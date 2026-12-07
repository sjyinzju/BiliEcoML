"""Collect archived Bilibili search keywords and the best observed daily ranks."""

import argparse
import gzip
import json
import re
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import polars as pl

from database import Checkpoint, ParquetStore


CHINA_TIME = timezone(timedelta(hours=8))
REQUEST_HEADERS = {"User-Agent": "BiliEcoML/1.0"}
TREND_RADAR_GAP = "theslugger/TrendRadar"
TREND_RADAR = {
    "NoriTang/trendradar": "1cd77c4177b2b279183b6621e832fab84b475262",
    "lqzxt/trendRadar": "57c35779b06fa48366bc2e6c7f5a2345d1717438",
    TREND_RADAR_GAP: "769ef78243df6986e72a83c6ed1ee4661cc63235",
}
SNAPSHOT = re.compile(r"[^/]+/output/(\d{4})年(\d{2})月(\d{2})日/txt/\d{2}时\d{2}分\.txt")
RESULT = re.compile(r"(\d+)\.\s+(.+?)(?:\s+\(排名\s*[:：]\s*(\d+)\))?$")
TREND_SECTIONS = {"bilibili 热搜", "bilibili-hot-search | bilibili 热搜"}
WAYBACK = "https://web.archive.org"
SEARCH_ENDPOINTS = (
    "s.search.bilibili.com/main/hotword*",
    "app.bilibili.com/x/v2/search/trending/ranking*",
    "api.bilibili.com/x/web-interface/search/square*",
    "api.bilibili.com/x/web-interface/wbi/search/square*",
)


def response_json(url: str, timeout: int = 25) -> dict | list:
    with urlopen(Request(url, headers=REQUEST_HEADERS), timeout=timeout) as response:
        return decode_json_payload(response.read())


def decode_json_payload(content: bytes) -> dict | list:
    if content.startswith(b"\x1f\x8b"):
        content = gzip.decompress(content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        wrapped = re.fullmatch(rb"\s*[A-Za-z_$][\w.$]*\s*\((.*)\)\s*;?\s*", content, re.DOTALL)
        if not wrapped:
            raise
        return json.loads(wrapped[1])


def cdx_index(query: str) -> list:
    for attempt in range(4):
        try:
            return response_json(f"{WAYBACK}/cdx/search/cdx?{query}", timeout=30)
        except (URLError, TimeoutError, IncompleteRead) as error:
            if attempt == 3 or (isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}):
                raise
            delay = 3 * (attempt + 1)
            if isinstance(error, HTTPError) and error.code == 429:
                wait = error.headers.get("Retry-After", "30")
                delay = int(wait) if wait.isdecimal() else 30
            print(f"Internet Archive index retry {attempt + 1} in {delay}s", flush=True)
            time.sleep(delay)


def trend_entries(snapshot: str):
    in_section = False
    for line in snapshot.splitlines():
        line = line.strip()
        if line in TREND_SECTIONS:
            in_section = True
            continue
        if not in_section:
            continue
        if not line:
            return
        result_text, _, source = line.partition(" [URL:")
        match = RESULT.fullmatch(result_text)
        if not match:
            return
        keyword = match[2].strip()
        if source:
            link = urlsplit(source.removesuffix("]"))
            if link.hostname != "search.bilibili.com":
                continue
            keyword = parse_qs(link.query).get("keyword", [keyword])[0].strip()
        if keyword:
            yield keyword, int(match[3] or match[1]), None


def hot_rows(store: ParquetStore, items: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(items, schema=store.schema("hot_search"), orient="row")


def collect_trend_radar(store: ParquetStore, archives: dict[str, str] = TREND_RADAR) -> None:
    for repository, revision in archives.items():
        stream = f"trend_radar/{repository}/hot_search"
        cursor = store.read_checkpoint(stream)
        if cursor == "complete":
            continue
        start, end = store.start, store.end
        if repository == TREND_RADAR_GAP:
            start = max(start, date(2025, 6, 17))
            end = min(end, date(2025, 10, 31))
        observations = []
        month = None
        snapshots = 0

        def flush() -> None:
            nonlocal cursor
            store.write("hot_search", hot_rows(store, observations), checkpoint=Checkpoint(stream, cursor, month))
            print(f"{repository} {month} {len(observations):,} keyword observations", flush=True)
            cursor = month
            observations.clear()

        url = f"https://codeload.github.com/{repository}/tar.gz/{revision}"
        request = Request(url, headers=REQUEST_HEADERS)
        with urlopen(request, timeout=60) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                match = SNAPSHOT.fullmatch(member.name)
                if not match or not member.isfile():
                    continue
                observed_on = date(int(match[1]), int(match[2]), int(match[3]))
                if observed_on > end:
                    break
                observed_month = observed_on.isoformat()[:7]
                if observed_on < start or (cursor and observed_month <= cursor):
                    continue
                if month and observed_month != month:
                    flush()
                month = observed_month
                with archive.extractfile(member) as file:
                    snapshot = file.read().decode("utf-8-sig")
                previous_count = len(observations)
                observations.extend((observed_on, *entry) for entry in trend_entries(snapshot))
                snapshots += len(observations) > previous_count
            if month:
                flush()
        store.write("hot_search", hot_rows(store, []), checkpoint=Checkpoint(stream, cursor, "complete"))
        print(f"{repository} {snapshots:,} snapshots with Bilibili search keywords", flush=True)


def search_entries(payload: dict):
    if payload.get("code", 0) != 0:
        return
    source = payload.get("data") or payload
    source = source.get("trending") or source
    for key in ("list", "top_list"):
        for index, item in enumerate(source.get(key) or [], 1):
            keyword = item.get("keyword") or item.get("show_name")
            if not isinstance(keyword, str) or not keyword.strip():
                continue
            rank = item.get("pos") or item.get("position") or (index if key == "list" else None)
            heat = item.get("heat_score")
            if not isinstance(rank, int) or rank < 1:
                rank = None
            if not isinstance(heat, (int, float)) or heat < 0:
                heat = None
            yield keyword.strip(), rank, heat


def collect_wayback(
    store: ParquetStore, all_captures: bool, missing_days: bool = False, *, covered_app: bool = False,
) -> None:
    stream = "internet_archive/hot_search/all" if all_captures else "internet_archive/hot_search/daily"
    if missing_days:
        stream += "/missing-days"
    if covered_app:
        stream += "/app-covered"
    cursor = store.read_checkpoint(stream)
    if cursor == "complete":
        return
    start = max(store.start, date(2025, 11, 1)) if covered_app else store.start
    endpoints = (SEARCH_ENDPOINTS[1],) if covered_app else SEARCH_ENDPOINTS
    covered = set()
    if missing_days or covered_app:
        with store.connect() as connection:
            covered = {row[0] for row in connection.sql("SELECT DISTINCT date FROM hot_search").fetchall()}
    groups = {}
    months = {}
    for endpoint in endpoints:
        query = urlencode({
            "url": endpoint,
            "from": (start - timedelta(days=1)).strftime("%Y%m%d"),
            "to": store.end.strftime("%Y%m%d"),
            "output": "json", "filter": "statuscode:200", "collapse": "digest",
        })
        index = cdx_index(query)
        for _, stamp, original, mime, _, _, length in index[1:]:
            captured_at = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            seen_on = captured_at.astimezone(CHINA_TIME).date()
            month = seen_on.isoformat()[:7]
            eligible = (seen_on in covered) == covered_app
            if start <= seen_on <= store.end and eligible and (cursor is None or month > cursor):
                groups.setdefault((seen_on, endpoint), []).append((stamp, original, mime, int(length)))
        print(f"Internet Archive indexes read {endpoint}", flush=True)
    for (seen_on, _), captures in groups.items():
        captures.sort(key=lambda c: (c[2] == "application/json", c[3], c[0]), reverse=True)
        months.setdefault(seen_on.isoformat()[:7], []).append((seen_on, captures))

    request_lock = threading.Lock()
    next_request = 0.0

    def replay(group: tuple[date, list[tuple]]) -> tuple[list[tuple], int, int]:
        nonlocal next_request
        seen_on, captures = group
        observations = []
        completed = failures = 0
        captures = [capture for capture in captures if capture[3] >= 300]
        if not all_captures:
            captures = captures[:4]
        for stamp, original, _, length in captures:
            with request_lock:
                requested_at = max(next_request, time.monotonic())
                next_request = requested_at + 0.35
            time.sleep(max(0.0, requested_at - time.monotonic()))
            try:
                payload = response_json(f"{WAYBACK}/web/{stamp}id_/{original}", timeout=12)
            except HTTPError as error:
                failures += 1
                if error.code == 429:
                    wait = error.headers.get("Retry-After", "30")
                    with request_lock:
                        next_request = max(next_request, time.monotonic() + (int(wait) if wait.isdecimal() else 30))
                    print(f"Internet Archive replay limit, retry delay {wait}", flush=True)
                continue
            except (URLError, TimeoutError, IncompleteRead, ValueError):
                failures += 1
                continue
            if not isinstance(payload, dict):
                continue
            source_time = payload.get("timestamp")
            if isinstance(source_time, (float, int)) and 946_684_800 <= source_time <= 4_102_444_800:
                observed = datetime.fromtimestamp(source_time, CHINA_TIME).date()
            else:
                observed = seen_on
            if store.start <= observed <= store.end:
                found = [(observed, *row) for row in search_entries(payload)]
                if found:
                    observations.extend(found)
                    completed += 1
                    if not all_captures:
                        break
        return observations, completed, failures

    with ThreadPoolExecutor(max_workers=3) as executor:
        for month, daily_groups in sorted(months.items()):
            print(f"Internet Archive {month} replaying {len(daily_groups):,} daily groups", flush=True)
            rows = []
            completed = failures = 0
            for found, source_count, failed_count in executor.map(replay, sorted(daily_groups)):
                rows.extend(found)
                completed += source_count
                failures += failed_count
            store.write("hot_search", hot_rows(store, rows), checkpoint=Checkpoint(stream, cursor, month))
            cursor = month
            print(
                f"Internet Archive {month} {len(rows):,} keyword observations, "
                f"{completed:,} valid captures, {failures:,} replay failures",
                flush=True,
            )
    store.write("hot_search", hot_rows(store, []), checkpoint=Checkpoint(stream, cursor, "complete"))


def collect_rsshub_archive(store: ParquetStore) -> None:
    # RSSHub's archived feed retains the order of the official trending list.
    stream = "internet_archive/rsshub/hot_search/20241001070415"
    if store.read_checkpoint(stream):
        return
    capture = "/web/20241001070415id_/https://rsshub.app/bilibili/hot-search"
    with urlopen(Request(WAYBACK + capture, headers=REQUEST_HEADERS), timeout=20) as response:
        if not urlsplit(response.geturl()).path.startswith(capture):
            raise ValueError("RSSHub capture redirected")
        body = response.read(1_000_000)
    if body.startswith(b"\x1f\x8b"):
        body = gzip.decompress(body)
    channel = ElementTree.fromstring(body).find("channel")
    # The cached feed was built before the Internet Archive retrieval date.
    observed_on = parsedate_to_datetime(channel.findtext("lastBuildDate")).astimezone(CHINA_TIME).date()
    if not store.start <= observed_on <= store.end:
        return
    source = urlsplit(channel.findtext("link"))
    if source.hostname != "api.bilibili.com" or source.path != "/x/web-interface/wbi/search/square":
        raise ValueError("RSSHub feed does not identify the official search endpoint")
    entries = []
    for rank, item in enumerate(channel.findall("item"), 1):
        keyword = item.findtext("title", "").strip()
        if keyword:
            entries.append((observed_on, keyword, rank, None))
    if entries:
        store.write("hot_search", hot_rows(store, entries), checkpoint=Checkpoint(stream, None, "complete"))
    print(f"RSSHub archive {observed_on}: {len(entries):,} ranked keywords", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("trend-radar", "wayback", "wayback-app-covered", "rsshub-archive", "all"), default="all")
    parser.add_argument("--every-wayback-capture", action="store_true", help="Replay all indexed captures instead of prioritizing daily coverage")
    parser.add_argument("--missing-days", action="store_true", help="Replay Wayback dates without existing rows")
    args = parser.parse_args()
    store = ParquetStore()
    if args.source in ("trend-radar", "all"):
        collect_trend_radar(store)
    if args.source in ("wayback", "all"):
        collect_wayback(store, args.every_wayback_capture, args.missing_days)
    if args.source == "wayback-app-covered":
        collect_wayback(store, False, covered_app=True)
    if args.source == "rsshub-archive":
        collect_rsshub_archive(store)


if __name__ == "__main__":
    main()
