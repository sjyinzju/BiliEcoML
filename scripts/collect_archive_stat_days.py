"""Fill early missing days with dated video-counter snapshots from Internet Archive."""

import argparse
import gzip
import json
import re
import time
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import polars as pl

from collect_everyday import CHINA_TIME, aid_to_bvid
from collect_hot_search import REQUEST_HEADERS, WAYBACK, cdx_index
from database import Checkpoint, ParquetStore


ENDPOINT = "/x/web-interface/archive/stat"
COUNTERS = ("view", "like", "coin", "favorite", "share", "reply", "danmaku")
BV_ID = re.compile(r"BV[0-9a-zA-Z]{10}")


def replay(stamp: str, original: str, observed_on: date) -> tuple | None:
    url = f"{WAYBACK}/web/{stamp}id_/{original}"
    with urlopen(Request(url, headers=REQUEST_HEADERS), timeout=12) as response:
        if not urlsplit(response.geturl()).path.startswith(f"/web/{stamp}id_/"):
            return None
        content = response.read()
    if content.startswith(b"\x1f\x8b"):
        content = gzip.decompress(content)
    body = json.loads(content)
    if body.get("code") != 0:
        return None
    data = body.get("data") or {}
    bvid = data.get("bvid")
    if not isinstance(bvid, str) or not BV_ID.fullmatch(bvid):
        aid = data.get("aid")
        if type(aid) is not int or not 0 < aid < (1 << 51):
            return None
        bvid = aid_to_bvid(aid)
    measures = (data.get(counter) for counter in COUNTERS)
    counts = tuple(value if type(value) is int and value >= 0 else None for value in measures)
    return (bvid, observed_on, *counts) if any(value is not None for value in counts) else None


def rate_delay(header: str | None) -> float:
    if not header:
        return 30
    if header.isdecimal():
        return float(header)
    try:
        return max(1.0, (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return 30


def collect(project: ParquetStore, output: ParquetStore, end: date, start: date | None = None) -> None:
    end = min(end, project.end)
    window_start = max(project.start, start or project.start)
    stream = f"internet_archive/archive_stat/{end.isoformat()}"
    if window_start != project.start:
        stream += f'/from-{window_start.isoformat()}'
    cursor = output.read_checkpoint(stream)
    if cursor == "complete":
        return
    existing = set(project.scan("stats").select("date").unique().collect()["date"])
    next_request = 0.0

    month = window_start.replace(day=1)
    while month <= end:
        last_day = month.replace(day=monthrange(month.year, month.month)[1])
        month_start = max(window_start, month)
        month_end = min(end, last_day)
        month_label = month.strftime("%Y-%m")
        month = last_day + timedelta(days=1)
        if cursor and month_label <= cursor:
            continue
        missing = [
            month_start + timedelta(days=offset)
            for offset in range((month_end - month_start).days + 1)
            if month_start + timedelta(days=offset) not in existing
        ]
        if not missing:
            continue
        query = urlencode({
            "url": "api.bilibili.com" + ENDPOINT + "*", "output": "json",
            "from": (missing[0] - timedelta(days=1)).strftime("%Y%m%d"), "to": missing[-1].strftime("%Y%m%d"),
            "filter": "statuscode:200", "collapse": "digest", "fl": "timestamp,original,mimetype,length",
        })
        print(f"Archive stat {month_label} looking for {len(missing):,} missing dates", flush=True)
        index = cdx_index(query)
        groups = {}
        for stamp, original, mime, length in index[1:]:
            if mime != "application/json" or not length.isdecimal() or int(length) < 250:
                continue
            if urlsplit(original).path.rstrip("/") != ENDPOINT:
                continue
            observed = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            day = observed.astimezone(CHINA_TIME).date()
            if month_start <= day <= month_end and day not in existing:
                groups.setdefault(day, []).append((stamp, original))

        rows = []
        for day, candidates in sorted(groups.items()):
            for stamp, original in sorted(set(candidates), reverse=True)[:3]:
                time.sleep(max(0.0, next_request - time.monotonic()))
                next_request = time.monotonic() + 1
                try:
                    row = replay(stamp, original, day)
                except HTTPError as error:
                    if error.code == 429:
                        delay = rate_delay(error.headers.get("Retry-After"))
                        next_request = max(next_request, time.monotonic() + delay)
                        print(f"Internet Archive requested a delay of {delay:.0f}s", flush=True)
                    continue
                except (URLError, TimeoutError, OSError, ValueError):
                    continue
                if row is not None:
                    rows.append(row)
                    break
        data = pl.DataFrame(rows, schema=output.schema("stats"), orient="row")
        output.write("stats", data, checkpoint=Checkpoint(stream, cursor, month_label))
        cursor = month_label
        print(f"Archive stat {month_label} {len(rows):,} newly observed days out of {len(groups):,} indexed", flush=True)
    output.write("stats", pl.DataFrame(schema=output.schema("stats")), checkpoint=Checkpoint(stream, cursor, "complete"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-dir", type=Path, help="Write to an isolated data directory")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat, default=date(2020, 9, 30))
    args = parser.parse_args()
    project = ParquetStore()
    output = project
    if args.staging_dir:
        output = ParquetStore()
        output.data_root = args.staging_dir.resolve()
        output.checkpoint_file = output.data_root / ".state" / "checkpoints.json"
    collect(project, output, args.end, args.start)


if __name__ == "__main__":
    main()
