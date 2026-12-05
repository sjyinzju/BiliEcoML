"""Fill unobserved days from archived Bilibili popular and ranking responses."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit

import polars as pl

from collect_everyday import CHINA_TIME
from collect_hot_search import WAYBACK, response_json
from collect_videos import BVID
from database import Checkpoint, ParquetStore


ROUTES = ("/x/web-interface/popular", "/x/web-interface/ranking/v2")
COUNTERS = ("view", "like", "coin", "favorite", "share", "reply", "danmaku")


def counter(value):
    return value if type(value) is int and value >= 0 else None


def collect(store: ParquetStore, end: date, video_seed: Path | None) -> None:
    stream = "internet_archive/stats/missing_days"
    cursor = store.read_checkpoint(stream)
    if cursor == "complete":
        return
    with store.connect() as database:
        observed_days = {row[0] for row in database.sql("SELECT DISTINCT date FROM stats").fetchall()}

    groups = {}
    for route in ROUTES:
        query = urlencode({
            "url": "api.bilibili.com" + route + "*", "output": "json",
            "from": (store.start - timedelta(days=1)).strftime("%Y%m%d"),
            "to": end.strftime("%Y%m%d"), "filter": "statuscode:200",
            "fl": "timestamp,original,mimetype,length",
        })
        index = response_json(f"{WAYBACK}/cdx/search/cdx?{query}")
        for stamp, original, mime, length in index[1:]:
            url = urlsplit(original)
            if url.path.rstrip("/") != route or int(length) < 400:
                continue
            captured = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            day = captured.astimezone(CHINA_TIME).date()
            month = day.isoformat()[:7]
            if not store.start <= day <= end or day in observed_days or (cursor and month <= cursor):
                continue
            params = parse_qs(url.query)
            key = (day, route, params.get("pn", ["1"])[0], params.get("rid", ["0"])[0])
            groups.setdefault(key, []).append((stamp, original, mime))
        print(f"Internet Archive video index {route} {len(index) - 1:,} captures", flush=True)

    gate = Lock()
    next_request = 0.0

    def replay(group):
        nonlocal next_request
        day, captures = group
        for stamp, original, _ in sorted(set(captures), reverse=True):
            with gate:
                slot = max(time.monotonic(), next_request)
                next_request = slot + 0.75
            time.sleep(max(0.0, slot - time.monotonic()))
            try:
                payload = response_json(f"{WAYBACK}/web/{stamp}id_/{original}")
            except HTTPError as error:
                if error.code == 429:
                    retry_after = error.headers.get("Retry-After", "30")
                    with gate:
                        next_request = max(next_request, time.monotonic() + (int(retry_after) if retry_after.isdecimal() else 30))
                continue
            except (URLError, TimeoutError, ValueError):
                continue
            if not isinstance(payload, dict) or payload.get("code") != 0:
                continue
            data = payload.get("data") or {}
            stats, videos = [], []
            for video in data.get("list", []):
                bvid = video.get("bvid")
                if not isinstance(bvid, str) or not BVID.fullmatch(bvid):
                    continue
                values = video.get("stat") or {}
                counters = tuple(counter(values.get(field)) for field in COUNTERS)
                if any(value is not None for value in counters):
                    stats.append((bvid, day, *counters))
                pubdate = video.get("pubdate")
                if isinstance(pubdate, int) and 0 < pubdate < 4_102_444_800:
                    published = datetime.fromtimestamp(pubdate, CHINA_TIME).date()
                    if store.start <= published <= store.end:
                        videos.append((bvid, video.get("title") or None, video.get("desc") or None,
                                       None, video.get("tname") or None, None, published))
            if stats:
                return stamp, stats, videos
        return None, [], []

    months = {}
    for (day, _, _, _), captures in groups.items():
        months.setdefault(day.strftime("%Y-%m"), []).append((day, captures))
    seeds = []
    if video_seed and video_seed.is_file():
        seeds.extend(pl.read_parquet(video_seed).iter_rows())
    with ThreadPoolExecutor(max_workers=2) as executor:
        for month, requests in sorted(months.items()):
            latest = {}
            replays = 0
            for stamp, rows, videos in executor.map(replay, sorted(requests)):
                replays += bool(rows)
                seeds.extend(videos)
                for row in rows:
                    key = row[:2]
                    if key not in latest or stamp > latest[key][0]:
                        latest[key] = stamp, row
            if video_seed and seeds:
                video_seed.parent.mkdir(parents=True, exist_ok=True)
                pl.DataFrame(seeds, schema=store.schema("videos"), orient="row").unique(
                    subset="bvid", keep="last"
                ).write_parquet(video_seed, compression=store.storage["compression"])
            rows = pl.DataFrame([item[1] for item in latest.values()], schema=store.schema("stats"), orient="row")
            store.write("stats", rows, checkpoint=Checkpoint(stream, cursor, month))
            cursor = month
            print(f"Internet Archive video stats {month} {rows.height:,} video-days from {replays:,} valid captures", flush=True)
    store.write("stats", pl.DataFrame(schema=store.schema("stats")), checkpoint=Checkpoint(stream, cursor, "complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=date.fromisoformat, default=date(2024, 5, 29))
    parser.add_argument("--video-seed", type=Path, help="可选的同次快照视频元数据暂存文件")
    args = parser.parse_args()
    store = ParquetStore()
    collect(store, min(store.end, args.end), args.video_seed)
