"""Fill missing observation days from Bilibili's archived legacy region charts."""

import argparse
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit

import polars as pl

from collect_archive_stat_days import BV_ID, rate_delay
from collect_everyday import CHINA_TIME, aid_to_bvid, number
from collect_hot_search import WAYBACK, cdx_index, response_json
from database import Checkpoint, ParquetStore


ROUTE = "/x/web-interface/ranking/region"
COUNTERS = ("play", "likes", "coins", "favorites", "shares", "review", "video_review")


def observations(payload, observed_on, start):
    if not isinstance(payload, dict) or payload.get("code") != 0:
        return []
    data = payload.get("data")
    if not isinstance(data, list):
        return []
    records = []
    for video in data:
        bvid = video.get("bvid")
        if not isinstance(bvid, str) or not BV_ID.fullmatch(bvid):
            aid = number(str(video.get("aid") or ""))
            if not aid or not aid < (1 << 51):
                continue
            bvid = aid_to_bvid(aid)
        try:
            published = datetime.fromisoformat(video.get("create") or "").date()
        except ValueError:
            continue
        if not start <= published <= observed_on:
            continue
        metrics = tuple(number(str(video.get(key, ""))) for key in COUNTERS)
        if any(value is not None for value in metrics):
            records.append(((bvid, observed_on, *metrics), (
                bvid, video.get("title") or None, None, None, None, None, published,
            )))
    return records


def collect(store, start, end, video_seed):
    stream = f"internet_archive/region_stats/{start}/{end}"
    cursor = store.read_checkpoint(stream)
    if cursor == "complete":
        return
    covered = set(store.scan("stats").select("date").unique().collect()["date"])
    next_request = 0.0
    for year in range(start.year, end.year + 1):
        first, last = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        if cursor and last.strftime("%Y-%m") <= cursor:
            continue
        query = urlencode({
            "url": "api.bilibili.com" + ROUTE + "*",
            "output": "json", "filter": "statuscode:200", "collapse": "digest",
            "from": (first - timedelta(days=1)).strftime("%Y%m%d"),
            "to": last.strftime("%Y%m%d"), "fl": "timestamp,original,length",
        })
        by_day = {}
        for stamp, original, length in cdx_index(query)[1:]:
            if urlsplit(original).path.rstrip("/") != ROUTE or not length.isdecimal() or int(length) < 800:
                continue
            capture = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            day = capture.astimezone(CHINA_TIME).date()
            if first <= day <= last and day not in covered and (not cursor or day.strftime("%Y-%m") > cursor):
                by_day.setdefault(day, []).append((int(length), stamp, original))
        print(f"Region archive {year}: {len(by_day):,} indexed missing dates", flush=True)

        months = {}
        for day in sorted(by_day):
            months.setdefault(day.strftime("%Y-%m"), []).append(day)
        for month, days in months.items():
            stats, videos = [], []
            for day in days:
                for _, stamp, original in sorted(set(by_day[day]), reverse=True)[:3]:
                    time.sleep(max(0.0, next_request - time.monotonic()))
                    next_request = time.monotonic() + 1
                    try:
                        payload = response_json(f"{WAYBACK}/web/{stamp}id_/{original}", timeout=12)
                        found = observations(payload, day, store.start)
                    except HTTPError as error:
                        if error.code == 429:
                            delay = rate_delay(error.headers.get("Retry-After"))
                            next_request = max(next_request, time.monotonic() + delay)
                            print(f"Internet Archive requested a delay of {delay:.0f}s", flush=True)
                        continue
                    except (URLError, TimeoutError, OSError, ValueError):
                        continue
                    if found:
                        stats.extend(row for row, _ in found)
                        videos.extend(row for _, row in found)
                        break
            if video_seed and videos:
                seeds = pl.DataFrame(videos, schema=store.schema("videos"), orient="row")
                if video_seed.is_file():
                    seeds = pl.concat([pl.read_parquet(video_seed), seeds])
                video_seed.parent.mkdir(parents=True, exist_ok=True)
                scratch = video_seed.with_suffix(".tmp")
                try:
                    seeds.unique(subset="bvid").write_parquet(scratch, compression=store.storage["compression"])
                    scratch.replace(video_seed)
                finally:
                    scratch.unlink(missing_ok=True)
            rows = pl.DataFrame(stats, schema=store.schema("stats"), orient="row")
            store.write("stats", rows, checkpoint=Checkpoint(stream, cursor, month))
            cursor = month
            print(f"Region archive {month}: {rows.height:,} records on {rows['date'].n_unique():,} days", flush=True)
    empty = pl.DataFrame(schema=store.schema("stats"))
    store.write("stats", empty, checkpoint=Checkpoint(stream, cursor, "complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2020, 9, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2024, 5, 29))
    parser.add_argument("--video-seed", type=Path)
    args = parser.parse_args()
    store = ParquetStore()
    collect(store, max(store.start, args.start), min(store.end, args.end), args.video_seed)
