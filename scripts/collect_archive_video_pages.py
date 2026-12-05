"""Find exact counters from the archived HTML of public Bilibili videos."""

import argparse
import gzip
import json
import re
import time
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import polars as pl

from collect_everyday import CHINA_TIME
from collect_hot_search import REQUEST_HEADERS, WAYBACK, cdx_index
from database import Checkpoint, ParquetStore


COUNTERS = ("view", "like", "coin", "favorite", "share", "reply", "danmaku")
INITIAL_STATE = re.compile(r"window\.__INITIAL_STATE__\s*=\s*")
TARGETS = {
    "2020-11": ("BV1E7411k7Qy", "BV19a411w7g1", "BV18C4y1h7qb", "BV1hD4y1o7UM", "BV1DE411T76v", "BV1GV411C7hf"),
    "2021-06": ("BV1E7411k7Qy", "BV19a411w7g1", "BV18C4y1h7qb", "BV14z4y1S7s2", "BV1DE411T76v", "BV17q4y1J7Td"),
}


def capture_rows(month: str, bvid: str):
    first = date.fromisoformat(f"{month}-01")
    next_month = (first + timedelta(days=32)).replace(day=1)
    query = urlencode({
        "url": f"www.bilibili.com/video/{bvid}*", "from": (first - timedelta(days=1)).strftime("%Y%m%d"),
        "to": (next_month - timedelta(days=1)).strftime("%Y%m%d"), "output": "json",
        "filter": "statuscode:200", "fl": "timestamp,original", "collapse": "timestamp:8",
    })
    index = cdx_index(query)
    for stamp, original in reversed(index[1:]):
        captured_at = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        day = captured_at.astimezone(CHINA_TIME).date()
        if not first <= day < next_month:
            continue
        time.sleep(1)
        try:
            archive = f"{WAYBACK}/web/{stamp}id_/{original}"
            with urlopen(Request(archive, headers=REQUEST_HEADERS), timeout=20) as response:
                archived_at = response.headers.get("Memento-Datetime")
                if archived_at and parsedate_to_datetime(archived_at) != captured_at:
                    continue
                if not archived_at and f"/web/{stamp}id_/" not in response.geturl():
                    continue
                body = response.read(4 * 1024 * 1024)
        except HTTPError as error:
            if error.code == 429:
                wait = error.headers.get("Retry-After", "30")
                time.sleep(int(wait) if wait.isdecimal() else 30)
            continue
        except (URLError, TimeoutError):
            continue
        if body.startswith(b"\x1f\x8b"):
            try:
                body = gzip.decompress(body)
            except (EOFError, gzip.BadGzipFile):
                continue
        page = body.decode("utf-8", errors="replace")
        assignment = INITIAL_STATE.search(page)
        if not assignment:
            continue
        try:
            state, _ = json.JSONDecoder().raw_decode(page[assignment.end():])
        except json.JSONDecodeError:
            continue
        video = state.get("videoData") or {}
        if (video.get("bvid") or state.get("bvid")) != bvid:
            continue
        values = video.get("stat") or {}
        counters = tuple(values.get(key) for key in COUNTERS)
        counters = tuple(value if type(value) is int and value >= 0 else None for value in counters)
        if any(value is not None for value in counters):
            yield stamp, (bvid, day, *counters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="可选的独立统计暂存 Parquet")
    args = parser.parse_args()
    store = ParquetStore()
    stream = "internet_archive/stats/archived_video_pages"
    cursor = store.read_checkpoint(stream)
    if args.output is None and cursor == "complete":
        raise SystemExit(0)
    latest = {}
    for month, videos in TARGETS.items():
        for bvid in videos:
            found = list(capture_rows(month, bvid))
            print(month, bvid, len(found), flush=True)
            for captured, row in found:
                if row[:2] not in latest or captured > latest[row[:2]][0]:
                    latest[row[:2]] = captured, row
            time.sleep(1)
        if args.output and latest:
            rows = pl.DataFrame([value[1] for value in latest.values()], schema=store.schema("stats"), orient="row")
            rows.write_parquet(args.output, compression=store.storage["compression"])
    if args.output is None and latest:
        rows = pl.DataFrame([value[1] for value in latest.values()], schema=store.schema("stats"), orient="row")
        known = store.scan("stats").select("bvid", "date")
        rows = rows.lazy().join(known, on=["bvid", "date"], how="anti").collect(engine="streaming")
        store.write("stats", rows, checkpoint=Checkpoint(stream, cursor, "complete"))
