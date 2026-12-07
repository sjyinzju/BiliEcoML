"""Read original Bilibili video metadata from the Common Crawl public archive."""

import argparse
import gzip
import json
import re
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

import brotli
import httpx
import polars as pl
import yaml

from collect_archive_video_pages import INITIAL_STATE
from collect_everyday import aid_to_bvid, bvid_to_aid
from collect_interactions import video_fields
from collect_video_history import CHINA_TIME, START, END, nonempty, stage_rows, timestamp
from database import ParquetStore


BASE = "https://data.commoncrawl.org"
PREFIX = b"com,bilibili)/video/"
AFTER = b"com,bilibili)/video0"


def ranged(client, url, offset, length):
    headers = {"Range": f"bytes={offset}-{offset+length-1}", "Accept-Encoding": "identity"}
    with client.stream("GET", url, headers=headers) as response:
        response.raise_for_status()
        extent = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not extent.startswith(f"bytes {offset}-"):
            raise RuntimeError(f"range not served at {offset}, status {response.status_code}")
        return response.read(), int(extent.rsplit("/", 1)[1])


def index_blocks(client, root):
    cluster = root + "/cluster.idx"
    _, total = ranged(client, cluster, 0, 1)
    low, high = 0, total - 1
    while high - low > 16384:
        mid = (low + high) // 2
        body, _ = ranged(client, cluster, mid, min(16384, total - mid))
        first = body.split(b"\n", 2)[1].split(b" ", 1)[0]
        if first < PREFIX:
            low = mid
        else:
            high = mid
    start = max(0, low - 16384)
    prev = None
    seen_start = False
    while start < total:
        body, _ = ranged(client, cluster, start, min(65536, total - start))
        lines = body.splitlines(keepends=True)
        for line in (lines[1:-1] if start else lines[:-1]):
            key = line.split(b" ", 1)[0]
            if key < PREFIX:
                prev = line
            else:
                if not seen_start:
                    if prev:
                        yield prev
                    seen_start = True
                if key >= AFTER:
                    return
                yield line
        start += len(body) - len(lines[-1]) - 1


def lookup(crawl, work):
    output = work / f"{crawl}.json"
    if output.is_file():
        return
    root = f"{BASE}/cc-index/collections/{crawl}/indexes"
    with httpx.Client(timeout=23, follow_redirects=True) as client:
        captures = []
        blocks = list(index_blocks(client, root))
        for line in blocks:
            _, file, offset, length, _ = line.decode("utf-8").split("\t")
            compressed, _ = ranged(client, f"{root}/{file}", int(offset), int(length))
            for item in gzip.decompress(compressed).splitlines():
                if not item.startswith(PREFIX):
                    continue
                key, stamp, payload = item.split(b" ", 2)
                row = json.loads(payload)
                if row["status"] == "200" and urlsplit(row["url"]).path.startswith("/video/"):
                    captures.append(dict(row, timestamp=stamp.decode()))
        output.write_text(json.dumps(captures, ensure_ascii=False), encoding="utf-8")
        print(crawl, "index blocks", len(blocks), "available captures", len(captures), flush=True)


def video_id(url):
    match = re.fullmatch(r"/video/(BV[A-Za-z0-9]{10}|av[0-9]+)/?", urlsplit(url).path)
    if match:
        value = match[1]
        return aid_to_bvid(int(value[2:])) if value.startswith("av") else value


def metadata(record, origin, bvid):
    warc_headers, _, response = gzip.decompress(record).partition(b"\r\n\r\n")
    if b"warc-type: response" not in warc_headers.lower():
        return None
    headers, _, body = response.partition(b"\r\n\r\n")
    coding = re.search(rb"(?im)^content-encoding:\s*([^\r\n]+)", headers)
    if coding:
        value = coding[1].strip().lower()
        if value == b"gzip" and body.startswith(b"\x1f\x8b"):
            body = gzip.decompress(body)
        elif value == b"br":
            body = brotli.decompress(body)
        elif value == b"deflate":
            body = zlib.decompress(body)
    page = body.decode("utf-8", errors="replace")
    marker = INITIAL_STATE.search(page)
    if not marker:
        return None
    document, _ = json.JSONDecoder().raw_decode(page[marker.end():])
    view = document.get("videoData") or {}
    if view.get("bvid") != bvid and (
        view.get("bvid") or not isinstance(view.get("aid"), int) or aid_to_bvid(view["aid"]) != bvid
    ):
        return None
    stamp = view.get("pubdate")
    if not isinstance(stamp, int) or stamp <= 0:
        return None
    date_published = datetime.fromtimestamp(stamp, CHINA_TIME).date()
    observed = datetime.strptime(origin["timestamp"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    if not START <= date_published <= min(END, observed.astimezone(CHINA_TIME).date()):
        return None
    tags = document.get("tags") or []
    row = video_fields({**view, "bvid": bvid}, tags, date_published, [])
    row["publish_date"] = date_published
    views = (view.get("stat") or {}).get("view")
    row.update(
        artifact=f"{BASE}/{origin['filename']}#bytes={origin['offset']},{origin['length']}",
        observed_at=observed.isoformat(), retrieved_at=timestamp(),
        reported_views=views if type(views) is int and views >= 0 else None,
    )
    return row


def fetch_archive(store, work, aid_floor, limit, priority, start_year, collections):
    target = work / "common_crawl"
    target.mkdir(parents=True, exist_ok=True)
    records = {}
    for collection in sorted(collections, reverse=True):
        catalog = work / f"{collection}.json"
        if not catalog.is_file():
            continue
        for rec in json.loads(catalog.read_text(encoding="utf-8")):
            if bvid := video_id(rec["url"]):
                records.setdefault(bvid, rec)
    pending = [(bvid, rec) for bvid, rec in records.items()
               if (bvid_to_aid(bvid) or 0) >= aid_floor and not (target / f"{bvid}.parquet").is_file()]
    start = START.replace(year=start_year)
    if pending:
        candidates = pl.LazyFrame({"bvid": [bvid for bvid, _ in pending]})
        fields = ("title", "description", "tags", "category")
        skipped = set(
            store.scan("videos").select("bvid", "publish_date", *fields)
            .join(candidates, on="bvid", how="semi")
            .filter(
                ~pl.col("publish_date").is_between(start, END)
                | pl.all_horizontal(nonempty(field, field) for field in fields)
            )
            .select("bvid").collect(engine="streaming")["bvid"]
        )
        pending = [(bvid, rec) for bvid, rec in pending if bvid not in skipped]
    months = defaultdict(list)
    for pair in sorted(pending):
        months[pair[1]["timestamp"][:6]].append(pair)
    pending = [pair for wave in zip_longest(*months.values()) for pair in wave if pair]
    pending.sort(key=lambda pair: pair[0] not in priority)
    print(f"Common Crawl: {len(records):,} indexed BV, {len(pending):,} prioritized BV", flush=True)
    paused = Event()
    with httpx.Client(timeout=22, headers={"User-Agent": "BiliEcoML public research"}) as client:
        def fetch(pair):
            if paused.is_set():
                return 0
            bvid, rec = pair
            try:
                data, _ = ranged(client, f"{BASE}/{rec['filename']}", int(rec["offset"]), int(rec["length"]))
                row = metadata(data, rec, bvid)
                if row and row["publish_date"] < start:
                    row = None
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 429:
                    paused.set()
                return 0
            except (httpx.TransportError, RuntimeError, ValueError, OSError, EOFError, brotli.error, zlib.error):
                return 0
            stage_rows(store, [row] if row else [], target / f"{bvid}.parquet")
            return int(row is not None)

        with ThreadPoolExecutor(max_workers=16) as pool:
            total = 0
            for n, added in enumerate(pool.map(fetch, pending[:limit]), 1):
                total += added
                if paused.is_set():
                    print("Common Crawl 返回 429，保留已读取记录。", flush=True)
                    break
                if n % 1000 == 0:
                    print(f"Common Crawl: {n:,} records checked, {total:,} dated videos", flush=True)
    print(f"Common Crawl: {total:,} dated videos in this batch", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-year", type=int, default=START.year, choices=range(START.year, END.year + 1))
    parser.add_argument("--collections", nargs="+", metavar="CC-MAIN-YYYY-WW")
    parser.add_argument("--prioritize", type=Path, help="优先读取其中 BV 的 Parquet 文件")
    args = parser.parse_args()
    store = ParquetStore()
    config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
    source = config["sources"]["common_crawl_video_history"]
    collections = args.collections or source["collections"]
    args.work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(lookup, crawl, args.work): crawl for crawl in collections}
        for task, crawl in tasks.items():
            try:
                task.result()
            except (httpx.HTTPError, RuntimeError, ValueError) as error:
                print(crawl, type(error).__name__, str(error)[:150], flush=True)
    if not args.index_only:
        priority = set(pl.read_parquet(args.prioritize, columns=["bvid"])["bvid"]) if args.prioritize else set()
        fetch_archive(store, args.work, source["aid_priority_floor"], args.limit, priority, args.start_year, collections)


if __name__ == "__main__":
    main()
