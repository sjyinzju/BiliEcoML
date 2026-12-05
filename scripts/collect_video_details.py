"""Collect public Bilibili video details and stage the configured video columns."""

import argparse
import asyncio
import json
import os
from datetime import date
from itertools import zip_longest
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import polars as pl
import yaml
from bpi import AsyncBpiClient
from bpi.errors import ApiError, BpiError

from collect_interactions import BVID, AccessLimit, Bilibili, read_seeds, video_fields
from database import ParquetStore


def text_or_null(value):
    return value if isinstance(value, str) and value.strip() else None


def normalize(row, store):
    bvid = row.get("bvid")
    stamp = row.get("publish_date")
    if not isinstance(bvid, str) or not BVID.fullmatch(bvid) or not isinstance(stamp, str):
        return None
    try:
        published = date.fromisoformat(stamp)
    except ValueError:
        return None
    if not store.start <= published <= store.end:
        return None
    tags = list(dict.fromkeys(tag for tag in row.get("tags") or () if text_or_null(tag)))
    return {
        "bvid": bvid,
        "title": text_or_null(row.get("title")),
        "description": text_or_null(row.get("description")),
        "tags": tags or None,
        "category": text_or_null(row.get("category")),
        "topic": text_or_null(row.get("topic")),
        "publish_date": published,
    }


def fill_archive_categories(videos, catalogs):
    missing = {bvid for bvid, row in videos.items() if "category" not in row}
    for catalog in catalogs:
        if not missing:
            return
        if catalog.is_dir():
            for page in sorted(catalog.glob("*.ndjson")):
                with page.open(encoding="utf-8") as stream:
                    for line in stream:
                        row = json.loads(line)
                        bvid, category = row.get("bvid"), text_or_null(row.get("tname"))
                        if bvid in missing and category:
                            videos[bvid]["category"] = category
                            missing.remove(bvid)
        elif catalog.suffix == ".parquet":
            source = pl.scan_parquet(catalog)
            if {"bvid", "category"} <= set(source.collect_schema().names()):
                rows = source.select("bvid", "category").filter(pl.col("bvid").is_in(sorted(missing))).collect()
                for bvid, category in rows.iter_rows():
                    if bvid in missing and text_or_null(category):
                        videos[bvid]["category"] = category
                        missing.remove(bvid)


def write_stage(store, inputs, catalogs, output):
    videos = {}
    for path in inputs:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = normalize(json.loads(line), store)
                if row:
                    saved = videos.setdefault(row["bvid"], {})
                    saved.update({field: value for field, value in row.items() if value is not None})
    fill_archive_categories(videos, catalogs)
    frame = pl.DataFrame(list(videos.values()), schema=store.schema("videos"))
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.with_suffix(".tmp")
    try:
        frame.write_parquet(scratch, compression=store.storage["compression"])
        scratch.replace(output)
    finally:
        scratch.unlink(missing_ok=True)
    counts = {field: frame.height - frame[field].null_count() for field in frame.columns}
    months = frame["publish_date"].dt.strftime("%Y-%m").n_unique()
    print(f"暂存 {frame.height:,} 个视频、{months} 个月，非空字段 {json.dumps(counts, ensure_ascii=False)}", flush=True)
    return set(videos)


def seed_order(store, seed_files, timezone):
    groups = [read_seeds(store, [path], [], timezone) for path in seed_files]
    return dict.fromkeys(seed for group in zip_longest(*groups) for seed in group if seed)


async def collect(store, config, args, seeds, details_file, unavailable_file):
    source = config["sources"]["bpi_py"]
    timezone = ZoneInfo(config["collection"]["timezone"])
    cookie = os.environ.get(source["cookie_env"])
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bilibili.com/"}
    if cookie:
        headers["Cookie"] = cookie
    success = 0
    visited = 0
    async with AsyncBpiClient(cookie=cookie, timeout=12) as bpi:
        async with httpx.AsyncClient(headers=headers, timeout=12) as http:
            api = Bilibili(bpi, http, args.delay, cookie, timezone, source["api_base"].rstrip("/"))
            with details_file.open("a", encoding="utf-8") as details, unavailable_file.open("a", encoding="utf-8") as unavailable:
                for seed in seeds:
                    visited += 1
                    try:
                        view, tags = await api.video(seed)
                    except AccessLimit:
                        break
                    except (BpiError, httpx.HTTPError) as error:
                        if isinstance(error, ApiError) and error.code in {-403, -404, 62002, 62004, 62012}:
                            unavailable.write(seed + "\n")
                            unavailable.flush()
                        print(f"{seed} 详情 {type(error).__name__} {getattr(error, 'code', '')}", flush=True)
                        continue
                    timestamp = view.get("pubdate")
                    published = api.posted_on(timestamp) if timestamp else None
                    if published is None or not store.start <= published <= store.end:
                        unavailable.write(seed + "\n")
                        unavailable.flush()
                        continue
                    row = video_fields(view, tags, published, [])
                    row["category"] = text_or_null(row["category"]) or view.get("tname_v2")
                    metadata = normalize(row, store)
                    if metadata:
                        metadata["publish_date"] = published.isoformat()
                        details.write(json.dumps(metadata, ensure_ascii=False) + "\n")
                        details.flush()
                        success += 1
                    if visited % 50 == 0:
                        print(f"详情已访问 {visited:,}/{len(seeds):,}，收到 {success:,} 条研究期记录", flush=True)
    print(f"详情访问 {visited:,}/{len(seeds):,}，新增 {success:,} 条研究期记录", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="append", type=Path, default=[], help="复用互动采集产生的详情 JSONL")
    parser.add_argument("--seed-file", action="append", type=Path, default=[], help="候选 BV Parquet 或 Viewer 页目录")
    parser.add_argument("--state", type=Path, required=True, help="保留已访问 BV 的本地续采目录")
    parser.add_argument("--output", type=Path, required=True, help="七字段暂存 Parquet")
    parser.add_argument("--delay", type=float, default=1.25, help="API 请求最短间隔（秒）")
    parser.add_argument("--limit", type=int, help="单次运行最多访问的视频数，0 仅整理现有详情")
    args = parser.parse_args()
    if args.delay < 1 or (args.limit is not None and args.limit < 0):
        parser.error("delay 至少为 1 秒，limit 不能为负")

    store = ParquetStore()
    args.state.mkdir(parents=True, exist_ok=True)
    details_file = args.state / "details.jsonl"
    unavailable_file = args.state / "unavailable.txt"
    committed_file = args.state / "committed.txt"
    details_file.touch(exist_ok=True)
    unavailable_file.touch(exist_ok=True)
    inputs = [*args.reuse, details_file]
    completed = write_stage(store, inputs, args.seed_file, args.output)
    if args.seed_file and args.limit != 0:
        completed.update(unavailable_file.read_text(encoding="utf-8").splitlines())
        if committed_file.is_file():
            completed.update(committed_file.read_text(encoding="utf-8").splitlines())
        config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
        timezone = ZoneInfo(config["collection"]["timezone"])
        seeds = [seed for seed in seed_order(store, args.seed_file, timezone) if BVID.fullmatch(seed) and seed not in completed]
        try:
            asyncio.run(collect(store, config, args, seeds[:args.limit], details_file, unavailable_file))
        finally:
            write_stage(store, inputs, args.seed_file, args.output)


if __name__ == "__main__":
    main()
