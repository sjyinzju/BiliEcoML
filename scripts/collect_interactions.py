"""Collect dated Bilibili comments and danmaku for known video IDs."""

import argparse
import asyncio
import json
import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import islice, zip_longest
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import polars as pl
import yaml
from bpi import AsyncBpiClient
from bpi.errors import ApiError, BpiError, HttpStatusError
from filelock import FileLock

from database import Checkpoint, ParquetStore


TYPES = ("comment", "danmaku")
STREAM = "bilibili_public"
BVID = re.compile(r"BV[0-9A-Za-z]{10}")
PACING_CODES = {412, 429, -352, -412, -429}


@dataclass(frozen=True)
class Record:
    scope: int
    source_id: int
    text: str | None
    date: date


def sample_records(records, tiers, seed):
    """Cover months, then days, then allocate extra draws by remaining counts."""
    unique = {(row.scope, row.source_id): row for row in records if row.text and row.text.strip()}
    total = len(unique)
    tier = next(
        tier for tier in tiers
        if total >= tier["min_count"] and (tier["max_count"] is None or total <= tier["max_count"])
    )
    limit = tier["sample_size"]
    if limit is None or total <= limit:
        return list(unique.values()), total

    rng = random.Random(seed)
    by_day = defaultdict(list)
    by_month = defaultdict(list)
    for row in sorted(unique.values(), key=lambda row: (row.date, row.scope, row.source_id)):
        by_day[row.date].append(row)
    for day, rows in by_day.items():
        by_month[(day.year, day.month)].append(day)
        rng.shuffle(rows)

    months = list(by_month)
    rng.shuffle(months)
    covered = [rng.choice(by_month[month]) for month in months[:limit]]
    remaining_days = sorted(by_day.keys() - set(covered))
    rng.shuffle(remaining_days)
    covered.extend(remaining_days[:limit - len(covered)])
    chosen = [by_day[day].pop() for day in covered]
    additional = limit - len(chosen)
    if additional:
        remaining = total - len(chosen)
        allocations = {
            day: divmod(len(rows) * additional, remaining)
            for day, rows in by_day.items()
        }
        floor_sum = sum(quota for quota, _ in allocations.values())
        by_remainder = sorted(
            allocations, key=lambda day: (allocations[day][1], rng.random()), reverse=True
        )
        extra_days = set(by_remainder[:additional - floor_sum])
        for day, (quota, _) in allocations.items():
            chosen.extend(by_day[day][:quota + (day in extra_days)])

    return chosen, total


def merge_samples(store, incoming, groups):
    """Replace sampled groups and add their new rows with one write per month."""
    directory = store._table_dir("interactions")
    rule = store.storage["tables"]["interactions"]
    date_column = rule["partition_date"]
    filename_format = store.storage["partition_filename"]
    filenames = set(
        incoming.select(pl.col(date_column).dt.strftime(filename_format).unique())
        .collect(engine="streaming").to_series().to_list()
    )
    if groups:
        filenames.update(path.name for path in store._partition_paths("interactions"))
    keys = pl.DataFrame(groups, schema=["bvid", "content_type"], orient="row").lazy()
    columns = store.schema("interactions").names()
    directory.mkdir(parents=True, exist_ok=True)
    for filename in sorted(filenames):
        path = directory / filename
        first = date.fromisoformat(f"{path.stem}-01")
        following = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
        rows = incoming.filter(pl.col(date_column).is_between(first, following, closed="left"))
        if path.is_file():
            existing = pl.scan_parquet(path, hive_partitioning=False)
            if groups:
                existing = existing.join(keys, on=["bvid", "content_type"], how="anti")
            rows = pl.concat([existing, rows])
        scratch = path.with_suffix(".parquet.tmp")
        try:
            # Incoming groups have already been deduplicated using their source identifiers.
            rows.select(columns).sink_parquet(
                scratch, compression=store.storage["compression"], engine="streaming"
            )
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


class AccessLimit(Exception):
    """Stop the run when Bilibili asks the client to slow down."""


class Bilibili:
    def __init__(self, bpi, http, delay, cookie, timezone, api_base):
        self.bpi = bpi
        self.http = http
        self.delay = delay
        self.authenticated = bool(cookie)
        self.timezone = timezone
        self.api_base = api_base
        self.lock = asyncio.Lock()
        self.next_request = 0.0
        self.limited = False

    async def request(self, call):
        async with self.lock:
            if self.limited:
                raise AccessLimit
            timer = asyncio.get_running_loop()
            await asyncio.sleep(max(0, self.next_request - timer.time()))
            self.next_request = timer.time() + self.delay
        try:
            return await call()
        except (ApiError, HttpStatusError, httpx.HTTPStatusError) as error:
            if isinstance(error, ApiError):
                code = error.code
            elif isinstance(error, HttpStatusError):
                code = error.status_code
            else:
                code = error.response.status_code
            if code in PACING_CODES:
                self.limited = True
                print(f"B站限流 {code}，保存断点后暂停。", flush=True)
                raise AccessLimit from None
            raise

    def posted_on(self, timestamp):
        return datetime.fromtimestamp(timestamp, self.timezone).date()

    async def video(self, seed):
        params = {"bvid": seed} if BVID.fullmatch(seed) else {"aid": int(seed)}

        async def get(path):
            response = await self.http.get(self.api_base + path, params=params)
            response.raise_for_status()
            result = response.json()
            if result["code"] != 0:
                raise ApiError(result["code"])
            return result["data"]

        try:
            detail = await self.request(lambda: get("/x/web-interface/view/detail"))
        except ApiError as error:
            if error.code not in {-101, -400, -403, -404}:
                raise
            view = await self.request(lambda: get("/x/web-interface/view"))
            return view, None
        return detail["View"], detail.get("Tags")

    async def comments(self, aid, start, end):
        results = []
        seen = set()

        def add(items):
            for row in items:
                if row.oid == aid and row.oid_type == 1 and row.rpid:
                    when = self.posted_on(row.ctime)
                    if start <= when <= end:
                        results.append(Record(aid, row.rpid, row.content.message or None, when))
                add(row.replies or ())

        page_number = 1
        while True:
            page = await self.request(lambda: self.bpi.comment.list(
                comment_type=1, oid=aid, page=page_number, page_size=20,
                sort=0 if self.authenticated else 2,
            ))
            roots = page.replies or ()
            fresh = [row for row in roots if row.rpid not in seen]
            add(fresh)
            add(page.top_replies or ())
            seen.update(row.rpid for row in fresh)
            if self.authenticated:
                for row in fresh:
                    if row.rcount > len(row.replies or ()):
                        await self.comment_thread(aid, row.rpid, add)
            if (
                not fresh or page.page is None or len(roots) < page.page.size
                or page_number * len(roots) >= page.page.count
            ):
                return results
            page_number += 1

    async def comment_thread(self, aid, rpid, add):
        page_number = 1
        seen = set()
        while True:
            page = await self.request(lambda: self.bpi.comment.replies(
                comment_type=1, oid=aid, root=rpid, page=page_number, page_size=20,
            ))
            replies = page.replies or ()
            fresh = [row for row in replies if row.rpid not in seen]
            add(fresh)
            seen.update(row.rpid for row in fresh)
            if (
                not fresh or page.page is None or len(replies) < page.page.size
                or page_number * len(replies) >= page.page.count
            ):
                return
            page_number += 1

    async def danmaku(self, cids, start, end):
        records = []
        for cid in cids:
            try:
                pool = await self.request(lambda: self.bpi.danmaku.xml_list(cid=cid))
            except ApiError as error:
                if error.code == -404:
                    continue
                raise
            for row in pool.danmakus:
                if row.meta.dmid and row.meta.send_time:
                    when = self.posted_on(row.meta.send_time)
                    if start <= when <= end:
                        records.append(Record(cid, row.meta.dmid, row.content or None, when))
        return records


def read_seeds(store, paths, literals, timezone):
    seeds_by_month = defaultdict(list)
    seen = set()

    def add(seed, day=None):
        if seed and seed not in seen:
            seen.add(seed)
            key = day.strftime("%Y-%m") if day else "~"
            seeds_by_month[key].append(seed)

    for path in paths:
        if path.is_dir():
            for part in sorted(path.glob("*.ndjson")):
                with part.open(encoding="utf-8") as stream:
                    for line in stream:
                        row = json.loads(line)
                        day = datetime.fromisoformat(row["pubdate"]).astimezone(timezone).date()
                        if store.start <= day <= store.end:
                            add(row["bvid"], day)
            continue
        if path.suffix != ".parquet":
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                add(line.strip())
            continue
        frame = pl.scan_parquet(path, hive_partitioning=False)
        columns = frame.collect_schema()
        identity = "bvid" if "bvid" in columns else "aid"
        posted = next((name for name in ("publish_date", "publish_date_utc", "date") if name in columns), None)
        date_column = pl.col(posted).cast(pl.Date, strict=False) if posted else pl.lit(None, pl.Date)
        frame = frame.select(pl.col(identity).cast(pl.String), date_column.alias("day"))
        for seed, day in frame.unique(subset=identity, maintain_order=True).collect(engine="streaming").iter_rows():
            add(seed, day)

    if not paths and not literals:
        for name in ("videos", "stats"):
            rows = store.scan(name).select("bvid", pl.col("publish_date" if name == "videos" else "date").alias("day"))
            for seed, day in rows.unique(subset="bvid", maintain_order=True).collect(engine="streaming").iter_rows():
                add(seed, day)

    # Round-robin across represented months so an interrupted first pass spreads coverage.
    groups = (sorted(seeds_by_month[key]) for key in sorted(seeds_by_month))
    return list(dict.fromkeys(
        [*literals, *(seed for group in zip_longest(*groups) for seed in group if seed)]
    ))


def video_fields(view, tags, publish_date, cids):
    topic = view.get("topic") or view.get("topic_detail")
    if isinstance(topic, dict):
        topic = topic.get("topic_name") or topic.get("name")
    if not topic:
        names = (tag["tag_name"] for tag in tags or () if tag.get("tag_type") == "topic" and tag.get("tag_name"))
        topic = next(names, None)
    return {
        "bvid": view["bvid"],
        "title": view.get("title") or None,
        "description": view.get("desc") or None,
        "tags": [
            tag["tag_name"] for tag in tags if tag.get("tag_name") and tag.get("tag_type") != "bgm"
        ] if tags is not None else None,
        "category": view.get("tname") or None,
        "topic": topic if isinstance(topic, str) else None,
        "publish_date": publish_date.isoformat(),
        "aid": view["aid"],
        "cids": cids,
    }


async def collect_video(api, seed, done, store, sampling):
    metadata = None
    rows = []
    outcomes = {}
    try:
        view, tags = await api.video(seed)
    except AccessLimit:
        return metadata, rows, outcomes
    except (BpiError, httpx.HTTPError, ValueError) as error:
        if isinstance(error, ApiError) and error.code in {-403, -404, 62002, 62004, 62012}:
            outcomes = dict.fromkeys(TYPES, 0)
        print(f"{seed} 视频接口 {error}", flush=True)
        return metadata, rows, outcomes
    if not view:
        return metadata, rows, outcomes
    bvid, aid = view.get("bvid"), view.get("aid")
    if not bvid or not aid:
        return metadata, rows, outcomes
    publish_date = api.posted_on(view["pubdate"]) if view.get("pubdate") else None
    if publish_date and publish_date > store.end:
        return metadata, rows, dict.fromkeys(TYPES, 0)

    cids = list(dict.fromkeys(page["cid"] for page in view.get("pages") or () if page.get("cid")))
    if not cids and view.get("cid"):
        cids = [view["cid"]]
    if publish_date and publish_date >= store.start:
        metadata = video_fields(view, tags, publish_date, cids)

    targets = {
        "comment": lambda: api.comments(aid, store.start, store.end),
        "danmaku": lambda: api.danmaku(cids, store.start, store.end),
    }
    for kind in TYPES:
        if kind in done.get(seed, {}) or kind in done.get(bvid, {}):
            continue
        try:
            published = await targets[kind]()
        except AccessLimit:
            break
        except (BpiError, httpx.HTTPError, ValueError) as error:
            print(f"{bvid} {kind} 接口 {error}", flush=True)
            if isinstance(error, ApiError) and error.code in {-403, -404, 62002, 62004, 62012}:
                outcomes[kind] = 0
            continue
        selected, distinct = sample_records(published, sampling["tiers"], f"{sampling['seed']}:{bvid}:{kind}")
        rows.extend((bvid, kind, row.text, row.date) for row in selected)
        outcomes[kind] = distinct
    return metadata, rows, outcomes


async def run(args):
    store = ParquetStore()
    config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
    sampling = config["collection"]["interactions"]
    timezone = ZoneInfo(config["collection"]["timezone"])
    store.checkpoint_file = store.data_root / ".state" / "interactions" / "checkpoints.json"
    store.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    previous = store.read_checkpoint(STREAM)
    done = json.loads(previous) if previous else {}
    seeds = read_seeds(store, args.seed_file, args.seed, timezone)
    pending = [seed for seed in seeds if set(done.get(seed, ())) != set(TYPES)]
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f"待采集视频 {len(pending):,}，已检查标识 {len(done):,}", flush=True)
    base = config["sources"]["bpi_py"]["api_base"].rstrip("/")
    cookie = os.environ.get(config["sources"]["bpi_py"]["cookie_env"])
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bilibili.com/"}
    workers = asyncio.Semaphore(args.workers)
    async with AsyncBpiClient(cookie=cookie, timeout=12) as bpi:
        async with httpx.AsyncClient(headers=headers, timeout=12) as http:
            api = Bilibili(bpi, http, args.delay, cookie, timezone, base)

            async def fetch(seed):
                async with workers:
                    return await collect_video(api, seed, done, store, sampling)

            remaining = iter(pending)
            count = 0
            while batch := list(islice(remaining, args.batch_size)):
                output = await asyncio.gather(*(fetch(seed) for seed in batch))
                metadata_rows = []
                interactions = []
                for seed, (metadata, rows, outcomes) in zip(batch, output):
                    if metadata:
                        metadata_rows.append(metadata)
                    if outcomes:
                        done.setdefault(seed, {}).update(outcomes)
                        if metadata and metadata["bvid"] != seed:
                            done.setdefault(metadata["bvid"], {}).update(outcomes)
                    interactions.extend(rows)
                if args.video_details and metadata_rows:
                    args.video_details.parent.mkdir(parents=True, exist_ok=True)
                    with args.video_details.open("a", encoding="utf-8") as details:
                        for row in metadata_rows:
                            details.write(json.dumps(row, ensure_ascii=False) + "\n")
                cursor = json.dumps(done, separators=(",", ":"))
                data = pl.DataFrame(interactions, schema=store.schema("interactions"), orient="row")
                with FileLock(store.checkpoint_file.parent / "sample-publish.lock"):
                    store.write("interactions", data, checkpoint=Checkpoint(STREAM, previous, cursor))
                previous = cursor
                count += len(batch)
                print(f"已处理 {count:,}/{len(pending):,} 个视频，本批选中 {len(interactions):,} 条", flush=True)
                if api.limited:
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-file", action="append", type=Path, default=[])
    parser.add_argument("--seed", action="append", default=[], help="BV 号或数字 AV 号")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--delay", type=float, default=0.8, help="同一平台请求的最短间隔（秒）")
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--video-details", type=Path, help="可选，给视频采集复用的字段 JSONL")
    args = parser.parse_args()
    if args.workers < 1 or args.delay < 0.5 or args.batch_size < 1:
        parser.error("workers、batch-size 至少为 1，API 请求间隔至少 0.5 秒")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
