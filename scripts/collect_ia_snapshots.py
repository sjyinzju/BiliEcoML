"""Read public Bilibili metadata snapshots from a pinned Internet Archive catalog."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from itertools import islice
import json
from pathlib import Path
import random
import sys
import threading
import time

from filelock import FileLock
import httpx
import polars as pl


from collect_video_history import BVID, CHINA_TIME, END, archived_collection_videos, timestamp


FIRST = date(2023, 1, 1)
USER_AGENT = "BiliEcoML-Archive-Research/1.1 (OpenAI Codex, GPT-6)"
BATCH_SIZE = 64
FILE_LIMIT = 2 * 1024 * 1024

SCHEMA = {
    "bvid": pl.String,
    "title": pl.String,
    "description": pl.String,
    "tags": pl.List(pl.String),
    "category": pl.String,
    "topic": pl.String,
    "published_at": pl.String,
    "observed_at": pl.String,
    "source_url": pl.String,
    "retrieved_at": pl.String,
    "archive_id": pl.String,
    "anchor_bvid": pl.String,
    "relation": pl.String,
    "reported_views": pl.Int64,
}


def strings(values):
    return list(dict.fromkeys(value for value in values if isinstance(value, str) and value.strip()))


def projection(view, tags, seed, url, observed, relation):
    bvid = view.get("bvid")
    title = view.get("title")
    published = view.get("pubdate")
    if not (isinstance(bvid, str) and BVID.fullmatch(bvid) and isinstance(title, str) and title.strip()):
        return None
    if type(published) is not int or published <= 0:
        return None
    when = datetime.fromtimestamp(published, CHINA_TIME)
    if not FIRST <= when.date() <= END or when > observed:
        return None

    labels = strings(tag.get("tag_name") for tag in tags)
    topics = strings(tag.get("tag_name") for tag in tags if tag.get("tag_type") == "topic")
    counts = view.get("stat") or {}
    views = counts.get("view")
    return {
        "bvid": bvid,
        "title": title,
        "description": view.get("desc") or None,
        "tags": labels or None,
        "category": view.get("tname") or None,
        "topic": topics[0] if topics else None,
        "published_at": when.isoformat(),
        "retrieved_at": timestamp(),
        "observed_at": observed.isoformat(),
        "source_url": url,
        "archive_id": seed["archive_id"],
        "anchor_bvid": seed["bvid"],
        "relation": relation,
        "reported_views": views if type(views) is int and views >= 0 else None,
    }


def fetch(seed, client, start_download, pause_downloads):
    if not start_download():
        return seed, "paused", []
    url = (
        f"https://archive.org/download/{seed['archive_id']}/"
        f"{seed['bvid']}_p{seed['part']}.info.json"
    )
    try:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            raw = bytearray()
            for chunk in response.iter_bytes(chunk_size=65536):
                raw.extend(chunk)
                if len(raw) > FILE_LIMIT:
                    return seed, "oversize", []
            modified = response.headers.get("Last-Modified")
        data = json.loads(raw)["data"]
        view = data["View"]
        if view["bvid"] != seed["bvid"]:
            return seed, "id_conflict", []
        observed = (
            parsedate_to_datetime(modified).astimezone(timezone.utc)
            if modified
            else datetime.fromisoformat(seed["observed_at"])
        )
        tags = data.get("Tags") or []
        root = projection(view, tags, seed, url, observed, "archive_main")
        related = [
            row for item in data.get("Related") or []
            if (row := projection(item, [], seed, url, observed, "archive_related"))
        ]
        rows = ([root] if root else []) + related
        seen = {seed["bvid"], *(row["bvid"] for row in related)}
        for item in archived_collection_videos(view):
            if item["bvid"] not in seen and (
                row := projection(item, [], seed, url, observed, "archive_collection")
            ):
                rows.append(row)
                seen.add(row["bvid"])
        return seed, "ok", rows
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        retry_after = exc.response.headers.get("Retry-After")
        if status == 429 or (status == 503 and retry_after):
            pause_downloads(retry_after)
        return seed, f"http_{status}", []
    except (ValueError, KeyError, TypeError) as exc:
        return seed, f"parse_{type(exc).__name__}", []
    except httpx.RequestError as exc:
        return seed, f"connection_{type(exc).__name__}", []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path, help="已核对归档编号和原始发布日期的 JSONL 目录")
    parser.add_argument("--output", required=True, type=Path, help="Parquet 分片和下载断点目录")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--priority-year", type=int, choices=(2023, 2024), help="优先读取指定投稿年份的待采档案")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / "collector.lock", timeout=0):
        collect(args)


def collect(args):
    retry_until = args.output / "retry-until.txt"
    pause_request = args.output / "pause.requested"
    if pause_request.exists():
        print("Archive downloads are paused by request.", flush=True)
        return
    if retry_until.exists() and float(retry_until.read_text(encoding="ascii")) > time.time():
        print("Archive Retry-After still applies.", flush=True)
        return

    finished = set()
    progress = args.output / "progress.jsonl"
    if progress.exists():
        with progress.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if row["status"] in {"ok", "http_403", "http_404", "http_410", "oversize", "id_conflict"}:
                    finished.add(row["archive_id"])

    by_month = {}
    with args.catalog.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            by_month.setdefault(row["published_at"][:7], []).append(row)
    rng = random.Random(20261208)
    for month in by_month.values():
        rng.shuffle(month)
    seeds = []
    for offset in range(max(map(len, by_month.values()), default=0)):
        for month in sorted(by_month):
            group = by_month[month]
            if offset < len(group) and group[offset]["archive_id"] not in finished:
                seeds.append(group[offset])
    if args.priority_year is not None:
        prefix = f"{args.priority_year}-"
        seeds.sort(key=lambda seed: not seed["published_at"].startswith(prefix))
    if args.limit is not None:
        seeds = seeds[:args.limit]

    paused = threading.Event()
    rate_lock = threading.Lock()
    next_download = 0.0

    def start_download():
        nonlocal next_download
        with rate_lock:
            if pause_request.exists():
                paused.set()
            if paused.wait(max(0, next_download - time.monotonic())):
                return False
            next_download = time.monotonic() + 1.0
            return True

    def pause_downloads(retry_after):
        paused.set()
        if not retry_after:
            retry_at = time.time() + 60.0
        elif retry_after.isdecimal():
            retry_at = time.time() + int(retry_after)
        else:
            retry_at = parsedate_to_datetime(retry_after).timestamp()
        with rate_lock:
            if retry_until.exists():
                retry_at = max(retry_at, float(retry_until.read_text(encoding="ascii")))
            retry_until.write_text(str(retry_at), encoding="ascii")

    worker = threading.local()

    def read_snapshot(seed):
        return fetch(seed, worker.client, start_download, pause_downloads)

    started = time.monotonic()
    with ExitStack() as stack, progress.open("a", encoding="utf-8") as checkpoint:
        clients = deque(
            stack.enter_context(httpx.Client(
                headers={"User-Agent": USER_AGENT},
                follow_redirects=True,
                timeout=12,
                limits=httpx.Limits(max_connections=2, max_keepalive_connections=2, keepalive_expiry=30),
            ))
            for _ in range(args.workers)
        )

        def initialize_worker():
            worker.client = clients.popleft()

        executor = stack.enter_context(ThreadPoolExecutor(
            max_workers=args.workers, initializer=initialize_worker,
        ))
        seed_iterator = iter(seeds)
        pending = {
            executor.submit(read_snapshot, seed)
            for seed in islice(seed_iterator, args.workers)
        }
        attempted = 0
        result = []
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            result.extend(future.result() for future in completed)
            if not paused.is_set():
                pending.update(
                    executor.submit(read_snapshot, seed)
                    for seed in islice(seed_iterator, len(completed))
                )
            if len(result) < BATCH_SIZE and pending:
                continue

            outcomes = Counter(status for _, status, _ in result)
            rows = [row for _, _, records in result for row in records]
            if rows:
                destination = args.output / f"metadata-{time.time_ns()}.parquet"
                temporary = destination.with_suffix(".tmp")
                pl.DataFrame(rows, schema=SCHEMA).write_parquet(temporary, compression="zstd")
                temporary.replace(destination)
            for seed, status, records in result:
                checkpoint.write(json.dumps({
                    "archive_id": seed["archive_id"],
                    "status": status,
                    "main": sum(row["relation"] == "archive_main" for row in records),
                    "related": sum(row["relation"] == "archive_related" for row in records),
                }) + "\n")
            checkpoint.flush()
            attempted += len(result)
            print(json.dumps({
                "attempted": attempted,
                "total": len(seeds),
                "statuses": outcomes,
                "rows": len(rows),
                "elapsed_seconds": round(time.monotonic() - started, 1),
            }), flush=True)
            if not rows and outcomes["http_503"] > len(result) // 2:
                paused.set()
            result.clear()

        if paused.is_set():
            print("Archive download queue paused.", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
