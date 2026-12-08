"""Import public Bilibili video metadata into the configured monthly table."""

import argparse
import ast
import csv
import io
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from shutil import disk_usage
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import polars as pl
import yaml
from filelock import FileLock
from huggingface_hub import HfFileSystem, get_hf_file_metadata, get_token, hf_hub_url

from database import ParquetStore


TOP_REPO = "Zixuan-Wang1215/Bilibili_Dataset"
MLP_REPO = "LUMOXu/Bilibili_MLP_Community_Dataset_241031"
CREATORS_REPO = "MinervaWyon/Bilibili-2025-Top-100-Creators-Video-Dataset"
DOWNLOAD_BLOCK = 64 * 1024 * 1024
BVID = re.compile(r"BV[A-Za-z0-9]{10}")
VIEWER_SCHEMA = {
    "bvid": pl.String,
    "aid": pl.UInt64,
    "cids": pl.List(pl.UInt64),
    "title": pl.String,
    "intro": pl.String,
    "tname": pl.String,
    "pubdate": pl.String,
}


def public_file(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "BiliEcoML research collector"})
    with urlopen(request, timeout=30) as response:
        return response.read()


def text_or_none(column: str) -> pl.Expr:
    text = pl.col(column)
    return pl.when(text.str.strip_chars() != "").then(text).otherwise(None)


def normalize_hf(
    source: pl.LazyFrame, publish_time: pl.Expr, timezone: str, *, include_ids: bool = False
) -> pl.LazyFrame:
    return source.select(
        "bvid",
        text_or_none("title"),
        text_or_none("intro").alias("description"),
        pl.lit(None, dtype=pl.List(pl.String)).alias("tags"),
        text_or_none("tname").alias("category"),
        pl.lit(None, dtype=pl.String).alias("topic"),
        publish_time.dt.convert_time_zone(timezone).dt.date().alias("publish_date"),
        *(("aid", "cids") if include_ids else ()),
    )


def hf_rows(store: ParquetStore, scan: pl.LazyFrame, timezone: str, include_ids: bool) -> pl.LazyFrame:
    return normalize_hf(scan, pl.col("pubdate"), timezone, include_ids=include_ids).filter(
        pl.col("bvid").str.contains(r"^BV[A-Za-z0-9]{10}$")
        & pl.col("publish_date").is_between(store.start, store.end)
    )


def merge_month(
    store: ParquetStore, month: str, source: pl.LazyFrame, *,
    prefer_source: bool = False, source_is_unique: bool = False,
) -> None:
    output = store.data_root / "raw" / "videos" / f"{month}.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.with_suffix(".parquet.tmp")
    columns = store.schema("videos").names()
    if not source_is_unique:
        source = source.group_by("bvid").agg(pl.exclude("bvid").drop_nulls().last()).select(columns)
    try:
        if output.is_file():
            existing = pl.scan_parquet(output)
            primary, fallback = (source, existing) if prefer_source else (existing, source)
            matching = primary.join(fallback, on="bvid", how="left", suffix="_fallback").select(
                "bvid",
                *(pl.coalesce(column, column + "_fallback").alias(column) for column in columns[1:]),
            )
            paired = primary.select("bvid").join(fallback.select("bvid"), on="bvid", how="semi")
            extra = fallback.join(paired, on="bvid", how="anti")
            source = pl.concat([matching, extra])
        source.select(columns).sink_parquet(
            scratch, compression=store.storage["compression"], engine="streaming"
        )
        deadline = time.monotonic() + 5
        while True:
            try:
                scratch.replace(output)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.25)
    finally:
        scratch.unlink(missing_ok=True)


def use_existing_dates(store: ParquetStore, rows: pl.DataFrame) -> pl.DataFrame:
    published = pl.col("publish_date")
    boundary = rows.filter(
        (published.dt.day() == 1) | (published == published.dt.month_end())
    ).select("bvid", "publish_date")
    dates = []
    for (candidate_day,), candidates in boundary.partition_by("publish_date", as_dict=True).items():
        neighbor = candidate_day + timedelta(days=1 if candidate_day.day != 1 else -1)
        known = store.scan("videos", month=neighbor.strftime("%Y-%m")).filter(
            published == neighbor
        ).join(candidates.select("bvid").unique().lazy(), on="bvid", how="semi").select(
            "bvid", published.alias("existing_date")
        ).collect(engine="streaming")
        if not known.is_empty():
            dates.append(known)
    if dates:
        known_dates = pl.concat(dates).unique("bvid", keep="last")
        rows = rows.join(known_dates, on="bvid", how="left").with_columns(
            pl.coalesce("existing_date", "publish_date").alias("publish_date")
        ).drop("existing_date")
    return rows.filter(pl.col("publish_date").is_between(store.start, store.end))


def partition_rows(store: ParquetStore, rows: pl.LazyFrame, *, align_dates: bool = False) -> int:
    rule = store.storage["tables"]["videos"]
    column = rule["partition_date"]
    rows = rows.filter(
        pl.col("bvid").str.contains(r"^BV[A-Za-z0-9]{10}$")
        & pl.col(column).is_between(store.start, store.end)
    )
    materialized = rows.collect(engine="streaming")
    if align_dates:
        materialized = use_existing_dates(store, materialized)
    materialized = materialized.with_columns(pl.col(column).dt.strftime("%Y-%m").alias("month"))
    for (month,), data in materialized.partition_by("month", as_dict=True).items():
        merge_month(store, month, data.drop("month").lazy())
    return materialized.height


def from_viewer(store: ParquetStore, pages: Path, timezone: str) -> None:
    files = sorted(pages.glob("*.ndjson"))
    if files:
        source = pl.scan_ndjson(files, schema=VIEWER_SCHEMA)
        partition_rows(store, normalize_hf(source, pl.col("pubdate").str.to_datetime(
            time_zone="UTC", strict=False
        ), timezone))


def from_top_archive(store: ParquetStore) -> None:
    base = "https://api.github.com/repos/" + TOP_REPO
    catalog = json.loads(public_file(base + "/git/trees/HEAD?recursive=1"))
    paths = [
        item["path"] for item in catalog["tree"]
        if re.fullmatch(r"Data/\d{4}-\d\d-\d\d/\d{4}-\d\d-\d\d_links\.csv", item["path"])
    ]
    rows = []
    csv.field_size_limit(1024 * 1024)
    for path in paths:
        data_url = f"https://raw.githubusercontent.com/{TOP_REPO}/HEAD/{quote(path)}"
        with io.StringIO(public_file(data_url).decode("utf-8-sig")) as data:
            for row in csv.DictReader(data):
                bvid = BVID.search(row.get("URL链接") or "")
                stamp = row.get("上传日期")
                if not bvid or not stamp:
                    continue
                try:
                    published = datetime.fromisoformat(stamp.strip()).date()
                except ValueError:
                    continue
                try:
                    tags = ast.literal_eval(row.get("分区") or "[]")
                    tags = [x for x in tags if isinstance(x, str) and x.strip()] if isinstance(tags, list) else []
                    tags = list(dict.fromkeys(tags))
                except (ValueError, SyntaxError):
                    tags = []
                rows.append(
                    (bvid.group(), row.get("标题") or None, row.get("简介") or None,
                     tags or None, None, None, published)
                )
        time.sleep(0.4)
    frame = pl.DataFrame(rows, schema=store.schema("videos"), orient="row")
    partition_rows(store, frame.lazy())
    print(f"{TOP_REPO}: {len(paths)} daily files; {frame.height:,} video observations", flush=True)


def mlp_tag_names(archive: Path) -> dict[int, list[str]]:
    names = subprocess.run(
        ["7z", "l", "-slt", str(archive), "data_*.json"], check=True,
        capture_output=True, encoding="utf-8",
    ).stdout
    ranges = iter(re.findall(r"^Path = data_\d+_(\d+)_(\d+)\.json$", names, flags=re.MULTILINE))
    decoder = json.JSONDecoder()
    result = {}
    with subprocess.Popen(
        ["7z", "x", "-so", str(archive), "data_*.json"], stdout=subprocess.PIPE,
        encoding="utf-8",
    ) as unpacked:
        buffer = ""
        while chunk := unpacked.stdout.read(1024 * 1024):
            buffer = (buffer + chunk).lstrip()
            while buffer:
                try:
                    rows, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    break
                begin_index, end_index = map(int, next(ranges))
                if len(rows) != end_index - begin_index + 1:
                    raise ValueError("MLP tags differ from the documented index range")
                for index, tags in enumerate(rows, begin_index):
                    if tags:
                        result[index] = list(dict.fromkeys(
                            tag["tag_name"] for tag in tags if tag.get("tag_name")
                        ))
                buffer = buffer[end:].lstrip()
        if unpacked.wait() or buffer or next(ranges, None) is not None:
            raise ValueError("MLP tags did not unpack completely")
    return result


def from_mlp_archive(store: ParquetStore, timezone: str, tags_archive: Path | None) -> None:
    local_time = ZoneInfo(timezone)
    url = f"https://media.githubusercontent.com/media/{MLP_REPO}/HEAD/1_video/video_data.csv"
    request = Request(url, headers={"User-Agent": "BiliEcoML research collector"})
    csv.field_size_limit(1024 * 1024)
    tags = mlp_tag_names(tags_archive) if tags_archive else {}
    month, rows, total, tagged = None, [], 0, 0
    with urlopen(request, timeout=60) as response, io.TextIOWrapper(
        response, encoding="utf-8-sig", newline=""
    ) as table:
        if response.status != 200:
            raise ValueError("MLP source did not return a complete CSV")
        for row in csv.DictReader(table):
            if not (row.get("pubdate") or "").isdecimal() or not BVID.fullmatch(row.get("bvid") or ""):
                continue
            published = datetime.fromtimestamp(int(row["pubdate"]), local_time).date()
            if not store.start <= published <= store.end:
                continue
            label = published.strftime("%Y-%m")
            if month and month != label:
                merge_month(store, month, pl.DataFrame(
                    rows, schema=store.schema("videos"), orient="row"
                ).lazy())
                total += len(rows)
                rows.clear()
            month = label
            names = tags.get(int(row["idx"])) or None
            tagged += names is not None
            rows.append((row["bvid"], row.get("title") or None, row.get("desc") or None,
                         names, row.get("tname") or None, None, published))
    if rows:
        merge_month(store, month, pl.DataFrame(
            rows, schema=store.schema("videos"), orient="row"
        ).lazy())
        total += len(rows)
    print(f"{MLP_REPO}: {total:,} video observations; {tagged:,} with tags", flush=True)


def from_creators_archive(store: ParquetStore) -> None:
    from openpyxl import load_workbook

    archive = public_file(f"https://raw.githubusercontent.com/{CREATORS_REPO}/HEAD/video_details.xlsx")
    workbook = load_workbook(io.BytesIO(archive), read_only=True, data_only=True)
    rows = []
    try:
        table = workbook.active.iter_rows(values_only=True)
        headers = next(table)
        for line in table:
            row = dict(zip(headers, line))
            bvid = str(row.get("BV号") or "")
            stamp = row.get("发布时间")
            if not BVID.fullmatch(bvid) or not stamp:
                continue
            try:
                published = datetime.fromisoformat(str(stamp).strip()).date()
            except ValueError:
                continue
            if store.start <= published <= store.end:
                rows.append((bvid, row.get("标题"), row.get("视频简介"),
                             None, row.get("分区"), None, published))
    finally:
        workbook.close()
    partition_rows(store, pl.DataFrame(rows, schema=store.schema("videos"), orient="row").lazy())
    print(f"{CREATORS_REPO}: {len(rows):,} video observations in the study period", flush=True)


def read_additional(store: ParquetStore, source: Path) -> None:
    frame = pl.scan_parquet(source)
    needs_local_date = "publish_date_utc" in frame.collect_schema()
    matched = None
    if needs_local_date:
        frame = frame.with_columns(
            pl.lit(None, dtype=pl.String).alias("description"),
            pl.lit(None, dtype=pl.List(pl.String)).alias("tags"),
            pl.lit(None, dtype=pl.String).alias("topic"),
        )
        observed_dates = store.scan("videos").select(
            "bvid", "publish_date", pl.col("title").is_null().alias("need_title"),
            pl.col("category").is_null().alias("need_category"),
        ).join(frame.select("bvid").unique(), on="bvid", how="semi").unique("bvid", keep="first")
        linked = frame.join(observed_dates, on="bvid", how="inner").collect(engine="streaming")
        matched = linked.height
        frame = linked.filter(
            (pl.col("need_title") & pl.col("title").is_not_null())
            | (pl.col("need_category") & pl.col("category").is_not_null())
        ).lazy()
    imported = partition_rows(store, frame.select(
        pl.col(column).cast(dtype) for column, dtype in store.schema("videos").items()
    ), align_dates=not needs_local_date)
    if needs_local_date:
        seeds = pl.scan_parquet(source).select(pl.len()).collect().item()
        print(
            f"{source.name}: {matched:,} of {seeds:,} seeds have a recorded Asia/Shanghai date; "
            f"{imported:,} videos received missing metadata",
            flush=True,
        )
    else:
        print(f"{source.name}: {imported:,} video observations in the study period", flush=True)


def from_related(
    store: ParquetStore, state: Path, timezone: str, seed_path: Path | None,
    *, seeds: list[str] | None = None, until: date | None = None,
) -> None:
    local_time = ZoneInfo(timezone)
    if seeds is None:
        known = store.scan("videos").select("bvid", "publish_date", "category")
        if seed_path:
            observed = pl.scan_parquet(seed_path).select(
                "bvid", pl.col("publish_date_utc").alias("publish_date"), "category"
            )
            known = pl.concat([known, observed])
        known = known.filter(pl.col("publish_date").is_between(store.start, store.end))
        monthly = known.group_by(pl.col("publish_date").dt.strftime("%Y-%m").alias("month")).agg(
            pl.col("bvid").sort().first()
        ).sort("month").collect()
        seeds = monthly["bvid"].to_list()
    checkpoint = state / "related-seeds.txt"
    completed = set(checkpoint.read_text(encoding="utf-8").splitlines()) if checkpoint.is_file() else set()
    pending = [bvid for bvid in seeds if bvid not in completed]
    latest = until or store.end
    rows, batch = [], []
    endpoint = "https://api.bilibili.com/x/web-interface/archive/related?bvid="
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
        "Referer": "https://www.bilibili.com/",
    }

    def flush() -> None:
        if batch:
            frame = pl.DataFrame(rows, schema=store.schema("videos"), orient="row")
            partition_rows(store, frame.lazy(), align_dates=until is not None)
            with checkpoint.open("a", encoding="utf-8") as output:
                output.writelines(f"{bvid}\n" for bvid in batch)
            print(f"Bilibili related: {len(batch)} seeds; {len(rows):,} video observations", flush=True)
            rows.clear()
            batch.clear()

    try:
        for bvid in pending:
            request = Request(endpoint + quote(bvid), headers=headers)
            try:
                with urlopen(request, timeout=30) as response:
                    payload = json.load(response)
            except HTTPError as error:
                if error.code in {412, 429}:
                    print(f"Bilibili related paused at HTTP {error.code}", flush=True)
                    break
                raise
            except RemoteDisconnected:
                if until is None:
                    raise
                print("Bilibili related paused after remote disconnect", flush=True)
                break
            status = payload.get("code")
            if status in {-352, -412, -509}:
                print(f"Bilibili related paused at platform code {status}", flush=True)
                break
            if status == 0:
                for video in payload.get("data") or []:
                    stamp = video.get("pubdate")
                    if not isinstance(stamp, int) or stamp <= 0:
                        continue
                    published = datetime.fromtimestamp(stamp, local_time).date()
                    if store.start <= published <= latest:
                        rows.append((
                            video.get("bvid"), video.get("title") or None, video.get("desc") or None,
                            None, video.get("tname") or None, None, published,
                        ))
            batch.append(bvid)
            if len(batch) >= 10:
                flush()
            time.sleep(1.75)
    finally:
        flush()


def download_hf_file(source: dict, path: str, destination: Path, token: str) -> Path:
    if destination.is_file():
        return destination
    url = hf_hub_url(source["repo_id"], path, repo_type="dataset", revision=source["revision"])
    info = get_hf_file_metadata(url, token=token, timeout=30)
    if not info.size:
        raise RuntimeError("Hugging Face file size is unavailable")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".parquet.partial")
    revision_file = destination.with_suffix(".parquet.etag")
    if revision_file.is_file() and revision_file.read_text(encoding="utf-8") != info.etag:
        partial.unlink(missing_ok=True)
    if info.etag:
        revision_file.write_text(info.etag, encoding="utf-8")
    start = partial.stat().st_size if partial.is_file() else 0
    if start > info.size:
        raise ValueError("Temporary Hugging Face file exceeds the source size")
    headers = {"User-Agent": "BiliEcoML research collector"}
    headers["accept-encoding"] = "identity"
    same_host = urlsplit(info.location).netloc == urlsplit(url).netloc

    def load_block(begin: int) -> bytes:
        end = min(begin + DOWNLOAD_BLOCK, info.size) - 1
        expected = f"bytes {begin}-{end}/{info.size}"
        for attempt in range(3):
            try:
                request = Request(info.location, headers={**headers, "Range": f"bytes={begin}-{end}"})
                if same_host:
                    request.add_unredirected_header("Authorization", f"Bearer {token}")
                with urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise RuntimeError(f"Hugging Face range failed with HTTP {response.status}")
                    payload = response.read()
                    if len(payload) == end - begin + 1:
                        return payload
            except HTTPError as error:
                if error.code == 429:
                    delay = error.headers.get("Retry-After", "")
                    time.sleep(max(30, int(delay)) if delay.isdecimal() else 60)
                elif error.code in {500, 502, 503, 504}:
                    time.sleep(2 ** attempt)
                else:
                    raise RuntimeError(f"Hugging Face range failed with HTTP {error.code}") from None
            except (OSError, IncompleteRead):
                if attempt < 2:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Hugging Face stopped sending {path} at byte {begin}")

    with partial.open("ab") as output, ThreadPoolExecutor(max_workers=2) as workers:
        remaining = range(start, info.size, DOWNLOAD_BLOCK)
        position = start
        for index in range(0, len(remaining), 2):
            for payload in workers.map(load_block, remaining[index:index + 2]):
                output.write(payload)
                position += len(payload)
            if (index + 2) % 8 == 0:
                print(f"{Path(path).stem}: {position:,} of {info.size:,} bytes saved", flush=True)
    partial.replace(destination)
    revision_file.unlink(missing_ok=True)
    return destination


def read_hf_arrow(
    store: ParquetStore, source: dict, path: str, work: Path, token: str,
    timezone: str, include_ids: bool, workers: int = 1, cdn: bool = False,
) -> list[Path]:
    import pyarrow.parquet as pq

    remote = f"datasets/{source['repo_id']}@{source['revision']}/{path}"
    columns = ["bvid", "title", "intro", "tname", "pubdate"]
    if include_ids:
        columns.extend(["aid", "cids"])
    work.mkdir(parents=True, exist_ok=True)
    completed = work / "complete"
    with FileLock(work.with_suffix(".lock")):
        if not completed.exists():
            started = time.monotonic()
            filesystem = HfFileSystem(token=token)
            options = {"cache_type": "none"}
            if cdn:
                from aiohttp import ClientTimeout
                from fsspec.implementations.http import HTTPFileSystem

                resolver = hf_hub_url(
                    source["repo_id"], path, repo_type="dataset", revision=source["revision"]
                )
                metadata = get_hf_file_metadata(resolver, token=token, timeout=30)
                if metadata.size and urlsplit(metadata.location).netloc != urlsplit(resolver).netloc:
                    filesystem = HTTPFileSystem(
                        client_kwargs={
                            "trust_env": True,
                            "timeout": ClientTimeout(total=None, connect=20, sock_read=60),
                        },
                        encoded=True,
                    )
                    remote = metadata.location
                    options["size"] = metadata.size
                    print(f"{Path(path).stem} using authorized CDN ranges", flush=True)
            with filesystem.open(remote, "rb", **options) as input_file:
                parquet = pq.ParquetFile(input_file, pre_buffer=True)
                pending = [
                    index for index in range(parquet.num_row_groups)
                    if not (work / f"{index:04d}.parquet").is_file()
                ]

                def project(reader, indexes: list[int]) -> None:
                    for index in indexes:
                        part = work / f"{index:04d}.parquet"
                        scratch = part.with_suffix(".parquet.tmp")
                        try:
                            batch = reader.read_row_group(index, columns=columns)
                            rows = hf_rows(store, pl.from_arrow(batch).lazy(), timezone, include_ids)
                            rows.sink_parquet(
                                scratch, compression=store.storage["compression"], engine="streaming"
                            )
                            scratch.replace(part)
                        finally:
                            scratch.unlink(missing_ok=True)
                        if (index + 1) % 4 == 0:
                            print(f"{Path(path).stem} row group {index + 1}/{parquet.num_row_groups} saved",
                                  flush=True)

                def project_other(indexes: list[int]) -> None:
                    with filesystem.open(remote, "rb", **options) as alternate_file:
                        alternate = pq.ParquetFile(
                            alternate_file, metadata=parquet.metadata, pre_buffer=True
                        )
                        project(alternate, indexes)

                if workers == 2 and len(pending) > 1:
                    with ThreadPoolExecutor(max_workers=1) as extra_reader:
                        second = extra_reader.submit(project_other, pending[1::2])
                        project(parquet, pending[::2])
                        second.result()
                else:
                    project(parquet, pending)
            completed.touch()
            print(f"{Path(path).stem}: {len(pending)} Arrow row groups in {time.monotonic()-started:.0f}s",
                  flush=True)
        parts = sorted(work.glob("????.parquet"))
    return parts


def import_hf(
    store: ParquetStore, config: dict, scratch_dir: Path, start: str, end: str,
    mapping_dir: Path | None, file_cache: Path | None, arrow: bool, arrow_workers: int, cdn: bool,
) -> None:
    source = config["sources"]["tiagozip_bilibili"]
    root = source["parquet_root"]
    revision = source["revision"]
    timezone = config["collection"]["timezone"]
    scratch_dir.mkdir(parents=True, exist_ok=True)
    month = date.fromisoformat(f"{start}-01")
    last_month = date.fromisoformat(f"{end}-01")
    earliest_source = (store.start.replace(day=1) - timedelta(days=1)).replace(day=1)
    if not earliest_source <= month <= last_month <= store.end.replace(day=1):
        raise ValueError("Hugging Face 月份必须在研究区间内。")
    while month <= last_month:
        label = month.strftime("%Y-%m")
        checkpoint = scratch_dir / f"{label}.done"
        temporary = scratch_dir / "video_source.parquet.tmp"
        if not checkpoint.exists():
            token = os.environ.get(source["token_env"]) or get_token()
            if not token:
                raise SystemExit("Hugging Face 原始 Parquet 需要已获数据集访问权的本机读取令牌。")
            path = source["parquet_paths"]["videos"].format(month=label)
            mapping = mapping_dir / f"{label}.parquet" if mapping_dir is not None else None
            include_ids = mapping is not None and not mapping.is_file()
            downloaded = None
            parts = []
            work = scratch_dir / f"{label}-projection"
            try:
                if arrow:
                    try:
                        parts = read_hf_arrow(
                            store, source, path, work, token, timezone, include_ids, arrow_workers, cdn
                        )
                    except Exception as error:
                        if not cdn:
                            raise
                        print(f"{label} CDN {type(error).__name__}; resuming via Hugging Face",
                              flush=True)
                        parts = read_hf_arrow(
                            store, source, path, work, token, timezone, include_ids, arrow_workers
                        )
                    fields = dict(store.schema("videos"))
                    if include_ids:
                        fields.update(aid=pl.UInt64, cids=pl.List(pl.UInt64))
                    local = pl.scan_parquet(parts, schema=fields, extra_columns="ignore")
                else:
                    if file_cache is not None:
                        downloaded = download_hf_file(source, path, file_cache / path, token)
                        scan = pl.scan_parquet(downloaded)
                    else:
                        scan = pl.scan_parquet(
                            f"{root}@{revision}/{path}", storage_options={"token": token}, cache=False
                        )
                    rows = hf_rows(store, scan, timezone, include_ids)
                    rows.sink_parquet(temporary, compression=store.storage["compression"], engine="streaming")
                    local = pl.scan_parquet(temporary)
                if downloaded is not None:
                    downloaded.unlink()
                    downloaded = None
                if include_ids:
                    mapping_dir.mkdir(parents=True, exist_ok=True)
                    mapping_temporary = mapping.with_suffix(".parquet.tmp")
                    try:
                        local.select("aid", "bvid", "cids").sink_parquet(
                            mapping_temporary, compression=store.storage["compression"], engine="streaming"
                        )
                        mapping_temporary.replace(mapping)
                    finally:
                        mapping_temporary.unlink(missing_ok=True)
                months = local.select(pl.col("publish_date").dt.strftime("%Y-%m").unique()).collect()
                local = local.select(store.schema("videos").names())
                # The Hugging Face export uses one row per video.
                for target in months["publish_date"]:
                    target_month = date.fromisoformat(f"{target}-01")
                    merge_month(store, target, local.filter(
                        pl.col("publish_date").dt.truncate("1mo") == target_month
                    ), prefer_source=True, source_is_unique=True)
                checkpoint.touch()
                if parts:
                    for part in parts:
                        part.unlink()
                    (work / "complete").unlink()
                    work.rmdir()
                    work.with_suffix(".lock").unlink(missing_ok=True)
                free_gib = disk_usage(store.data_root).free / 1024**3
                print(f"{label} Hugging Face Parquet imported, {free_gib:.2f} GiB free", flush=True)
            finally:
                temporary.unlink(missing_ok=True)
                if downloaded is not None:
                    downloaded.unlink(missing_ok=True)
        month = date(month.year + (month.month == 12), month.month % 12 + 1, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="采集研究期 B 站视频基础信息")
    parser.add_argument("--viewer-pages", type=Path, help="已授权 Dataset Viewer 的 NDJSON 页")
    parser.add_argument("--top-archive", action="store_true", help="导入公开 2024 Top100 视频档案")
    parser.add_argument("--mlp-archive", action="store_true", help="导入小马社区公开视频档案")
    parser.add_argument("--mlp-tags", type=Path, help="可选的小马社区官方标签压缩档案")
    parser.add_argument("--creators-archive", action="store_true", help="导入 2025 年百大 UP 公开视频档案")
    parser.add_argument("--related", action="store_true", help="按发布月种子采集公开关联视频")
    parser.add_argument("--related-seed", type=Path, help="可选的 EverydayNews 视频种子")
    parser.add_argument("--additional", nargs="*", type=Path, default=[], help="导入标准化视频 Parquet")
    parser.add_argument("--hf-months", nargs=2, metavar=("FIRST", "LAST"), help="从 Hugging Face 按列读取首末月份")
    parser.add_argument("--hf-mapping-dir", type=Path, help="供互动表联接使用的临时 aid/bvid/cids 月分区")
    parser.add_argument("--hf-file-cache", type=Path, help="可选的单月源文件临时目录，完成投影后删除源文件")
    parser.add_argument("--hf-arrow", action="store_true", help="使用 Arrow 仅远程读取用到的列，按行组续采")
    parser.add_argument("--hf-arrow-workers", type=int, choices=(1, 2), default=1, help="同一源月的 Arrow 读取并发")
    parser.add_argument("--hf-arrow-cdn", action="store_true", help="优先用官方已授权 CDN 读取 Arrow 列")
    args = parser.parse_args()
    store = ParquetStore()
    config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
    state = store.data_root / ".state"
    state.mkdir(parents=True, exist_ok=True)
    timezone = config["collection"]["timezone"]
    with FileLock(state / "videos.lock"):
        if args.viewer_pages:
            from_viewer(store, args.viewer_pages, timezone)
        for source in args.additional:
            read_additional(store, source)
        if args.top_archive:
            from_top_archive(store)
        if args.mlp_archive:
            from_mlp_archive(store, timezone, args.mlp_tags)
        if args.creators_archive:
            from_creators_archive(store)
        if args.related:
            from_related(store, state, timezone, args.related_seed)
        if args.hf_months:
            import_hf(
                store, config, state / "hf_videos", *args.hf_months,
                args.hf_mapping_dir, args.hf_file_cache, args.hf_arrow, args.hf_arrow_workers, args.hf_arrow_cdn,
            )


if __name__ == "__main__":
    main()
