"""Import authorized Zeroroku historical metadata through the video backfill."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import disk_usage

import polars as pl
import yaml
from filelock import FileLock
from huggingface_hub import HfApi, get_token

from collect_video_history import (
    CHINA_TIME, END, START, apply_source, categories, timestamp, valid_metadata, write_json,
)
from collect_videos import download_hf_file, text_or_none
from database import ParquetStore


def fetch(source, path, cache, token):
    output = cache / Path(path).name
    if not output.is_file():
        if disk_usage(cache).free < 8 * 1024**3:
            raise RuntimeError("Zeroroku 下载所需的磁盘余量不足")
        download_hf_file(source, path, output, token)
    return output


def category_name(zones):
    name = text_or_none("tname")
    if zones:
        name = pl.coalesce(
            name, pl.col("tid").replace_strict(zones, default=None, return_dtype=pl.String),
        )
    return name.alias("category")


def stage_shard(store, raw, target, artifact, dictionary, zones):
    # tag_list is ordered. Use the row index because the export can repeat a BV.
    rows = (
        pl.scan_parquet(raw)
        .select(
            "bvid", text_or_none("title"), text_or_none("desc").alias("description"),
            category_name(zones), pl.lit(None, pl.String).alias("topic"),
            pl.col("pubdate").dt.convert_time_zone(str(CHINA_TIME)).dt.date().alias("publish_date"),
            "tag_list", pl.col("updated_at").dt.to_string("%+").alias("observed_at"),
        )
        .filter(pl.col("publish_date").is_between(START, END))
        .with_row_index("row")
        .collect(engine="streaming")
    )
    tag_names = (
        rows.lazy().select("row", "tag_list").explode("tag_list").drop_nulls("tag_list")
        .join(dictionary.lazy(), left_on="tag_list", right_on="tag_id", how="inner", maintain_order="left")
        .group_by("row")
        .agg(
            pl.col("tag_name").unique(maintain_order=True).alias("tags"),
            pl.col("tag_updated_at").max().dt.to_string("%+").alias("tag_names_observed_at"),
        )
    )
    scratch = target.with_suffix(".tmp")
    try:
        (
            rows.lazy().join(tag_names, on="row", how="left")
            .with_columns(
                pl.lit(artifact).alias("artifact"), pl.lit(timestamp()).alias("retrieved_at"),
                pl.lit(None, pl.Int64).alias("reported_views"),
            )
            .select(*store.schema("videos").names(), "artifact", "observed_at", "retrieved_at",
                    "reported_views", "tag_names_observed_at")
            .sort("publish_date")
            .sink_parquet(
                scratch, compression=store.storage["compression"], row_group_size=8192, engine="streaming",
            )
        )
        scratch.replace(target)
    finally:
        scratch.unlink(missing_ok=True)
    return rows.height


def collect_shards(store, work, source, workers, local_only, zones):
    cache = work / "zeroroku-download"
    staging = work / "zeroroku"
    cache.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)
    token = os.environ.get(source["token_env"]) or get_token()
    if not token:
        raise RuntimeError("Zeroroku 需要已获访问权的 Hugging Face 令牌")
    shards = sorted(
        entry.path for entry in HfApi(token=token).list_repo_tree(
            source["repo_id"], "data/video_info", repo_type="dataset", revision=source["revision"],
        )
        if entry.path.endswith(".parquet")
    )
    if not shards:
        raise RuntimeError("Zeroroku 版本中没有视频分片")

    def needs_read(path):
        target = staging / Path(path).name
        return not target.is_file() and (not local_only or (cache / target.name).is_file())

    pending = [path for path in shards if needs_read(path)]
    if pending:
        tags = fetch(source, source["tags_path"], cache, token)
        dictionary = (
            pl.scan_parquet(tags).select(
                pl.col("tag_id").cast(pl.Int32),
                text_or_none("tag_name"),
                pl.col("updated_at").alias("tag_updated_at"),
            )
            .drop_nulls(["tag_id", "tag_name"])
            .collect(engine="streaming")
        )

        def stage(path):
            started = time.monotonic()
            local = fetch(source, path, cache, token)
            target = staging / local.name
            rows = stage_shard(store, local, target, path, dictionary, zones)
            local.unlink()
            print(f"{target.stem}: {rows:,} dated rows staged in {time.monotonic() - started:.0f}s", flush=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(stage, pending))
    files = [staging / Path(path).name for path in shards]
    return files, [path for path in files if path.exists()]


def identify(store, files, work, identity_file):
    facts = identity_file.with_suffix(".json")
    if facts.is_file():
        return json.loads(facts.read_text(encoding="utf-8"))
    projection = work / "zeroroku-keys.parquet"
    scratch = projection.with_suffix(".tmp")
    if not projection.is_file():
        try:
            valid_metadata(pl.scan_parquet(files)).select("bvid", "publish_date").sink_parquet(
                scratch, compression=store.storage["compression"], engine="streaming",
            )
            scratch.replace(projection)
        finally:
            scratch.unlink(missing_ok=True)
    with store.connect() as db:
        db.execute("SET threads=6")
        db.execute("SET memory_limit='4GB'")
        db.execute("SET preserve_insertion_order=false")
        db.execute("SET temp_directory=?", [str(work / "zeroroku-spill")])
        reserve = disk_usage(work).free - 8 * 1024**3
        if reserve <= 0:
            raise RuntimeError("Zeroroku 全库去重所需的磁盘余量不足")
        db.execute("SET max_temp_directory_size=?", [f"{reserve}B"])
        db.from_parquet(str(projection)).create_view("zeroroku_valid")
        db.execute("""
            CREATE TEMP TABLE candidate_dates AS
            SELECT bvid, min(publish_date) AS day,
                min(publish_date) <> max(publish_date) AS source_conflict
            FROM zeroroku_valid GROUP BY bvid
        """)
        destination = identity_file.as_posix().replace("'", "''")
        db.execute(f"""
            COPY (
                SELECT c.bvid, c.source_conflict, known.known_date
                FROM candidate_dates AS c
                LEFT JOIN (
                    SELECT v.bvid, min(v.publish_date) AS known_date
                    FROM videos AS v SEMI JOIN candidate_dates AS k USING (bvid)
                    GROUP BY v.bvid
                ) AS known USING (bvid)
                WHERE c.source_conflict OR known.known_date IS NOT NULL
            ) TO '{destination}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        unique, conflicts = db.execute(
            "SELECT count(*), count(*) FILTER (WHERE source_conflict) FROM candidate_dates"
        ).fetchone()
    info = {"unique_bvids": unique, "source_date_conflicts": conflicts}
    write_json(facts, info)
    projection.unlink(missing_ok=True)
    return info


def apply_shards(store, files, work):
    state = store.data_root / ".state/video_history"
    state.mkdir(parents=True, exist_ok=True)
    overall = state / "zeroroku.json"
    lock = FileLock(store.data_root / ".state/videos.lock")
    identity_file = work / "zeroroku-identity.parquet"
    with lock:
        if overall.is_file():
            print(overall.read_text(encoding="utf-8"), flush=True)
            return
        identity = identify(store, files, work, identity_file)
        known = pl.read_parquet(identity_file).lazy()
        months = (
            pl.scan_parquet(files).select(pl.col("publish_date").dt.strftime("%Y-%m").alias("month"))
            .unique().sort("month").collect(engine="streaming").to_series()
        )
        for month in months:
            apply_source(store, work, "zeroroku_" + month.replace("-", "_"),
                         files=files, month=month, identities=known, lock=lock)
        parts = [json.loads((state / ("zeroroku_" + month.replace("-", "_") + ".json")).read_text(
            encoding="utf-8",
        )) for month in months]
        summary = {
            key: sum(part[key] for part in parts)
            for key in ("staged_rows", "valid_rows", "existing_date_conflicts", "matched_existing",
                        "new_videos", "enriched_videos", "new_with_reported_views")
        }
        summary.update(identity, staged_files=len(files))
        write_json(overall, summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--zones", type=Path, metavar="ZONE_CATALOG", help="用分区对照表还原缺失的分区名")
    parser.add_argument("--local-only", action="store_true", help="只转换已下载的完整分片")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("并发数须大于 0")
    store = ParquetStore()
    settled = store.data_root / ".state/video_history/zeroroku.json"
    if settled.is_file():
        print(settled.read_text(encoding="utf-8"), flush=True)
        return
    config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
    zones = categories(args.zones) if args.zones else {}
    expected, files = collect_shards(
        store, args.work, config["sources"]["zeroroku_video_history"], args.workers, args.local_only, zones,
    )
    print(f"Zeroroku stage: {len(files):,}/{len(expected):,} video shards", flush=True)
    if args.apply:
        if files != expected:
            parser.error("来源分片尚未全部转换")
        apply_shards(store, files, args.work)


if __name__ == "__main__":
    main()
