"""Backfill metadata from small public video archives and select detail seeds."""

import argparse
import csv
import io
import json
from datetime import date, datetime
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import polars as pl
from filelock import FileLock

from collect_video_details import text_or_null
from collect_videos import BVID, from_related, partition_rows
from database import ParquetStore


CUT_OFF = date(2025, 1, 31)
CHINAOPEN = (
    "https://raw.githubusercontent.com/JewelChen2019/ChinaOpen/main/ChianOpen-1K-annotations.json"
)
MASTERPIECES = (
    "https://huggingface.co/datasets/wencan2024/bilibili-masterpieces/resolve/main/bilibili-masterpieces-v0.jsonl"
)

VRETENTION = ("https://raw.githubusercontent.com/flowtele/vRetention/"
              "0be51742b414422f1d304546573c42768ed400cb/dataset/bilibili.csv")

BLIZZARD = "https://www.kaggle.com/api/v1/datasets/download/pengpengwang1999/blizzard-games-popularity-on-bilibilicomchina/"
BLIZZARD_FILES = ("Bing feng wang zuo.csv", "Call of duty.csv", "Hearthstone.csv", "Warcraft.csv", "X_zhanjing.csv")


def open_archive(url):
    return urlopen(Request(url, headers={"User-Agent": "BiliEcoML/1.0"}), timeout=60)


def archive_rows():
    with open_archive(CHINAOPEN) as stream:
        for bvid, item in json.load(stream).items():
            tags = [tag for tag in item["Labels"]["User-tag"] or () if text_or_null(tag)]
            yield {
                "bvid": bvid,
                "title": text_or_null(item["Captions"]["User-title"]),
                "tags": list(dict.fromkeys(tags)) or None,
            }
    with open_archive(MASTERPIECES) as stream:
        for line in io.TextIOWrapper(stream, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            yield {
                "bvid": row.get("bvid"),
                "title": text_or_null(row.get("title")),
                "description": text_or_null(row.get("desc")),
                "category": text_or_null(row.get("tname")),
            }


def import_archives(store, stage):
    if not stage.is_file():
        rows = [row for row in archive_rows() if BVID.fullmatch(row["bvid"] or "")]
        frame = pl.DataFrame(rows, schema=store.schema("videos"))
        frame = frame.group_by("bvid").agg(pl.exclude("bvid").drop_nulls().last())
        frame.select(store.schema("videos").names()).write_parquet(stage, compression="zstd")

    archived = pl.scan_parquet(stage).drop("publish_date")
    columns = ["title", "description", "tags", "category"]
    existing = (
        store.scan("videos")
        .filter(pl.col("publish_date") <= CUT_OFF)
        .select("bvid", "publish_date", *columns)
        .join(archived.select("bvid"), on="bvid", how="semi")
        .unique("bvid", keep="first")
    )
    joined = existing.join(archived, on="bvid", how="inner", suffix="_archive")
    needs = [pl.col(col).is_null() & pl.col(f"{col}_archive").is_not_null() for col in columns]
    updates = joined.filter(pl.any_horizontal(needs)).select(
        "bvid", "publish_date", "topic",
        *(pl.when(expr).then(pl.col(f"{field}_archive")).alias(field) for field, expr in zip(columns, needs)),
    ).collect(engine="streaming")
    print(f"Public archives: {updates.height:,} existing videos to fill; "
          + ", ".join(f"{name}={updates.height - updates[name].null_count():,}" for name in columns), flush=True)
    partition_rows(store, updates.select(store.schema("videos").names()).lazy())



def import_vretention(store, stage):
    if not stage.is_file():
        local_time = ZoneInfo("Asia/Shanghai")
        rows = []
        with open_archive(VRETENTION) as response:
            for row in csv.DictReader(io.TextIOWrapper(response, encoding="utf-8-sig")):
                bvid, timestamp = row["id"], row["publishedAt"]
                if not BVID.fullmatch(bvid or "") or not timestamp:
                    continue
                published = datetime.fromisoformat(timestamp).astimezone(local_time).date()
                if store.start <= published <= CUT_OFF:
                    rows.append((bvid, text_or_null(row["title"]), None, None, None, None, published))
        frame = pl.DataFrame(rows, schema=store.schema("videos"), orient="row").unique("bvid", keep="first")
        staging = stage.with_suffix(".tmp")
        try:
            frame.write_parquet(staging, compression="zstd")
            staging.replace(stage)
        finally:
            staging.unlink(missing_ok=True)

    import_dated(store, pl.scan_parquet(stage), "vRetention")


def blizzard_rows(store, work):
    for filename in BLIZZARD_FILES:
        # The Call of Duty sample may already be available from inspection.
        inspected = work / "blizzard-cod.csv"
        if filename == "Call of duty.csv" and inspected.is_file():
            stream = inspected.open("rb")
        else:
            stream = open_archive(BLIZZARD + quote(filename))
        with stream, io.TextIOWrapper(stream, encoding="gb18030") as response:
            for row in csv.DictReader(response):
                bvid = BVID.search(row.get("url") or "")
                timestamp = (row.get("upload_date") or "").strip()
                if not bvid or not timestamp:
                    continue
                published = date.fromisoformat(timestamp[:10])
                if store.start <= published <= CUT_OFF:
                    yield bvid[0], text_or_null(row["title"]), None, None, None, None, published


def import_dated(store, frame, source):
    months = frame.select(pl.col("publish_date").dt.strftime("%Y-%m").unique()).collect()["publish_date"]

    def size(month):
        return store.scan("videos", month=month).select(pl.len()).collect().item()

    before = sum(map(size, months))
    imported = partition_rows(store, frame, align_dates=True)
    print(f"{source}: {imported:,} archive videos, {len(months)} months, "
          f"{sum(map(size, months)) - before:,} net rows in archive months", flush=True)


def detail_seeds(store, output, per_month, *, description_only=False):
    state = store.data_root / ".state" / "video_details"
    visited = set()
    for name in ("committed.txt", "unavailable.txt"):
        path = state / name
        if path.is_file():
            visited.update(path.read_text(encoding="utf-8").splitlines())
    reference = (
        store.scan("stats").select("bvid", "view_count")
        .group_by("bvid").agg(pl.col("view_count").max())
        .filter(pl.col("view_count").is_not_null())
        .collect(engine="streaming").lazy()
    )
    keywords = (
        store.scan("hot_search").select("date", "keyword", "best_rank", "peak_heat")
        .filter(pl.col("keyword").str.len_chars() >= 3)
        .with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
        .sort("best_rank", "peak_heat", descending=[False, True], nulls_last=True)
        .collect(engine="streaming")
    )
    missing = pl.col("description").is_null()
    if not description_only:
        missing = pl.any_horizontal(pl.col("description", "tags", "topic").is_null())
    candidates = []
    for path in sorted((store.data_root / "raw" / "videos").glob("*.parquet")):
        month = path.stem
        if month > CUT_OFF.strftime("%Y-%m"):
            break
        if not path.is_file():
            continue
        videos = (
            pl.scan_parquet(path)
            .select("bvid", "title", "publish_date", "description", "tags", "topic")
            .filter(
                ~pl.col("bvid").is_in(sorted(visited))
                & missing
            )
        )
        popular = (
            videos.join(reference, on="bvid", how="inner")
            .sort("view_count", "bvid", descending=[True, False])
            .select("bvid", "publish_date").head(per_month)
        )
        words = (
            keywords.filter(pl.col("month") == month)["keyword"]
            .unique(maintain_order=True).head(12).to_list()
        )
        if words:
            matched = videos.filter(pl.col("title").str.contains_any(words)).select(
                "bvid", "publish_date",
            ).sort("bvid").head(per_month)
            popular = pl.concat([popular, matched])
        candidates.append(popular.collect(engine="streaming"))
    rows = pl.concat(candidates).unique("bvid", keep="first", maintain_order=True)
    rows.write_parquet(output, compression="zstd")
    print(f"Details: {rows.height:,} seeds, "
          f"{rows['publish_date'].dt.strftime('%Y-%m').n_unique()} months", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--per-month", type=int, default=2)
    parser.add_argument("--missing-description", action="store_true", help="只从缺简介视频中选详情种子")
    parser.add_argument("--related", action="store_true", help="定向读取早期视频的公开相关推荐")
    args = parser.parse_args()
    store = ParquetStore()
    args.work.mkdir(parents=True, exist_ok=True)
    state = store.data_root / ".state"
    state.mkdir(parents=True, exist_ok=True)
    checkpoint = state / "video-backfill-archives.done"
    stage = args.work / "archives.parquet"
    with FileLock(state / "videos.lock"):
        if not checkpoint.is_file():
            import_archives(store, stage)
            checkpoint.touch()
        stage.unlink(missing_ok=True)
        vretention_done = state / "video-backfill-vretention.done"
        vretention_stage = args.work / "vretention.parquet"
        if not vretention_done.is_file():
            import_vretention(store, vretention_stage)
            vretention_done.touch()
        vretention_stage.unlink(missing_ok=True)
        blizzard_done = state / "video-backfill-blizzard.done"
        if not blizzard_done.is_file():
            rows = pl.DataFrame(blizzard_rows(store, args.work), schema=store.schema("videos"), orient="row")
            import_dated(store, rows.unique("bvid", keep="first").lazy(), "Blizzard games")
            blizzard_done.touch()
        seed_path = args.work / ("description-seeds.parquet" if args.missing_description else "seeds.parquet")
        if not seed_path.is_file():
            detail_seeds(store, seed_path, args.per_month, description_only=args.missing_description)
        if args.related:
            seeds = (
                pl.read_parquet(seed_path)
                .with_columns(pl.col("publish_date").dt.truncate("1mo").alias("month"))
                .group_by("month").agg(pl.col("bvid").first()).sort("month")["bvid"].to_list()
            )
            from_related(store, state, "Asia/Shanghai", None, seeds=seeds, until=CUT_OFF)


if __name__ == "__main__":
    main()
