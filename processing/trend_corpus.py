"""Monthly corpus, independent BV reservoirs and day-by-region exposure."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import polars as pl
import yaml

from scripts.database import COLUMN_TYPES, ROOT, ParquetStore

CONFIG = ROOT / "TrendData" / "trend_discovery.yaml"
STRATUM = ["date", "region", "channel", "holdout"]
DEPTH_STRATUM = [*STRATUM, "depth"]
DOC = ["bvid", *STRATUM, "text"]
EMPTY_TEXT = r"^[\p{Z}\p{Cc}\p{Cf}]*$"


def read_json(path):
    return path and json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    partial.replace(path)


def write_parquet(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    frame.write_parquet(partial, compression="zstd")
    partial.replace(path)


class Run:
    def __init__(self, preset="full", config=CONFIG, *, samples_only=False):
        self.cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        self.study = yaml.safe_load((ROOT / self.cfg["study"]).read_text(encoding="utf-8"))
        self.store = ParquetStore(ROOT)
        self.runtime = self.cfg["runtime"]
        self.base = ROOT / self.runtime["work_dir"]
        self.work = self.base / preset
        self.work.mkdir(parents=True, exist_ok=True)
        videos = self.cfg["inputs"]["videos"]
        if preset == "pilot":
            self.months = self.runtime["pilot_months"]
        elif samples_only:
            self.months = sorted(path.name.split(".")[0] for path in (self.work / "corpus").glob("*.semantic.parquet"))
        else:
            self.months = sorted(
                path.stem
                for path in self.store._partition_paths(videos["table"])
                if self.store.start.strftime("%Y-%m") <= path.stem <= self.store.end.strftime("%Y-%m")
            )
        self.bounds = [self.store.start, self.store.end]
        self.preset = preset

    def split(self):
        split = self.cfg["split"]
        return (
            pl.col("bvid").hash(seed=split["seed"]) % split["total_buckets"]
            < split["holdout_buckets"]
        ).alias("holdout")

    def region(self):
        return pl.col(self.cfg["inputs"]["videos"]["region"]).fill_null(
            self.cfg["observation"]["unknown_region"]
        ).alias("region")

    def videos(self, month):
        spec = self.cfg["inputs"]["videos"]
        fields = [
            pl.col(name).list.join("\n") if self.store.schema(spec["table"])[name] == pl.List(pl.String)
            else pl.col(name)
            for name in spec["text"]
        ]
        return (
            self.store.scan(spec["table"], month=month).select(
                "bvid", pl.col(spec["date"]).alias("date"), self.region(),
                pl.lit("video").alias("channel"), pl.concat_str(fields, separator="\n", ignore_nulls=True).alias("text"),
            )
            .filter(pl.col("date").is_between(*self.bounds))
        )

    def lookup(self):
        path = self.base / "interaction_video_lookup.parquet"
        if path.exists():
            return pl.scan_parquet(path)
        started = time.perf_counter()
        spec = self.cfg["inputs"]
        interaction_bv = self.store.scan(spec["interactions"]["table"]).select("bvid").unique()
        video_index = self.store.scan(spec["videos"]["table"]).select(
            "bvid", self.region(), pl.col(spec["videos"]["date"]).alias("published")
        )
        matched = video_index.join(interaction_bv, on="bvid", how="semi").collect(engine="streaming")
        print(f"interaction BV lookup: {matched.height:,} matched in {time.perf_counter()-started:.1f}s", flush=True)
        write_parquet(path, matched)
        return pl.scan_parquet(path)

    def interactions(self, month):
        spec = self.cfg["inputs"]["interactions"]
        return (
            self.store.scan(spec["table"], month=month)
            .select("bvid", pl.col(spec["date"]).alias("date"), pl.col(spec["type"]).alias("channel"),
                    pl.col(spec["text"]).alias("text"))
            .filter(pl.col("date").is_between(*self.bounds) & pl.col("channel").is_in(spec["channels"]))
            .join(self.lookup(), on="bvid", how="left")
        )

    def video_batches(self, month):
        return self.videos(month).collect_batches(chunk_size=self.runtime["batch_rows"], engine="streaming")

    def interaction_month(self, month):
        raw = self.interactions(month).collect(engine="streaming")
        missing, early = raw.select(
            pl.col("published").is_null().sum(),
            (pl.col("date") < pl.col("published")).sum(),
        ).row(0)
        rows = usable(raw.filter(pl.col("date") >= pl.col("published"))).select(
            "bvid", "date", "region", "channel", "text"
        ).with_columns(self.split())
        return rows, {"raw": raw.height, "missing_bv": missing, "before_publish": early, "usable": rows.height}

    def table_schema(self):
        fields = self.study["trend_data"]["tables"]["trends"]
        return {column: COLUMN_TYPES[dtype][0] for column, dtype in fields.items()}


def usable(frame):
    return frame.filter(
        pl.col("text").is_not_null() & ~pl.col("text").str.contains(EMPTY_TEXT)
    )


def normalize(expr):
    return expr.str.normalize("NFKC").str.to_lowercase().str.replace_all(r"[\t\u200b\ufeff]+", "")


def interaction_depth(rows):
    key = ["bvid", *STRATUM]
    return (
        rows.select(*key, normalize(pl.col("text")).str.strip_chars().alias("normalized"))
        .group_by(key)
        .agg(pl.col("normalized").n_unique().alias("messages"))
        .with_columns(pl.col("messages").log(2).floor().cast(pl.UInt8).alias("depth"))
    )


def merge_frames(previous, batch):
    return batch if previous is None else pl.concat([previous, batch], how="vertical")


def lowest(rows, limit, seed, *, interaction=False):
    key = ["region", "channel"]
    if interaction:
        # Each BV gets one priority, independent of how many times it comments.
        rows = (
            rows.with_columns(pl.struct("date", "text").hash(seed=seed).alias("_message_priority"))
            .group_by([*key, "bvid"])
            .agg(pl.struct("date", "text").sort_by("_message_priority").first().alias("record"))
            .unnest("record")
        )
    return rows.with_columns(
        pl.col("bvid").hash(seed=seed).alias("priority"),
        pl.col("text").str.slice(0, 320),
    ).group_by(key).agg(
        pl.struct("date", "bvid", "text", "priority").bottom_k_by("priority", k=limit).alias("record")
    ).explode("record").unnest("record")


def update_reservoir(previous, rows, cap, seed, *, interaction=False):
    found = lowest(rows, cap, seed, interaction=interaction)
    if previous is None or found.is_empty():
        return found if previous is None else previous
    return lowest(merge_frames(previous, found), cap, seed)


def prepare_month(run, month):
    started = time.perf_counter()
    folder = run.work / "corpus"
    marker = folder / f"{month}.json"
    if marker.exists():
        return read_json(marker)
    lex = run.cfg["discovery"]["lexical"]
    sem = run.cfg["discovery"]["semantic"]
    cap_setting = "pilot_sample_per_month_region_channel" if run.preset == "pilot" else "sample_per_month_region_channel"
    exposure = []
    word = semantic = None
    raw_videos = usable_videos = 0
    for batch in run.video_batches(month):
        raw_videos += batch.height
        batch = usable(batch).with_columns(run.split())
        usable_videos += batch.height
        exposure.append(batch.group_by(STRATUM).len(name="n").with_columns(
            pl.lit(0, dtype=pl.UInt8).alias("depth"), pl.col("n").cast(pl.UInt64),
            pl.col("n").cast(pl.UInt64).alias("texts"),
        ).select(
            *DEPTH_STRATUM, "n", "texts",
        ))
        train = batch.filter(~pl.col("holdout"))
        word = update_reservoir(word, train, lex[cap_setting], lex["sample_seed"])
        semantic = update_reservoir(
            semantic, train, sem[cap_setting], sem["sample_seed"]
        )

    interactions, interaction_info = run.interaction_month(month)
    depth = interaction_depth(interactions)
    exposure.append(depth.group_by(DEPTH_STRATUM).agg(
        pl.len().cast(pl.UInt64).alias("n"), pl.col("messages").cast(pl.UInt64).sum().alias("texts"),
    ))
    train = interactions.filter(~pl.col("holdout"))
    word = update_reservoir(
        word, train, lex[cap_setting], lex["sample_seed"], interaction=True
    )
    semantic = update_reservoir(
        semantic, train, sem[cap_setting], sem["sample_seed"], interaction=True
    )
    n = pl.concat(exposure).group_by(DEPTH_STRATUM).agg(pl.col("n", "texts").sum()).sort(DEPTH_STRATUM)
    write_parquet(folder / f"{month}.exposure.parquet", n)
    for label, sample in (("lexical", word), ("semantic", semantic)):
        write_parquet(folder / f"{month}.{label}.parquet", sample.drop("priority").sort(
            "region", "channel", "bvid"
        ))
    coverage = {
        "month": month, "video_rows": raw_videos, "usable_video_rows": usable_videos,
        "interactions": interaction_info, "lexical_sample": word.height,
        "semantic_sample": semantic.height, "observed_strata": n.height,
        "seconds": round(time.perf_counter() - started, 2),
    }
    write_json(marker, coverage)
    print(json.dumps(coverage, ensure_ascii=False), flush=True)
    return coverage


def samples(run, kind):
    paths = [run.work / "corpus" / f"{month}.{kind}.parquet" for month in run.months]
    return pl.concat([
        pl.read_parquet(path).with_columns(pl.lit(month).alias("month"))
        for month, path in zip(run.months, paths)
    ])


def exposures(run):
    return pl.scan_parquet([run.work / "corpus" / f"{month}.exposure.parquet" for month in run.months])


def prepare(run):
    run.lookup()
    stat = [prepare_month(run, month) for month in run.months]
    write_json(run.work / "coverage.json", stat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    prepare(Run(args.preset))
