"""Read archived partitions and maintain small exact-exposure and discovery summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from scripts.database import COLUMN_TYPES, ROOT, ParquetStore

CONFIG = ROOT / "TrendData" / "trend_discovery.yaml"
STRATUM = ["date", "region", "channel", "holdout"]
DEPTH_STRATUM = [*STRATUM, "depth"]
DOC = ["bvid", *STRATUM, "text"]
EMPTY_TEXT = r"^[\p{Z}\p{Cc}\p{Cf}]*$"
DELIMITERS = r"""[\r\n，,。！？!?；;：:、/|\[\]【】《》「」『』〈〉（）()“”"<>]+"""
REPLY_PREFIX = r"^\s*回复\s*@[^:\n]{1,80}\s*[:：]\s*"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
        config = Path(config)
        self.cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        self.study = yaml.safe_load((ROOT / self.cfg["study"]).read_text(encoding="utf-8"))
        self.store = ParquetStore(ROOT)
        self.runtime = self.cfg["runtime"]
        self.base = ROOT / self.runtime["work_dir"]
        self.work = self.base / preset
        self.corpus = self.base / "corpus"
        self.work.mkdir(parents=True, exist_ok=True)
        self.corpus.mkdir(parents=True, exist_ok=True)
        relevant = {key: self.cfg[key] for key in ("inputs", "observation", "split", "discovery", "propagation")}
        self.signature = hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()
        self.bounds = [self.store.start, self.store.end]
        self.preset = preset
        if samples_only:
            self.months = sorted(p.name.split(".")[0] for p in self.corpus.glob("*.embedding.parquet"))
        elif preset == "pilot":
            self.months = self.runtime["pilot_months"]
        else:
            self.months = sorted(
                path.stem for path in self.store._partition_paths(self.cfg["inputs"]["videos"]["table"])
                if self.store.start.strftime("%Y-%m") <= path.stem <= self.store.end.strftime("%Y-%m")
            )

    def bucket(self):
        split = self.cfg["split"]
        return pl.col("bvid").hash(seed=split["seed"]) % split["total_buckets"]

    def reference(self):
        return (self.bucket() < self.cfg["split"]["reference_buckets"]).alias("reference")

    def split(self):
        split = self.cfg["split"]
        return (self.bucket() < split["holdout_buckets"] + split["reference_buckets"]).alias("holdout")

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
                pl.lit("video").alias("channel"),
                pl.concat_str(fields, separator="\n", ignore_nulls=True).alias("text"),
            ).filter(pl.col("date").is_between(*self.bounds))
        )

    def lookup(self):
        path = self.base / "interaction_video_lookup.parquet"
        if not path.exists():
            spec = self.cfg["inputs"]
            interaction_bv = self.store.scan(spec["interactions"]["table"]).select("bvid").unique()
            video_index = self.store.scan(spec["videos"]["table"]).select(
                "bvid", self.region(), pl.col(spec["videos"]["date"]).alias("published")
            )
            matched = video_index.join(interaction_bv, on="bvid", how="semi").collect(engine="streaming")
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
        ).with_columns(self.split(), self.reference())
        return rows, {"raw": raw.height, "missing_bv": missing, "before_publish": early, "usable": rows.height}

    def table_schema(self):
        fields = self.study["trend_data"]["tables"]["trends"]
        return {column: COLUMN_TYPES[dtype][0] for column, dtype in fields.items()}


def usable(frame):
    return frame.filter(pl.col("text").is_not_null() & ~pl.col("text").str.contains(EMPTY_TEXT))


def normalize(expr):
    value = expr.str.normalize("NFKC").str.to_lowercase().str.replace_all(r"[\t\u200b\ufeff]+", "")
    return value.str.replace(REPLY_PREFIX, "")


def interaction_depth(rows):
    key = ["bvid", *STRATUM]
    return (
        rows.select(*key, normalize(pl.col("text")).str.strip_chars().alias("normalized"))
        .group_by(key).agg(pl.col("normalized").n_unique().alias("messages"))
        .with_columns(pl.col("messages").log(2).floor().cast(pl.UInt8).alias("depth"))
    )


def clipped(expr, size):
    return pl.when(expr.str.len_chars() <= size).then(expr).otherwise(
        pl.concat_str(expr.str.slice(0, size - 88), expr.str.slice(-80), separator="\n…\n")
    )


def reservoir_key():
    return ["region", "channel", "week"]


def sample_batch(rows, size, seed, chars):
    if rows.is_empty():
        return None
    week = (((pl.col("date").dt.day() - 1) // 7).cast(pl.UInt8)).alias("week")
    keys = reservoir_key()
    return (
        rows.select("bvid", "date", "region", "channel", week, clipped(pl.col("text"), chars).alias("text"))
        .with_columns(pl.col("bvid").hash(seed=seed).alias("order"),
                      pl.struct("bvid", "date", "text").hash(seed=seed).alias("doc_order"))
        .group_by(keys).agg(
            pl.struct("bvid", "date", "text", "order", "doc_order").bottom_k_by(
                ["order", "doc_order"], k=size
            ).alias("record")
        ).explode("record").unnest("record")
    )


def combine_sample(parts, size, *, adaptive):
    data = pl.concat(parts)
    keys = reservoir_key()
    data = data.sort("order", "doc_order").unique(subset=[*keys, "bvid"], keep="first")
    # An observed week is represented even in a rare stratum. More usable
    # videos buy a wider draw, with logarithmic growth and a per-cell memory cap.
    keys_and_counts = data.group_by(keys).agg(pl.len().alias("available"))
    ranked = data.join(keys_and_counts, on=keys).sort("order", "doc_order").with_columns(
        pl.int_range(pl.len()).over(keys).alias("within")
    )
    limit = pl.min_horizontal(pl.lit(size), (1 + pl.col("available").log(2) * .75).ceil()) if adaptive else size
    return ranked.filter(pl.col("within") < limit).select("bvid", "date", "region", "channel", "text", "week")


def interaction_sample(rows, size, seed, chars):
    if rows.is_empty():
        return None
    week = ((pl.col("date").dt.day() - 1) // 7).alias("sample_week")
    # A BV is selected regardless of how many comments it contributes.
    one = (rows.with_columns(week, pl.struct("date", "text").hash(seed=seed).alias("document"))
           .group_by("bvid", "channel", "sample_week")
           .agg(pl.struct("date", "region", "text").bottom_k_by("document", k=1).first().alias("record"))
           .unnest("record"))
    return sample_batch(one, size, seed, chars)


def clauses(rows, low, high, *, interaction=False):
    values = rows.select(
        "bvid", "date", "channel",
        normalize(pl.col("text")).str.replace_all(DELIMITERS, "\n")
        .str.split("\n").list.eval(pl.element().str.strip_chars()).list.unique().alias("term"),
    ).explode("term").filter(
        pl.col("term").str.len_chars().is_between(low, high)
        & pl.col("term").str.contains(r"[\p{Han}\p{L}]{2}|[a-z0-9]{3,}|[\p{So}]{2}")
        & ~pl.col("term").str.contains(r"^(https?|www\.|bv[0-9a-z]{7,}|av[0-9]+)")
    )
    if interaction:
        return values.unique(subset=["bvid", "channel", "term", "date"]).select("date", "channel", "term")
    return values.drop("bvid")


class ClauseCounts:
    """Nominate repeated clauses without a per-batch support cutoff.

    A deterministic count-min first pass nominates keys as soon as they recur
    anywhere in a month. A second pass over the monthly clause spool counts
    those keys exactly, so hash collisions cannot inflate the result.
    """

    def __init__(self, run, month):
        import pyarrow.parquet as pq

        spec = run.cfg["discovery"]["lexical"]
        self.width = int(spec["sketch_width"])
        self.tables = np.zeros((3, self.width), dtype=np.uint32)
        self.min_length, self.max_length = spec["clause_lengths"]
        self.path = run.corpus / f"{month}.clauses.tmp"
        self.writer = None
        self.pq = pq

    def add(self, rows, *, interaction=False):
        values = clauses(rows, self.min_length, self.max_length, interaction=interaction)
        if values.is_empty():
            return
        # Use hashes of distinct terms per input row. Video BVs are globally
        # unique; interaction rows are deduplicated per BV, date and channel.
        table = values.select(pl.col("term").hash(seed=1301).alias("h"))
        counts = table.group_by("h").len()
        h = counts["h"].to_numpy()
        n = counts["len"].to_numpy()
        for i, shift in enumerate((0, 21, 42)):
            ix = ((h >> shift) % self.width).astype(np.intp)
            np.add.at(self.tables[i], ix, n)
        arrow = values.to_arrow()
        if self.writer is None:
            self.writer = self.pq.ParquetWriter(self.path, arrow.schema, compression="zstd",
                                                use_dictionary=["channel", "term"])
        self.writer.write_table(arrow)

    def finish(self, minimum):
        schema = {"term": pl.String, "channel": pl.String, "n": pl.UInt32, "days": pl.UInt32,
                  "start": pl.Date, "last": pl.Date, "peak_day": pl.Date, "peak_n": pl.UInt32}
        if self.writer is None:
            return pl.DataFrame(schema=schema)
        self.writer.close()
        # The first pass is a memory-efficient filter. Independent hash segments
        # bound the exact merge even on months containing millions of singletons.
        mask = self.tables[0] >= minimum
        second = (self.tables[1] >= minimum)
        third = (self.tables[2] >= minimum)
        kept = []
        for source in self.pq.ParquetFile(self.path).iter_batches(batch_size=262144):
            frame = pl.from_arrow(source)
            h = frame.select(pl.col("term").hash(seed=1301)).to_series().to_numpy()
            selected = mask[h % self.width] & second[(h >> 21) % self.width] & third[(h >> 42) % self.width]
            if selected.any():
                kept.append(frame.filter(pl.Series(selected)).group_by("term", "channel", "date").len())
        self.path.unlink()
        exact = pl.concat(kept).group_by("term", "channel", "date").agg(pl.col("len").sum()) if kept else None
        if exact is None:
            return pl.DataFrame(schema=schema)
        return (
            exact.group_by("term", "channel").agg(
                pl.col("len").sum().alias("n"), pl.len().alias("days"),
                pl.col("date").min().alias("start"), pl.col("date").max().alias("last"),
                pl.col("date").sort_by(pl.col("len"), descending=True).first().alias("peak_day"),
                pl.col("len").max().alias("peak_n"),
            ).filter(pl.col("n") >= minimum).cast(schema)
        )


def prepare_month(run, month):
    started = time.perf_counter()
    marker = run.corpus / f"{month}.json"
    if marker.exists():
        old = read_json(marker)
        if old["signature"] == run.signature:
            return old
    lex = run.cfg["discovery"]["lexical"]
    sem = run.cfg["discovery"]["semantic"]
    chars = run.runtime["working_text_chars"]
    counters = ClauseCounts(run, month)
    measures, lex_parts, sem_parts, ref_parts = [], [], [], []
    raw_videos = usable_videos = 0
    for batch in run.video_batches(month):
        raw_videos += batch.height
        observed = usable(batch).with_columns(run.split(), run.reference())
        usable_videos += observed.height
        active = observed.filter(~pl.col("reference"))
        measures.append(active.group_by(STRATUM).len(name="n").with_columns(
            pl.lit(0, dtype=pl.UInt8).alias("depth"), pl.col("n").cast(pl.UInt64),
            pl.col("n").cast(pl.UInt64).alias("texts"),
        ).select(*DEPTH_STRATUM, "n", "texts"))
        train = active.filter(~pl.col("holdout"))
        counters.add(train)
        lex_parts.append(sample_batch(train, lex["sample_per_week_stratum"], lex["sample_seed"], chars))
        sem_parts.append(sample_batch(train, sem["sample_per_week_stratum"], sem["sample_seed"], chars))
        ref_parts.append(sample_batch(observed.filter(pl.col("reference")), 2, 923, chars))

    interactions, interaction_info = run.interaction_month(month)
    active = interactions.filter(~pl.col("reference"))
    depth = interaction_depth(active)
    measures.append(depth.group_by(DEPTH_STRATUM).agg(
        pl.len().cast(pl.UInt64).alias("n"), pl.col("messages").cast(pl.UInt64).sum().alias("texts"),
    ))
    train = active.filter(~pl.col("holdout"))
    counters.add(train, interaction=True)
    lex_parts.append(interaction_sample(train, lex["sample_per_week_stratum"], lex["sample_seed"], chars))
    sem_parts.append(interaction_sample(train, sem["sample_per_week_stratum"], sem["sample_seed"], chars))
    ref_parts.append(interaction_sample(interactions.filter(pl.col("reference")), 2, 923, chars))

    # This is a monthly search-resolution bound, not a publication threshold.
    # It grows as the chance of coincidental repeated strings grows.
    month_floor = max(2, int(np.log10(max(10, raw_videos + interactions.height))) - 1)
    recurrent = counters.finish(month_floor)
    exposure = pl.concat(measures).group_by(DEPTH_STRATUM).agg(pl.col("n", "texts").sum()).sort(DEPTH_STRATUM)
    write_parquet(run.corpus / f"{month}.exposure.parquet", exposure)
    write_parquet(run.corpus / f"{month}.clauses.parquet", recurrent)
    counts = {}
    for label, parts, cap, adaptive in (
        ("lexical", lex_parts, lex["sample_per_week_stratum"], False),
        ("semantic", sem_parts, sem["sample_per_week_stratum"], True),
        ("reference", ref_parts, 2, False),
    ):
        sample = combine_sample([part for part in parts if part is not None], cap, adaptive=adaptive)
        write_parquet(run.corpus / f"{month}.{label}.parquet", sample)
        counts[label + "_sample"] = sample.height
    coverage = {
        "signature": run.signature, "month": month, "video_rows": raw_videos,
        "usable_video_rows": usable_videos, "interactions": interaction_info, **counts,
        "clause_keys": recurrent.height, "clause_search_resolution": month_floor,
        "observed_strata": exposure.height, "seconds": round(time.perf_counter() - started, 2),
    }
    write_json(marker, coverage)
    print(json.dumps(coverage, ensure_ascii=False), flush=True)
    return coverage


def samples(run, kind):
    return pl.concat([
        pl.read_parquet(run.corpus / f"{month}.{kind}.parquet").with_columns(pl.lit(month).alias("month"))
        for month in run.months
    ])


def exposures(run):
    return pl.scan_parquet([run.corpus / f"{month}.exposure.parquet" for month in run.months])


def prepare(run):
    run.lookup()
    stat = [prepare_month(run, month) for month in run.months]
    write_json(run.work / "coverage.json", stat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    prepare(Run(args.preset))
