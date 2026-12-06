"""Candidate retrieval, frozen contextual match rules and BV validation evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import re
from itertools import chain
import time
from zoneinfo import ZoneInfo

import polars as pl

from processing.trend_corpus import (
    DEPTH_STRATUM, DOC, Run, interaction_depth, normalize, read_json,
    usable, write_json, write_parquet,
)
from processing.trend_lexical import admissible, exact_words, make_automaton
from processing.trend_semantic import normalized

REPLY_PREFIX = re.compile(r"^\s*回复\s*@[^:\n]{1,80}\s*:\s*")
COUNT_SCHEMA = {
    "key": pl.String, "date": pl.Date, "region": pl.String, "channel": pl.String,
    "holdout": pl.Boolean, "depth": pl.UInt8, "c": pl.UInt64,
}


def candidate_terms(run):
    lexical = read_json(run.work / "lexical_candidates.json")["candidates"]
    semantic = read_json(run.work / "semantic_candidates.json")["topics"]
    by_month = defaultdict(set)
    for candidate in lexical:
        for source in candidate["sources"]:
            month = source["month"]
            i = run.months.index(month)
            # Context review covers the nomination month and adjacent observed months.
            for nearby in run.months[max(0, i-1):i+2]:
                by_month[nearby].add(candidate["term"])
    graph_file = run.work / "graph_candidates.json"
    graph = read_json(graph_file)["topics"] if graph_file.exists() else []
    for candidate in [*semantic, *graph]:
        terms = [term for term in candidate["terms"] if admissible(term)][:6]
        context_months = [row["month"] for row in candidate.get("strata", candidate["examples"])]
        for month in set(context_months):
            i = run.months.index(month)
            for nearby in run.months[max(0, i-1):i+2]:
                by_month[nearby].update(terms)
    return by_month


def excerpt(text, term, size=160):
    i = normalized(text).find(term)
    if i < 0:
        return text[:2 * size]
    return text[max(0, i-size):i+len(term)+size]


def candidate_month(run, month, terms):
    folder = run.work / "retrieval"
    path = folder / f"{month}.parquet"
    if path.exists():
        return
    started = time.perf_counter()
    terms = sorted(terms)
    seed = run.cfg["split"]["seed"]
    size = run.cfg["discovery"]["evidence"]["examples_per_query"]
    results = []
    interaction, _ = run.interaction_month(month)
    for raw in chain(run.video_batches(month), (interaction,)):
        rows = raw if "holdout" in raw.columns else usable(raw).with_columns(run.split())
        rows = rows.filter(~pl.col("holdout"))
        records = (
            rows.with_columns(normalize(pl.col("text")).str.extract_many(terms, overlapping=True)
                              .list.unique().alias("term"))
            .filter(pl.col("term").list.len() > 0)
            .explode("term")
            .group_by("term", "channel")
            .agg(
                pl.col("bvid").n_unique().alias("bv"),
                pl.struct("bvid", "region", "date", pl.col("text").str.slice(0, 450))
                  .bottom_k_by(pl.col("bvid").hash(seed=seed), k=size).alias("examples"),
            )
        )
        results.append(records)
    combined = pl.concat(results).group_by("term", "channel").agg(
        pl.col("bv").cast(pl.UInt64).sum(),
        pl.col("examples").list.explode().alias("examples"),
    )
    # Keep at most one record per BV and pick varied examples across the month.
    combined = combined.with_columns(
        pl.col("examples").list.unique().list.eval(
            pl.element().sort_by(pl.element().struct.field("bvid").hash(seed=seed))
        ).list.head(size)
    )
    write_parquet(path, combined.sort("term", "channel"))
    print(f"Candidate retrieval {month}: {len(terms):,} probes, {combined.height:,} term-channels, "
          f"{time.perf_counter()-started:.1f}s", flush=True)


def retrieve(run):
    queries = candidate_terms(run)
    for month in run.months:
        candidate_month(run, month, queries[month])


class Rules:
    def __init__(self, records, context):
        self.records = records
        self.context = context
        self.terms = sorted({term for rule in records for branch in rule["branches"] for term in branch})
        self.anchors = sorted({branch[0] for rule in records for branch in rule["branches"]})
        self.matchers = make_automaton(self.terms)
        index = {term: i for i, term in enumerate(self.terms)}
        self.by_anchor = defaultdict(list)
        for rule in records:
            for branch in rule["branches"]:
                indices = [index[term] for term in branch]
                self.by_anchor[indices[0]].append((
                    rule["key"], indices, rule.get("channels"), rule.get("cross_field", False),
                ))

    def check(self, text, channel):
        if channel == "comment":
            text = REPLY_PREFIX.sub("", text)
        offsets = defaultdict(list)
        for index, start, end in exact_words(self.matchers, text):
            offsets[index].append((start, end))
        accepted, queried = {}, {}
        for anchor in offsets.keys() & self.by_anchor.keys():
            for key, branch, channels, cross_field in self.by_anchor[anchor]:
                if channels and channel not in channels:
                    continue
                queried[key] = self.terms[anchor]
                if key in accepted or not all(index in offsets for index in branch):
                    continue
                for start, end in offsets[anchor]:
                    left, right = max(0, start - self.context), min(len(text), end + self.context)
                    if not cross_field:
                        left = max(left, text.rfind("\n", 0, start) + 1)
                        delimiter = text.find("\n", end)
                        if delimiter != -1:
                            right = min(right, delimiter)
                    if all(any(left <= a and b <= right for a, b in offsets[index]) for index in branch[1:]):
                        accepted[key] = self.terms[anchor]
                        break
        return accepted, queried


def freeze(run):
    destination = run.work / "frozen_rules.json"
    if destination.exists():
        return read_json(destination)
    payload = read_json(run.work / "rules.json")
    lexical = {row["id"] for row in read_json(run.work / "lexical_candidates.json")["candidates"]}
    semantic = {row["id"] for row in read_json(run.work / "semantic_candidates.json")["topics"]}
    graph_file = run.work / "graph_candidates.json"
    graph = {row["id"] for row in read_json(graph_file)["topics"]} if graph_file.exists() else set()
    pilot = set()
    if run.preset == "full":
        for name, rows in (("semantic", "topics"), ("lexical", "candidates"), ("graph", "topics")):
            pilot_file = run.base / "pilot" / f"{name}_candidates.json"
            if pilot_file.exists():
                pilot.update("P:" + row["id"] for row in read_json(pilot_file)[rows])
    seen = set()
    for rule in payload["rules"]:
        if rule["key"] in seen or not rule["candidates"] or not set(rule["candidates"]) <= lexical | semantic | graph | pilot:
            raise ValueError(f"Invalid or duplicate discovery provenance: {rule['key']}")
        seen.add(rule["key"])
        rule["branches"] = [[normalized(term) for term in branch] for branch in rule["branches"]]
        if not rule["branches"] or any(not all(branch) for branch in rule["branches"]):
            raise ValueError(f"Missing matching clause: {rule['key']}")
    payload["frozen_at"] = datetime.now(ZoneInfo(run.study["timezone"])).isoformat(timespec="seconds")
    write_json(destination, payload)
    return payload


def priority(bvid, date, key):
    return hashlib.blake2s(f"{bvid}|{date}|{key}".encode(), digest_size=8).digest()


def match_month(run, month, rules):
    path = run.work / "matched" / f"{month}.json"
    if path.exists():
        return
    started = time.perf_counter()
    size = run.cfg["discovery"]["evidence"]["examples_per_query"]
    summaries = []
    samples = defaultdict(dict)
    match_bvs = defaultdict(set)
    interaction, _ = run.interaction_month(month)
    depth = interaction_depth(interaction).drop("messages")

    def match_batch(rows, kind):
        rows = rows.select(*DOC).with_columns(normalize(pl.col("text")).alias("_normalized"))
        rows = rows.filter(pl.col("_normalized").str.contains_any(rules.anchors))
        outputs = []
        for bvid, day, region, channel, holdout, text, value in rows.iter_rows():
            positives, queries = rules.check(value, channel)
            for key, term in queries.items():
                used = key in positives
                bucket = samples[key, channel, holdout, used]
                sort_key = priority(bvid, day, key)
                existing = bucket.get(bvid)
                if existing is None or sort_key < existing[0]:
                    if len(bucket) < size or existing is not None or sort_key < max(v[0] for v in bucket.values()):
                        bucket[bvid] = (sort_key, {
                            "bvid": bvid, "date": day, "region": region, "channel": channel, "holdout": holdout,
                            "accepted_by_rule": used, "anchor": term, "text": excerpt(text, term),
                        })
                        if len(bucket) > size:
                            del bucket[max(bucket, key=lambda bv: bucket[bv][0])]
            for key in positives:
                outputs.append((key, bvid, day, region, channel, holdout))
                # Persistent counts stay in the monthly cubes. These bounded
                # sets establish within-month cross-video replication.
                bvs = match_bvs[key, channel, holdout]
                if len(bvs) < size:
                    bvs.add(bvid)
        if not outputs:
            return pl.DataFrame(schema=COUNT_SCHEMA)
        keyed = pl.DataFrame(outputs, schema={
            "key": pl.String, "bvid": pl.String, "date": pl.Date, "region": pl.String,
            "channel": pl.String, "holdout": pl.Boolean,
        }, orient="row")
        if kind == "interaction":
            keyed = keyed.join(depth, on=["bvid", "date", "region", "channel", "holdout"],
                               how="inner", validate="m:1")
        else:
            keyed = keyed.with_columns(pl.lit(0, dtype=pl.UInt8).alias("depth"))
        return keyed.group_by(["key", *DEPTH_STRATUM]).agg(pl.col("bvid").n_unique().cast(pl.UInt64).alias("c"))

    for raw in run.video_batches(month):
        summaries.append(match_batch(usable(raw).with_columns(run.split()), "video"))
    summaries.append(match_batch(interaction, "interaction"))
    summary = pl.concat(summaries).group_by(["key", *DEPTH_STRATUM]).agg(pl.col("c").sum())
    write_parquet(path.with_suffix(".parquet"), summary)
    write_json(path, {"examples": [
        {"key": key, "rows": [doc for _, doc in sorted(bvs.values(), key=lambda row: row[0])]}
        for (key, _, _, _), bvs in sorted(samples.items())
    ], "replicated_bvs": [
        {"key": key, "channel": channel, "holdout": holdout, "observed_up_to_cap": len(bvs)}
        for (key, channel, holdout), bvs in sorted(match_bvs.items())
    ]})
    print(f"Frozen-rule match {month}: {summary.height:,} observed cells, {summary['c'].sum():,} hits, "
          f"{time.perf_counter()-started:.1f}s", flush=True)


def validate(run):
    payload = freeze(run)
    engine = Rules(payload["rules"], run.cfg["discovery"]["evidence"]["context_chars"])
    for month in run.months:
        match_month(run, month, engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("retrieve", "validate"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    run = Run(args.preset)
    if args.stage == "retrieve":
        retrieve(run)
    else:
        validate(run)
