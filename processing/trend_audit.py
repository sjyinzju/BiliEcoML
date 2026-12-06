"""Compare the frozen catalog with independently archived Bilibili searches."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import chain

import polars as pl

from processing.trend_corpus import Run, normalize, read_json, usable, write_json
from processing.trend_evidence import Rules
from processing.trend_semantic import normalized


def archive_probes(run):
    source = run.cfg["inputs"]["hot_search"]
    data = (
        run.store.scan(source["table"]).filter(pl.col("best_rank").is_not_null())
        .with_columns(
            normalize(pl.col("keyword")).str.strip_chars().alias("term"),
            pl.col("date").dt.year().alias("year"), pl.col("date").dt.quarter().alias("quarter"),
        )
        .filter(pl.col("term").str.len_chars().is_between(3, 45))
        .group_by("year", "quarter", "term").agg(
            pl.len().alias("archived_days"), pl.col("best_rank").min(),
            pl.col("date").sort_by("best_rank", "date").first().alias("archive_date"),
        )
        .sort(["year", "quarter", "best_rank", "archived_days", "term"],
              descending=[False, False, False, True, False])
        .group_by("year", "quarter", maintain_order=True).head(6)
        .collect(engine="streaming")
    )
    return data.to_dicts()


def audit(run):
    decisions = read_json(run.work / "decisions.json")
    reviewed = {item["key"] for item in decisions["confirmed"]}
    frozen = read_json(run.work / "frozen_rules.json")
    rules = Rules(
        [item for item in frozen["rules"] if item["key"] in reviewed],
        run.cfg["discovery"]["evidence"]["context_chars"],
    )
    by_month = defaultdict(list)
    for probe in archive_probes(run):
        by_month[probe["archive_date"].strftime("%Y-%m")].append(probe)
    results = []
    for month, probes in sorted(by_month.items()):
        terms = sorted({probe["term"] for probe in probes})
        evidence = defaultdict(dict)
        overlap = defaultdict(set)
        interaction, _ = run.interaction_month(month)
        for raw in chain(run.video_batches(month), (interaction,)):
            rows = usable(raw).select("bvid", "date", "region", "channel", "text")
            found = (
                rows.with_columns(
                    normalize(pl.col("text")).str.extract_many(terms, overlapping=True).list.unique().alias("term"),
                ).filter(pl.col("term").list.len() > 0).explode("term")
            )
            for bvid, day, region, channel, text, term in found.iter_rows():
                if len(evidence[term]) < 8 and bvid not in evidence[term]:
                    hit, _ = rules.check(normalized(text), channel)
                    overlap[term].update(hit)
                    evidence[term][bvid] = {
                        "bvid": bvid, "date": day, "region": region, "channel": channel,
                        "text": text[:300], "matched_rule_keys": sorted(hit),
                    }
        for probe in probes:
            term = probe["term"]
            results.append({
                **probe, "examples": list(evidence[term].values()), "matched_rule_keys": sorted(overlap[term]),
            })
        print(f"Independent archive {month}: {len(probes)} ranked probes", flush=True)
    write_json(run.work / "archive_audit.json", {
        "archived_rows": run.store.scan(run.cfg["inputs"]["hot_search"]["table"]).select(pl.len()).collect().item(),
        "probes": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    audit(Run(args.preset))
