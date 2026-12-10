"""Discover Bilibili cultural phenomena and publish their observed propagation."""

import argparse
import json
from pathlib import Path

from joblib import dump
import numpy as np
import polars as pl

from processing.culture_classifier import candidates_table, choose_cutoff, classify, feature_matrix
from processing.culture_corpus import prepare, train_vectors
from processing.culture_graph import cluster_nodes
from processing.culture_observations import (
    collect_nodes, mark_contextual, measure_clusters, period_exposures, phrase_history, write_observations,
)
from processing.culture_supervision import align, lexical_matches, load_partition, metrics, seal_split, window_subset
from scripts.database import ParquetStore


PILOT_MONTHS = (
    "2020-04", "2020-11", "2021-06", "2021-11", "2022-04", "2022-08", "2023-05",
    "2023-11", "2024-03", "2024-08", "2025-02", "2025-07", "2026-03", "2026-07",
)


def discover(store, months, work, train, validation, *, scale, quota, resolution, text_features):
    prepare(store, months, work, scale=scale, quota=quota)
    w2v = train_vectors(months, work)
    vocabulary = write_observations(months, work)
    exposure = period_exposures(months, work)
    nodes, node_quotes, video, interactions = collect_nodes(months, work, vocabulary, exposure)
    training_links = lexical_matches(nodes, train)
    membership, report = cluster_nodes(nodes, node_quotes, w2v, video, interactions, train, training_links, resolution)
    mapping = mark_contextual(
        nodes.select("node", "term", "year", "salience", "n").with_columns(pl.Series("cluster", membership))
    ).sort("node")
    observations, examples = measure_clusters(months, work, mapping)
    node_words = nodes["term"].to_list()
    fitted = align(train, training_links, membership, examples, node_words, training=True)
    tuning = align(validation, lexical_matches(nodes, validation), membership, examples, node_words)
    history = phrase_history(months, work, node_words)
    measurements, contexts = feature_matrix(mapping, observations, examples, months, exposure, history)
    np.save(work / "features.npy", measurements)
    pl.DataFrame({"context": contexts}).write_parquet(work / "contexts.parquet")
    scores, kind, model, class_counts = classify(measurements, contexts, fitted, text_features=text_features)
    threshold, result = choose_cutoff(tuning, scores)
    selected = candidates_table(mapping, scores, kind, threshold)
    print(json.dumps({"trained": class_counts, "validation": result, "threshold": threshold,
                      "selected_clusters": selected["cluster"].n_unique()}, ensure_ascii=False), flush=True)
    report.update(validation=result, threshold=threshold, labels_trained=class_counts,
                  months=months, selected_clusters=selected["cluster"].n_unique())
    work.mkdir(parents=True, exist_ok=True)
    (work / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / "validation_rows.json").write_text(json.dumps([
        {key: row[key] for key in ("name", "year", "label", "cluster", "terms")} |
        {"score": None if row["cluster"] is None else float(scores[row["cluster"]]),
         "nearby": [] if row["cluster"] is None else
         mapping.filter(pl.col("cluster") == row["cluster"])["term"].unique().head(14).to_list()}
        for row in tuning
    ], ensure_ascii=False, indent=2), encoding="utf-8")
    mapping.write_parquet(work / "membership.parquet")
    selected.write_parquet(work / "selected.parquet")
    examples.write_parquet(work / "cluster_examples.parquet")
    pl.DataFrame({"cluster": np.arange(len(scores), dtype=np.int32), "score": scores, "type": kind}).write_parquet(
        work / "predictions.parquet")
    dump(model, work / "forest.joblib", compress=3)


def evaluate_final(work, split, months):
    mapping = pl.read_parquet(work / "membership.parquet").sort("node")
    predictions = pl.read_parquet(work / "predictions.parquet").sort("cluster")
    chosen = pl.read_parquet(work / "selected.parquet")
    examples = pl.read_parquet(work / "cluster_examples.parquet")
    summary = json.loads((work / "validation.json").read_text(encoding="utf-8"))
    scores = predictions["score"].to_numpy()
    membership = mapping["cluster"].to_numpy()
    lookups = []
    selected_matches = []
    selected_ids = set(chosen["cluster"])
    for file in split:
        labels = load_partition(file)
        lexical = lexical_matches(mapping, labels)
        quoted = mapping["term"].to_list()
        matched = align(labels, lexical, membership, examples, quoted)
        accepted = align(labels, lexical, membership, examples, quoted, eligible=selected_ids)
        outcome = metrics(matched, scores, summary["threshold"], accepted=accepted)
        summary[file.stem] = outcome
        lookups.extend(matched)
        selected_matches.extend(accepted)
    summary["annotation_total"] = metrics(lookups, scores, summary["threshold"], accepted=selected_matches)
    strong = lexical_matches(mapping, lookups)
    labels_found = {row["cluster"] for row in lookups if row["cluster"] is not None}
    labels_found.update(row["cluster"] for row in selected_matches if row["cluster"] is not None)
    labels_found.update(int(membership[node]) for matches in strong.values() for node, weight in matches.items()
                        if weight >= 0.98)
    novel = sorted(set(chosen["cluster"]).difference(labels_found))
    summary["outside_workbook"] = len(novel)
    summary["discovery_start"] = months[0]
    summary["discovery_end"] = months[-1]
    (work / "final_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary, novel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--preset", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--resolution", type=float, default=0.36)
    parser.add_argument("--text-features", type=int, default=44)
    parser.add_argument("--publish", action="store_true", help="使用冻结预测评价独立测试集并计算全量传播")
    args = parser.parse_args()
    if args.publish and args.preset != "full":
        parser.error("--publish 需要 --preset full")
    store = ParquetStore()
    first, last = store.start.strftime("%Y-%m"), store.end.strftime("%Y-%m")
    months = (list(PILOT_MONTHS) if args.preset == "pilot"
              else [p.stem for p in store._partition_paths("videos") if first <= p.stem <= last])
    task = store.data_root / ".state" / "culture-run"
    work = task / args.preset
    split = seal_split(args.workbook, task)
    if args.publish:
        from processing.culture_release import publish
        metrics_, novel = evaluate_final(work, split, months)
        publish(store, months, work, metrics_, novel)
    else:
        training = window_subset(load_partition(split[0]), months)
        validation = window_subset(load_partition(split[1]), months)
        discover(store, months, work, training, validation,
                 scale=0.55 if args.preset == "pilot" else 1.0,
                 quota=620 if args.preset == "pilot" else 520,
                 resolution=args.resolution, text_features=args.text_features)


if __name__ == "__main__":
    main()
