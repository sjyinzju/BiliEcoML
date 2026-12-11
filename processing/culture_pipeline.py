"""Run the four stages of cultural phenomenon discovery on the archive."""

import argparse
from collections import Counter
from itertools import groupby
import json
from os import environ
from pathlib import Path
from shutil import rmtree

from joblib import dump, load
import numpy as np
import polars as pl

from processing.culture_classifier import (
    RELATIVE_ACTIVITY, archive_temporal_features, candidates_table, choose_cutoff, classify,
    engagement_features, feature_matrix,
    source_spread_features, title_independence_features, usage_context_features, variant_spread_features,
)
from processing.culture_corpus import prepare
from processing.culture_graph import (
    cluster_uses, collect_uses, degree_pressure, density_partition, learn_embeddings, pronunciation, usage_rates,
)
from processing.culture_observations import observe, phrase_inventory, scan_cluster_examples
from processing.culture_supervision import (
    align, final_audit_ids, lexical_matches, load_partition, metrics, seal_split, window_subset,
)
from scripts.database import ParquetStore


PILOT = ("2020-04", "2020-11", "2021-06", "2021-11", "2022-08", "2023-05", "2023-11", "2024-07", "2025-01")
INVENTORY_FORMAT = "complete-background-clause-episodes"
OBSERVATION_FORMAT = "complete-background-clause-episodes-word-offsets"
RELATION_FORMAT = "shared-component-background-and-episode-peaks"


def archive_months(store):
    start = store.start.year * 12 + store.start.month - 1
    end = store.end.year * 12 + store.end.month - 1
    months = [f"{slot // 12}-{slot % 12 + 1:02}" for slot in range(start, end + 1)]
    missing = {}
    for table in ("videos", "interactions", "stats", "hot_search"):
        present = {p.stem for p in store._partition_paths(table)}
        unavailable = [month for month in months if month not in present]
        if unavailable:
            missing[table] = unavailable
    if missing:
        coverage = "，".join(f"{table} 缺 {len(unavailable)} 月（首个为 {unavailable[0]}）"
                             for table, unavailable in missing.items())
        raise ValueError(f"全期原始分区待补齐。{coverage}。")
    return months


def exposures(months, work):
    return {m: dict(pl.read_parquet(work / "observed" / f"{m}.exposure.parquet")
                    .group_by("channel").agg(pl.col("len").sum()).iter_rows()) for m in months}


def prepare_study(store, months, base, work):
    work.mkdir(parents=True, exist_ok=True)
    inventory = work / "inventory.parquet"
    stamp = work / "inventory_format"
    if not inventory.is_file() or not stamp.is_file() or stamp.read_text(encoding="utf-8") != INVENTORY_FORMAT:
        prepare(store, months, base)
        temporary = inventory.with_suffix(".tmp")
        phrase_inventory(store, months, base).write_parquet(temporary, compression="zstd")
        temporary.replace(inventory)
        stamp.write_text(INVENTORY_FORMAT, encoding="utf-8")
    return pl.read_parquet(inventory)


def expression_history(base, months):
    return pl.concat([
        pl.scan_parquet(base / "grams" / f"{month}.parquet").select(
            "term", "title", "interaction", pl.lit(month).alias("month"))
        for month in months
    ])


def study_windows(months, counts):
    windows, current, size = [], [], 0
    for month in months:
        if current and size + counts[month] > 900_000:
            windows.append(current)
            current, size = [], 0
        current.append(month)
        size += counts[month]
    return [*windows, current]


def feature_path(work):
    scratch = environ.get("BILIECO_FEATURE_TMP")
    return (Path(scratch) if scratch else work) / "features.npy"


def saved_format(work, stage):
    stamp = work / f"{stage}_format"
    return stamp.read_text(encoding="utf-8") if stamp.is_file() else None


def refresh_study(work):
    """Invalidate derived stages while reusing observations with the current format."""
    observations_changed = saved_format(work, "observation") != OBSERVATION_FORMAT
    if not observations_changed and saved_format(work, "relation") == RELATION_FORMAT:
        return False
    root = work.resolve()
    remove = ("observed", "communities", "replay") if observations_changed else ("communities", "replay")
    for name in remove:
        directory = work / name
        if directory.exists():
            if directory.resolve() != root / name:
                raise ValueError(f"Unexpected culture cache path: {directory}")
            rmtree(directory)
    for name in ("association.joblib", "membership.parquet", "community_map.parquet", "features.npy",
                 "relations.json", "predictions.parquet", "selected.parquet", "forest.joblib",
                 "validation.json", "validation_rows.json", "release_sample.json", "final_metrics.json"):
        (work / name).unlink(missing_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if observations_changed:
        (work / "observation_format").write_text(OBSERVATION_FORMAT, encoding="utf-8")
    (work / "relation_format").write_text(RELATION_FORMAT, encoding="utf-8")
    return True


def write_window(store, period, observations, phrases, observed_exposures, training, w2v, association, name):
    print(f"Graph window {period[0]} to {period[-1]}", flush=True)
    nodes, history, examples = collect_uses(period, observations, phrases)
    print(f"{nodes.height:,} contextual expressions and {examples.height:,} representative uses", flush=True)
    rate, total = usage_rates(nodes, history, period, observed_exposures)
    membership, vectors, boundaries, cohesion, association, graph = cluster_uses(
        nodes, examples, rate, training, lexical_matches(nodes, training), w2v, association)
    matrix = feature_matrix(nodes, history, membership, rate, total, vectors)
    mass = np.log1p(nodes["n"].to_numpy())
    context_boundaries = np.zeros((len(matrix), boundaries.shape[1]), dtype=np.float32)
    np.add.at(context_boundaries, membership, boundaries * mass[:, None])
    context_boundaries /= np.bincount(membership, weights=mass)[:, None]
    matrix = np.c_[matrix, cohesion, context_boundaries,
                   engagement_features(store, period, examples, membership, len(matrix))]
    local = nodes.select("node", "term", "year", "episode", "start", "end", "support", "n").with_columns(
        pl.Series("cluster", membership)).sort("node")
    local.write_parquet(name.with_suffix(".membership.parquet"), compression="zstd")
    quotes = (examples.lazy().join(local.select("node", "cluster", "term").lazy(), on="node").drop("node")
              .unique(["cluster", "term", "bvid", "text"])
              .with_columns(pl.len().over("cluster", "term", "channel").log1p().ceil().alias("reserve"),
                            pl.col("order").rank("ordinal").over("cluster", "term", "channel").alias("position"))
              .filter(pl.col("position") <= pl.col("reserve") * 2).drop("position", "reserve"))
    quotes.sink_parquet(name.with_suffix(".quotes.parquet"), compression="zstd")
    centres = np.zeros((len(matrix), vectors.shape[1]), dtype=np.float32)
    np.add.at(centres, membership, vectors * mass[:, None])
    centres /= np.maximum(1e-6, np.linalg.norm(centres, axis=1))[:, None]
    np.save(name.with_suffix(".features.npy"), matrix)
    np.save(name.with_suffix(".vectors.npy"), centres)
    graph.update(first_month=period[0], last_month=period[-1], expression_uses=nodes.height, communities=len(matrix))
    return association, graph


def relation_stage(store, months, base, work, training, *, observations=None):
    observations = observations or work
    phrases = prepare_study(store, months, base, work)
    if work.name == "pilot":
        windows = [months]
        association = None
    else:
        saved = work / "association.joblib"
        if not saved.is_file():
            saved = base / "pilot" / "association.joblib"
        association = load(saved) if saved.is_file() else None
        counts = dict(phrases.group_by("month").len().iter_rows())
        windows = study_windows(months, counts)
    blocks = work / "communities"
    blocks.mkdir(exist_ok=True)
    pending_periods = [period for period in windows if not (blocks / f"{period[0]}.json").is_file()]
    if pending_periods:
        (work / "membership.parquet").unlink(missing_ok=True)
        needed = {month for period in pending_periods for month in period}
        observe(store, months, observations, phrases,
                needed=needed if (work / "word2vec.kv").is_file() else None)
        w2v = learn_embeddings(months, work, observations)
    observed_exposures = exposures(months, observations)
    results = []
    graphs = []
    for period in windows:
        name = blocks / period[0]
        results.append(name)
        report = name.with_suffix(".json")
        if report.is_file():
            graphs.append(json.loads(report.read_text(encoding="utf-8")))
            continue
        association, graph = write_window(
            store, period, observations, phrases, observed_exposures, training, w2v, association, name)
        dump(association, work / "association.joblib", compress=3)
        report.with_suffix(".tmp").write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")
        report.with_suffix(".tmp").replace(report)
        graphs.append(graph)
    report = work / "relations.tmp"
    report.write_text(json.dumps(graphs, ensure_ascii=False), encoding="utf-8")
    report.replace(work / "relations.json")
    del phrases
    if pending_periods:
        del w2v
    combine_windows(results, work)


def variant_links(forms):
    """Propose links between independently measured pronunciations and recurring forms."""
    def pronunciation_key(term):
        reduced = "".join(char for char, run in groupby(term) if len(list(run)) == 1)
        return pronunciation(reduced if len(reduced) >= 4 else term)

    anchors = (forms.group_by("cluster").agg(
        pl.struct("term", "share", "start", "end").sort_by(["n", "term", "start"], descending=[True, False, False])
        .first().alias("anchor"))
        .unnest("anchor").with_columns(pl.col("term").str.len_chars().alias("letters"))
        .filter(pl.col("letters") >= 4).collect(engine="streaming").lazy())

    def link_rows(pairs, similarity):
        anchor = (pl.col("share") * pl.col("share_right")).sqrt()
        return (pairs.filter((pl.col("cluster") != pl.col("cluster_right")) & (pl.col("term") != pl.col("term_right")))
                .select(pl.min_horizontal("cluster", "cluster_right").alias("left"),
                        pl.max_horizontal("cluster", "cluster_right").alias("right"),
                        similarity.cast(pl.Float32).alias("lexical"), anchor.alias("anchor"),
                        (anchor * similarity / pl.col("documents").log1p()).alias("importance"),
                        ((pl.col("start") <= pl.col("end_right")) & (pl.col("start_right") <= pl.col("end"))).alias("overlap")))

    pronounced = anchors.with_columns(pl.col("term").map_elements(pronunciation_key, return_dtype=pl.String).alias("key"))
    trailing = anchors.filter(pl.col("letters") > 4).with_columns(
        pl.col("term").str.slice(0, pl.col("letters") - 1).alias("key"))
    variations = []
    for names, certainty in ((pronounced, pl.lit(1.0)), (trailing, (pl.col("letters") - 1) / pl.col("letters"))):
        keyed = names.with_columns(pl.len().over("key").alias("documents")).filter(pl.col("documents") > 1)
        same_key = keyed.join(names, on="key").filter(pl.col("cluster") < pl.col("cluster_right"))
        variations.append(link_rows(same_key, certainty))

    # A shortened form must itself be an observed anchor. This keeps a generic prefix
    # from connecting every longer expression that starts with it.
    stems = (anchors.with_columns(pl.int_ranges(((pl.col("letters") + 1) // 2).clip(4), pl.col("letters"))
                                  .alias("prefix_length"))
             .explode("prefix_length").drop_nulls("prefix_length")
             .with_columns(pl.col("term").str.slice(0, pl.col("prefix_length")).alias("key")))
    short = anchors.with_columns(pl.col("term").alias("key"), pl.len().over("term").alias("documents"))
    variations.append(link_rows(stems.join(short, on="key"),
                                2 * pl.col("letters_right") / (pl.col("letters") + pl.col("letters_right"))))
    return (pl.concat(variations).group_by("left", "right")
            .agg(pl.col("lexical", "anchor", "importance", "overlap").max()))


def cross_window_families(mapping, vectors, offset):
    family = np.arange(offset, dtype=np.int32)
    centres = np.concatenate(vectors)
    available = np.any(centres != 0, axis=1)
    if not available.any():
        return family
    centres -= centres.sum(axis=0) / available.sum()
    centres[~available] = 0
    centres /= np.maximum(1e-6, np.linalg.norm(centres, axis=1))[:, None]
    pairs = np.random.default_rng(781).choice(np.flatnonzero(available), size=(20_000, 2))
    null_affinity = np.einsum("ij,ij->i", centres[pairs[:, 0]], centres[pairs[:, 1]])
    median, background = np.quantile(null_affinity, [0.5, 0.95])
    context_scale = background - median
    noise = null_affinity[null_affinity > background] - background
    forms = (mapping.group_by("cluster", "term", "window").agg(pl.col("n").sum(), pl.col("start").min(), pl.col("end").max())
             .with_columns((pl.col("n") / pl.col("n").sum().over("cluster")).cast(pl.Float32).alias("share")))
    bridges = (forms.with_columns(pl.col("term").hash(seed=4217).alias("expression"))
               .select("expression", "cluster", "window", "share")
               .with_columns(pl.len().over("expression").alias("documents"))
               .filter(pl.col("documents") > 1)
               .with_columns((pl.col("expression") % 64).cast(pl.UInt8).alias("block"))
               .collect(engine="streaming"))
    edges, weights = [], []
    total_importance, comparisons = 0.0, 0
    for part in bridges.partition_by("block", include_key=False):
        pairs = (part.lazy().join(part.select("expression", "cluster", "window", "share").lazy(), on="expression")
                 .filter(pl.col("window") < pl.col("window_right"))
                 .with_columns((pl.col("share") * pl.col("share_right")).sqrt().alias("anchor"))
                 .select("cluster", "cluster_right", "anchor",
                         (pl.col("anchor") / pl.col("documents").log1p()).alias("importance")))
        for batch in pairs.collect_batches(chunk_size=140_000, engine="streaming"):
            left, right = batch["cluster"].to_numpy(), batch["cluster_right"].to_numpy()
            importance = batch["importance"].to_numpy()
            total_importance += importance.sum(dtype=np.float64)
            comparisons += len(importance)
            affinity = (np.einsum("ij,ij->i", centres[left], centres[right]) - background
                        + context_scale * batch["anchor"].to_numpy())
            kept = (affinity > 0) & available[left] & available[right]
            if kept.any():
                edges.append(np.column_stack([left[kept], right[kept]]))
                weights.append((affinity[kept] * importance[kept]).astype(np.float32))
    del bridges
    for batch in variant_links(forms).collect_batches(chunk_size=140_000, engine="streaming"):
        left, right = batch["left"].to_numpy(), batch["right"].to_numpy()
        importance = batch["importance"].to_numpy()
        support = (batch["anchor"].to_numpy() + batch["overlap"].to_numpy()) * batch["lexical"].to_numpy()
        affinity = np.einsum("ij,ij->i", centres[left], centres[right]) - background + context_scale * support
        kept = (affinity > 0) & available[left] & available[right]
        total_importance += importance.sum(dtype=np.float64)
        comparisons += len(importance)
        if kept.any():
            edges.append(np.column_stack([left[kept], right[kept]]))
            weights.append((affinity[kept] * importance[kept]).astype(np.float32))
    del centres
    if edges:
        left, right = np.concatenate(edges).T
        weights = np.concatenate(weights)
        del edges
        resolution = max(np.finfo(np.float32).eps, noise.sum() / max(1, len(noise))
                         * total_importance / comparisons)
        family = density_partition(offset, left, right, weights, resolution, degree_pressure(left, right, offset))
    return family


def combine_windows(windows, work):
    members, features, vectors = [], [], []
    membership_path = work / "membership.parquet"
    remap_path = work / "community_map.parquet"
    reuse_membership = membership_path.is_file() and (len(windows) == 1 or remap_path.is_file())
    offset = 0
    for number, name in enumerate(windows):
        feat = np.load(name.with_suffix(".features.npy"), mmap_mode="r")
        features.append(feat)
        if not reuse_membership:
            members.append(pl.scan_parquet(name.with_suffix(".membership.parquet")).with_columns(
                pl.col("cluster") + offset, pl.lit(number).alias("window")))
            if len(windows) > 1:
                vectors.append(np.load(name.with_suffix(".vectors.npy"), mmap_mode="r"))
        offset += len(feat)
    if reuse_membership:
        print("Reusing the completed full-period community mapping", flush=True)
        family = (pl.read_parquet(remap_path).sort("local")["cluster"].to_numpy() if len(windows) > 1
                  else np.arange(offset, dtype=np.int32))
    else:
        mapping = pl.concat(members).drop("node").with_row_index("node")
        family = np.arange(offset, dtype=np.int32)
        if len(windows) > 1:
            family = cross_window_families(mapping, vectors, offset)
            vectors.clear()
            remap = pl.DataFrame({"cluster": np.arange(offset, dtype=np.int32), "phenomenon": family}).lazy()
            mapping = mapping.join(remap, on="cluster").drop("cluster").rename({"phenomenon": "cluster"})
            remap.rename({"cluster": "local", "phenomenon": "cluster"}).sink_parquet(remap_path, compression="zstd")
        temporary = membership_path.with_suffix(".tmp")
        mapping.sink_parquet(temporary, compression="zstd")
        temporary.replace(membership_path)
    print(f"Aggregating feature blocks for {int(family.max()) + 1:,} phenomena", flush=True)
    size = int(family.max()) + 1
    target = feature_path(work)
    buffer = target.with_suffix(".tmp.npy")
    output = np.lib.format.open_memmap(buffer, mode="w+", dtype=np.float32, shape=(size, features[0].shape[1]))
    weight = np.zeros(size, dtype=np.float32)
    peak_activity = np.zeros((size, output[:, RELATIVE_ACTIVITY].shape[1]), dtype=np.float32)
    begin = 0
    for block in features:
        stop = begin + len(block)
        ids = family[begin:stop]
        strength = np.maximum(1, block[:, 0] + block[:, 1])
        np.add.at(output, ids, block * strength[:, None])
        np.add.at(weight, ids, strength)
        np.maximum.at(peak_activity, ids, block[:, RELATIVE_ACTIVITY])
        begin = stop
    output /= weight[:, None]
    output[:, RELATIVE_ACTIVITY] = peak_activity
    output.flush()
    del output
    buffer.replace(target)


def align_study(annotations, mapping, quotes, *, training=False, eligible=None):
    return align(annotations, lexical_matches(mapping, annotations), mapping["cluster"].to_numpy(), quotes,
                 mapping["term"], mapping["n"].to_numpy(), training=training, eligible=eligible)


def classification_stage(work, training, validation, *, store, inventory, background):
    mapping = pl.read_parquet(work / "membership.parquet").sort("node")
    quotes = scan_cluster_examples(work)
    train = align_study(training, mapping, quotes, training=True)
    validation_rows = align_study(validation, mapping, quotes)
    matrix = np.load(feature_path(work), mmap_mode="r")
    contextual = np.c_[usage_context_features(train, quotes, len(matrix)),
                       source_spread_features(quotes, len(matrix)), variant_spread_features(mapping, len(matrix)),
                       archive_temporal_features(store, inventory, mapping, len(matrix), background=background),
                       title_independence_features(quotes, len(matrix))]
    print(f"Forest training and scoring for {len(matrix):,} communities", flush=True)
    scores, kinds, forest, label_counts = classify(matrix, contextual, train)
    cutoff, result = choose_cutoff(validation_rows, scores)
    chosen = candidates_table(mapping, scores, kinds, cutoff)
    keyed = pl.DataFrame({"cluster": np.arange(len(scores), dtype=np.int32), "score": scores, "type": kinds})
    keyed.write_parquet(work / "predictions.parquet")
    chosen.write_parquet(work / "selected.parquet")
    dump(forest, work / "forest.joblib", compress=3)
    report = {"training": label_counts, "validation": result, "cutoff": cutoff,
              "predictions": len(scores), "selected": chosen["cluster"].n_unique()}
    (work / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / "validation_rows.json").write_text(json.dumps([
        {**row, "score": None if row["cluster"] is None else float(scores[row["cluster"]])}
        for row in validation_rows], ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def draw_audit_sample(work):
    selected = pl.read_parquet(work / "selected.parquet", columns=["cluster"])["cluster"].unique()
    ids = pl.Series("cluster", sorted(final_audit_ids(selected)), dtype=pl.Int32)
    lookup = ids.to_frame().lazy()
    scores = pl.scan_parquet(work / "predictions.parquet").join(lookup, on="cluster", how="semi")
    terms = (pl.scan_parquet(work / "membership.parquet").join(lookup, on="cluster", how="semi")
             .group_by("cluster", "term").agg(pl.col("n").sum(), pl.col("year").min())
             .sort("n", descending=True).group_by("cluster")
             .agg(pl.struct("term", "n", "year").head(10).alias("terms")))
    quotes = (scan_cluster_examples(work, clusters=ids)
              .select("cluster", "bvid", "date", "text", "term", "channel", "literal", "order")
              .sort(["literal", "order"], descending=[True, False]).unique(["cluster", "bvid"], maintain_order=True)
              .group_by("cluster", "channel").head(4).group_by("cluster")
              .agg(pl.struct("bvid", "date", "text", "term", "channel").alias("quotes")))
    rows = scores.join(terms, on="cluster").join(quotes, on="cluster", how="left").sort("score", descending=True)
    samples = rows.collect(engine="streaming").to_dicts()
    (work / "release_sample.json").write_text(
        json.dumps(samples, ensure_ascii=False, default=str, indent=2), encoding="utf-8")


def evaluate(work, known, independent):
    mapping = pl.read_parquet(work / "membership.parquet").sort("node")
    selected = pl.read_parquet(work / "selected.parquet")
    quotes = scan_cluster_examples(work)
    scores = pl.read_parquet(work / "predictions.parquet").sort("cluster")["score"].to_numpy()
    summary = json.loads((work / "validation.json").read_text(encoding="utf-8"))
    chosen = set(selected["cluster"])
    found = set()
    for name, labels in (("workbook", known), ("independent", independent)):
        proposed = align_study(labels, mapping, quotes)
        called = align_study(labels, mapping, quotes, eligible=chosen)
        summary[name] = metrics(proposed, scores, summary["cutoff"], accepted=called)
        if name == "workbook":
            families = {}
            for row in called:
                families.setdefault(row["cluster"], set()).add(row["family"])
            recovered = [row for row in called if row["cluster"] is not None
                         and row["label"] in ("热梗", "潮流") and len(families[row["cluster"]]) == 1]
            found.update(row["cluster"] for row in recovered)
            totals = Counter(row["year"] for row in labels if row["label"] in ("热梗", "潮流"))
            hits = Counter(row["year"] for row in recovered)
            summary["workbook_by_year"] = {year: {"positive": total, "recovered": hits[year]}
                                          for year, total in sorted(totals.items())}
    return summary, found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--preset", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--independent", type=Path)
    parser.add_argument("--hard-cases", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    check_results = args.publish or args.independent is not None or args.audit is not None
    if check_results and (args.preset != "full" or not args.independent or not args.audit):
        parser.error("全期结果评价须提供独立测试和冻结模型的随机抽查。")
    store = ParquetStore()
    base = store.data_root / ".state" / "culture-run"
    work = base / args.preset
    months = list(PILOT) if args.preset == "pilot" else archive_months(store)
    files = seal_split(args.workbook, base)
    if check_results:
        if args.publish and (saved_format(work, "observation") != OBSERVATION_FORMAT
                             or saved_format(work, "relation") != RELATION_FORMAT):
            parser.error("当前工作区需要重新运行自主发现并完成评价。")
        chosen = pl.read_parquet(work / "selected.parquet", columns=["cluster"])["cluster"].unique()
        audited = load_partition(args.audit)
        identifiers = {row["cluster"] for row in audited}
        if (not audited or len(identifiers) != len(audited) or identifiers != final_audit_ids(chosen)
                or any(type(row.get("positive")) is not bool for row in audited)):
            parser.error("抽查记录须逐一对应冻结模型的随机入选样本。")
        correct = sum(row["positive"] for row in audited)
        accuracy = correct / len(audited)
        records = [row for file in files for row in load_partition(file)]
        independent = load_partition(args.independent)
        summary, found = evaluate(work, records, independent)
        summary["audit"] = {"size": len(audited), "correct": correct, "accuracy": accuracy}
        (work / "final_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if not args.publish:
            return
        existing, unobserved = summary["workbook"]["recall"], summary["independent"]["recall"]
        if accuracy < 0.90 or existing is None or existing < 0.90 or unobserved is None or unobserved < 0.80:
            parser.error("冻结评估未达到发布目标。结果已写入 final_metrics.json。")
        from processing.culture_release import publish
        publish(store, months, work, summary, found)
        return
    train, validation = (window_subset(load_partition(f), months) for f in files[:2])
    refreshed = refresh_study(work)
    if refreshed or not ((work / "membership.parquet").is_file() and feature_path(work).is_file()):
        if args.preset == "full" and not (work / "association.joblib").is_file():
            pilot = base / "pilot"
            if refresh_study(pilot) or not (pilot / "association.joblib").is_file():
                calibration = list(PILOT)
                relation_stage(store, calibration, base, pilot, window_subset(train, calibration))
        relation_stage(store, months, base, work, train)
    supplements = load_partition(args.hard_cases) if args.hard_cases else []
    prepare(store, months, base)
    inventory = base / "full" / "inventory.parquet"
    classification_stage(work, [*train, *supplements], validation,
                         store=store, inventory=inventory if inventory.is_file() else work / "inventory.parquet",
                         background=expression_history(base, months))
    if args.preset == "full":
        draw_audit_sample(work)


if __name__ == "__main__":
    main()
