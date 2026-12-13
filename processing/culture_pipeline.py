"""Run the four stages of cultural phenomenon discovery on the archive."""

import argparse
from collections import Counter
import json
from os import environ
from pathlib import Path
from shutil import rmtree

from gensim.models import KeyedVectors
from joblib import dump, load
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from processing.culture_classifier import (
    RELATIVE_ACTIVITY, candidates_table, choose_cutoff, classify, contextual_features, engagement_features,
    adoption_signal, feature_matrix, learn_usage_context, project_uses, USAGE_MOMENTS, usage_context_features,
    opposing_uses, usage_senses,
)
from processing.culture_corpus import prepare
from processing.culture_graph import (
    cluster_uses, collect_uses, completed_forms, density_partition, learn_embeddings,
    pooled_communities, relation_observations, relation_samples, relative_degree, train_links, usage_rates,
)
from processing.culture_observations import observe, phrase_inventory, scan_cluster_examples
from processing.culture_supervision import (
    align, field_cases, final_audit_ids, load_partition, metrics, mixed_clusters, seal_split, window_subset,
)
from scripts.database import ParquetStore


PILOT = ("2020-04", "2020-11", "2021-06", "2021-11", "2022-08", "2023-05", "2023-11", "2024-07", "2025-01")
INVENTORY_FORMAT = "complete-background-clause-episodes"
OBSERVATION_FORMAT = "complete-background-clause-episodes-word-offsets"
RELATION_FORMAT = "pooled-usage-profiles"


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
    for name in ("association.joblib", "membership.parquet", "community_map.parquet", "context_mismatches.parquet",
                 "features.npy", "relations.json", "predictions.parquet", "selected.parquet", "forest.joblib",
                 "validation.json", "validation_rows.json", "release_sample.json", "final_metrics.json"):
        (work / name).unlink(missing_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if observations_changed:
        (work / "observation_format").write_text(OBSERVATION_FORMAT, encoding="utf-8")
    (work / "relation_format").write_text(RELATION_FORMAT, encoding="utf-8")
    return True


def relation_labels():
    file = Path(__file__).resolve().parents[1] / "analysis" / "culture_relations.jsonl"
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def relation_training(work, windows, inventory, exposures, training, w2v):
    """Learn links on actual window candidates, after recovering complete spans."""
    reviewed = relation_labels()
    terms = {t for row in training for t in row["aliases"]}
    terms.update(row[k] for row in reviewed for k in ("left", "right"))
    observations = relation_observations(work, windows, inventory, sorted(terms))
    months = [month for period in windows for month in period]
    # A judgement of a whole group does not supervise every edge in it.
    labelled = [r for r in training if r.get("source") != "feedback"]
    nodes, _, examples = observations
    readings = (examples.filter("literal").select("node", "date", "norm")
                .join(nodes.select("node", "term"), on="node").drop("node"))
    projector = learn_usage_context(training, readings)
    usage = project_uses(examples.lazy().join(nodes.select("node", "term").lazy(), on="node"),
                         nodes.sort("node")["term"], projector)
    learned = train_links(*relation_samples(*observations, months, exposures, labelled, w2v, reviewed,
                                            adoption_signal(usage)))
    return learned, readings, projector


def write_window(store, period, observations, phrases, observed_exposures, w2v, association, name, projector):
    print(f"Graph window {period[0]} to {period[-1]}", flush=True)
    nodes, history, examples = collect_uses(period, observations, phrases)
    print(f"{nodes.height:,} contextual expressions and {examples.height:,} representative uses", flush=True)
    rate, total = usage_rates(nodes, history, period, observed_exposures)
    # Preserve the actual scanned nodes for local edge scoring. A clipped
    # reading should not become a separate name, search term or temporal bridge.
    resolved = completed_forms(nodes, examples)
    changed = resolved != nodes["term"]
    forms = nodes.with_columns(resolved)
    quotes = examples
    if changed.any():
        quotes = (examples.join(forms.filter(changed).select("node", "term"), on="node", how="left")
                  .filter(pl.col("term").is_null()
                          | pl.col("norm").str.replace_all(" ", "").str.contains(pl.col("term"), literal=True))
                  .drop("term"))
    readings = quotes.lazy().join(forms.select("node", "term").lazy(), on="node")
    usage = project_uses(readings, resolved, projector)
    membership, vectors, boundaries, cohesion, comparisons, graph = cluster_uses(
        nodes, examples, rate, w2v, association, adoption_signal(usage))
    nodes, examples = forms, quotes
    graph["restored"] = int(changed.sum())
    left, right, margin = comparisons
    identity = resolved.hash(seed=4217)
    links = pl.DataFrame({"expression": identity.gather(left), "other": identity.gather(right), "margin": margin})
    links.write_parquet(name.with_suffix(".links.parquet"), compression="zstd")
    del comparisons, left, right, margin, links
    matrix = feature_matrix(nodes, history, membership, rate, total, vectors)
    mass = np.log1p(nodes["n"].to_numpy())
    context_boundaries = np.zeros((len(matrix), boundaries.shape[1]), dtype=np.float32)
    np.add.at(context_boundaries, membership, boundaries * mass[:, None])
    context_boundaries /= np.bincount(membership, weights=mass)[:, None]
    matrix = np.c_[matrix, cohesion, context_boundaries,
                   engagement_features(store, period, examples, membership, len(matrix))]
    local = nodes.select("node", "term", "year", "episode", "start", "end", "support", "n").with_columns(
        pl.Series("cluster", membership)).sort("node")
    readings = examples.lazy().join(local.select("node", "cluster", "term").lazy(), on="node")
    local.hstack(usage).write_parquet(name.with_suffix(".membership.parquet"), compression="zstd")
    quotes = (readings.drop("node")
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
    return graph


def relation_stage(store, months, base, work, training, *, observations=None):
    observations = observations or work
    phrases = prepare_study(store, months, base, work)
    counts = dict(phrases.group_by("month").len().iter_rows())
    windows = [months] if work.name == "pilot" else study_windows(months, counts)
    saved = work / "association.joblib"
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
    if pending_periods:
        if not saved.exists():
            association, reference, projector = relation_training(
                observations, windows, phrases, observed_exposures, training, w2v)
            dump((association, reference), saved, compress=3)
        else:
            association, reference = load(saved)
            projector = learn_usage_context(training, reference)
        del reference
    results = []
    graphs = []
    for period in windows:
        name = blocks / period[0]
        results.append(name)
        report = name.with_suffix(".json")
        if report.is_file():
            graphs.append(json.loads(report.read_text(encoding="utf-8")))
            continue
        graph = write_window(
            store, period, observations, phrases, observed_exposures, w2v, association, name, projector)
        report.with_suffix(".tmp").write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")
        report.with_suffix(".tmp").replace(report)
        graphs.append(graph)
    report = work / "relations.tmp"
    report.write_text(json.dumps(graphs, ensure_ascii=False), encoding="utf-8")
    report.replace(work / "relations.json")
    del phrases
    if pending_periods:
        del w2v, projector
    combine_windows(results, work)


def variant_links(uses, comparisons):
    """Pool the learned support for two uses over the windows in which they were compared."""
    forms = uses.with_columns(pl.struct("expression", "sense").hash().alias("key"))
    leading = (forms.filter(pl.col("share") == pl.col("share").max().over("cluster"))
               .select("key", "cluster", "share", "specificity"))
    lookup = (forms.select("window", "expression", "key").unique()
              .join(leading.select("key"), on="key", how="semi"))
    # Negative comparisons of the same senses offset isolated positive matches.
    pairs = (comparisons.join(lookup, on=["window", "expression"])
             .join(lookup.rename({"expression": "other", "key": "partner"}), on=["window", "other"])
             .filter(pl.col("key") != pl.col("partner"))
             .group_by(pl.min_horizontal("key", "partner").alias("first"),
                       pl.max_horizontal("key", "partner").alias("second"))
             .agg(pl.col("margin").mean().alias("support"))
             .filter(pl.col("support") > 0)
             .join(leading, left_on="first", right_on="key")
             .join(leading, left_on="second", right_on="key")
             .filter(pl.col("cluster") != pl.col("cluster_right")))
    mass = pl.col("share") * pl.col("share_right")
    return pairs.select(pl.col("cluster").alias("left"), pl.col("cluster_right").alias("right"),
                        (1 - pl.col("support")).alias("uncertainty"),
                        (mass * pl.col("support") * pl.min_horizontal("specificity", "specificity_right")).alias("anchor"),
                        (mass * pl.col("support")).sqrt().alias("importance"))


def group_components(size, left, right, weights, resolution, exact):
    """Leiden CPM separates over disconnected components. Keep complete components together."""
    # An extension such as a date may compete with thousands of spellings.
    # Only propose an approximate bridge if its gain beats this competition.
    # An observed identical spelling still contributes its entire weight.
    competition = relative_degree(left, right, size)
    pressure = competition ** 0.25
    keep = np.ones(len(weights), dtype=bool)
    for start in range(exact, len(weights), 4_000_000):
        part = slice(start, start + 4_000_000)
        keep[part] = weights[part] > resolution * competition[left[part]] * competition[right[part]]
    left, right, weights = left[keep], right[keep], weights[keep]
    del keep, competition
    network = csr_matrix((np.ones(len(left), dtype=bool), (left, right)), shape=(size, size))
    _, roots = connected_components(network, directed=False)
    del network
    batches = 1 + len(left) // 3_000_000
    roots %= batches
    owner = roots[left]
    local = np.empty(size, dtype=np.int32)
    family = np.empty(size, dtype=np.int32)
    offset = 0
    for block in range(batches):
        nodes = np.flatnonzero(roots == block)
        if not len(nodes):
            continue
        local[nodes] = np.arange(len(nodes), dtype=np.int32)
        edges = owner == block
        labels = density_partition(len(nodes), local[left[edges]], local[right[edges]], weights[edges],
                                   resolution, pressure[nodes])
        family[nodes] = labels + offset
        offset += labels.max() + 1
    return family


def cross_window_families(mapping, vectors, offset, comparisons_by_window):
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
    forms = (mapping.group_by("cluster", "term", "window").agg(pl.sum("n", "title_sum", "title_square", "titles"))
             .with_columns((pl.col("n") / pl.col("n").sum().over("cluster")).cast(pl.Float32).alias("share")))
    bridges = (forms.with_columns(pl.col("term").hash(seed=4217).alias("expression"))
               .select("expression", "cluster", "window", "share", "title_sum", "title_square", "titles",
                       pl.col("term").str.len_chars().cast(pl.Float32).log(2).alias("specificity"))
               .with_columns(pl.len().over("expression").alias("documents"))
               .filter(pl.col("documents") > 1)
               .with_columns((pl.col("expression") % 64).cast(pl.UInt8).alias("block"))
               .collect(engine="streaming"))
    edges, weights = [], []
    total_importance, comparisons = 0.0, 0

    def bridge(batch, left, right, bonus, uncertainty=1.0):
        nonlocal total_importance, comparisons
        importance = batch["importance"].to_numpy()
        total_importance += importance.sum(dtype=np.float64)
        comparisons += len(importance)
        affinity = np.einsum("ij,ij->i", centres[left], centres[right])
        # A quote consisting only of the phrase has an empty masked context.
        # Its context is neutral, so only a distinctive intact match can carry it.
        affinity[~(available[left] & available[right])] = median
        # The edge model already used context. Strong agreement across its
        # observed comparisons reduces reliance on any one pair of windows.
        affinity = (affinity - background) * uncertainty + context_scale * bonus
        kept = affinity > 0
        if kept.any():
            edges.append(np.column_stack([left[kept], right[kept]]))
            weights.append((affinity[kept] * importance[kept]).astype(np.float32))

    # A repeated, intact phrase may travel to very different contexts. Use
    # the overlap of its two volume shares to preserve this link across time.
    senses = []
    for part in bridges.partition_by("block", include_key=False):
        senses.append(usage_senses(part))
        uses = senses[-1].lazy()
        pairs = (uses.join(uses.drop("specificity"), on=["expression", "sense"])
                 .filter(pl.col("cluster") < pl.col("cluster_right"))
                 .with_columns((pl.col("share") * pl.col("share_right")).alias("anchor"))
                 .select("cluster", "cluster_right",
                         (pl.col("anchor") * pl.col("specificity")).alias("anchor"),
                         pl.col("anchor").sqrt().alias("importance")))
        for batch in pairs.collect_batches(chunk_size=140_000, engine="streaming"):
            left, right = batch["cluster"].to_numpy(), batch["cluster_right"].to_numpy()
            bridge(batch, left, right, batch["anchor"].to_numpy())
    del bridges
    exact = sum(map(len, weights))
    if not comparisons:
        return family
    # Estimate background density on intact repetitions. Scoring more tenuous
    # neighbours must not lower the cost of merging unrelated communities.
    resolution = max(np.finfo(np.float32).eps, noise.sum() / max(1, len(noise))
                     * total_importance / comparisons)
    variants = variant_links(pl.concat(senses).lazy(), comparisons_by_window)
    for batch in variants.collect_batches(chunk_size=140_000, engine="streaming"):
        left, right = batch["left"].to_numpy(), batch["right"].to_numpy()
        bridge(batch, left, right, batch["anchor"].to_numpy(), batch["uncertainty"].to_numpy())
    del centres, senses
    if edges:
        left, right = np.concatenate(edges).T
        weights = np.concatenate(weights)
        del edges
        family = group_components(offset, left, right, weights, resolution, exact)
    return family


def pool_anchors(work):
    # Complete the coarsening on the same weighted graph. The local split
    # may have left a leading form under a different core in other windows.
    mapping = pl.scan_parquet(work / "membership.parquet")
    forms = (mapping.group_by("cluster", "term")
             .agg(pl.sum("n", "sum_context", "square_context"))
             .with_columns(pl.col("term").sort_by(["n", "term"], descending=[True, False])
                           .first().over("cluster").alias("head"))
             .collect(engine="streaming"))
    principal = pl.col("term") == pl.col("head")
    leads = forms.filter(principal).drop("head").sort("cluster")
    levels = adoption_signal(leads)
    # Connect competing principal forms via the same local co-assignment.
    # An identical spelling alone supplies no cross-sense evidence.
    variants = forms.lazy().filter(~principal).select("cluster", "term", "head")
    pairs = pl.concat([
        variants.join(leads.lazy().select("cluster", "term"), on="term").select("cluster", "cluster_right"),
        variants.join(variants, on=["term", "head"]).filter(pl.col("cluster") < pl.col("cluster_right"))
                .select("cluster", "cluster_right"),
    ])
    links = (pairs.select(pl.min_horizontal("cluster", "cluster_right").alias("i"),
                          pl.max_horizontal("cluster", "cluster_right").alias("j"))
             .unique().sort("i", "j").collect(engine="streaming"))
    a, b = (links[k].to_numpy() for k in ("i", "j"))
    apart = opposing_uses(levels[a], levels[b])
    del forms, links, variants, pairs
    left, right = a[~apart], b[~apart]
    if not len(left):
        return np.arange(len(leads), dtype=np.int32)
    involved, packed = np.unique(np.r_[left, right], return_inverse=True)
    a, b = np.split(packed.astype(np.int32), 2)
    nodes = leads[involved].with_row_index("node")
    lookup = nodes.lazy().select("node", "cluster", "term")
    observations = (scan_cluster_examples(work, clusters=nodes["cluster"]).filter("literal")
                    .join(lookup, on=["cluster", "term"])
                    .select("node", "norm", pl.col("bvid").hash().alias("use"))
                    .unique().collect(engine="streaming"))
    frequency = (mapping.select("cluster", "term", "window", "n").join(lookup, on=["cluster", "term"])
                 .group_by("node", "window").agg(pl.sum("n")).collect(engine="streaming"))
    learned = load(work / "association.joblib")[0]
    vectors = KeyedVectors.load(str(work / "word2vec.kv"), mmap="r")
    group = pooled_communities(nodes, observations, frequency, a, b, vectors, learned,
                               adoption_signal(nodes), relation_labels())
    ids = np.arange(len(leads), dtype=np.int32)
    _, reps = np.unique(group, return_index=True)
    ids[involved] = involved[reps[group]]
    return np.unique(ids, return_inverse=True)[1].astype(np.int32)



def pool_blocks(features, family):
    size = int(family.max()) + 1
    # Accumulate random group updates in RAM and write the shared filesystem once.
    output = np.zeros((size, features[0].shape[1]), dtype=np.float32)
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
    return output


def remap_families(work, blocks, family):
    # Update the quotation lookup and the expression map with the same cluster IDs.
    # Both files are streamed, preserving the original observation order.
    if family.max() + 1 == len(family):
        return blocks
    for name in ("community_map", "membership"):
        path = work / f"{name}.parquet"
        temporary = path.with_suffix(".tmp")
        remapped = pl.scan_parquet(path).with_columns(
            pl.col("cluster").map_batches(lambda ids: pl.Series(family[ids.to_numpy()]),
                                          return_dtype=pl.Int32, is_elementwise=True))
        remapped.sink_parquet(temporary, compression="zstd")
        temporary.replace(path)
    print(f"Pooled {len(family):,} groups into {family.max() + 1:,} phenomena", flush=True)
    return pool_blocks([blocks], family)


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
            comparisons = pl.concat([pl.scan_parquet(name.with_suffix(".links.parquet")).with_columns(
                pl.lit(i).alias("window")) for i, name in enumerate(windows)])
            family = cross_window_families(mapping, vectors, offset, comparisons)
            vectors.clear()
            remap = pl.DataFrame({"cluster": np.arange(offset, dtype=np.int32), "phenomenon": family}).lazy()
            mapping = mapping.join(remap, on="cluster").drop("cluster").rename({"phenomenon": "cluster"})
            remap.rename({"cluster": "local", "phenomenon": "cluster"}).sink_parquet(remap_path, compression="zstd")
        temporary = membership_path.with_suffix(".tmp")
        mapping.sink_parquet(temporary, compression="zstd")
        temporary.replace(membership_path)
    print(f"Aggregating feature blocks for {int(family.max()) + 1:,} phenomena", flush=True)
    output = pool_blocks(features, family)
    if len(windows) > 1 and not reuse_membership:
        output = remap_families(work, output, pool_anchors(work))
    target = feature_path(work)
    buffer = target.with_suffix(".tmp.npy")
    np.save(buffer, output)
    buffer.replace(target)


def phenomenon_uses(work):
    """Share the same dated forms between alignment, scoring and evaluation.

    A variant may legitimately belong to another sense in a later window.
    Its global frequency there says nothing about this local association.
    """
    keys = ["cluster", "term"]
    background = pl.scan_parquet(work / "context_mismatches.parquet")
    members = (pl.scan_parquet(work / "membership.parquet").drop(*USAGE_MOMENTS)
               .join(background, on=keys, how="anti")
               .sort("node").drop("node").with_row_index("node").collect(engine="streaming"))
    return members, scan_cluster_examples(work).join(background, on=keys, how="anti")


def classification_stage(work, training, validation, *, store, inventory, background, calibration=None):
    matrix = np.load(feature_path(work), mmap_mode="r")
    context, mismatches = usage_context_features(work, len(matrix))
    mismatches.write_parquet(work / "context_mismatches.parquet")
    mapping, quotes = phenomenon_uses(work)
    aligned = align(training + validation, mapping, quotes)
    validation_rows = aligned[len(training):]
    # The full refit uses the workbook as supervision. Its development scores
    # use out-of-bag votes. The independent archive is opened only in evaluate.
    train = aligned if work.name == "full" else aligned[:len(training)]
    contextual = contextual_features(work, mapping, context, store=store, inventory=inventory, background=background)
    print(f"Forest training and scoring for {len(matrix):,} communities", flush=True)
    population = np.bincount(mapping["cluster"].to_numpy(), weights=mapping["n"].to_numpy(), minlength=len(matrix))
    scores, kinds, forest, label_counts = classify(matrix, contextual, train, population)
    cutoff, result, judged = choose_cutoff(validation_rows, scores, train, forest[0], calibration)
    chosen = candidates_table(mapping, scores, kinds, cutoff)
    keyed = pl.DataFrame({"cluster": np.arange(len(scores), dtype=np.int32), "score": scores, "type": kinds})
    keyed.write_parquet(work / "predictions.parquet")
    chosen.write_parquet(work / "selected.parquet")
    dump(forest, work / "forest.joblib", compress=3)
    report = {"training": label_counts, "validation": result, "cutoff": cutoff,
              "validation_mode": "out_of_bag" if work.name == "full" else "held_out",
              "predictions": len(scores), "selected": chosen["cluster"].n_unique()}
    (work / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / "validation_rows.json").write_text(json.dumps([
        {**row, "score": judged.get(row["cluster"])}
        for row in validation_rows], ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def draw_audit_sample(work):
    selected = pl.read_parquet(work / "selected.parquet", columns=["cluster"])["cluster"].unique()
    ids = pl.Series("cluster", sorted(final_audit_ids(selected)), dtype=pl.Int32)
    lookup = ids.to_frame().lazy()
    scores = pl.scan_parquet(work / "predictions.parquet").join(lookup, on="cluster", how="semi")
    members = pl.scan_parquet(work / "selected.parquet").join(lookup, on="cluster", how="semi")
    terms = (members
             .group_by("cluster", "term").agg(pl.col("n").sum(), pl.col("year").min())
             .sort("n", descending=True).group_by("cluster")
             .agg(pl.struct("term", "n", "year").head(10).alias("terms")))
    quotes = (scan_cluster_examples(work, clusters=ids)
              .join(members.select("cluster", "term"), on=["cluster", "term"], how="semi")
              .select("cluster", "bvid", "date", "text", "term", "channel", "literal", "order")
              .sort(["literal", "order"], descending=[True, False]).unique(["cluster", "bvid"], maintain_order=True)
              .group_by("cluster", "channel").head(4).group_by("cluster")
              .agg(pl.struct("bvid", "date", "text", "term", "channel").alias("quotes")))
    rows = scores.join(terms, on="cluster").join(quotes, on="cluster", how="left").sort("score", descending=True)
    samples = rows.collect(engine="streaming").to_dicts()
    (work / "release_sample.json").write_text(
        json.dumps(samples, ensure_ascii=False, default=str, indent=2), encoding="utf-8")


def evaluate(work, known, independent, mismatches):
    mapping, quotes = phenomenon_uses(work)
    selected = pl.read_parquet(work / "selected.parquet")
    scores = pl.read_parquet(work / "predictions.parquet").sort("cluster")["score"].to_numpy()
    summary = json.loads((work / "validation.json").read_text(encoding="utf-8"))
    chosen = set(selected["cluster"])
    for name, labels in (("workbook", known), ("independent", independent)):
        called = align(labels, mapping, quotes)
        # A verified mismatch changes only the correspondence with the
        # workbook. Preserve the predictions and the independent evaluation.
        if name == "workbook":
            summary["automatic_alignment"] = metrics(called, scores, summary["cutoff"])
            rejected = {item["cluster"] for item in mismatches}
            called = [dict(row, cluster=None) if row["cluster"] in rejected else row for row in called]
        summary[name] = metrics(called, scores, summary["cutoff"])
        if name == "workbook":
            mixed = mixed_clusters(called)
            recovered = [row for row in called if row["cluster"] in chosen
                         and row["label"] in ("热梗", "潮流") and row["cluster"] not in mixed]
            totals = Counter(row["year"] for row in labels if row["label"] in ("热梗", "潮流"))
            hits = Counter(row["year"] for row in recovered)
            summary["workbook_by_year"] = {year: {"positive": total, "recovered": hits[year]}
                                          for year, total in sorted(totals.items())}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--preset", choices=("pilot", "full"), default="pilot")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--publish", action="store_true")
    output.add_argument("--experiment", type=Path, help="在 BilibiliData/outputs 下的结果目录复算传播数据")
    parser.add_argument("--independent", type=Path)
    parser.add_argument("--hard-cases", type=Path)
    parser.add_argument("--calibration", type=Path, help="入选概率分层随机抽查的判定记录")
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    measure = args.publish or args.experiment is not None
    check_results = measure or args.independent is not None or args.audit is not None
    if check_results and (args.preset != "full" or not args.independent or not args.audit):
        parser.error("全期结果评价须提供独立测试和冻结模型的随机抽查。")
    store = ParquetStore()
    base = store.data_root / ".state" / "culture-run"
    work = base / args.preset
    months = list(PILOT) if args.preset == "pilot" else archive_months(store)
    files = seal_split(args.workbook, base)
    if check_results:
        if measure and (saved_format(work, "observation") != OBSERVATION_FORMAT
                        or saved_format(work, "relation") != RELATION_FORMAT):
            parser.error("当前工作区需要重新运行自主发现并完成评价。")
        chosen = pl.read_parquet(work / "selected.parquet", columns=["cluster"])["cluster"].unique()
        review = load_partition(args.audit)
        audited = review["sample"]
        identifiers = {row["cluster"] for row in audited}
        if (not audited or len(identifiers) != len(audited) or identifiers != final_audit_ids(chosen)
                or any(type(row.get("positive")) is not bool for row in audited)):
            parser.error("抽查记录须逐一对应冻结模型的随机入选样本。")
        records = [row for file in files for row in load_partition(file)]
        independent = load_partition(args.independent)
        mismatches = review.get("mismatches", ())
        summary = evaluate(work, records, independent, mismatches)
        for name, sample in (("audit", audited), ("unseen_sample", review.get("unseen_sample"))):
            if sample:
                correct = sum(row["positive"] for row in sample)
                summary[name] = {"size": len(sample), "correct": correct, "accuracy": correct / len(sample)}
        (work / "final_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if not measure:
            return
        existing, unobserved = summary["workbook"]["recall"], summary["independent"]["recall"]
        if args.publish and (summary["audit"]["accuracy"] < 0.90 or (existing or 0) < 0.90 or (unobserved or 0) < 0.80):
            parser.error("冻结评估未达到发布目标。结果已写入 final_metrics.json。")
        destination = None
        if args.experiment is not None:
            destination = (args.experiment / "传播数据").resolve()
            if not destination.is_relative_to((store.data_root / "outputs").resolve()):
                parser.error("实验结果目录须位于 BilibiliData/outputs 下。")
        from processing.culture_release import publish
        rejected = {r["cluster"] for r in mismatches}
        rejected.update(r["cluster"] for r in audited + review.get("unseen_sample", []) if not r["positive"])
        publish(store, months, work, summary, records, independent, rejected, destination)
        return
    train, validation = (window_subset(load_partition(f), months) for f in files[:2])
    train.extend(window_subset(field_cases(), months))
    if args.hard_cases:
        train.extend(load_partition(args.hard_cases))
    if args.preset == "full":
        train.extend(load_partition(files[2]))
    if refresh_study(work) or not (work / "membership.parquet").is_file() or not feature_path(work).is_file():
        # Judgements of complete output groups train the classifier only.
        relation_stage(store, months, base, work, [r for r in train if r.get("source") != "cluster"])
    prepare(store, months, base)
    inventory = base / "full" / "inventory.parquet"
    classification_stage(work, train, validation,
                         store=store, inventory=inventory if inventory.is_file() else work / "inventory.parquet",
                         background=expression_history(base, months),
                         calibration=load_partition(args.calibration) if args.calibration else None)
    if args.preset == "full":
        draw_audit_sample(work)


if __name__ == "__main__":
    main()
