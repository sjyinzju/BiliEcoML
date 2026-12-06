"""Quarterly sparse graphs over independent, discovery-side context occurrences."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import math
import re
import time

import igraph as ig
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from processing.trend_corpus import Run, read_json, samples, write_json, write_parquet
from processing.trend_lexical import exact_words, make_automaton
from processing.trend_semantic import configure_text_cache, normalized, unit, word_tokens

REFERENCES = re.compile(r"(?i)\b(bv1[a-z0-9]{9})\b")
CREATION = re.compile(r"原版|原曲|原梗|出处|素材|二创|模仿|翻拍|复刻|配音|卡点|改编|同款|联动|翻唱|鬼畜|手书|mmd", re.I)


def reference_set(text):
    return {match.lower() for match in REFERENCES.findall(text)}


def cues(text):
    return set(CREATION.findall(normalized(text)))


def quarter(month):
    return f"{month[:4]}Q{(int(month[5:7]) - 1) // 3 + 1}"


def community_vector(vector_store, text):
    tokens = word_tokens(text)
    words = [vector_store[word] for word in tokens if word in vector_store]
    return unit(np.asarray(words).mean(axis=0)) if words else np.zeros(vector_store.vector_size, dtype=np.float32)


def neighbors(x, k):
    n = len(x)
    if n < 2:
        return np.empty((n, 0), int)
    return NearestNeighbors(n_neighbors=min(k, n-1), metric="cosine", algorithm="brute").fit(x).kneighbors(
        return_distance=False
    )


def context_stats(documents, terms, vocab, months):
    """Balanced document rates and co-occurrence backgrounds from local strata."""
    groups = defaultdict(list)
    for i, doc in enumerate(documents):
        groups[doc["month"], doc["region"], doc["channel"]].append(i)
    cell_rows, cell_columns, cell_values = [], [], []
    observed = Counter()
    activity = np.zeros((len(vocab), len(months)), dtype=np.float32)
    month_weights = Counter(key[0] for key in groups)
    month_index = {month: i for i, month in enumerate(months)}
    for column, (key, indices) in enumerate(groups.items()):
        local = Counter()
        for i in indices:
            terms_i = terms[i]
            local.update(terms_i)
            observed.update(combinations(sorted(terms_i), 2))
        for term, value in local.items():
            row = vocab[term]
            cell_rows.append(row)
            cell_columns.append(column)
            cell_values.append(value / math.sqrt(len(indices)))
            activity[row, month_index[key[0]]] += value / len(indices) / month_weights[key[0]]
    background = csr_matrix((cell_values, (cell_rows, cell_columns)), shape=(len(vocab), len(groups)))
    return observed, background, activity


def period_graph(run, phase, docs, emb, projected, word_vec, contexts, vocab, global_co):
    from scipy.stats import poisson
    from statsmodels.stats.multitest import multipletests

    spec = run.cfg["discovery"]["graph"]
    if len(docs) < 2:
        return [], []
    months = sorted({doc["month"] for doc in docs})
    activity_counts, background, activity = context_stats(docs, contexts, vocab, months)
    local_co = {}
    adjusted = []
    pairs = [pair for pair, value in activity_counts.items() if value >= 2]
    for batch in range(0, len(pairs), 30_000):
        choices = pairs[batch:batch+30_000]
        a, b = np.asarray([(vocab[a], vocab[b]) for a, b in choices]).T
        expectation = np.asarray(background[a].multiply(background[b]).sum(axis=1)).ravel()
        adjusted.extend((key, activity_counts[key], float(mean)) for key, mean in zip(choices, expectation))
    if adjusted:
        keep = multipletests([poisson.sf(count-1, mean) for _, count, mean in adjusted], alpha=.05, method="fdr_bh")[0]
        local_co = {
            key: (count, mean) for (key, count, mean), significant in zip(adjusted, keep)
            if significant and count > mean
        }

    focus = (neighbors(projected, spec["context_neighbors"]), neighbors(word_vec, spec["word_neighbors"]))
    proposals = defaultdict(set)
    for method, indices in zip(("bge", "skipgram"), focus):
        for i, linked in enumerate(indices):
            for j in linked:
                proposals[tuple(sorted((i, int(j))))].add(method)
    doc_refs = [reference_set(doc["text"]) for doc in docs]
    doc_cues = [cues(doc["text"]) for doc in docs]
    indexes = defaultdict(list)
    for i, doc in enumerate(docs):
        indexes[doc["bvid"].lower()].append(i)
    for i, refs in enumerate(doc_refs):
        for ref in refs:
            for j in indexes.get(ref, [])[:spec["context_neighbors"]]:
                proposals[tuple(sorted((i, j)))].add("reference")

    edges = []
    pair_strength = {}
    for (i, j), methods in proposals.items():
        left, right = docs[i], docs[j]
        if left["bvid"] == right["bvid"] or normalized(left["text"]) == normalized(right["text"]):
            continue
        nouns, other = contexts[i], contexts[j]
        shared = nouns & other
        shared_cues = doc_cues[i] & doc_cues[j]
        exact_ref = bool(doc_refs[i] & doc_refs[j] or "reference" in methods)
        options = []
        for a in nouns:
            for b in other:
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                local, external = local_co.get(key), global_co.get(key)
                if local or external:
                    c, n = local or external
                    strength = math.log1p(max(0., c - n) / (1 + n))
                    options.append((strength, a, b, c, n, bool(local)))
        score, a, b, joint, expected, in_period = max(options, default=(0., None, None, 0, 0., False))
        if not (shared or shared_cues or exact_ref or score or len(methods) > 1):
            continue
        semantic = float(np.dot(emb[i], emb[j]))
        community = float(np.dot(word_vec[i], word_vec[j]))
        # Normalized rates have equal weight for the observed region-channel cells.
        monthly_a = activity[[vocab[word] for word in nouns]].sum(axis=0) if nouns else np.zeros(len(months))
        monthly_b = activity[[vocab[word] for word in other]].sum(axis=0) if other else np.zeros(len(months))
        temporal = float(np.dot(unit(monthly_a), unit(monthly_b))) if len(months) > 1 else 0.
        weight = (
            max(0., semantic) + .45 * max(0., community) + .25 * temporal
            + .35 * math.tanh(score) + .20 * bool(shared) + .18 * bool(shared_cues) + .75 * exact_ref
        )
        if not weight:
            continue
        row = {
            "period": phase, "left": left["_doc"], "right": right["_doc"],
            "bge_cosine": semantic, "skipgram_cosine": community, "adjusted_cooccurrence": score,
            "cooccurring_bv_contexts": joint, "expected_cooccurrence": expected,
            "cooccurrence_in_period": in_period, "temporal_cosine": temporal,
            "distinct_bv": True, "citation": exact_ref, "shared_reuse_cues": sorted(shared_cues),
            "shared_expressions": sorted(shared), "left_word": a, "right_word": b, "weight": weight,
        }
        pair_strength[(i, j)] = row
        edges.append((i, j))

    if not edges:
        return [], []
    graph = ig.Graph(n=len(docs), edges=edges)
    labels = graph.community_leiden(objective_function="modularity",
                                    weights=[pair_strength[edge]["weight"] for edge in edges]).membership
    membership = defaultdict(list)
    for index, label in enumerate(labels):
        membership[label].append(index)
    inverse = Counter(term for items in contexts for term in items)
    edge_topics = defaultdict(list)
    degrees = defaultdict(float)
    for (i, j), row in pair_strength.items():
        if labels[i] == labels[j]:
            edge_topics[labels[i]].append((i, j, row))
            degrees[i] += row["weight"]
            degrees[j] += row["weight"]
    candidates = []
    for label, links in edge_topics.items():
        nodes = membership[label]
        bvs = {docs[i]["bvid"] for i in nodes}
        if len(bvs) < 2:
            continue
        terms = Counter(term for i in nodes for term in contexts[i])
        ranked = sorted(terms, key=lambda term: (-terms[term] * math.log1p(len(docs)/(1+inverse[term])), term))
        texts, seen = [], set()
        for i in sorted(nodes, key=lambda index: (-degrees[index], docs[index]["date"], docs[index]["bvid"])):
            doc = docs[i]
            fingerprint = normalized(doc["text"])
            if doc["bvid"] in seen or fingerprint in seen:
                continue
            texts.append({key: value for key, value in doc.items() if key != "_doc"})
            seen.update((doc["bvid"], fingerprint))
            if len(texts) == 10:
                break
        if len(texts) < 2:
            continue
        pairs = sorted(links, key=lambda entry: (
            not entry[2]["citation"], bool(entry[2]["shared_expressions"]), -entry[2]["weight"]
        ))[:5]
        candidates.append({
            "id": f"G{phase}-{label:04d}", "period": phase, "distinct_bv": len(bvs), "terms": ranked[:10],
            "examples": texts,
            "edge_examples": [
                {**row, "left_source": docs[i], "right_source": docs[j]} for i, j, row in pairs
            ],
            "center": unit(emb[nodes].mean(axis=0)),
        })
    return candidates, list(pair_strength.values())


def discover_graph(run):
    from gensim.models import KeyedVectors
    import random

    started = time.perf_counter()
    configure_text_cache(run)
    target = run.work / "graph_candidates.json"
    if target.exists():
        return read_json(target)
    ig.set_random_number_generator(random.Random(run.cfg["split"]["seed"]))
    lexical = read_json(run.work / "lexical_candidates.json")["candidates"]
    vocab = {row["term"]: i for i, row in enumerate(lexical)}
    matcher = make_automaton(list(vocab))
    global_co = {
        tuple(sorted((row["term"], edge["term"]))): (edge["observed"], edge["expected"])
        for row in lexical for edge in row["cooccurrence"]
    }
    vectors = KeyedVectors.load(str(run.work / "skipgram.kv"))
    frame = samples(run, "semantic").with_row_index("_doc")
    docs = frame.to_dicts()
    context_vocab = []
    expressions = list(vocab)
    for doc in docs:
        terms = {expressions[i] for i, _, _ in exact_words(matcher, normalized(doc["text"]))}
        context_vocab.append(set(sorted(terms, key=lambda term: (-len(term), term))[:12]))
    word_vec = np.stack([community_vector(vectors, doc["text"]) for doc in docs])
    X = np.concatenate([
        np.load(run.work / "embeddings" / f"{month}.npy", allow_pickle=False) for month in run.months
    ]).astype(np.float32)
    lightweight = PCA(n_components=min(64, len(X)-1), svd_solver="randomized", random_state=42).fit_transform(X)
    ids = defaultdict(list)
    for i, doc in enumerate(docs):
        ids[quarter(doc["month"])].append(i)
    candidates, edges = [], []
    by_period = {}
    for phase, indices in sorted(ids.items()):
        news, links = period_graph(
            run, phase, [docs[i] for i in indices], X[indices], lightweight[indices], word_vec[indices],
            [context_vocab[i] for i in indices], vocab, global_co,
        )
        by_period[phase] = news
        candidates.extend(news)
        if links:
            edges.append(pl.DataFrame(links, infer_schema_length=None).with_columns(
                pl.col("left_word", "right_word").cast(pl.String),
                pl.col("shared_reuse_cues", "shared_expressions").cast(pl.List(pl.String)),
            ))
        print(f"Leiden {phase}: {len(indices):,} contexts, {len(links):,} links, {len(news):,} communities", flush=True)
    for current, following in zip(by_period.values(), list(by_period.values())[1:]):
        if not current or not following:
            continue
        similarity = np.stack([row["center"] for row in current]) @ np.stack([row["center"] for row in following]).T
        for i, row in enumerate(current):
            row["next_period_candidates"] = [
                {"id": following[j]["id"], "cosine": round(float(similarity[i, j]), 5),
                 "shared_terms": sorted(set(row["terms"]) & set(following[j]["terms"]))}
                for j in np.argsort(-similarity[i])[:3]
            ]
    for item in candidates:
        del item["center"]
    if edges:
        write_parquet(run.work / "graph_edges.parquet", pl.concat(edges, how="vertical_relaxed"))
    result = {"contexts": len(docs), "periods": list(by_period), "edges": sum(df.height for df in edges),
              "topics": candidates, "seconds": round(time.perf_counter()-started, 2)}
    write_json(target, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    discover_graph(Run(args.preset))
