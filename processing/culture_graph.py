"""Learn phrase relationships from independent contexts and cluster them with Leiden."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
import random

import igraph as ig
import numpy as np
import polars as pl
from pypinyin import lazy_pinyin
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from processing.culture_corpus import words


def sound(term):
    return tuple(lazy_pinyin(term, errors=lambda value: list(value)))


def context_view(nodes, examples, model):
    terms = nodes["term"].to_list()
    contexts = [""] * len(terms)
    for node, lines in examples.sort(["node", "selection"]).group_by("node").agg("norm").iter_rows():
        contexts[node] = " ".join(line[:88].replace(terms[node], " ") for line in lines[:7])
    matrix = TfidfVectorizer(analyzer="char", ngram_range=(2, 2), min_df=3,
                             max_features=34_000, dtype=np.float32).fit_transform(contexts)
    dense = np.zeros((len(terms), model.vector_size), dtype=np.float32)
    vocabulary = model.key_to_index
    for node, text in enumerate(contexts):
        tokens = {vocabulary[token] for token in words(terms[node] + " " + text[:480])
                  if token in vocabulary}
        if tokens:
            dense[node] = model.vectors[sorted(tokens)].mean(axis=0)
    return matrix, normalize(dense)


def ordered_pair(a, b):
    return (a, b) if a < b else (b, a)


def propose_edges(nodes, examples, phones, vectors, periods):
    terms, years = nodes["term"].to_list(), nodes["year"].to_numpy()
    co_use = Counter()
    # A single heavily sampled host gets one vote for each node pair.
    for (local,) in (examples.select("host", "year", "node").unique()
                     .group_by("host", "year").agg("node").select("node").iter_rows()):
        if len(local) > 1:
            representatives = sorted(local, key=lambda node: (-len(terms[node]), node))[:18]
            co_use.update(ordered_pair(a, b) for a, b in combinations(representatives, 2))
    co_use = Counter({pair: strength for pair, strength in co_use.items() if strength >= 2})
    edges = set(co_use)
    term_nodes = defaultdict(list)
    blocks = defaultdict(list)
    for node, (term, phone, year) in enumerate(zip(terms, phones, years)):
        term_nodes[term].append(node)
        if len(phone) >= 3:
            blocks[(int(year), phone)].append(node)
            if len(phone) >= 4:
                blocks[(int(year), phone[:-1])].append(node)
                blocks[(int(year), phone[1:])].append(node)
    edges.update(pair for group in term_nodes.values() for pair in combinations(group, 2))
    for group in blocks.values():
        if 1 < len(group) < 25:
            edges.update(ordered_pair(a, b) for a, b in combinations(sorted(set(group)), 2))
    literal_phrases = [term for term in term_nodes if len(term) >= 3]
    contains = (pl.DataFrame({"term": terms}).select(
        pl.col("term").str.extract_many(literal_phrases, overlapping=True).list.unique()).to_series())
    for node, parts in enumerate(contains):
        for fragment in parts:
            if len(fragment) >= max(3, len(terms[node]) * 0.55):
                edges.update(ordered_pair(node, child) for child in term_nodes[fragment]
                             if node != child and abs(years[node] - years[child]) <= 1)
    peaks = np.argmax(periods, axis=1)
    compact_vectors = PCA(n_components=12, random_state=813).fit_transform(vectors)
    for peak in np.unique(peaks):
        current = np.where(peaks == peak)[0]
        local = np.where(np.abs(peaks - peak) <= 1)[0]
        if len(local) < 2:
            continue
        tree = cKDTree(compact_vectors[local])
        distances, nearest = tree.query(compact_vectors[current], k=min(7, len(local)), workers=5)
        for i, row in enumerate(nearest):
            edges.update(ordered_pair(int(current[i]), int(local[j])) for d, j in zip(distances[i], row)
                         if current[i] != local[j] and d < 0.82 and d > 0)
    return edges, co_use


def learn_pairs(nodes, lexical, train, proposed):
    matches = defaultdict(list)
    positive = set()
    years = nodes["year"].to_numpy()
    for row in train:
        choices = sorted((n for n, strength in lexical[row["id"]].items() if strength >= 0.91),
                         key=lambda n: (-lexical[row["id"]][n], n))[:12]
        for node in choices:
            matches[node].append(row["family"])
        positive.update(ordered_pair(a, b) for a, b in combinations(choices, 2))
    # Skip terms which align to more than one annotation family.
    families = {node: next(iter(family)) for node, labels in matches.items()
                if len(family := set(labels)) == 1}
    positive = {pair for pair in positive if pair[0] in families and pair[1] in families}
    negative = {pair for pair in proposed if pair[0] in families and pair[1] in families
                and families[pair[0]] != families[pair[1]]}
    others = [pair for pair in combinations(sorted(families), 2)
              if years[pair[0]] == years[pair[1]] and families[pair[0]] != families[pair[1]] and pair not in negative]
    rng = random.Random(991)
    negative.update(rng.sample(others, min(len(others), max(60, 2 * len(positive) - len(negative)))))
    return sorted(positive), sorted(negative)


def pair_features(pairs, nodes, phones, text, vectors, rates, co_use, hosts):
    terms = nodes["term"].to_list()
    pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
    settings = np.zeros((len(pairs), 9), dtype=np.float32)
    for start in range(0, len(pairs), 8_192):
        end = min(len(pairs), start + 8_192)
        left, right = pairs[start:end].T
        settings[start:end, 0] = np.asarray(text[left].multiply(text[right]).sum(axis=1)).ravel()
        settings[start:end, 1] = np.einsum("ij,ij->i", vectors[left], vectors[right])
        settings[start:end, 2] = np.einsum("ij,ij->i", rates[left], rates[right])
        gap = np.abs(np.argmax(rates[left], axis=1) - np.argmax(rates[right], axis=1))
        settings[start:end, 3] = np.log1p(gap)
        for offset, (a, b) in enumerate(zip(left, right), start):
            word, other = terms[a], terms[b]
            settings[offset, 4] = SequenceMatcher(None, word, other, autojunk=False).ratio()
            settings[offset, 5] = SequenceMatcher(None, phones[a], phones[b], autojunk=False).ratio()
            settings[offset, 6] = float(word in other or other in word)
            count = co_use[(a, b)]
            settings[offset, 7] = np.log1p(count)
            settings[offset, 8] = count / max(1.0, (hosts[a] * hosts[b]) ** 0.5)
    return settings


def cluster_nodes(nodes, examples, vocab_vectors, video_rate, interaction_rate, train, lexical, resolution):
    matrix, dense = context_view(nodes, examples, vocab_vectors)
    phones = [sound(term) for term in nodes["term"]]
    signals = np.log1p(video_rate) + np.log1p(interaction_rate)
    ranges = normalize(signals, norm="l2")
    edges, co_use = propose_edges(nodes, examples, phones, dense, signals)
    print(f"Graph: {nodes.height:,} nodes, {len(edges):,} proposed links", flush=True)
    supports = np.bincount(examples["node"].to_numpy(), minlength=nodes.height)
    positive, negative = learn_pairs(nodes, lexical, train, edges)
    features = lambda pairs: pair_features(pairs, nodes, phones, matrix, dense, ranges, co_use, supports)
    model = LogisticRegression(class_weight="balanced", C=1.2, max_iter=400, random_state=2026)
    model.fit(features(positive + negative), [1] * len(positive) + [0] * len(negative))
    edge_list = sorted(edges)
    weights = model.predict_proba(features(edge_list))[:, 1]
    degree = Counter()
    retained = []
    for k in np.argsort(-weights, kind="stable"):
        a, b = edge_list[k]
        prob = float(weights[k])
        if prob < 0.60:
            break
        if degree[a] < 7 and degree[b] < 7:
            retained.append(((a, b), prob))
            degree[a] += 1
            degree[b] += 1
    graph = ig.Graph(n=nodes.height, edges=[pair for pair, _ in retained])
    ig.set_random_number_generator(random.Random(1170))
    communities = graph.community_leiden(objective_function="CPM", weights=[p for _, p in retained],
                                         resolution=resolution, n_iterations=3)
    membership = np.array(communities.membership, dtype=np.int32)
    total = len(communities)
    print(f"Leiden: {len(retained):,} links, {total:,} communities, {len(positive)} positive relation pairs", flush=True)
    return membership, {
        "nodes": nodes.height, "proposed_links": len(edges), "links": len(retained), "clusters": total,
        "training_pairs_same": len(positive), "training_pairs_different": len(negative),
    }
