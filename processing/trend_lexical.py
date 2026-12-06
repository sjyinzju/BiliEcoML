"""Community Skip-gram, contrastive n-grams and local co-occurrence."""

from __future__ import annotations

import argparse
import math
import re
import time
from collections import Counter, defaultdict
from itertools import chain

import ahocorasick
import numpy as np
import polars as pl

from processing.trend_corpus import Run, normalize, read_json, samples, usable, write_json, write_parquet
from processing.trend_semantic import HAN, SEPARATORS, URL, configure_text_cache, normalized, word_tokens

# Natural punctuation and line boundaries give whole-phrase candidates from
# the full stream, including phrases absent from the balanced n-gram sample.
CLAUSE = r"(?m)(?:^|[，。！？!?；;【「])\s*([^\r\n，。！？!?；;【】「」]{4,24})(?:[，。！？!?；;】」]|$)"
LATIN = re.compile(r"^[a-z\d_.+-]+$")
STRATUM = ("month", "region", "channel")


def admissible(term):
    if len(term) < 3 or len(term) > 25 or len(set(term)) < 2:
        return False
    if LATIN.fullmatch(term):
        return any(ch.isalpha() for ch in term) or len(term) >= 4
    return sum(ch.isalnum() for ch in term) >= 2


def ngrams(text, spec):
    text = URL.sub(" ", normalized(text))[:180]
    small, large = spec["character_ngrams"]
    result = set()
    for span in SEPARATORS.split(text):
        if not span:
            continue
        if HAN.search(span):
            result.update(
                span[i:i + n] for n in range(small, large + 1) for i in range(len(span) - n + 1)
            )
        elif admissible(span):
            result.add(span)
    tokens = word_tokens(text)
    low, high = spec["word_ngrams"]
    for size in range(low, high + 1):
        for i in range(len(tokens) - size + 1):
            term = "".join(tokens[i:i + size])
            if term in text:
                result.add(term)
    return tokens, {term for term in result if admissible(term)}


def diverse(items, size):
    selected = []
    for score, term, count in sorted(items, reverse=True):
        if any(
            (term in existing or existing in term) and min(count, n) >= .75 * max(count, n)
            for _, existing, n in selected
        ):
            continue
        selected.append((score, term, count))
        if len(selected) >= size:
            break
    return selected


def score_features(counter, docs):
    for term, count in counter.items():
        if count < 3:
            continue
        prefix, suffix = counter.get(term[:-1], count), counter.get(term[1:], count)
        cohesion = (count / max(count, prefix) * count / max(count, suffix)) ** .5
        score = count / docs * (0.5 + cohesion) * math.log1p(len(term))
        yield score, term, count


def whole_clauses(run):
    """Count recurrent natural clauses at native speed, bounded to each batch."""
    directory = run.work / "clauses"
    spec = run.cfg["discovery"]["lexical"]
    for month in run.months:
        destination = directory / f"{month}.parquet"
        if destination.exists():
            continue
        started = time.perf_counter()
        interaction, _ = run.interaction_month(month)
        candidates = []
        for raw in chain(run.video_batches(month), (interaction,)):
            rows = raw if "holdout" in raw.columns else usable(raw).with_columns(run.split())
            rows = rows.filter(~pl.col("holdout"))
            phrases = rows.select(
                "region", "channel", "bvid",
                normalize(pl.col("text")).str.extract(CLAUSE).str.strip_chars().alias("term"),
            ).filter(pl.col("term").is_not_null())
            local = (
                phrases.group_by("channel", "region", "term").agg(pl.col("bvid").n_unique().alias("count"))
                .filter(pl.col("count") >= 2)
            )
            candidates.append(local)
        groups = pl.concat(candidates).group_by("channel", "region", "term").agg(pl.col("count").sum())
        rank = (
            groups.filter(pl.col("term").str.contains(r"[\p{Han}A-Za-z]{2}"))
            .group_by("channel", "region")
            .agg(pl.struct("term", "count").top_k_by("count", k=spec["review_terms_per_month_region_channel"]).alias("row"))
            .explode("row").unnest("row")
            .with_columns(pl.lit(month).alias("month"))
        )
        write_parquet(destination, rank)
        print(f"Full-stream clauses {month}: {rank.height:,} regional nominations in {time.perf_counter()-started:.1f}s", flush=True)


def make_automaton(terms):
    matcher = ahocorasick.Automaton()
    for i, term in enumerate(terms):
        matcher.add_word(term, (i, term))
    if terms:
        matcher.make_automaton()
    return matcher


def exact_words(matcher, text):
    for end, (i, term) in matcher.iter(text):
        start = end + 1 - len(term)
        if term[0].isascii() and term[0].isalnum() and start and text[start - 1].isascii() and text[start - 1].isalnum():
            continue
        if term[-1].isascii() and term[-1].isalnum() and end + 1 < len(text) and text[end + 1].isascii() and text[end + 1].isalnum():
            continue
        yield i, start, end + 1


def make_candidates(run):
    configure_text_cache(run)
    from gensim.models import Word2Vec
    from scipy.sparse import csr_matrix
    from scipy.stats import poisson
    from sklearn.neighbors import NearestNeighbors
    from statsmodels.stats.multitest import multipletests

    started = time.perf_counter()
    output = run.work / "lexical_candidates.json"
    if output.exists():
        return read_json(output)
    lex = run.cfg["discovery"]["lexical"]
    frame = samples(run, "lexical").with_row_index("_doc_index")
    nominations, monthly = defaultdict(list), {}
    sentences = [None] * frame.height
    for month in run.months:
        subset = frame.filter(pl.col("month") == month)
        timers = time.perf_counter()
        for (channel,), group in subset.partition_by(["channel"], as_dict=True).items():
            combined = Counter()
            for (region,), branch in group.partition_by(["region"], as_dict=True).items():
                counts = Counter()
                for index, text in branch.select("_doc_index", "text").iter_rows():
                    tokens, grams = ngrams(text, lex)
                    sentences[index] = tokens
                    counts.update(grams)
                combined.update(counts)
                for score, term, count in diverse(score_features(counts, branch.height), lex["review_terms_per_month_region_channel"]):
                    nominations[term].append({
                        "month": month, "region": region, "channel": channel,
                        "score": score, "sample_df": count, "sample_n": branch.height, "source": "regional_ngrams",
                    })
            monthly[month, channel] = Counter({term: n for term, n in combined.items() if n >= 3})
        print(f"N-grams {month}: {subset.height:,} documents in {time.perf_counter()-timers:.1f}s", flush=True)
    month_counts = {key: docs.height for key, docs in frame.partition_by(["month", "channel"], as_dict=True).items()}
    for (month, channel), counts in monthly.items():
        n = month_counts[month, channel]
        # A comparable temporal background within each channel and sampling regime.
        break_month = run.cfg["observation"]["video_break"][:7]
        comparable = [key for key in monthly if key[1] == channel and key[0] != month and
                      (key[0] >= break_month) == (month >= break_month)]
        if not comparable:
            comparable = [key for key in monthly if key[1] == channel and key[0] != month]
        background_n = sum(month_counts[key] for key in comparable)
        ranking = []
        for tf, term, count in score_features(counts, n):
            df = sum(monthly[key].get(term, 0) for key in comparable)
            in_months = sum(term in monthly[key] for key in comparable)
            idf = math.log1p((len(comparable) + 1) / (in_months + 1))
            expected = (df + .5) * n / (background_n + n)
            surprise = math.log1p(max(0., (count - expected) / math.sqrt(expected + 1.)))
            ranking.append((tf * idf * (1. + surprise), term, count))
        for score, term, count in diverse(ranking, lex["review_terms_per_month_channel"]):
            nominations[term].append({
                "month": month, "region": None, "channel": channel,
                "score": score, "sample_df": count, "sample_n": n, "source": "temporal_tfidf",
            })

    clause_paths = sorted((run.work / "clauses").glob("*.parquet"))
    if clause_paths:
        for row in pl.read_parquet(clause_paths).to_dicts():
            term = row.pop("term")
            if admissible(term):
                nominations[term].append({**row, "source": "full_stream_clause", "score": 0.0})

    # Train on the independently stratified lexical corpus. Annotate learned
    # multiword strings as single tokens without discarding their constituents.
    ranked = sorted(nominations)
    matcher = make_automaton(ranked)
    for text, tokens in zip(frame["text"], sentences):
        hits = sorted(set(i for i, _, _ in exact_words(matcher, normalized(text)[:180])))
        tokens.extend(ranked[i] for i in hits if ranked[i] not in tokens)
    model = Word2Vec(
        sentences=sentences, sg=1, min_count=3, vector_size=lex["vector_size"],
        window=lex["context_radius_words"], epochs=lex["word2vec_epochs"],
        workers=run.runtime["local"]["word2vec_workers"], seed=run.cfg["split"]["seed"],
        sorted_vocab=1,
    )
    model.wv.save(str(run.work / "skipgram.kv"), separately=[])
    print(f"Skip-gram: {len(sentences):,} documents, {len(model.wv):,} terms", flush=True)
    del sentences

    examples, observed, pair_strata = defaultdict(list), Counter(), Counter()
    strata_rows, strata_terms, strata_frequencies = [], [], []
    strata = frame.partition_by(list(STRATUM), maintain_order=False)
    for stratum, group in enumerate(strata):
        docs = group.drop("_doc_index").to_dicts()
        row_ids, cols = [], []
        for row, doc in enumerate(docs):
            for i in set(i for i, _, _ in exact_words(matcher, normalized(doc["text"]))):
                row_ids.append(row)
                cols.append(i)
                item = examples[i]
                if len(item) < 12 and all(previous["bvid"] != doc["bvid"] for previous in item):
                    item.append(doc)

        if not cols:
            continue
        # The small active submatrix is local to this month, region and source.
        active, column_ids = np.unique(cols, return_inverse=True)
        X = csr_matrix((np.ones(len(cols), dtype=np.int32), (row_ids, column_ids)), shape=(len(docs), len(active)))
        co = (X.T @ X).tocoo()
        marginal = np.asarray(X.sum(axis=0)).ravel()
        for i, j, value in zip(co.row, co.col, co.data):
            if i < j:
                pair = (int(active[i]), int(active[j]))
                observed[pair] += int(value)
                pair_strata[pair] += 1
        strata_rows.extend([stratum] * len(active))
        strata_terms.extend(active.tolist())
        strata_frequencies.extend((marginal / np.sqrt(len(docs))).tolist())

    # Expected intersections include strata where both terms occurred but
    # never co-occurred. Compute them only for edges with observed replication.
    background = csr_matrix(
        (strata_frequencies, (strata_terms, strata_rows)), shape=(len(ranked), len(strata))
    )
    repeated = [pair for pair, count in observed.items() if count >= 2]
    pairs = []
    for start in range(0, len(repeated), 50_000):
        part = repeated[start:start + 50_000]
        left, right = np.asarray(part).T
        expected = np.asarray(background[left].multiply(background[right]).sum(axis=1)).ravel()
        pairs.extend((pair, observed[pair], float(mean)) for pair, mean in zip(part, expected)
                     if 0 < mean < observed[pair])
    accepted = multipletests([poisson.sf(count - 1, mean) for _, count, mean in pairs],
                             alpha=.05, method="fdr_bh")[0] if pairs else []
    related = defaultdict(list)
    graph_edges = []
    for (pair, count, mean), keep in zip(pairs, accepted):
        if not keep:
            continue
        i, j = pair
        graph_edges.append((i, j, math.log1p(count / max(mean, 1e-6))))
        for a, b in [(i, j), (j, i)]:
            related[a].append({
                "term": ranked[b], "observed": count, "expected": round(mean, 3), "strata": pair_strata[pair],
            })
    communities = {}
    if graph_edges:
        import igraph as ig

        active = sorted({i for a, b, _ in graph_edges for i in (a, b)})
        labels = {term: i for i, term in enumerate(active)}
        graph = ig.Graph(n=len(active), edges=[(labels[a], labels[b]) for a, b, _ in graph_edges])
        result = graph.community_leiden(objective_function="modularity", weights=[w for _, _, w in graph_edges])
        communities = dict(zip(active, result.membership))

    vector_terms = [term for term in ranked if term in model.wv]
    similar = {}
    if len(vector_terms) >= 2:
        X = np.asarray([model.wv[term] for term in vector_terms])
        nearest = NearestNeighbors(n_neighbors=min(6, len(X)), metric="cosine").fit(X)
        distances, indices = nearest.kneighbors(X)
        for i, neighbors in enumerate(indices):
            similar[vector_terms[i]] = [
                {"term": vector_terms[j], "cosine": round(float(1 - distance), 4)}
                for j, distance in zip(neighbors, distances[i]) if j != i
            ]

    rows = []
    for i, term in enumerate(ranked):
        sources = nominations[term]
        rows.append({
            "id": f"L{i:05d}", "term": term, "sources": sources, "examples": examples[i],
            "cooccurrence": sorted(related[i], key=lambda edge: edge["observed"] / edge["expected"], reverse=True)[:8],
            "skipgram": similar.get(term, []), "community": communities.get(i),
        })
    payload = {
        "documents": frame.height, "model_vocabulary": len(model.wv), "candidates": rows,
        "stratified_edges": len(graph_edges), "elapsed_seconds": round(time.perf_counter()-started, 1),
    }
    write_json(output, payload)
    print(f"Lexical: {len(rows):,} candidates, {len(graph_edges):,} adjusted co-occurrence edges", flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("clauses", "learn"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    run = Run(args.preset)
    if args.stage == "clauses":
        whole_clauses(run)
    else:
        make_candidates(run)
