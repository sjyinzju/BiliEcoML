"""Learn relations between observed uses and organize their expression families."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import math
from pathlib import Path
import random
import sys

from gensim.models import KeyedVectors, Word2Vec
import igraph as ig
import numpy as np
import polars as pl
from pypinyin import lazy_pinyin
from rapidfuzz import process
from rapidfuzz.distance import Indel
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import normalize

from processing.culture_corpus import reply_body, text_expr, words
from processing.culture_observations import USE_CUES, aggregate_block, prepare_documents


STATS = ("records", "hosts", "origins", "shapes", "direct", "copies", "quoted", "days", "length",
         "standalone", "direct_quoted", *(f"usage_{i}" for i in range(len(USE_CUES))))


def contextual_forms(nodes, examples):
    """Recover recurrent quoted or punctuated forms around an observed expression."""
    candidates = (examples.lazy().filter("literal").join(nodes.select("node", "term").lazy(), on="node")
                  .with_columns(pl.col("text").str.replace_all(r"[\p{P}\n]+", "\x01")
                                .str.split("\x01").alias("form"))
                  .explode("form").with_columns(text_expr(pl.col("form")).alias("form"))
                  .filter((pl.col("form").str.len_chars() > pl.col("term").str.len_chars())
                          & pl.col("form").str.contains(pl.col("term"), literal=True))
                  .drop("term", "node").rename({"form": "term"})
                  .join(nodes.select("term", "year").unique().lazy(), on=["term", "year"], how="anti")
                  .unique(["term", "bvid", "date", "text"])
                  .filter(pl.col("bvid").n_unique().over("term", "year") > 1)
                  .with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
                  .collect(engine="streaming"))
    if candidates.is_empty():
        return None
    labels = (candidates.group_by("term", "year").agg(
        pl.col("month").min().alias("start"), pl.col("month").max().alias("end"),
        pl.len().alias("n"), pl.col("host").unique().bottom_k(24).alias("sources"),
        (pl.col("channel") == "video").sum().alias("title"),
        (pl.col("channel") != "video").sum().alias("interaction"),
    ).with_columns(pl.lit(0).alias("episode"), pl.lit(0).alias("metadata"), pl.lit(0).alias("search"),
                   pl.col("n").log1p().alias("support"), pl.lit(0.0).alias("gain"))
        .sort("term", "year").with_row_index("node", offset=nodes.height))
    joined = candidates.join(labels.select("term", "node", "year"), on=["term", "year"])
    batches = []
    for (month, year), part in joined.partition_by("month", "year", as_dict=True).items():
        data = part.with_columns(pl.col("text").alias("body"), pl.lit(None, dtype=pl.String).alias("source_bvid"))
        measured = aggregate_block(prepare_documents(data)).select("term", "channel", *STATS)
        batches.append(measured.join(labels.filter(pl.col("year") == year).select("term", "node"), on="term")
                       .with_columns(pl.lit(month).alias("month")).select("node", "month", "channel", *STATS))
    return labels.select(pl.col(col).cast(dtype) for col, dtype in nodes.schema.items()), pl.concat(batches), joined


def collect_uses(months, work, inventory):
    position = pl.col("month").str.slice(0, 4).cast(pl.Int32) * 12 + pl.col("month").str.slice(5, 2).cast(pl.Int32)
    active = (inventory.filter(pl.col("month").is_in(months)).sort(["term", "month"])
              .with_columns(position.alias("slot"))
              .with_columns((pl.col("slot").diff().over("term").fill_null(1) > 1).alias("separated"))
              .with_columns(pl.col("separated").cum_sum().over("term").alias("episode")))
    labels = active.group_by("term", "episode").agg(
        pl.col("support").max(), pl.col("title", "interaction", "metadata", "search").sum(),
        pl.col("gain").max(),
        pl.col("month").first().alias("start"), pl.col("month").last().alias("end"),
        pl.col("month").sort_by("gain", descending=True).first().str.slice(0, 4).cast(pl.Int32).alias("year"),
    )
    observed = (pl.concat([pl.scan_parquet(work / "observed" / f"{month}.parquet")
                           .with_columns(pl.lit(month).alias("month")) for month in months])
                .join(active.select("term", "month", "episode").lazy(), on=["term", "month"]))
    origins = observed.group_by("term", "episode").agg(
        pl.col("sources").explode().unique().bottom_k(24), pl.col("records").sum().alias("n"))
    nodes = (labels.lazy().join(origins, on=["term", "episode"]).sort(["year", "term", "episode"])
             .collect(engine="streaming").with_row_index("node"))
    keyed = observed.join(nodes.select("term", "episode", "year", "node").lazy(), on=["term", "episode"])
    history = keyed.select("node", "month", "channel", *STATS).collect(engine="streaming")
    examples = (keyed.select("node", "year", "term", "examples").explode("examples").unnest("examples")
                .with_columns(reply_body(pl.col("text"), pl.col("channel")).alias("content"))
                .filter((pl.col("text") == pl.col("content"))
                        | text_expr(pl.col("content")).str.contains(pl.col("term"), literal=True))
                .drop("term", "text").rename({"content": "text"})
                .unique(["node", "bvid", "text"]).with_columns(
                    text_expr(pl.col("text"), separated=True).alias("norm"),
                    pl.col("bvid").hash(seed=982).alias("host")).collect(engine="streaming"))
    additions = contextual_forms(nodes, examples)
    if additions is not None:
        extra_nodes, extra_history, extra_examples = additions
        nodes = pl.concat([nodes, extra_nodes])
        history = pl.concat([history, extra_history], how="vertical_relaxed")
        examples = pl.concat([examples, extra_examples.select(examples.columns)])
    return nodes, history, examples


class ContextSentences:
    def __init__(self, months, work):
        self.paths = [work / "observed" / f"{month}.parquet" for month in months]

    def __iter__(self):
        for path in self.paths:
            example = pl.col("examples").struct
            text = reply_body(example.field("text"), example.field("channel"))
            contexts = (pl.scan_parquet(path).select("examples").explode("examples")
                        .select(text_expr(text, separated=True).alias("norm")).unique())
            for batch in contexts.collect_batches(chunk_size=80_000, engine="streaming"):
                for value in batch["norm"]:
                    yield words(value)


def learn_embeddings(months, work, observations, *, complete=True):
    saved = work / "word2vec.kv"
    if saved.is_file():
        return KeyedVectors.load(str(saved))
    checkpoint = work / "word2vec.model"
    model = (Word2Vec.load(str(checkpoint)) if checkpoint.is_file() else
             Word2Vec(vector_size=32, window=6, min_count=5, epochs=2, workers=4, sg=0, seed=665))
    completed = getattr(model, "archive_months", [])
    contexts_per_period = np.asarray([
        (observations / "observed" / f"{m}.parquet").stat().st_size for m in months], dtype=np.float64)
    reference = getattr(model, "archive_context_bytes", float(np.median(contexts_per_period)))
    model.archive_context_bytes = reference
    corpus = work / "word2vec.corpus.tmp"
    for month, volume in zip(months, contexts_per_period):
        if month in completed:
            continue
        try:
            with corpus.open("w", encoding="utf-8", newline="\n") as stream:
                for sentence in ContextSentences([month], observations):
                    if sentence:
                        stream.write(" ".join(sentence) + "\n")
            model.build_vocab(corpus_file=str(corpus), update=bool(completed))
            step = model.alpha * min(1.0, np.sqrt(reference / volume))
            model.train(corpus_file=str(corpus), total_words=model.corpus_total_words, epochs=model.epochs,
                        start_alpha=step, end_alpha=step * 0.12)
        finally:
            corpus.unlink(missing_ok=True)
        completed.append(month)
        model.archive_months = completed
        temporary = checkpoint.with_suffix(".tmp")
        model.save(str(temporary), separately=[], sep_limit=sys.maxsize)
        temporary.replace(checkpoint)
        print(f"{month} context embedding, {len(model.wv):,} tokens", flush=True)
    if complete:
        temporary = Path(str(saved) + ".tmp")
        model.wv.save(str(temporary), separately=[], sep_limit=sys.maxsize)
        temporary.replace(saved)
        checkpoint.unlink()
    return model.wv


def representations(nodes, examples, vectors_model):
    original = nodes["term"].to_list()
    # Keep the lexical shape and masked context as separate representations.
    embeddings = vectors_model.vectors
    background = embeddings.mean(axis=0)
    vocabulary = vectors_model.key_to_index
    vectors = np.zeros((len(original), vectors_model.vector_size), dtype=np.float32)
    boundaries = np.zeros((len(original), 6), dtype=np.float32)
    for node, utterances in examples.group_by("node").agg("norm").iter_rows():
        term = original[node]
        uses = list(dict.fromkeys(utterances))
        left, right = Counter(), Counter()
        readings = 0
        for utterance in uses:
            masked = utterance.replace(" ", "").replace(term, " ")
            indices = {vocabulary[w] for w in words(masked) if w in vocabulary}
            if indices:
                vector = embeddings[list(indices)].mean(axis=0) - background
                length = np.linalg.norm(vector)
                if length:
                    vectors[node] += vector / length
                    readings += 1
            start = utterance.find(term)
            if start >= 0:
                end = start + len(term)
                left[utterance[start - 1] if start else " "] += 1
                right[utterance[end] if end < len(utterance) else " "] += 1
        for index, side in enumerate((left, right)):
            total = sum(side.values())
            if total:
                boundaries[node, index * 2] = side[" "] / total
                boundaries[node, index * 2 + 1] = -sum(n / total * math.log(n / total) for n in side.values())
        if readings > 1:
            boundaries[node, 4] = (vectors[node] @ vectors[node] - readings) / (readings * (readings - 1))
        boundaries[node, 5] = math.log1p(readings)
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=2, dtype=np.float32)
    return tfidf.fit_transform(original), normalize(vectors), boundaries


def usage_rates(nodes, history, months, exposures):
    position = {m: i for i, m in enumerate(months)}
    rates = np.zeros((nodes.height, len(months), 2), dtype=np.float32)
    total = np.zeros_like(rates)
    counts = history.select("node", pl.col("month").replace_strict(position, return_dtype=pl.UInt32).alias("slot"),
                            (pl.col("channel") != "video").cast(pl.UInt8).alias("interaction"),
                            pl.when(pl.col("channel") == "video").then(pl.col("origins"))
                            .otherwise(pl.col("records")).alias("observed"))
    np.add.at(total, tuple(counts[name].to_numpy() for name in ("node", "slot", "interaction")),
              counts["observed"].to_numpy())
    video = np.asarray([exposures[m].get("video", 0) for m in months])
    replies = np.asarray([exposures[m].get("comment", 0) + exposures[m].get("danmaku", 0) for m in months])
    rates[:, :, 0] = total[:, :, 0] / np.maximum(1, video) * 1e6
    rates[:, :, 1] = total[:, :, 1] / np.maximum(1, replies) * 1e6
    return rates, total


def ordered_pair(a, b):
    return (a, b) if a < b else (b, a)


@lru_cache(maxsize=32_768)
def spoken_character(character):
    return lazy_pinyin(character, errors=lambda value: [value])[0]


def pronunciation(term):
    return " ".join(spoken_character(character) for character in term)


def edge_keys(a, b):
    left = np.minimum(a, b).astype(np.uint64)
    return (left << 32) | np.maximum(a, b).astype(np.uint64)


def unpack_edges(keys):
    return (keys >> 32).astype(np.int32), (keys & 0xFFFFFFFF).astype(np.int32)


def common_uses(rows, size):
    if rows.is_empty():
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)
    column = (rows["use"].rank("dense") - 1).cast(pl.UInt32).to_numpy()
    use = csr_matrix((np.ones(rows.height, dtype=np.uint32),
                      (rows["node"].to_numpy(), column)), shape=(size, int(column.max()) + 1))
    reverse = use.T.tocsr()
    degrees = np.diff(reverse.indptr).astype(np.int64)
    # Bound temporary products by the number of pair contributions, including
    # the many one-use edges discarded before they enter the graph.
    work = np.r_[0, np.cumsum(use @ degrees)]
    keys, counts = [], []
    start = 0
    while start < size:
        stop = max(start + 1, np.searchsorted(work, work[start] + 6_000_000, side="right") - 1)
        related = (use[start:stop] @ reverse).tocoo(copy=False)
        left = related.row + start
        keep = (related.col > left) & (related.data > 1)
        packed = edge_keys(left[keep], related.col[keep])
        order = packed.argsort()
        keys.append(packed[order])
        counts.append(related.data[keep][order])
        start = stop
    return np.concatenate(keys), np.concatenate(counts)


def contextual_edges(terms, embeddings, profiles):
    """Propose related forms using their shared components, contexts and active periods."""
    usable = np.flatnonzero(np.any(embeddings != 0, axis=1))
    by_component = defaultdict(list)
    for index in usable:
        term = terms[index]
        if len(term) >= 3:
            front, back = term[:2], term[-2:]
            by_component[front].append(index)
            if back != front:
                by_component[back].append(index)

    groups = [np.asarray(members, dtype=np.int32) for members in by_component.values() if len(members) > 1]
    if not groups:
        return np.empty(0, dtype=np.uint64)
    sizes = np.asarray([len(members) for members in groups], dtype=np.int64)
    pair_counts = sizes * (sizes - 1)
    offsets = np.r_[0, np.cumsum(sizes[:-1])]
    members = np.concatenate(groups)
    # Compare against chance pairs with the same kind of shared lexical evidence.
    rng = np.random.default_rng(803)
    buckets = rng.choice(len(groups), size=40_000, p=pair_counts / pair_counts.sum())
    first = rng.integers(sizes[buckets])
    second = rng.integers(sizes[buckets] - 1)
    second += second >= first
    left, right = members[offsets[buckets] + first], members[offsets[buckets] + second]
    background = np.einsum("ij,ij->i", embeddings[left], embeddings[right])
    background *= np.einsum("ij,ij->i", profiles[left], profiles[right])
    background.sort()

    edges = []
    for nodes in groups:
        context, timing = embeddings[nodes], profiles[nodes]
        # Common components imply more chance pairs and require stronger joint similarity.
        quantile = max(0.95, 1.0 - 1.0 / (len(nodes) - 1))
        noise = background[min(len(background) - 1, int(quantile * len(background)))]
        block = max(1, 1_500_000 // len(nodes))
        for start in range(0, len(nodes), block):
            stop = min(len(nodes), start + block)
            similarity = context[start:stop] @ context.T
            similarity *= timing[start:stop] @ timing.T
            left, right = np.nonzero(similarity > noise)
            left += start
            forward = left < right
            if forward.any():
                edges.append(edge_keys(nodes[left[forward]], nodes[right[forward]]))
    return np.concatenate(edges) if edges else np.empty(0, dtype=np.uint64)


def propose_edges(nodes, examples):
    term_nodes = defaultdict(list)
    sounds = defaultdict(list)
    labels = nodes["term"].to_list()
    phonetic = []
    for i, term in enumerate(labels):
        term_nodes[term].append(i)
        pron = pronunciation(term)
        phonetic.append(pron)
        if len(term) >= 3:
            sounds[pron].append(i)
    proposals = []
    for collection in (term_nodes, sounds):
        proposals.append(np.fromiter(((a << 32) | b for values in collection.values()
                                     for a, b in combinations(values, 2)), dtype=np.uint64))
    origin = nodes.select("node", pl.col("sources").alias("use")).explode("use").drop_nulls()
    shared = common_uses(origin, nodes.height)
    print(f"{len(shared[0]):,} repeated origins", flush=True)
    quoted = examples.filter("literal").select("node", pl.col("order").alias("use")).unique()
    quote_support = np.bincount(quoted["node"].to_numpy(), minlength=nodes.height)
    # A literal co-use in the same utterance is more specific than a shared video.
    repeated = quoted.filter(pl.len().over("use") > 1)
    same_utterance = common_uses(repeated, nodes.height)
    print(f"{len(same_utterance[0]):,} repeated literal co-uses", flush=True)
    proposals.extend([shared[0], same_utterance[0]])
    def containment():
        for node, term in enumerate(labels):
            for width in range(max(3, (len(term) + 1) // 2), len(term)):
                parts = {term[i:i + width] for i in range(len(term) - width + 1)}
                for part in parts:
                    for other in term_nodes.get(part, ()):
                        yield (min(node, other) << 32) | max(node, other)

    proposals.append(np.fromiter(containment(), dtype=np.uint64))
    return np.unique(np.concatenate(proposals)), shared, same_utterance, quote_support, phonetic


def relation_examples(training, lexical, examples, nodes, edges):
    reference_hosts = defaultdict(set)
    target = {bvid for example in training for bvid in example["bvids"]}
    for node, bvid in (examples.filter(pl.col("bvid").is_in(sorted(target)))
                       .select("node", "bvid").unique().iter_rows()):
        reference_hosts[node].add(bvid)
    assignment = defaultdict(set)
    same = set()
    terms = nodes["term"].to_list()
    usage = nodes["n"].to_numpy()
    all_aliases = Counter(alias for row in training for alias in row["aliases"])
    for record in training:
        actual = set(record["bvids"])
        matches = lexical[record["id"]]
        witnessed = {i: {k for k, context in enumerate(record["witnesses"]) if terms[i] in context}
                     for i, score in matches.items() if score >= 0.94}
        grounded = [i for i, support in witnessed.items() if
                    (reference_hosts[i] & actual or len(support) >= 2 or
                     (support and terms[i] in record["aliases"] and all_aliases[terms[i]] == 1))]
        for i in grounded:
            assignment[i].add(record["family"])
        aliases = set(record["aliases"])
        for a, b in combinations(grounded, 2):
            u, v = ordered_pair(a, b)
            distinct_use = bool(witnessed[u] and witnessed[v]) and len(witnessed[u] | witnessed[v]) > 1
            same_phrase = terms[u] in terms[v] or terms[v] in terms[u]
            explicit = terms[u] in aliases and terms[v] in aliases
            comparable = max(usage[u], usage[v]) < 30 * max(1, min(usage[u], usage[v]))
            if (distinct_use and explicit and comparable) or (same_phrase and witnessed[u] & witnessed[v]):
                same.add((u, v))
    clean = {i: next(iter(families)) for i, families in assignment.items() if len(families) == 1}
    same = sorted(edge for edge in same if all(i in clean for i in edge))
    labels = np.full(nodes.height, -1, dtype=np.int32)
    labels[list(clean)] = list(clean.values())
    a, b = unpack_edges(edges)
    disagree = (labels[a] >= 0) & (labels[b] >= 0) & (labels[a] != labels[b])
    different = set(zip(a[disagree].tolist(), b[disagree].tolist()))
    rng = random.Random(702)
    letters = sorted(clean)
    # Contrast distinct annotated families with weaker background examples
    # from edges that attach much more common expressions to the same works.
    size = int(np.ceil(np.sqrt(max(1, len(same)))))
    adjacent = defaultdict(list)
    nearby = (labels[a] >= 0) ^ (labels[b] >= 0)
    for left, right in zip(a[nearby], b[nearby]):
        one, two = (left, right) if labels[left] >= 0 else (right, left)
        if usage[two] > 6 * usage[one] and terms[two] not in all_aliases:
            adjacent[int(one)].append(int(two))
    for index in letters:
        other = adjacent[index]
        if other:
            different.update(ordered_pair(index, j) for j in rng.sample(other, min(size, len(other))))
    if len(letters) > 1 and len(different) < 2 * len(same):
        for i in letters:
            different.update(ordered_pair(i, j) for j in rng.sample(letters, min(size, len(letters)))
                             if clean[j] != clean[i])
    return np.asarray(same, dtype=np.int32).reshape(-1, 2), np.asarray(sorted(different), dtype=np.int32).reshape(-1, 2)


def pair_support(keys, known):
    pairs, counts = known
    if not len(pairs):
        return np.zeros(len(keys), dtype=np.float32)
    slots = np.minimum(np.searchsorted(pairs, keys), len(pairs) - 1)
    return np.where(pairs[slots] == keys, counts[slots], 0)


def link_features(a, b, terms, sizes, sources, text, embeddings, profiles, shared, same_utterance,
                  quote_support, phones, peaks):
    ta, tb = [terms[i] for i in a], [terms[i] for i in b]
    pa, pb = [phones[i] for i in a], [phones[i] for i in b]
    same_shape = process.cpdist(ta, tb, scorer=Indel.normalized_similarity)
    same_sound = process.cpdist(pa, pb, scorer=Indel.normalized_similarity)
    contained = np.fromiter((min(len(x), len(y)) / max(len(x), len(y))
                             if x in y or y in x else 0 for x, y in zip(ta, tb)), dtype=np.float32)
    keys = edge_keys(a, b)
    overlap = pair_support(keys, shared)
    co_use = pair_support(keys, same_utterance)
    low, high = np.minimum(sources[a], sources[b]), np.maximum(sources[a], sources[b])
    return np.column_stack([
        np.asarray(text[a].multiply(text[b]).sum(axis=1)).ravel(),
        np.einsum("ij,ij->i", embeddings[a], embeddings[b]),
        np.einsum("ij,ij->i", profiles[a], profiles[b]), np.log1p(np.abs(peaks[a] - peaks[b])),
        same_shape, same_sound, contained, np.log1p(overlap),
        np.log1p(np.maximum(sizes[a], sizes[b]) / np.maximum(1, np.minimum(sizes[a], sizes[b]))),
        overlap / np.maximum(1, low), overlap / np.maximum(1, high),
        np.log1p(co_use), co_use / np.maximum(1, np.minimum(quote_support[a], quote_support[b])),
    ]).astype(np.float32)


def degree_pressure(left, right, size):
    degree = np.bincount(left, minlength=size) + np.bincount(right, minlength=size)
    typical = max(1, np.log1p(np.median(degree)))
    return np.maximum(1, np.sqrt(np.log1p(degree) / typical))


def density_partition(size, left, right, weights, reference, pressure):
    ig.set_random_number_generator(random.Random(555))
    graph = ig.Graph(n=size, edges=np.column_stack([left, right]))
    communities = graph.community_leiden(objective_function="CPM", weights=weights, node_weights=pressure,
                                         resolution=reference, n_iterations=4)
    return np.asarray(communities.membership, dtype=np.int32)


def community_features(membership, left, right, weights, uses):
    count = np.bincount(membership).astype(np.float64)
    inside = membership[left] == membership[right]
    community = membership[left[inside]]
    edges = np.bincount(community, minlength=len(count))
    relatedness = np.bincount(community, weights=weights[inside], minlength=len(count))
    observed = pair_support(edge_keys(left[inside], right[inside]), uses)
    utterances = np.bincount(community, weights=observed > 0, minlength=len(count))
    return np.column_stack([
        2 * edges / np.maximum(count * (count - 1), 1),
        relatedness / np.maximum(edges, 1),
        utterances / np.maximum(edges, 1),
    ]).astype(np.float32)


def cluster_uses(nodes, examples, rates, training, lexical, vectors_model, learned=None):
    tfidf, vectors, boundaries = representations(nodes, examples, vectors_model)
    print(f"{tfidf.nnz:,} sparse text features", flush=True)
    profiles = normalize(np.log1p(rates).sum(axis=2))
    terms = nodes["term"].to_list()
    possible, shared, same_utterance, quote_support, phones = propose_edges(nodes, examples)
    direct_edges = len(possible)
    possible = np.union1d(possible, contextual_edges(terms, vectors, profiles))
    added_edges = len(possible) - direct_edges
    print(f"{nodes.height:,} expression uses, {len(possible):,} candidate relationships"
          f" ({added_edges:,} inferred from context and timing)", flush=True)
    sizes = nodes["n"].to_numpy()
    sources = nodes["sources"].list.len().to_numpy()
    peaks = np.argmax(profiles, axis=1)
    def features(left, right):
        return link_features(left, right, terms, sizes, sources, tfidf, vectors, profiles,
                             shared, same_utterance, quote_support, phones, peaks)
    left, right = unpack_edges(possible)
    pressure = degree_pressure(left, right, nodes.height)
    same, different = [], []
    if learned is None:
        same, different = relation_examples(training, lexical, examples, nodes, possible)
        labelled = np.vstack([same, different])
        predictor = LogisticRegression(C=0.8, max_iter=300, random_state=405)
        trained = features(*labelled.T)
        judgement = np.r_[np.ones(len(same), dtype=np.int8), np.zeros(len(different), dtype=np.int8)]
        predictor.fit(trained, judgement)
        probability = predictor.predict_proba(trained)[:, 1] / pressure[labelled].prod(axis=1)
        precision, recall, thresholds = precision_recall_curve(judgement, probability)
        value = 1.49 * precision[:-1] * recall[:-1] / np.maximum(1e-8, 0.49 * precision[:-1] + recall[:-1])
        reference = float(thresholds[np.argmax(value)])
        learned = predictor, reference
    predictor, reference = learned
    if not len(possible):
        return (np.arange(nodes.height, dtype=np.int32), vectors, boundaries,
                np.zeros((nodes.height, 3), dtype=np.float32), learned, {"links": 0})
    weights = np.empty(len(possible), dtype=np.float32)
    for base in range(0, len(possible), 48_000):
        stop = min(len(possible), base + 48_000)
        a, b = left[base:stop], right[base:stop]
        weights[base:stop] = predictor.predict_proba(features(a, b))[:, 1]
    # Penalize unsupported pairs inside a cluster. Modularity gave a high
    # reward to sparse chains through frequent words even when their uses varied.
    membership = density_partition(nodes.height, left, right, weights, reference, pressure)
    cohesion = community_features(membership, left, right, weights, same_utterance)
    print(f"{membership.max() + 1:,} communities, {len(same):,} grounded same-phenomenon pairs; density {reference:.4f}", flush=True)
    return membership, vectors, boundaries, cohesion, learned, {
        "links": len(possible), "context_links": added_edges, "same_pairs": len(same),
        "different_pairs": len(different), "density": reference,
    }
