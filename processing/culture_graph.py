"""Learn relations between observed uses and organize their expression families."""

from array import array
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
from numba import njit
from pypinyin import lazy_pinyin
from rapidfuzz import process
from rapidfuzz.distance import Indel
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.preprocessing import normalize

from processing.culture_corpus import reply_body, text_expr, words
from processing.culture_supervision import POSITIVE, lexical_matches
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
                  .with_columns(pl.col("date").dt.year().alias("year"))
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
                # Keep the first direct use, even when another channel repeats it later.
                .sort(["literal", "date", "order"], descending=[True, False, False])
                .unique(["node", "bvid", "text"], keep="first").with_columns(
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


def embedding_center(model):
    return np.average(model.vectors, axis=0, weights=model.expandos["count"]).astype(np.float32)


@njit
def add_context_vectors(words_by_quote, owners, stops, embeddings, background, size):
    """Average the distinct words in each masked quote before pooling by expression."""
    width = embeddings.shape[1]
    vectors = np.zeros((size, width), dtype=np.float32)
    readings = np.zeros(size, dtype=np.int32)
    value = np.zeros(width, dtype=np.float32)
    start = 0
    for stop in stops:
        owner = owners[start]
        value.fill(0)
        for i in range(start, stop):
            value += embeddings[words_by_quote[i]]
        value /= np.float32(stop - start)
        value -= background
        length = np.sqrt(np.dot(value, value))
        if length:
            vectors[owner] += value / length
            readings[owner] += 1
        start = stop
    return vectors, readings


def representations(nodes, examples, vectors_model):
    original = nodes["term"].to_list()
    # Keep the lexical shape and masked context as separate representations.
    embeddings = vectors_model.vectors
    background = embedding_center(vectors_model)
    vocabulary = vectors_model.key_to_index
    boundaries = np.zeros((len(original), 6), dtype=np.float32)
    tokens, owners, stops = array("I"), array("I"), array("I")
    for node, utterances in examples.group_by("node").agg("norm").iter_rows():
        term = original[node]
        uses = list(dict.fromkeys(utterances))
        left, right = Counter(), Counter()
        for utterance in uses:
            masked = utterance.replace(" ", "").replace(term, " ")
            indices = {vocabulary[w] for w in words(masked) if w in vocabulary}
            if indices:
                tokens.extend(indices)
                owners.extend([node] * len(indices))
                stops.append(len(tokens))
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
    token_ids, node_ids = np.asarray(tokens), np.asarray(owners)
    vectors, readings = add_context_vectors(token_ids, node_ids, np.asarray(stops), embeddings, background, len(original))
    norm = np.einsum("ij,ij->i", vectors, vectors)
    many = readings > 1
    r = readings[many].astype(np.float64)
    boundaries[many, 4] = (norm[many] - r) / (r * (r - 1))
    boundaries[:, 5] = np.log1p(readings)
    # Keep singleton n-grams: discarding them makes two rare phrases with one
    # common fragment identical, particularly on supervised subgraphs.
    shape = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), dtype=np.float32).fit_transform(original)
    counts = csr_matrix((np.ones(len(tokens), dtype=np.float32), (node_ids, token_ids)),
                        shape=(len(original), len(vocabulary)))
    context = TfidfTransformer(sublinear_tf=True).fit_transform(counts)
    shape.sort_indices()
    context.sort_indices()
    return (shape, context), normalize(vectors), boundaries


@njit
def sparse_cosines(a, b, data, indices, ptr):
    output = np.zeros(len(a), dtype=np.float32)
    for k, (i, j) in enumerate(zip(a, b)):
        p, q = ptr[i], ptr[j]
        while p < ptr[i + 1] and q < ptr[j + 1]:
            if indices[p] < indices[q]:
                p += 1
            elif indices[q] < indices[p]:
                q += 1
            else:
                output[k] += data[p] * data[q]
                p += 1
                q += 1
    return output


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
        if len(term) >= 4:
            front, back = term[:3], term[-3:]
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
        # Allow one chance neighbour per form under the sampled background.
        # A rare shared span can connect two uses from very different scenes.
        quantile = 1.0 - 1.0 / (len(nodes) - 1)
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


def variation_slots(forms):
    """Group spellings differing at one position without comparing every pair."""
    term, slot = pl.col("term"), pl.col("slot")
    key = pl.struct(slot, term.str.head(slot).alias("before"), term.str.slice(slot + 1).alias("after"))
    return (forms.filter(pl.col("letters") >= 4)
            .with_columns(pl.int_ranges(0, "letters").alias("slot")).explode("slot")
            .with_columns(key.hash().alias("key")))


def propose_edges(nodes, examples):
    term_nodes = defaultdict(list)
    sounds = defaultdict(list)
    labels = nodes["term"].to_list()
    phonetic = []
    for i, term in enumerate(labels):
        term_nodes[term].append(i)
        pron = pronunciation(term)
        phonetic.append(pron)
        if len(term) >= 2:
            sounds[pron].append(i)
    proposals = []
    for collection in (term_nodes, sounds):
        proposals.append(np.fromiter(((a << 32) | b for values in collection.values()
                                     for a, b in combinations(values, 2)), dtype=np.uint64))
    origin = nodes.select("node", pl.col("sources").alias("use")).explode("use").drop_nulls()
    shared = common_uses(origin, nodes.height)
    print(f"{len(shared[0]):,} repeated origins", flush=True)
    quoted = examples.filter("literal").select("node", pl.col("order").alias("use")).unique()
    # A literal co-use in the same utterance is more specific than a shared video.
    repeated = quoted.filter(pl.len().over("use") > 1)
    same_utterance = common_uses(repeated, nodes.height)
    print(f"{len(same_utterance[0]):,} repeated literal co-uses", flush=True)
    proposals.extend([shared[0], same_utterance[0]])
    def containment():
        for node, term in enumerate(labels):
            for width in range(max(3, (len(term) + 1) // 2), len(term)):
                parts = {term[i:i + width] for i in range(len(term) - width + 1)}
                # A longer variant may add a particle inside the phrase.
                if width >= 4 and width == len(term) - 1:
                    parts.update(term[:i] + term[i + 1:] for i in range(1, width))
                for part in parts:
                    for other in term_nodes.get(part, ()):
                        yield (min(node, other) << 32) | max(node, other)

    proposals.append(np.fromiter(containment(), dtype=np.uint64))
    forms = nodes.lazy().select("node", "term", pl.col("term").str.len_chars().alias("letters"))
    keys = (variation_slots(forms).select("node", "key")
            .filter(pl.len().over("key") > 1).collect(engine="streaming"))
    slots = keys.join(keys, on="key").filter(pl.col("node") < pl.col("node_right"))
    proposals.append(edge_keys(slots["node"].to_numpy(), slots["node_right"].to_numpy()))
    return np.unique(np.concatenate(proposals)), shared, same_utterance, phonetic


def relation_examples(training, lexical, examples, nodes, reviewed):
    """Resolve labelled uses on nominated nodes. A split family is not itself a synonym set."""
    hosts = defaultdict(set)
    target = {bvid for row in training for bvid in row["bvids"]}
    for node, bvid in examples.filter(pl.col("bvid").is_in(sorted(target))).select("node", "bvid").iter_rows():
        hosts[node].add(bvid)
    terms = nodes["term"].to_list()
    volumes = nodes["n"].to_numpy()
    families = defaultdict(set)
    positive = set()
    for row in training:
        sources = set(row["bvids"])
        grounded = []
        for i, score in lexical[row["id"]].items():
            term = terms[i]
            witnessed = sum(term in text for text in row["witnesses"])
            explicit = term in row["aliases"]
            if score < 0.94 or not (sources & hosts[i] or witnessed >= 2 or (explicit and witnessed)):
                continue
            families[i].add(row["family"])
            if row["label"] in POSITIVE and explicit:
                grounded.append(i)
        positive.update(ordered_pair(a, b) for a, b in combinations(grounded, 2) if terms[a] != terms[b])
    labelled = {i: next(iter(group)) for i, group in families.items() if len(group) == 1}
    pairs = {edge: True for edge in positive if all(i in labelled for i in edge)}
    # A judgement concerns the observed uses in its period. The same words
    # in a later window need not have the same relation.
    index = defaultdict(list)
    for i, term in enumerate(terms):
        index[term].append(i)
    periods = nodes.select("start", "end", "window").rows()
    manual = set()
    for row in reviewed:
        stamp = row["period"]
        first, last = ((stamp + "-01", stamp + "-12") if len(stamp) == 4 else (stamp, stamp))
        left, right = index[row["left"]], index[row["right"]]
        if not left or not right:
            continue

        def rank(edge):
            a, b = edge
            active = sum(periods[i][0] <= last and periods[i][1] >= first for i in edge)
            gap = sum(abs(int(periods[i][0][:4]) - int(stamp[:4])) for i in edge)
            return (active == 2, periods[a][2] == periods[b][2], active, -gap,
                    min(volumes[a], volumes[b]), max(volumes[a], volumes[b]))

        # Some reviews name the year the parent first appeared, before
        # the shorter variant was nominated. Use one closest shared episode.
        a, b = max(((i, j) for i in left for j in right), key=rank)
        key = ordered_pair(a, b)
        pairs[key] = row["same"]
        manual.add(key)
    return pairs, manual, labelled


def relation_observations(work, windows, inventory, terms):
    """Use the actual nominated forms, including spans recovered from quoted text."""
    nodes, history, samples = [], [], []
    # A recovered clause can only come from a nominated substring.
    # Restrict the training join without changing the graph's full inventory.
    fragments = {s[a:b] for s in terms for a in range(len(s)) for b in range(a + 2, len(s) + 1)}
    inventory = inventory.filter(pl.col("term").is_in(sorted(fragments)))
    offset = 0
    for k, period in enumerate(windows):
        labels, uses, quotes = collect_uses(period, work, inventory.filter(pl.col("month").is_in(period)))
        chosen = labels.filter(pl.col("term").is_in(terms))
        key = chosen.select("node").with_row_index("index", offset=offset)

        def subset(frame):
            return frame.join(key, on="node").drop("node").rename({"index": "node"})

        nodes.append(subset(chosen).with_columns(pl.lit(k, dtype=pl.Int32).alias("window")))
        history.append(subset(uses))
        samples.append(subset(quotes))
        offset += key.height
        del labels, uses, quotes
    return tuple(pl.concat(parts, how="vertical_relaxed") for parts in (nodes, history, samples))


def relation_samples(nodes, history, examples, months, exposures, training, w2v, reviewed, adoption):
    """Train on the dated uses of checked pairs and their actual neighbours."""
    nodes = nodes.sort("node")
    pairs, manual, labelled = relation_examples(training, lexical_matches(nodes, training),
                                                examples, nodes, reviewed)
    rates, _ = usage_rates(nodes, history, months, exposures)
    profiles = normalize(np.log1p(rates).sum(axis=2))
    text, vectors, boundaries = representations(nodes, examples, w2v)
    terms = nodes["term"].to_list()
    volumes = nodes["n"].to_numpy()
    proposed, shared, _, phones = propose_edges(nodes, examples)
    proposed = np.union1d(proposed, contextual_edges(terms, vectors, profiles))
    for i, j in zip(*unpack_edges(proposed)):
        if i in labelled and j in labelled and labelled[i] != labelled[j] and terms[i] != terms[j]:
            pairs.setdefault((i, j), False)
    # Also learn from the closest competing labelled phrase, not arbitrary negatives.
    ids = {}
    for i in sorted(labelled, key=volumes.__getitem__):
        ids[terms[i]] = i
    ids = list(ids.values())
    rivals = (text[0][ids] @ text[0][ids].T).toarray()
    for i, row in zip(ids, rivals):
        for j in np.argsort(-row):
            if row[j] <= 0:
                break
            if labelled[ids[j]] != labelled[i]:
                pairs.setdefault(ordered_pair(i, ids[j]), False)
                break

    # A pair may recur at many dates. Keep each labelled observation, giving
    # equal total training mass to each pair of expressions in train_links.
    explicit = {tuple(sorted((terms[i], terms[j]))) for i, j in manual}
    observations, edges, labels, checked = [], [], [], []
    for (i, j), same_family in sorted(pairs.items(), key=lambda item: sorted(terms[i] for i in item[0])):
        key = tuple(sorted((terms[i], terms[j])))
        reviewed_pair = (i, j) in manual
        if not reviewed_pair and key in explicit:
            continue
        observations.append((i, j))
        edges.append(key)
        labels.append(same_family)
        checked.append(reviewed_pair)
    x = link_features(*np.asarray(observations).T, terms, volumes, text, vectors, profiles,
                      shared, adoption, phones, boundaries)
    return x, np.asarray(labels), np.asarray(checked), edges


def adoption_signal(moments):
    return moments["sum_context"].to_numpy() / np.sqrt(np.maximum(moments["square_context"].to_numpy(), 1e-12))


def pooled_inputs(nodes, observations, frequency, vectors_model):
    text, vectors, boundaries = representations(nodes, observations, vectors_model)
    shared = common_uses(observations.select("node", "use").unique(), len(nodes))
    rates = np.zeros((len(nodes), frequency["window"].max() + 1), dtype=np.float32)
    rates[frequency["node"].to_numpy(), frequency["window"].to_numpy()] = np.log1p(frequency["n"].to_numpy())
    return (text, vectors, normalize(rates, copy=False), shared, adoption_signal(nodes),
            list(map(pronunciation, nodes["term"])), boundaries)


def pooled_samples(nodes, examples, usage, reviewed, vectors_model):
    """Represent full-period judgements with the same literal uses and window profiles as inference."""
    groups = (nodes.select("term", "n").hstack(usage.select("sum_context", "square_context"))
              .group_by("term").sum().sort("term").with_row_index("node"))
    ids = dict(groups.select("term", "node").iter_rows())
    present = [(ids[r["left"]], ids[r["right"]], r["same"]) for r in reviewed
               if r["left"] in ids and r["right"] in ids]
    if not present:
        return None
    left, right, labels = map(np.asarray, zip(*present))
    key = (nodes.select(pl.col("node").alias("old"), "term", "window", "n")
           .join(groups.select("node", "term"), on="term"))
    frequency = key.group_by("node", "window").agg(pl.sum("n"))
    observations = (examples.filter("literal").select(pl.col("node").alias("old"), "norm",
                                                      pl.col("bvid").hash().alias("use"))
                    .join(key.select("old", "node"), on="old").drop("old").unique())
    inputs = pooled_inputs(groups, observations, frequency, vectors_model)
    terms = groups["term"].to_list()
    features = link_features(left, right, terms, groups["n"].to_numpy(), *inputs)
    return features, labels, [tuple(sorted((terms[i], terms[j]))) for i, j in zip(left, right)]


def train_links(x, y, checked, edges, pooled):
    local = len(y)
    if pooled is not None:
        features, targets, keys = pooled
        x = np.vstack((x, features))
        y = np.r_[y, targets]
        checked = np.r_[checked, np.ones_like(targets)]
        edges = edges + keys
    # Equal total weight for each pair, with all connected forms held out together.
    net = ig.Graph.TupleList([edge for edge, use in zip(edges, checked | y) if use])
    group = dict(zip(net.vs["name"], net.connected_components().membership))
    first = {e: i for i, e in enumerate(edges)}
    ids = np.array([i for i in first.values() if checked[i]])
    families = np.array([group[edges[i][0]] for i in ids])
    counts = Counter(edges)
    mass = np.array([1.0 / counts[e] for e in edges])
    weights = mass * np.where(checked, 2.0, 1.0)
    model = RandomForestClassifier(n_estimators=160, min_samples_leaf=2, random_state=405, n_jobs=4)
    splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=405)
    probability = np.zeros(len(y))
    for _, hold in splits.split(x[ids], y[ids], families):
        excluded = set(families[hold])
        train = [i for i, (a, b) in enumerate(edges) if group.get(a) not in excluded and group.get(b) not in excluded]
        test = [i for i, (a, _) in enumerate(edges) if checked[i] and group[a] in excluded]
        model.fit(x[train], y[train], sample_weight=weights[train])
        probability[test] = model.predict_proba(x[test])[:, 1]
    model.fit(x, y, sample_weight=weights)
    # A mistaken bridge can absorb a whole background topic. Fit the
    # separation on held-out families, with equal cost per class.
    dated = checked & (np.arange(len(y)) < local)
    false_positive, hit, threshold = roc_curve(y[dated], probability[dated], sample_weight=mass[dated])
    best = np.argmax(hit - false_positive)
    reference = float(threshold[best])
    accepted = dated & (probability >= reference)
    accuracy = np.average(y[accepted], weights=mass[accepted])
    unique = y[list(first.values())]
    counts = dict(same_pairs=int(unique.sum()), different_pairs=int((~unique).sum()),
                  reviewed_same=int(y[ids].sum()), reviewed_different=int((~y[ids]).sum()),
                  held_out_recall=float(hit[best]), held_out_precision=float(accuracy))
    # Choose the cross-window cost from predictions for wholly unseen families.
    # Extra opportunities to merge across the archive call for higher precision.
    counts["pooled_density"] = None
    if pooled is not None and targets.any() and not targets.all():
        precision, recall, points = precision_recall_curve(targets, probability[local:])
        eligible = np.flatnonzero((points >= reference) & (precision[:-1] >= 0.90))
        counts.update(pooled_same=int(targets.sum()), pooled_different=int((~targets).sum()))
        if len(eligible):
            k = eligible[0]
            counts.update(pooled_density=float(points[k]), pooled_precision=float(precision[k]),
                          pooled_recall=float(recall[k]))
    print("Relation training", counts, "density", reference, flush=True)
    return model, reference, counts


def pair_support(keys, known):
    pairs, counts = known
    if not len(pairs):
        return np.zeros(len(keys), dtype=np.float32)
    slots = np.minimum(np.searchsorted(pairs, keys), len(pairs) - 1)
    return np.where(pairs[slots] == keys, counts[slots], 0)


def link_features(a, b, terms, volumes, text, embeddings, profiles, shared, adoption, phones, boundaries):
    ta, tb = [terms[i] for i in a], [terms[i] for i in b]
    pa, pb = [phones[i] for i in a], [phones[i] for i in b]
    same_shape = process.cpdist(ta, tb, scorer=Indel.normalized_similarity)
    same_sound = process.cpdist(pa, pb, scorer=Indel.normalized_similarity)
    keys = edge_keys(a, b)
    overlap = pair_support(keys, shared)
    shape, context = (sparse_cosines(a, b, mat.data, mat.indices, mat.indptr) for mat in text)
    # Keep direction. A clipped fragment and a productive shorter form can
    # have the same character overlap with an expansion but opposite usage.
    la, lb = np.asarray([len(t) for t in ta]), np.asarray([len(t) for t in tb])
    swap = (la > lb) | ((la == lb) & (volumes[a] > volumes[b]))
    short, long = np.where(swap, b, a), np.where(swap, a, b)
    small, large = np.log1p(volumes[short]), np.log1p(volumes[long])
    complete = boundaries[:, 0] + boundaries[:, 2]
    return np.column_stack([
        shape, np.einsum("ij,ij->i", embeddings[a], embeddings[b]),
        np.einsum("ij,ij->i", profiles[a], profiles[b]), same_shape, same_sound,
        np.minimum(la, lb) / np.maximum(la, lb), np.log1p(np.minimum(la, lb)),
        np.sqrt(np.maximum(0, context)),
        (small - large) / (small + large),
        # A full span and its nested short form rarely share an exact quote.
        # Use the weaker side's masked context to distinguish a generic parent.
        np.log1p(overlap), np.minimum(adoption[a], adoption[b]),
        complete[short], complete[long],
        np.fromiter((x in y or y in x for x, y in zip(ta, tb)), np.float32),
        small,  # A very frequent short form may have many unrelated ordinary uses.
    ]).astype(np.float32)


def relative_degree(left, right, size):
    degree = np.bincount(left, minlength=size) + np.bincount(right, minlength=size)
    typical = max(1, np.log1p(np.median(degree)))
    return np.maximum(1, np.log1p(degree) / typical)


def density_partition(size, left, right, weights, reference, pressure, *, discount_unobserved=False):
    ig.set_random_number_generator(random.Random(555))
    graph = ig.Graph(n=size, edges=np.column_stack([left, right]))
    if discount_unobserved:
        # Charge the full density cost for every pair the edge model assessed.
        # Two uses of the same expression need not share their own proposal.
        # Estimate coverage from closed neighbour triples in this window.
        closure = graph.transitivity_undirected()
        if 0 < closure < 1:
            weights = weights - (1 - closure) * reference * pressure[left] * pressure[right]
            reference *= closure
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


def completed_forms(nodes, examples):
    """Recover the part clipped by the longest-match scan from repeated literal contexts."""
    terms = nodes["term"].to_list()
    available = set(terms)
    completed = terms.copy()
    readings = examples.filter("literal").group_by("node").agg(pl.col("norm").unique())
    for node, values in readings.iter_rows():
        if len(values) < 3:
            continue
        term = terms[node]
        spans = []
        for text in values:
            left, found, right = text.partition(term)
            if found:
                spans.append((left.rsplit(" ", 1)[-1], right.split(" ", 1)[0]))
        # A one-sided 95% lower bound must still favour the completion over the fragment.
        minimum = (len(values) + 1.645 * math.sqrt(len(values))) / 2
        if minimum >= len(spans):
            continue
        # Only follow a continuation shared by a majority of distinct literal contexts.
        prefix = suffix = ""
        while True:
            sides = Counter()
            for left, right in spans:
                if len(left) > len(prefix):
                    sides[0, left[-len(prefix) - 1]] += 1
                if len(right) > len(suffix):
                    sides[1, right[len(suffix)]] += 1
            if not sides:
                break
            (side, char), hits = max(sides.items(), key=lambda item: (item[1], item[0]))
            if hits <= minimum:
                break
            if side:
                suffix += char
            else:
                prefix = char + prefix
            spans = [(l, r) for l, r in spans if l.endswith(prefix) and r.startswith(suffix)]
            form = prefix + term + suffix
            if form in available:
                completed[node] = form
    return pl.Series("term", completed)


def score_links(nodes, left, right, predictor, text, vectors, profiles, shared, adoption, phones, boundaries):
    terms = nodes["term"].to_list()
    volumes = nodes["n"].to_numpy()
    weights = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(left), 48_000):
        part = slice(start, start + 48_000)
        pairs = link_features(left[part], right[part], terms, volumes, text, vectors, profiles,
                              shared, adoption, phones, boundaries)
        weights[part] = predictor.predict_proba(pairs)[:, 1]
    return weights


def linked_communities(size, left, right, weights, predictor, reference):
    # Count competing plausible meanings, not rejected background neighbours.
    strong = weights >= reference
    pressure = relative_degree(left[strong], right[strong], size) ** 0.25

    def evidence(probability):
        return -np.log1p(-np.minimum(probability, 1 - 0.5 / len(predictor.estimators_)))

    return density_partition(size, left, right, evidence(weights), evidence(reference),
                             pressure, discount_unobserved=True)


def pooled_communities(nodes, observations, frequency, left, right, vectors_model, learned):
    """Finish Leiden coarsening with the same predictor on full-period use profiles."""
    predictor, _, counts = learned
    reference = counts["pooled_density"]
    if reference is None:
        return np.arange(len(nodes), dtype=np.int32)
    inputs = pooled_inputs(nodes, observations, frequency, vectors_model)
    weights = score_links(nodes, left, right, predictor, *inputs)
    return linked_communities(len(nodes), left, right, weights, predictor, reference)


def cluster_uses(nodes, examples, rates, vectors_model, learned, adoption):
    tfidf, vectors, boundaries = representations(nodes, examples, vectors_model)
    print(f"{tfidf[0].nnz:,} sparse text features", flush=True)
    profiles = normalize(np.log1p(rates).sum(axis=2))
    terms = nodes["term"].to_list()
    possible, shared, same_utterance, phones = propose_edges(nodes, examples)
    direct_edges = len(possible)
    possible = np.union1d(possible, contextual_edges(terms, vectors, profiles))
    added_edges = len(possible) - direct_edges
    print(f"{nodes.height:,} expression uses, {len(possible):,} candidate relationships"
          f" ({added_edges:,} inferred from context and timing)", flush=True)

    left, right = unpack_edges(possible)
    predictor, reference, counts = learned
    if not len(possible):
        return (np.arange(nodes.height, dtype=np.int32), vectors, boundaries,
                np.zeros((nodes.height, 3), dtype=np.float32), (left, right, np.empty(0, np.float32)), {"links": 0})
    weights = score_links(nodes, left, right, predictor, tfidf, vectors, profiles, shared, adoption, phones, boundaries)
    membership = linked_communities(nodes.height, left, right, weights, predictor, reference)
    cohesion = community_features(membership, left, right, weights, same_utterance)
    print(f"{membership.max() + 1:,} communities, {counts['same_pairs']:,} learned same-phenomenon pairs; density {reference:.4f}", flush=True)
    margin = (weights - reference) / max(1 - reference, np.finfo(np.float32).eps)
    return membership, vectors, boundaries, cohesion, (left, right, margin), {
        "links": len(possible), "context_links": added_edges, **counts, "density": reference,
    }
