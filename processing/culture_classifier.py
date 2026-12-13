"""Learn one phenomenon-level binary decision from observed adoption."""

from collections import Counter, defaultdict
from functools import lru_cache
import re

from ahocorasick_rs import BytesAhoCorasick
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.stats import norm, rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from processing.culture_corpus import match_utf8_documents, reply_body, text_expr
from processing.culture_graph import STATS
from processing.culture_observations import USE_CUES, archive_counts, scan_cluster_examples
from processing.culture_supervision import LABELS, POSITIVE, metrics


# The first two columns measure absolute activity, followed by four relative-rate columns.
RELATIVE_ACTIVITY = slice(2, 6)


def entropy(weights, axis):
    p = weights / np.maximum(1, weights.sum(axis=axis, keepdims=True))
    return -(p * np.log(np.maximum(p, 1e-15))).sum(axis=axis)


def temporal_features(x):
    logged = np.log1p(x)
    appearing = (x > 0).sum(axis=1)
    total, peak = x.sum(axis=1), x.max(axis=1)
    average = total / np.maximum(1, appearing)
    rise = np.diff(logged, axis=1, prepend=logged[:, :1])
    return np.column_stack([logged.max(axis=1), np.log1p(total), np.log1p(average),
                            peak / np.maximum(1, total), rise.max(axis=1), -rise.min(axis=1),
                            np.log1p(peak / np.maximum(0.01, average)), entropy(x, 1), appearing / x.shape[1]])


def feature_matrix(nodes, history, membership, rates, totals, vectors):
    n = int(membership.max()) + 1
    group = pl.DataFrame({"cluster": np.arange(n, dtype=np.int32)})
    records = (history.with_columns(pl.Series("cluster", membership[history["node"].to_numpy()]))
               .group_by("cluster", "channel").agg(pl.col(STATS).cast(pl.UInt64).sum()))
    stats, volumes = [], []
    for channel in ("video", "comment", "danmaku"):
        local = group.join(records.filter(pl.col("channel") == channel).drop("channel"), on="cluster", how="left")
        local = local.sort("cluster").fill_null(0)
        count = local["records"].to_numpy().astype(np.float32)
        volumes.append(count)
        features = ("hosts", "origins", "shapes", "direct", "copies", "quoted", "days", "length",
                    "standalone", "direct_quoted", *(f"usage_{i}" for i in range(len(USE_CUES))))
        stats.append(local.select(features).to_numpy().astype(np.float32) / np.maximum(count, 1)[:, None])
    volume = np.stack(volumes, axis=1)
    raw = np.zeros((n, totals.shape[1], 2), dtype=np.float32)
    rate = np.zeros_like(raw)
    np.maximum.at(raw, membership, totals)
    np.maximum.at(rate, membership, rates)
    absolute = np.log1p(np.c_[raw.sum(axis=1), rate.max(axis=1), rate.sum(axis=1)])
    shape = (nodes.with_columns(pl.Series("cluster", membership),
                                pl.col("term").str.len_chars().alias("letters"),
                                pl.col("term").str.count_matches(r"\p{N}").alias("digits"),
                                pl.struct(pl.col("term").str.head(2).alias("starts"),
                                          pl.col("term").str.tail(2).alias("ends")).alias("frame"))
             .group_by("cluster").agg(
                 pl.col("year").sort_by("n", descending=True).first(),
                 pl.col("term").n_unique().log1p().alias("forms"), pl.col("frame").n_unique().log1p().alias("frames"),
                 pl.col("letters").max().alias("longest"),
                 (pl.col("n") * pl.col("letters")).sum().truediv(pl.col("n").sum()).alias("length"),
                 (pl.col("n") * pl.col("digits") / pl.col("letters")).sum().truediv(pl.col("n").sum()).alias("numeric"),
                 pl.col("n").max().log1p().alias("main"),
                 (pl.col("n").max() / pl.col("n").sum()).alias("core_share"),
                 pl.col("metadata", "search").sum().log1p(), pl.col("gain", "support").max().log1p())
             .sort("cluster"))
    vector_weight = np.log1p(nodes["n"].to_numpy())
    context = np.zeros((n, vectors.shape[1]), dtype=np.float32)
    np.add.at(context, membership, vectors * vector_weight[:, None])
    context /= np.maximum(1, np.bincount(membership, weights=vector_weight, minlength=n))[:, None]
    yearly = shape["year"].to_numpy()
    percentiles = np.zeros_like(absolute)
    # Keep the absolute scale and encode how unusual it was for that period.
    for year in set(yearly):
        slots = np.flatnonzero(yearly == year)
        percentiles[slots] = rankdata(absolute[slots], axis=0) / len(slots)
    matrix = np.column_stack([absolute, percentiles, temporal_features(rate[:, :, 0]),
                              temporal_features(rate[:, :, 1]), np.log1p(np.sqrt(rate.prod(axis=2)).sum(axis=1)),
                              np.log1p(volume), volume / np.maximum(1, volume.sum(axis=1))[:, None], entropy(volume, 1),
                              shape.drop("cluster", "year").to_numpy(), np.linalg.norm(context, axis=1),
                              *stats, context])
    return matrix.astype(np.float32)


def engagement_features(store, months, examples, membership, size):
    views = pl.col("view_count").cast(pl.Float64)
    snapshots = (pl.concat([store.scan("stats", month=month) for month in months]).group_by("bvid").agg(
        views.sort_by("date").last().clip(0).log1p().alias("reach"),
        (views.sort_by("date").last() - views.sort_by("date").first()).clip(0).log1p().alias("growth"),
        (pl.col("share_count").sort_by("date").last() / views.sort_by("date").last().replace(0, None)).alias("sharing"),
        (pl.col("like_count").sort_by("date").last() / views.sort_by("date").last().replace(0, None)).alias("approval"),
        (pl.col("date").n_unique() > 1).alias("serial"),
    ))
    videos = examples.filter(pl.col("channel") == "video").select("node", "bvid")
    representative = videos.with_columns(pl.Series("cluster", membership[videos["node"].to_numpy()])).drop("node").unique()
    results = (representative.lazy().join(snapshots, on="bvid", how="left").group_by("cluster").agg(
        pl.col("reach", "growth", "sharing", "approval").mean(),
        pl.col("reach").is_not_null().mean().alias("observed_stats"),
        pl.col("serial").fill_null(False).mean().alias("observed_change"),
    ))
    return (pl.LazyFrame({"cluster": np.arange(size, dtype=np.int32)}).join(results, on="cluster", how="left")
            .sort("cluster").drop("cluster").fill_null(0.0).collect(engine="streaming").to_numpy().astype(np.float32))


# Use the context outside the expression. A title explaining or imitating a
# named phrase is more informative than an occurrence of the cue inside it.
EXPLANATION = ("是什么梗", "什么梗", "是啥梗", "这个梗", "原梗", "梗百科", "梗指南", "梗科普", "梗的由来",
               "玩梗", "热梗", "名梗", "空耳", "全网都在", "火遍全网", "爆火", "为什么火", "火出圈")
IMITATION = ("跟风", "跟个风", "我也来", "复刻", "翻跳", "模仿", "仿拍", "描改")


def adoption_examples(store):
    cues = EXPLANATION + IMITATION + ("梗",)
    for table, field in (("videos", "title"), ("interactions", "text")):
        for path in sorted(store._partition_paths(table)):
            content = pl.col(field)
            if table == "interactions":
                content = reply_body(content, pl.col("content_type"))
            yield (pl.scan_parquet(path).filter(pl.col(field).str.contains_any(cues))
                   .select("bvid", text_expr(content).alias("caption"), pl.lit(path.stem).alias("month"))
                   .filter(pl.col("caption").str.contains_any(cues)).collect(engine="streaming"))


def citation_uses(documents, vocabulary):
    # Search only previously observed forms. An explanation can appear after
    # the burst that nominated a phrase or use different punctuation.
    matches = pl.col("caption").str.extract_many(vocabulary.to_list(), overlapping=True).list.unique()
    hits = documents.with_columns(matches.alias("term")).explode("term").drop_nulls("term").lazy()
    left, right = pl.col("left"), pl.col("right")
    split = pl.col("caption").str.split_exact(pl.col("term"), 1).struct
    hits = (hits.with_columns(split.field("field_0").str.tail(6).alias("left"),
                              split.field("field_1").str.head(6).alias("right"))
            .select("term", "bvid", "month", pl.col("caption").str.replace_all("[a-z0-9]+", "0").hash().alias("frame"),
                    (right.str.contains(r"^(?:是|的|到底|什么|啥|这个|这|个|又是){0,3}梗")
                     | left.str.contains(r"(?:梗百科|梗指南|热梗|名梗|什么梗|玩梗|空耳)$")).alias("reference"),
                    (left.str.contains("梗") | right.str.contains("梗")).alias("mentioned"),
                    (left.str.contains_any(IMITATION) | right.str.contains_any(IMITATION)).alias("adopted"))
            .filter(pl.any_horizontal("reference", "mentioned", "adopted"))
            .sort("month", "bvid").unique(["term", "frame"], keep="first"))
    return hits.drop("frame").collect(engine="streaming")


def adoption_features(mapping, size, documents):
    terms = mapping.select("term").unique().filter(~pl.col("term").str.contains_any(EXPLANATION + IMITATION))
    hits = pl.concat([citation_uses(documents, part["term"]) for part in terms.iter_slices(400_000)])
    signals = ("reference", "mentioned", "adopted")
    # A mention belongs to the nearest observed use of that spelling, once.
    def month(field):
        return (pl.col(field).str.head(4).cast(pl.Int32) * 12 + pl.col(field).str.tail(2).cast(pl.Int32))

    months = hits.select("term", "month").unique().lazy()
    assigned = (months.join(mapping.lazy().select("term", "start", "end", "cluster", "n"), on="term")
                .with_columns(pl.max_horizontal(0, month("start") - month("month"),
                                                month("month") - month("end")).alias("distance"))
                .group_by("term", "month").agg(
                    pl.col("cluster").sort_by(["distance", "n", "cluster"], descending=[False, True, False]).first()))
    cited = (hits.lazy().join(assigned, on=["term", "month"]).group_by("cluster", "bvid").agg(pl.col(*signals).any())
             .group_by("cluster").agg(pl.sum(*signals)).collect(engine="streaming"))
    measures = np.zeros((size, 3), dtype=np.float32)
    measures[cited["cluster"].to_numpy()] = cited.drop("cluster").to_numpy()
    scale = np.bincount(mapping["cluster"].to_numpy(), weights=mapping["n"].to_numpy(), minlength=size)
    return np.c_[np.log1p(measures), np.log1p(measures / np.sqrt(1 + scale[:, None]))].astype(np.float32)


def training_instances(matches):
    by_cluster = defaultdict(list)
    for row in matches:
        if row["cluster"] is not None:
            by_cluster[row["cluster"]].append(row)
    cases = []
    for _, group in sorted(by_cluster.items()):
        # A review of this exact cluster, grounded in its BVs, is more
        # specific than a workbook family projected from shared words.
        reviewed = [row for row in group if row.get("source") in ("feedback", "cluster")]
        group = reviewed or group
        if not reviewed and len({r["family"] for r in group}) != 1:
            continue
        if len({r["label"] in POSITIVE for r in group}) == 1:
            cases.append(max(group, key=lambda r: r["aligned_score"]))
    return cases


def project_contexts(texts, matcher, idf):
    # Scan all fitted character n-grams once. The separator is outside the
    # normalized alphabet, so matches cannot cross from one use to another.
    _, rows, hits = match_utf8_documents(texts, matcher, overlapping=True)
    counts = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, hits[:, 0])),
                        shape=(len(texts), len(idf)))
    counts.data *= idf[counts.indices]
    return normalize(counts, copy=False)


def masked_text(frame):
    """Keep the phrase's grammatical position, including clause and title boundaries."""
    contexts = []
    for text, term in frame.select("norm", "term").iter_rows():
        left, anchor, right = text.partition(term)
        if not anchor:
            left, anchor, right = text.replace(" ", "").partition(term)
        if not anchor:
            contexts.append("")
            continue
        before = left[-8:] if len(left) > 8 else "^" + left
        after = right[:8] if len(right) > 8 else right + "$"
        contexts.append(re.sub(r"\d+", "0", before + "§" + after))
    return contexts


def learn_usage_context(training, examples):
    """Learn the meaning of surrounding text from dated, literal uses only."""
    cases = [(term, row["year"], row["family"], row["label"])
             for row in training for term in row["aliases"]
             if (row.get("source") and term == row["name"])
             or any(term in text for text in row["witnesses"])]
    lookup = pl.LazyFrame(cases, schema=["term", "year", "family", "label"], orient="row")
    reference = (examples.lazy().with_columns(pl.col("date").dt.year().alias("year"))
                 .join(lookup, on=["term", "year"])
                 .group_by("family", "label", "norm").agg(
                     pl.col("term").sort_by([pl.col("term").str.len_chars(), "term"],
                                            descending=[True, False]).first())
                 .sort("family", "label", "norm").collect(engine="streaming"))
    contexts = masked_text(reference)
    by_family_text = defaultdict(list)
    for family, context in zip(reference["family"], contexts):
        by_family_text[family].append(context)
    # Each family contributes one document to vocabulary and IDF.
    grams = TfidfVectorizer(analyzer="char", ngram_range=(2, 3)).build_analyzer()
    tfidf = TfidfVectorizer(
        analyzer=lambda document: (gram for context in document.split("\x01") for gram in grams(context)),
        min_df=3, dtype=np.float32,
    )
    tfidf.fit(["\x01".join(documents) for documents in by_family_text.values()])
    recorded = tfidf.transform(contexts)
    matcher = BytesAhoCorasick([gram.encode() for gram in tfidf.get_feature_names_out()])
    idf = tfidf.idf_
    family_ids = reference["family"].to_numpy()
    labels = reference["label"].to_numpy()
    by_family = defaultdict(list)
    class_counts = np.zeros((len(LABELS), recorded.shape[1]), dtype=np.float32)
    masses = []
    for family, label in reference.select("family", "label").unique().sort("family", "label").iter_rows():
        observed = (family_ids == family) & (labels == label)
        profile = np.asarray(recorded[observed].mean(axis=0)).ravel()
        label_index = LABELS.index(label)
        by_family[family].append((label_index, profile))
        class_counts[label_index] += profile
        masses.append(profile.sum())
    prior = max(np.finfo(np.float32).eps, np.median(masses))

    @lru_cache(maxsize=24)
    def context_weights(leave_out=()):
        counts = class_counts
        if leave_out:
            counts = class_counts.copy()
            for family in leave_out:
                for label_index, profile in by_family[family]:
                    counts[label_index] -= profile
            np.maximum(counts, 0, out=counts)
        background = counts.sum(axis=0) + prior / counts.shape[1]
        background /= background.sum()
        conditional = (counts + prior * background) / (counts.sum(axis=1, keepdims=True) + prior)
        # The binary contrast pools all subtypes. A context unique to a small
        # negative subtype should not win a six-way maximum by construction.
        pooled = np.stack((counts[:-2].sum(axis=0), counts[-2:].sum(axis=0)))
        smoothed = pooled + prior * background
        probability = smoothed / smoothed.sum(axis=1, keepdims=True)
        precision = 1.0 / np.sqrt((1.0 / smoothed).sum(axis=0))
        contrast = np.log(probability[1] / probability[0]) * precision
        return np.vstack([np.log(conditional / background), contrast]).astype(np.float32)

    families = defaultdict(set)
    for term, _, family, _ in cases:
        families[term].add(family)
    return {t: tuple(sorted(ids)) for t, ids in families.items()}, context_weights, matcher, idf


def usage_blocks(work, forms, size):
    """Bound joins by complete communities, keeping all their examples together."""
    for start in range(0, size, 1_200_000):
        end = min(start + 1_200_000, size)
        selected = pl.Series("cluster", np.arange(start, end, dtype=np.int32))
        subset = forms.filter(pl.col("cluster").is_between(start, end, closed="left"))
        yield start, end, subset, scan_cluster_examples(work, clusters=selected)


USAGE_LABELS = tuple(f"affinity_{i}" for i in range(len(LABELS)))
USAGE_MOMENTS = (*USAGE_LABELS, "sum_context", "square_context", "top_context", "title_sum",
                 "title_square", "observed", "titles")


def project_uses(quotes, terms, learned):
    """Project each literal use once, before a spelling can bridge different uses."""
    families, weights_for, matcher, idf = learned
    weights = weights_for()
    totals = {name: np.zeros(len(terms), dtype=np.float32) for name in USAGE_MOMENTS}
    totals["top_context"].fill(-np.inf)
    held = {i: families[term] for i, term in enumerate(terms) if term in families}
    held_ids = np.fromiter(held, dtype=np.uint32)
    rows = (quotes.filter("literal").select("node", "term", "norm", "channel")
            .unique(["node", "norm", "channel"]).sort("node"))
    for part in rows.collect_batches(chunk_size=48_000, engine="streaming"):
        projection = project_contexts(masked_text(part), matcher, idf)
        similarity = projection @ weights.T
        ids = part["node"].to_numpy()
        for node in np.unique(ids[np.isin(ids, held_ids)]):
            chosen = ids == node
            similarity[chosen] = projection[chosen] @ weights_for(held[node]).T
        compare = similarity[:, -1]
        title = (part["channel"] == "video").to_numpy()
        for name, column in zip(USAGE_LABELS, similarity.T):
            np.add.at(totals[name], ids, column)
        np.add.at(totals["sum_context"], ids, compare)
        np.add.at(totals["square_context"], ids, compare ** 2)
        np.maximum.at(totals["top_context"], ids, compare)
        np.add.at(totals["title_sum"], ids[title], compare[title])
        np.add.at(totals["title_square"], ids[title], compare[title] ** 2)
        np.add.at(totals["observed"], ids, 1)
        np.add.at(totals["titles"], ids[title], 1)
    return pl.DataFrame(totals)


def adoption_signal(moments):
    return moments["sum_context"].to_numpy() / np.sqrt(np.maximum(moments["square_context"].to_numpy(), 1e-12))


def opposing_uses(left, right):
    return (left * right < 0) & (np.minimum(np.abs(left), np.abs(right)) > norm.ppf(0.95))


def usage_senses(forms):
    """Split an expression only where a change in the direction of adoption is sustained."""
    ordered = forms.sort("expression", "window")
    terms = ordered["expression"].to_numpy()
    windows = ordered["window"].to_numpy()
    starts = np.flatnonzero(np.r_[True, terms[:-1] != terms[1:]])
    counts = np.diff(np.r_[starts, len(terms)])

    def sides(column):
        cumulative = ordered[column].to_numpy().cumsum(dtype=np.float64)
        prior = np.r_[0, cumulative[starts[1:] - 1]]
        total = np.r_[prior[1:], cumulative[-1]]
        return cumulative - np.repeat(prior, counts), np.repeat(total, counts) - cumulative

    before, after = sides("title_sum")
    left, right = sides("titles")
    left_square, right_square = sides("title_square")
    # Opposing usage on both sides establishes a change. Locate it where
    # the difference in mean usage explains the most variation.
    boundary = np.r_[(terms[:-1] == terms[1:]) & (windows[:-1] != windows[1:]), False]
    valid = boundary & (left > 0) & (right > 0)
    magnitude = abs(before * right - after * left) / np.sqrt(np.maximum(left * right, 1))
    reversal = valid & (before * after < 0)
    evidence = np.minimum(abs(before) / np.sqrt(np.maximum(left_square, 1e-12)),
                          abs(after) / np.sqrt(np.maximum(right_square, 1e-12)))
    changed = np.maximum.reduceat(np.where(reversal, evidence, 0), starts) > norm.ppf(0.95)
    strength = np.where(reversal, magnitude, 0)
    strongest = np.repeat(np.maximum.reduceat(strength, starts), counts)
    cut = np.repeat(changed, counts) & (strength == strongest)
    first = np.minimum.reduceat(np.where(cut, windows, windows.max()), starts)
    return ordered.select("expression", "cluster", "share", "window", "specificity").with_columns(
        pl.Series("sense", windows > np.repeat(first, counts)))


def usage_context_features(work, groups):
    moments = [name for name in USAGE_MOMENTS if name not in ("top_context", "title_square")]
    moments = (pl.scan_parquet(work / "membership.parquet")
               .group_by("cluster", "term").agg(pl.sum("n", *moments), pl.max("top_context"))
               .sort(["cluster", "n", "term"], descending=[False, True, False])
               .collect(engine="streaming"))
    forms = moments.select("cluster", "term").with_row_index("form")
    size = len(forms)
    total = moments.select(USAGE_LABELS).to_numpy()
    contrast_sum, contrast_square, title_sum, count, title_count = (
        moments[name].to_numpy() for name in ("sum_context", "square_context", "title_sum", "observed", "titles"))
    contrast_top = moments["top_context"].to_numpy(writable=True)
    # Compare a variant with the leading form using the observed contexts.
    # Opposing directions must both exceed one-sided sampling noise. A direct
    # quotation containing the full anchor is still an instance of the phrase.
    cluster = forms["cluster"].to_numpy()
    leading = np.flatnonzero(np.r_[True, np.diff(cluster) != 0])
    signal = adoption_signal(moments)
    anchor = signal[leading][cluster]
    opposing = opposing_uses(anchor, signal)
    different = forms.filter(opposing).with_columns(
        forms["term"].gather(leading[cluster[opposing]]).alias("primary"))
    embedded = pl.col("term").str.contains(pl.col("primary"), literal=True)
    latin = pl.col("primary").str.contains(r"^[a-z0-9]|[a-z0-9]$")
    excluded = different.filter(~embedded | latin)
    retain = np.ones(size, dtype=bool)
    retain[excluded["form"].to_numpy()] = False
    owner = cluster[retain]

    def pool(values):
        return np.bincount(owner, weights=values[retain], minlength=groups)

    count, title_count = pool(count), pool(title_count)
    contrast_sum, contrast_square, title_sum = pool(contrast_sum), pool(contrast_square), pool(title_sum)
    total = np.stack([pool(column) for column in total.T], axis=1)
    contrast_top[~retain] = -np.inf
    contrast_top = np.maximum.reduceat(contrast_top, leading)
    covered = np.maximum(1, count)
    mean = contrast_sum / covered
    variance = np.maximum(0, contrast_square / covered - mean ** 2)
    signals = np.column_stack([total / covered[:, None], mean, np.sqrt(variance),
                               np.where(count, contrast_top, 0), title_sum / np.maximum(1, title_count)])
    return signals.astype(np.float32), excluded.select("cluster", "term")


def source_spread_features(examples, size):
    video = pl.col("channel") == "video"
    sources = examples.group_by("cluster", "bvid").agg(
        video.any().alias("video"), (~video).any().alias("reply"),
        pl.col("category").filter(video & pl.col("category").ne("")).first(),
    )
    reach = sources.group_by("cluster").agg(
        pl.len().log1p().alias("work_support"),
        ((~pl.col("video") & pl.col("reply")).sum() / pl.col("reply").sum().clip(lower_bound=1)).alias("new_hosts"),
        (pl.col("category").is_not_null().sum() / pl.col("video").sum().clip(lower_bound=1)).alias("category_coverage"),
    )
    share = pl.col("amount") / pl.col("amount").sum().over("cluster")
    spread = (sources.drop_nulls("category").group_by("cluster", "category").len(name="amount")
              .with_columns(share.alias("share")).group_by("cluster").agg(
                  pl.len().log1p().alias("category_count"),
                  (-(pl.col("share") * pl.col("share").log()).sum()).alias("category_entropy"),
                  pl.col("share").max().alias("largest_category")))
    return (pl.LazyFrame({"cluster": np.arange(size, dtype=np.int32)}).join(reach, on="cluster", how="left")
            .join(spread, on="cluster", how="left").sort("cluster").drop("cluster").fill_null(0.0)
            .collect(engine="streaming").to_numpy().astype(np.float32))


def title_independence_features(examples, size):
    """Measure concentration of directly observed title forms across works."""
    titles = (examples.filter((pl.col("channel") == "video") & pl.col("literal"))
              .select("cluster", "bvid", pl.col("norm").str.replace_all(" ", "")
                      .str.replace_all(r"\p{N}+", "0").hash(seed=971).alias("shape"))
              .unique(["cluster", "bvid"]).group_by("cluster", "shape").len(name="hosts"))
    hosts = pl.col("hosts").cast(pl.Float64)
    observed = hosts.sum()
    measures = titles.group_by("cluster").agg(
        observed.log1p().alias("represented_video_hosts"),
        pl.len().log1p().alias("distinct_title_forms"),
        (observed ** 2 / (hosts ** 2).sum()).log1p().alias("effective_title_forms"),
        ((hosts * (hosts - 1)).sum() / (observed * (observed - 1) + 2)).alias("duplicate_title_probability"),
        (hosts.max() / observed).alias("largest_title_share"),
    )
    slots = pl.LazyFrame({"cluster": np.arange(size, dtype=np.int32)})
    return (slots.join(measures, on="cluster", how="left").sort("cluster")
            .drop("cluster").fill_null(0.0).collect(engine="streaming").to_numpy().astype(np.float32))


def variant_spread_features(mapping, size):
    forms = (mapping.lazy().group_by("cluster", "term").agg(pl.col("n").sum(), pl.col("window").n_unique())
             .with_columns(pl.col("term").sort_by(["n", "term"], descending=[True, False])
                           .first().over("cluster").alias("anchor")))
    distinct = ~(pl.col("term").str.contains(pl.col("anchor"), literal=True)
                 | pl.col("anchor").str.contains(pl.col("term"), literal=True))
    use = pl.col("n").filter(distinct).sum()
    measures = forms.group_by("cluster").agg(
        distinct.sum().log1p().alias("distinct_forms"),
        use.log1p().alias("variant_activity"),
        (use / pl.col("n").sum().clip(1)).alias("variant_share"),
        pl.col("window").filter(distinct).max().log1p().alias("variant_periods"),
    )
    return (pl.LazyFrame({"cluster": np.arange(size, dtype=np.int32)}).join(measures, on="cluster", how="left")
            .sort("cluster").drop("cluster").fill_null(0.0).collect(engine="streaming").to_numpy().astype(np.float32))


def temporal_anchors(mapping):
    return (mapping.lazy().group_by("cluster").agg(
        pl.struct("term", "year").sort_by(["n", "term", "year"], descending=[True, False, False]).first().alias("form")
    ).unnest("form"))


def archive_temporal_features(store, inventory, mapping, size, *, background):
    """Compare the complete community trajectory with its leading expression's background."""
    videos, replies = (archive_counts(store, table) for table in ("videos", "interactions"))
    months = sorted(videos)
    exposure = pl.LazyFrame({"month": months, "video_total": [videos[m] for m in months],
                             "reply_total": [replies.get(m, 0) for m in months]})
    def monthly_rates(frame):
        return (frame.select("term", "month", "title", "interaction").join(exposure, on="month")
                .with_columns(pl.col("month").str.slice(0, 4).cast(pl.Int32).alias("year"),
                              (100_000 * pl.col("title").cast(pl.Float32) / pl.col("video_total").clip(1)).alias("v"),
                              (100_000 * pl.col("interaction").cast(pl.Float32) / pl.col("reply_total").clip(1)).alias("i")))

    usage = monthly_rates(pl.scan_parquet(inventory))
    anchors = temporal_anchors(mapping).collect(engine="streaming").lazy()
    history = monthly_rates(background.join(anchors.select("term").unique(), on="term", how="semi"))
    annual = (history.group_by("term", "year").agg(
        pl.col("v").sum().alias("annual_v"), pl.col("i").sum().alias("annual_i"),
        pl.col("v").max().alias("peak_v"), pl.col("i").max().alias("peak_i"),
        (pl.col("title") > 0).sum().alias("active_v"), (pl.col("interaction") > 0).sum().alias("active_i"),
    ).with_columns(pl.col("annual_v", "annual_i", "active_v", "active_i").sum().over("term").name.suffix("_all"),
                   pl.col("peak_v", "peak_i").max().over("term").name.suffix("_all")))
    attributes = []
    for channel in ("v", "i"):
        year, total = (pl.col(f"annual_{channel}{suffix}") for suffix in ("", "_all"))
        peak, history_peak = (pl.col(f"peak_{channel}{suffix}") for suffix in ("", "_all"))
        life = pl.col(f"active_{channel}_all")
        attributes.extend([
            year.log1p().alias(f"relative_{channel}"),
            (year / total.clip(0.01)).alias(f"annual_share_{channel}"),
            (peak / history_peak.clip(0.01)).alias(f"peak_share_{channel}"),
            (peak / year.clip(0.01)).alias(f"burst_{channel}"),
            life.log1p().alias(f"months_{channel}"),
            (total / life.clip(1)).log1p().alias(f"background_{channel}"),
        ])
    background = anchors.join(annual, on=["term", "year"], how="left").select("cluster", *attributes)
    periods = mapping.lazy().select("cluster", "term", "start", "end").unique()
    monthly = (usage.join(periods, on="term")
               .filter(pl.col("month").is_between(pl.col("start"), pl.col("end")))
               .group_by("cluster", "month").agg(pl.col("v", "i").max())
               .filter((pl.col("v") + pl.col("i")) > 0)
               .with_columns((pl.col("month").str.slice(0, 4).cast(pl.Int32) * 12
                              + pl.col("month").str.slice(5, 2).cast(pl.Int32)).alias("position")))
    time = pl.col("position")
    video_rate, reply_rate = pl.col("v"), pl.col("i")
    span = (time.max() - time.min() + 1).clip(1)
    trajectory = monthly.group_by("cluster").agg(
        pl.len().log1p().alias("observed_months"),
        (pl.len() / span).alias("continuity"),
        (video_rate.max() / video_rate.sum().clip(0.01)).alias("video_concentration"),
        (reply_rate.max() / reply_rate.sum().clip(0.01)).alias("reply_concentration"),
        (video_rate * reply_rate).sqrt().sum().log1p().alias("joint_activity"),
        ((time.sort_by(video_rate + reply_rate, descending=True).first() - time.min()) / span).alias("peak_position"),
    )
    data = pl.LazyFrame({"cluster": np.arange(size, dtype=np.int32)})
    return (data.join(background, on="cluster", how="left").join(trajectory, on="cluster", how="left")
            .sort("cluster").drop("cluster").fill_null(0.0).collect(engine="streaming").to_numpy().astype(np.float32))


def contextual_features(work, mapping, context, *, store, inventory, background):
    size = len(context)
    sources, titles, histories = [], [], []
    for start, end, subset, quotes in usage_blocks(work, mapping, size):
        examples = (quotes.join(subset.select("cluster", "term").lazy(), on=["cluster", "term"], how="semi")
                    .with_columns(pl.col("cluster") - start))
        sources.append(source_spread_features(examples, end - start))
        titles.append(title_independence_features(examples, end - start))
        histories.append(archive_temporal_features(
            store, inventory, subset.with_columns(pl.col("cluster") - start), end - start, background=background))
    return np.c_[context, np.vstack(sources), variant_spread_features(mapping, size), np.vstack(histories),
                 np.vstack(titles), adoption_features(mapping, size, pl.concat(list(adoption_examples(store))))]


def classify(structured, contextual, matches, population):
    cases = training_instances(matches)
    ids = np.array([row["cluster"] for row in cases], dtype=np.int32)
    labels = [row["label"] for row in cases]
    counts = Counter(labels)
    y = np.array([kind in POSITIVE for kind in labels])
    # Keep workbook and field positives represented. Negative judgements
    # concentrate on high-volume errors, so partially correct their sampling
    # odds using the size distribution of all observed candidate groups.
    weights = np.asarray([counts[kind] ** -0.5 for kind in labels])
    field = np.asarray([bool(row.get("source")) for row in cases])
    for source in np.unique(field[y]):
        positive = y & (field == source)
        weights[positive] /= weights[positive].sum()
    size = np.rint(np.log1p(population)).astype(np.int32)
    background = np.bincount(size)
    sampled = size[ids[~y]]
    weights[~y] = np.sqrt(background[sampled] / np.bincount(sampled)[sampled])
    for group in (y, ~y):
        weights[group] *= np.count_nonzero(~y) / weights[group].sum()
    data = np.c_[structured[ids], contextual[ids]]
    forest = RandomForestClassifier(n_estimators=360, n_jobs=5, max_samples=1.0,
                                    random_state=3111, oob_score=True)
    forest.fit(data, y, sample_weight=weights)
    # Store the positive vote and its trend component together. Each observation
    # traverses each tree once, including the subtype calculation.
    is_trend = np.array([kind == "潮流" for kind in labels])
    votes = []
    for tree, drawn in zip(forest.estimators_, forest.estimators_samples_):
        positive = drawn[y[drawn]]
        ids_in_tree = tree.apply(data[positive])
        count = np.bincount(ids_in_tree, minlength=tree.tree_.node_count)
        trends = np.bincount(ids_in_tree, weights=is_trend[positive], minlength=len(count))
        values = tree.tree_.value[:, 0, :]
        probability = values[:, 1] / values.sum(axis=1)
        votes.append(np.c_[probability, probability * trends / np.maximum(1, count)].astype(np.float32))
    scores = np.empty(len(structured), dtype=np.float32)
    classes = np.empty(len(structured), dtype=bool)
    for offset in range(0, len(structured), 48_000):
        stop = min(len(structured), offset + 48_000)
        projected = np.ascontiguousarray(np.c_[structured[offset:stop], contextual[offset:stop]], dtype=np.float32)
        sums = np.zeros((len(projected), 2), dtype=np.float32)
        for tree, table in zip(forest.estimators_, votes):
            sums += table[tree.apply(projected, check_input=False)]
        scores[offset:stop] = sums[:, 0] / len(votes)
        classes[offset:stop] = 2 * sums[:, 1] > sums[:, 0]
    return scores, np.where(classes, "潮流", "热梗"), (forest, votes), dict(counts)


def choose_cutoff(validation, scores, training, forest, calibration=None):
    # Use held-out trees for actual open candidates, including formerly high-scoring errors.
    cases = training_instances(training)
    out_of_bag = {row["cluster"]: float(p) for row, p in zip(cases, forest.oob_decision_function_[:, 1])}
    points = [(out_of_bag[row["cluster"]], row["label"] in POSITIVE) for row in cases if row.get("source")]
    judged = {r["cluster"]: out_of_bag.get(r["cluster"], float(scores[r["cluster"]]))
              for r in validation if r["cluster"] is not None}
    # In a stratified audit, each judgement represents population / sample
    # size candidates. Hard cases alone cannot estimate deployment precision.
    bands = defaultdict(list)
    for row in calibration or ():
        bands[row["floor"]].append(row)
    if bands:
        observed = set(bands)
        points = [(floor, row["positive"], row["population"] / len(sample))
                  for floor, sample in bands.items() for row in sample]
    else:
        observed = set(judged.values()) | {p for p, _ in points}
        points = [(p, y, 1) for p, y in points]
    trials = []
    for boundary in observed:
        result = metrics(validation, judged, boundary)
        precision, recall = result["precision"] or 0.0, result["recall"] or 0.0
        if points:
            proposed = [(y, w) for p, y, w in points if p >= boundary]
            estimate = sum(y * w for y, w in proposed) / max(1, sum(w for _, w in proposed))
            precision = estimate if bands else min(precision, estimate)
            method = "calibration" if bands else "case_oob"
            result[f"{method}_precision"] = estimate
            result[f"{method}_selected"] = len(proposed)
        balance = 1.49 * precision * recall / max(1e-12, 0.49 * precision + recall)
        # Maximize coverage at the required precision when a population
        # sample is available. A single correct hard case is not a work point.
        eligible = bool(bands) and precision >= 0.90
        trials.append(((eligible, -boundary if eligible else balance, recall, precision), boundary, result))
    _, boundary, result = max(trials)
    return boundary, result, judged


def candidates_table(mapping, scores, kind, cutoff):
    keyed = pl.DataFrame({"cluster": np.arange(len(scores), dtype=np.int32), "score": scores, "type": kind})
    return mapping.join(keyed.filter(pl.col("score") >= cutoff), on="cluster")
