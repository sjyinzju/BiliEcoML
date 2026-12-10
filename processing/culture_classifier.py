"""Train one phenomenon-level Random Forest on features measured from raw use."""

from collections import Counter, defaultdict
import re

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2

from processing.culture_corpus import compact
from processing.culture_observations import example_group, profiles
from processing.culture_supervision import POSITIVE, metrics


USAGE_CUES = (
    ("模仿", "改编", "二创", "接梗", "鬼畜", "仿拍", "空耳", "配音"),
    ("挑战", "同款", "打卡", "变装", "复刻", "自制", "跟跳", "教程"),
    ("正片", "合集", "录播", "演唱会", "饭拍", "直播回放", "预告", "全场"),
    ("通报", "正式发布", "发布会", "获奖", "夺冠", "开播", "上线", "新闻"),
)


def entropy(items):
    if not items:
        return 0.0
    values = np.array(list(Counter(items).values()), dtype=float)
    values /= values.sum()
    return float(-np.dot(values, np.log(values)))


def rate_shape(rate):
    total = np.sum(rate)
    if total == 0:
        return [0.0] * 5
    active = rate[rate > 0]
    smooth = np.log1p(rate)
    residual = np.diff(smooth)
    return [
        float(np.max(smooth)), float(np.log1p(total)), float(np.max(rate) / total),
        float(np.log1p(np.max(rate) / max(0.01, float(np.median(active))))),
        float(np.max(np.abs(residual))) if len(residual) else 0.0,
    ]


def feature_matrix(mapping, observations, examples, months, exposures, history):
    aliases = defaultdict(list)
    for cluster, term, salience in mapping.filter(~pl.col("contextual")).select("cluster", "term", "salience").iter_rows():
        aliases[cluster].append((term, salience))
    n = max(aliases) + 1
    grouped = example_group(examples, "cluster")
    periods = defaultdict(list)
    for row in observations.iter_rows(named=True):
        periods[row["cluster"]].append(row)
    video_rate, interaction_rate = profiles(observations.rename({"cluster": "node"}), months, exposures, n)
    structure = []
    contexts = []
    for cluster in range(n):
        term_rank = sorted(set(aliases[cluster]), key=lambda item: (-item[1], -len(item[0]), item[0]))
        expressions = list(dict.fromkeys(term for term, _ in term_rank))
        records = periods[cluster]
        examples_here = grouped[cluster]
        vids = [record for record in examples_here if record["channel"] == "video"]
        context_names = [r["category"] for r in vids if r["category"]]
        sub = re.compile("|".join(re.escape(term) for term in sorted(expressions[:14], key=len, reverse=True)))
        residuals = [sub.sub(" ", r["caption"]).strip()[:145] for r in examples_here]
        positions = []
        left = []
        right = []
        local = []
        present = []
        explicit = []
        for record in examples_here:
            caption = compact(record["caption"])
            match = sub.search(caption)
            if match:
                a, b = match.span()
                positions.append(a / max(1, len(caption)))
                left.append(caption[max(0, a - 4):a])
                right.append(caption[b:b + 4])
                local.append(caption[max(0, a - 12):a] + " " + caption[b:b + 12])
                present.append(caption)
                explicit.append(bool(set(record["text"] or "") & set("「」【】“”《》⚡")))
        contexts.append(" ".join(local + residuals))

        def summed(key):
            return sum((entry[key] or 0) for entry in records)

        def largest(key):
            return max((entry[key] or 0 for entry in records), default=0)

        mentions, video = summed("n"), summed("video")
        unique_forms = sum(not any(term != other and term in other for other in expressions) for term in expressions)
        # Region and title forms come from raw projects, while relative rates use month exposure.
        ratio = lambda a, b: a / max(1, b)
        rest_lengths = [len(r) for r in residuals]
        correlated = np.sqrt(video_rate[cluster] * interaction_rate[cluster])
        baseline = history.get(expressions[0], np.zeros(len(months), dtype=np.float32))
        quarter = max(1, len(baseline) // 4)
        top = np.sort(baseline)[-quarter:]
        usage = [ratio(sum(any(cue in caption for cue in lexicon) for caption in present), len(present))
                 for lexicon in USAGE_CUES]
        structure.append([
            np.log1p(mentions), np.log1p(video), np.log1p(summed("sources")),
            np.log1p(summed("hosts")), np.log1p(largest("sources")),
            np.log1p(summed("video_weight")), np.log1p(summed("interaction_weight")),
            np.log1p(largest("regions")), np.log1p(len(context_names)), entropy(context_names),
            np.log1p(summed("days")), np.log1p(len(records)), np.log1p(largest("days")),
            ratio(video, mentions), ratio(summed("comment"), mentions), ratio(summed("danmaku"), mentions),
            ratio(summed("sources"), video), ratio(summed("title_shapes"), video),
            ratio(summed("direct_video"), video),
            ratio(summed("utterances"), mentions - video), ratio(summed("interaction_hosts"), mentions - video),
            ratio(summed("copies"), mentions), ratio(summed("view_n"), video),
            ratio(summed("view_log"), summed("view_n")), largest("view_max"),
            np.log1p(len(expressions)), np.log1p(unique_forms), max(map(len, expressions)), len(expressions[0]),
            float(np.mean(list(map(len, expressions)))), float(np.std(list(map(len, expressions)))),
            np.log1p(term_rank[0][1]), float(np.mean(rest_lengths)) if rest_lengths else 0.0,
            float(np.std(rest_lengths)) if rest_lengths else 0.0,
            ratio(len(set(residuals)), len(residuals)), entropy([r[:3] for r in residuals if r]),
            ratio(len(positions), len(examples_here)), float(np.mean(positions)) if positions else 0.0,
            float(np.std(positions)) if positions else 0.0, entropy(left), entropy(right),
            ratio(sum(bool(a and b) for a, b in zip(left, right)), len(left)),
            ratio(sum(explicit), len(explicit)), *usage,
            np.count_nonzero(baseline) / len(baseline), np.log1p(np.mean(top)),
            np.log1p(np.median(baseline)), np.log1p(np.sum(baseline)),
            *rate_shape(baseline),
            *rate_shape(video_rate[cluster]), *rate_shape(interaction_rate[cluster]), np.log1p(correlated.sum()),
        ])
    return np.asarray(structure, dtype=np.float32), contexts


def training_instances(matches):
    by_cluster = defaultdict(list)
    for record in matches:
        if record["cluster"] is not None:
            by_cluster[record["cluster"]].append(record)
    clean = [max(bag, key=lambda r: r["aligned_score"]) for bag in by_cluster.values()
             if len({r["family"] for r in bag}) == 1 and len({r["label"] for r in bag}) == 1]
    return sorted(clean, key=lambda row: row["id"])


def classify(structured, contexts, matches, *, text_features=44):
    cases = training_instances(matches)
    y = [row["label"] for row in cases]
    chosen = np.asarray([row["cluster"] for row in cases], dtype=np.int32)
    if text_features:
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=4, max_df=0.87,
                                 max_features=3200, dtype=np.float32)
        values = tfidf.fit_transform([contexts[k] for k in chosen])
        selector = SelectKBest(chi2, k=min(text_features, values.shape[1])).fit(
            values, [label in POSITIVE for label in y])
        lexical = selector.transform(tfidf.transform(contexts)).toarray()
        matrix = np.c_[structured, lexical]
    else:
        tfidf = selector = None
        matrix = structured
    class_counts = Counter(y)
    kinds = Counter(label in POSITIVE for label in class_counts)
    weights = [r.get("fit_weight", 1.0) / (class_counts[label] * kinds[label in POSITIVE])
               for r, label in zip(cases, y)]
    forest = RandomForestClassifier(n_estimators=480, n_jobs=6, max_features=0.65, min_samples_leaf=2,
                                    max_depth=12, random_state=1333)
    forest.fit(matrix[chosen], y, sample_weight=np.asarray(weights) * len(y))
    p = forest.predict_proba(matrix)
    positive = np.array([label in POSITIVE for label in forest.classes_])
    scores = p[:, positive].sum(axis=1)
    kind = forest.classes_[positive][p[:, positive].argmax(axis=1)]
    return scores, kind, (forest, tfidf, selector), dict(class_counts)


def choose_cutoff(validation, scores):
    choices = []
    # The annotation set is case-control. Its apparent precision omits most
    # ordinary proposals, so choose within the high-score band.
    for cut in np.arange(0.90, 0.981, 0.005).round(3):
        result = metrics(validation, scores, cut)
        precision, recall = result["precision"] or 0.0, result["recall"] or 0.0
        merit = 1.25 * precision * recall / (0.25 * precision + recall) if precision + recall > 0 else 0
        choices.append(((precision >= 0.90 and result["true_positive"] >= 3, merit, precision, recall), float(cut), result))
    _, threshold, outcome = max(choices, key=lambda row: row[0])
    return threshold, outcome


def candidates_table(mapping, scores, kind, cutoff):
    return (mapping.with_columns(pl.col("cluster").map_elements(
        lambda id_: float(scores[id_]), return_dtype=pl.Float64).alias("score"))
        .filter(pl.col("score") >= cutoff)
        .with_columns(pl.col("cluster").map_elements(
            lambda id_: str(kind[id_]), return_dtype=pl.String).alias("type")))
