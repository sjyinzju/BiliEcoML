"""Learn latent text contexts from independently drawn weekly samples."""

from __future__ import annotations

import argparse
import logging
import re
import unicodedata

import numpy as np

URL = re.compile(r"https?://[^\s　]+", re.I)
HAN = re.compile(r"[\u3400-\u9fff]")
SEPARATORS = re.compile(r"[\s，,。！？!?；;：:、/|\[\]【】《》「」]+")


def normalized(text):
    return unicodedata.normalize("NFKC", text).lower().translate({9: None, 0x200b: None, 0xfeff: None})


def word_tokens(text):
    import jieba

    return [
        token for token in jieba.lcut(URL.sub(" ", normalized(text)), HMM=True)
        if any(ch.isalnum() or unicodedata.category(ch) == "So" for ch in token)
    ]


def configure_text_cache(run):
    import jieba

    jieba.setLogLevel(logging.WARN)
    jieba.dt.tmp_dir = str(run.base)


def unit(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-12)


def cluster(run):
    """Learn local latent contexts from the independent text reservoir."""
    from collections import defaultdict

    import polars as pl
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from threadpoolctl import threadpool_limits

    from processing.trend_corpus import read_json, write_json

    output = run.work / "semantic_candidates.json"
    if output.exists():
        result = read_json(output)
        if result.get("signature") == run.signature:
            return result
    configure_text_cache(run)
    spec = run.cfg["discovery"]["semantic"]
    by_quarter = defaultdict(list)
    for month in run.months:
        by_quarter[(int(month[:4]), (int(month[5:]) - 1) // 3 + 1)].append(month)
    topics, summary = [], []
    for (year, quarter), months in sorted(by_quarter.items()):
        frame = pl.concat([
            pl.read_parquet(run.corpus / f"{month}.semantic.parquet").with_columns(pl.lit(month).alias("month"))
            for month in months
        ]).unique(subset=["bvid", "channel", "text"], maintain_order=True)
        text = frame["text"].to_list()
        tag = f"{year}Q{quarter}"
        if len(text) < spec["min_cluster_size"]:
            continue
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2,
                                     max_features=45000, sublinear_tf=True, dtype=np.float32)
        weighted = vectorizer.fit_transform(text)
        if min(weighted.shape) < 2:
            continue
        with threadpool_limits(limits=4):
            latent = unit(TruncatedSVD(n_components=min(spec["dimensions"], weighted.shape[1] - 1),
                                       random_state=293).fit_transform(weighted))
            groups = MiniBatchKMeans(n_clusters=max(2, len(text)//spec["target_cluster_size"]),
                                     batch_size=1024, n_init=3, random_state=293).fit_predict(latent)
        sparse_words = TfidfVectorizer(tokenizer=word_tokens, token_pattern=None, ngram_range=(1, 3),
                                       min_df=2, sublinear_tf=True, max_features=45000)
        words = sparse_words.fit_transform(text)
        names = sparse_words.get_feature_names_out()
        before = len(topics)
        for label in np.unique(groups):
            members = np.flatnonzero(groups == label)
            if len(members) < spec["min_cluster_size"]:
                continue
            center = unit(latent[members].mean(axis=0))
            distance = latent[members] @ center
            # Medoid/quartile sampling retains contexts that use other words.
            ordered = members[np.argsort(-distance)]
            pick = ordered[np.linspace(0, len(ordered) - 1, num=min(len(ordered), spec["distinct_bv_examples"]),
                                       dtype=int)]
            assignments = frame[members].group_by("month", "region", "channel").len()
            coeff = np.asarray(words[members].mean(axis=0)).ravel()
            accepted = []
            for index in np.argsort(-coeff):
                if coeff[index] <= 0 or len(accepted) >= 16:
                    break
                term = re.sub(r"(?<=[\u3400-\u9fff]) | (?=[\u3400-\u9fff])", "", names[index])
                if 2 <= len(term) <= 24 and not any(old in term or term in old for old in accepted):
                    accepted.append(term)
            topics.append({"id": f"S{tag}-{label:03d}", "terms": accepted, "size": len(members),
                           "strata": assignments.to_dicts(), "examples": frame[pick].to_dicts()})
        summary.append({"quarter": tag, "independent_documents": len(text), "groups": len(topics) - before})
        print(f"Latent context {tag}: {len(text):,} raw documents, {len(topics)-before:,} clusters", flush=True)
    result = {"signature": run.signature, "method": "char_tfidf_truncated_svd_minibatch_kmeans",
              "topics": topics, "quarters": summary}
    write_json(output, result)
    return result


if __name__ == "__main__":
    from processing.trend_corpus import Run
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("cluster",))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    cluster(Run(args.preset))
