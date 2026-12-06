"""Weakly supervised pair classifier with explicitly held-out BV cases."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import math

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from processing.trend_corpus import Run, read_json, write_json
from processing.trend_graph import community_vector, cues, quarter, reference_set
from processing.trend_semantic import OnnxBge, configure_text_cache, normalized, word_tokens

LABELS = ["same_usage", "conditional_keyword", "related_independent", "unrelated"]
FEATURES = [
    "bge_context_cosine", "skipgram_context_cosine", "token_jaccard", "shared_surface_anchor",
    "other_anchor_mentions", "cooccurrence_excess", "same_quarter", "date_distance_log",
    "same_region", "same_channel", "reuse_cue_overlap", "same_reference", "context_anchor_overlap",
    "monthly_rate_cosine", "shared_observed_months",
]


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def case_features(run, pairs):
    from gensim.models import KeyedVectors

    configure_text_cache(run)
    lexical = read_json(run.work / "lexical_candidates.json")["candidates"]
    anchors = {
        normalized(case[end]["anchor"]) for case in pairs for end in ("left", "right")
    }
    counts = {}
    rates = {}
    for item in lexical:
        if item["term"] not in anchors:
            continue
        for edge in item["cooccurrence"]:
            if edge["term"] in anchors:
                counts[tuple(sorted((item["term"], edge["term"])))] = edge["observed"], edge["expected"]
        monthly = {}
        for source in item["sources"]:
            if source.get("sample_n", 0):
                month = source["month"]
                monthly[month] = max(monthly.get(month, 0.), source["sample_df"] / source["sample_n"])
        rates[item["term"]] = monthly
    del lexical
    vec = KeyedVectors.load(str(run.work / "skipgram.kv"))
    docs = {}
    for case in pairs:
        for endpoint in (case["left"], case["right"]):
            text = normalized(endpoint["text"])
            anchor = normalized(endpoint["anchor"])
            context = text.replace(anchor, " ").strip()
            docs.setdefault((text, anchor), context if context else text)
    keys = list(docs)
    representations = OnnxBge(run).encode([docs[key] for key in keys])
    cache = {
        key: (representation, community_vector(vec, docs[key]), set(word_tokens(docs[key])),
              cues(key[0]), reference_set(key[0]))
        for key, representation in zip(keys, representations)
    }
    records = []
    for case in pairs:
        a, b = case["left"], case["right"]
        at, aa = normalized(a["text"]), normalized(a["anchor"])
        bt, ba = normalized(b["text"]), normalized(b["anchor"])
        ae, aw, ak, ac, ar = cache[at, aa]
        be, bw, bk, bc, br = cache[bt, ba]
        co, expected = counts.get(tuple(sorted((aa, ba))), (0, 0.))
        left_date, right_date = date.fromisoformat(a["date"]), date.fromisoformat(b["date"])
        a_rate, b_rate = rates.get(aa, {}), rates.get(ba, {})
        observed = sorted(a_rate.keys() & b_rate.keys())
        if len(observed) > 1:
            r, s = np.array([a_rate[month] for month in observed]), np.array([b_rate[month] for month in observed])
            profile_agreement = float(np.dot(r, s) / max(np.linalg.norm(r) * np.linalg.norm(s), 1e-12))
        else:
            profile_agreement = 0.
        records.append([
            float(ae @ be), float(aw @ bw), jaccard(ak, bk), float(aa == ba),
            float(ba in at) + float(aa in bt),
            math.log1p(max(0., co - expected)/(1+expected)),
            float(quarter(a["date"][:7]) == quarter(b["date"][:7])),
            math.log1p(abs((left_date-right_date).days)),
            float(a["region"] == b["region"]), float(a["channel"] == b["channel"]),
            jaccard(ac, bc), float(bool(ar & br or a["bvid"].lower() in br or b["bvid"].lower() in ar)),
            float(ba in docs[at, aa]) + float(aa in docs[bt, ba]),
            profile_agreement, math.log1p(len(observed)),
        ])
    return np.array(records, dtype=np.float32)


def run_association(run):
    training = read_json(run.work / "weak_train.json")["pairs"]
    validation = read_json(run.work / "weak_validation.json")["pairs"]
    train_bvs, val_bvs = [
        {pair[end]["bvid"] for pair in cases for end in ("left", "right")}
        for cases in (training, validation)
    ]
    assert not train_bvs & val_bvs
    split = pl.DataFrame({"bvid": sorted(train_bvs | val_bvs)}).with_columns(run.split())
    assert set(split.filter(pl.col("holdout"))["bvid"]) == val_bvs
    y_train = [item["label"] for item in training]
    y_val = [item["label"] for item in validation]
    X = case_features(run, [*training, *validation])
    train, evaluation = X[:len(training)], X[len(training):]
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500, random_state=42))
    model.fit(train, y_train)
    predicted = model.predict(evaluation)
    baseline = [Counter(y_train).most_common(1)[0][0]] * len(y_val)
    score = f1_score(y_val, predicted, labels=LABELS, average="macro", zero_division=0)
    base_score = f1_score(y_val, baseline, labels=LABELS, average="macro", zero_division=0)
    incorrect_merges = [
        case["case"] for case, pred in zip(validation, predicted) if pred == "same_usage" and case["label"] != pred
    ]
    # A successful pair classifier may rank follow-up probes. Each public
    # merge still requires direct, replicated context evidence.
    eligible = set(y_val) == set(LABELS) and score > base_score and not incorrect_merges
    reg = model[-1]
    scaler = model[0]
    report = {
        "labels": LABELS, "weak_training_counts": Counter(y_train), "heldout_counts": Counter(y_val),
        "training_bvs": len(train_bvs), "heldout_bvs": len(val_bvs),
        "heldout_macro_f1": float(score), "most_frequent_class_macro_f1": float(base_score),
        "confusion_matrix": confusion_matrix(y_val, predicted, labels=LABELS).tolist(),
        "false_merge_cases": incorrect_merges, "eligible_for_candidate_triage": eligible,
        "use_in_catalog": "prioritize_context_review" if eligible else "evidence_only",
        "cases": [{**case, "prediction": str(pred)} for case, pred in zip(validation, predicted)],
        "model": {
            "class_order": reg.classes_.tolist(), "features": FEATURES,
            "coefficients": reg.coef_.tolist(), "intercepts": reg.intercept_.tolist(),
            "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
        },
    }
    write_json(run.work / "association.json", report)
    print(f"Association: {len(training)} discovery pairs, {len(validation)} independent BV pairs, "
          f"macro F1={score:.3f}, false merges={len(incorrect_merges)}; {report['use_in_catalog']}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    run_association(Run(args.preset))
