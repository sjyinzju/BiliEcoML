"""Learn whether a documented use of a candidate is an independent adoption."""

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


TRAINING = Path(__file__).with_name("trend_use_training.json")
ACTIVE_USES = frozenset({"active_reuse", "participation"})
COPY_RELATIONS = frozenset({"mechanical", "original"})
EXPLICIT = re.compile(r"二次创作|二创|模仿|挑战|复刻|翻跳|翻唱|改编|填词|改词|仿妆|手势舞|共创|恶搞|接梗|空耳")
LINK = re.compile(r"https?://[^\s\u3400-\u9fff]+|\bbv[a-z0-9]{10}\b|\bav\d+\b")
MENTION = re.compile(r"^回复\s*@[^:：\r\n]+\s*[:：]\s*")
COMPACT = re.compile(r"[^\w]+|_+", re.UNICODE)
CLIP = re.compile(r"转自|转载|搬运|切自|切片|回放|一刀未剪|原片|原视频的片段|完整版收录|原声字幕|原声中字|单曲纯享|油管搬运")
SOURCE = re.compile(r"本家|原曲|原唱|原作|素材(?:来自|来源)|出自|源视频|参考视频")
CREDIT = re.compile(r"作词\s*[:：]|词\s*[:：]|演奏\s*[:：]|配音\s*[:：]|渲染\s*[:：]|编曲\s*[:：]|谱师|调音|手绘|运镜|声源|镜头|自制|重谱|换成")
REACTION = re.compile(r"reaction|乐评|锐评|评价|观后感|第一次看|看完|现场反应|收听|相比|更好听|以前.{0,12}听|播放量|上榜|名场面|花絮|重温|来历|由来")
ORDINARY = re.compile(r"招募|预告|赛况|教学|攻略|注册|直播间|领取|来店|优惠|进店|好物|官方账号|日常更新|版本介绍|官方.{0,12}(?:上线|首发)|第[一二三四五六七八九十\d]+[集期季章话]")
PLAY = re.compile(r"[dD][oO][gG][eE]|滑稽|妙啊|脱单|吃瓜|bushi|狗头|belike|[\w一-龥]{1,14}[:：][“\"「]?")
EXPRESSION = re.compile(r"句式|代入|套[到用进]|把.{1,18}(?:放|替|换|唱|接|填)到|叫做|这不就是|这也太像|不愧是|(?:你|我)说.{1,20}[?:：？]|如果.{1,20}(?:就|那么)")


def normal(text):
    return unicodedata.normalize("NFKC", text or "").casefold()


@lru_cache(maxsize=16384)
def candidate_pattern(candidate):
    plain = COMPACT.sub("", normal(candidate))
    if len(plain) < 2 or len(plain) > 32:
        return None
    return re.compile(r"[\W_]{0,2}".join(map(re.escape, plain)))


def overlap(left, right):
    left, right = COMPACT.sub("", left), COMPACT.sub("", right)
    phrases = {left[i:i + 3] for i in range(len(left) - 2)}
    if not phrases:
        return 0.0
    return sum(phrase in right for phrase in phrases) / len(phrases)


def use_features(row):
    channel = row["channel"]
    body = MENTION.sub("", normal(row["text"]))[:300]
    title = normal(row.get("title"))[:145]
    notes = normal(row.get("description"))[:400]
    tags = row.get("tags") or ""
    tags = normal(" ".join(tags) if isinstance(tags, list) else tags)[:180]
    if channel == "video":
        body = title or body.split("\n", 1)[0]

    pattern = candidate_pattern(row["candidate"])
    host = " ".join((title, notes, tags))
    candidate_in_body = bool(pattern and pattern.search(body))
    candidate_in_title = bool(pattern and pattern.search(title))
    candidate_in_notes = bool(pattern and pattern.search(notes + " " + tags))
    measures = {
        "channel=" + channel: 1,
        "body_length": min(1.0, len(body) / 100),
        "description_length": min(1.0, len(notes) / 170),
        "host_metadata": float(bool(title or notes or tags)),
        "body_link": float(bool(LINK.search(body))),
        "host_link": float(bool(LINK.search(host))),
        "body_candidate": float(candidate_in_body),
        "host_title_candidate": float(candidate_in_title),
        "context_candidate": float(candidate_in_notes),
        "candidate_in_different_host": float(channel != "video" and candidate_in_body and
                                             not (candidate_in_title or candidate_in_notes)),
        "quoted_body": float(any(mark in body for mark in "《「“『\"")),
        "question_body": float("?" in body),
        "exclamation_body": float("!" in body),
        "body_host_overlap": overlap(body, host) if channel != "video" else overlap(body, notes),
    }

    def mask(value):
        if pattern:
            value = pattern.sub(" ", value)
        return EXPLICIT.sub(" ", LINK.sub(" ", value))

    body, title, notes, tags = map(mask, (body, title, notes, tags))
    host = " ".join((title, notes, tags))
    for name, expression in (("source", SOURCE), ("credit", CREDIT), ("clip", CLIP),
                             ("reaction", REACTION), ("ordinary", ORDINARY),
                             ("play", PLAY), ("expression", EXPRESSION)):
        measures["body_" + name] = float(bool(expression.search(body)))
        measures["host_" + name] = float(bool(expression.search(host)))
    measures["credited_new_production"] = float(channel == "video" and bool(CREDIT.search(notes)) and
                                                not bool(CLIP.search(host)))
    measures["quoted_in_reaction"] = float(candidate_in_body and bool(REACTION.search(body + " " + host)))
    measures["role_or_target_beyond_quote"] = float(bool(COMPACT.sub("", body).strip()) and
                                                   bool(EXPRESSION.search(body) or PLAY.search(body)))
    return body, host, measures


class UseModel:
    def __init__(self, features, labels):
        body, host, measures = zip(*features)
        self.body = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        self.host = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        self.measures = DictVectorizer()
        design = hstack((self.body.fit_transform(body), self.host.fit_transform(host),
                         self.measures.fit_transform(measures)), format="csr")
        self.model = LogisticRegression(max_iter=300, C=3).fit(design, labels)
        self.adoption = LogisticRegression(max_iter=300, C=3).fit(design, np.isin(labels, list(ACTIVE_USES)))
        self.threshold = 0.5
        self.audit = {}

    def probabilities(self, features):
        body, host, measures = zip(*features)
        design = hstack((self.body.transform(body), self.host.transform(host),
                         self.measures.transform(measures)), format="csr")
        return self.model.predict_proba(design), self.adoption.predict_proba(design)[:, 1]

    def predict(self, rows):
        if not rows:
            return []
        probabilities, scores = self.probabilities([use_features(row) for row in rows])
        labels = self.model.classes_
        active_classes = np.isin(labels, list(ACTIVE_USES))
        out = []
        for row, values, score in zip(rows, probabilities, scores):
            score = float(score)
            active = score >= self.threshold
            allowed = active_classes if active else ~active_classes
            label = str(labels[allowed][np.argmax(values[allowed])])
            if row.get("source_relation") in COPY_RELATIONS:
                active, score = False, 0.0
                label = "mechanical" if row["channel"] == "video" else "watching"
            elif row["channel"] != "video" and not (row.get("title") or row.get("description") or row.get("tags")):
                active, label = False, "insufficient"
            out.append({"label": label, "active": active, "score": score})
        return out


def calibration_result(actual, scores, threshold):
    accepted = scores >= threshold
    return {"positive": int(actual.sum()), "positive_correct": int((actual & accepted).sum()),
            "negative": int((~actual).sum()), "negative_correct": int((~actual & ~accepted).sum())}


def fit_use_model():
    """Fit on Codex's raw-document judgments, calibrated on unseen phenomena."""
    examples = json.loads(TRAINING.read_text(encoding="utf-8"))["examples"]
    labels = np.array([row["label"] for row in examples])
    groups = np.array([row["candidate"] for row in examples])
    channels = np.array([row["channel"] for row in examples])
    features = [use_features(row) for row in examples]
    actual = np.isin(labels, list(ACTIVE_USES))
    scores = np.zeros(len(examples))
    behavior = np.empty(len(examples), dtype=labels.dtype)
    folds = GroupKFold(n_splits=5)
    for train, test in folds.split(features, labels, groups):
        model = UseModel([features[i] for i in train], labels[train])
        probabilities, scores[test] = model.probabilities([features[i] for i in test])
        classes = model.model.classes_
        behavior[test] = classes[np.argmax(probabilities, axis=1)]

    def operating_point(threshold):
        metrics = calibration_result(actual, scores, threshold)
        tp, tn = metrics["positive_correct"], metrics["negative_correct"]
        precision = tp / max(1, tp + metrics["negative"] - tn)
        adoption_recall, rejection_recall = tp / metrics["positive"], tn / metrics["negative"]
        return adoption_recall + rejection_recall, min(adoption_recall, rejection_recall), precision, float(threshold)

    model = UseModel(features, labels)
    model.threshold = float(max(np.unique(np.r_[0.5, scores]), key=operating_point))
    variables = len(model.measures.feature_names_)
    effect = model.adoption.coef_[0, -variables:]
    structured_weights = {name: round(float(weight), 4) for name, weight in
                          zip(model.measures.feature_names_, effect)}
    model.audit = {
        "training_rows": len(examples), "groups": len(set(groups)), "label_counts": dict(Counter(labels)),
        "split": "GroupKFold by candidate phenomenon", "folds": folds.n_splits,
        "explicit_words_masked": EXPLICIT.pattern, "active_threshold": model.threshold,
        "calibration": calibration_result(actual, scores, model.threshold),
        "exact_behavior_correct": int((behavior == labels).sum()),
        "by_phenomenon": {str(group): calibration_result(actual[groups == group], scores[groups == group],
                                                           model.threshold) for group in sorted(set(groups))},
        "by_channel": {str(channel): calibration_result(actual[channels == channel], scores[channels == channel],
                                                       model.threshold) for channel in sorted(set(channels))},
        "masked_rows_with_explicit_words": sum(bool(EXPLICIT.search(normal(row["text"]) +
            normal(row["title"]) + normal(row["description"]))) for row in examples),
        "structured_adoption_weights": structured_weights,
    }
    return model
