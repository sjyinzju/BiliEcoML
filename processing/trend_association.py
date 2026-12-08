"""Learn whether a documented use of a candidate is an independent adoption."""

from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
import hashlib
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
REFERENCE = Path(__file__).with_name("trend_audit_cases.json")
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
WORK_TITLE = re.compile(r"""[《「『“]([^》」』”\n]{2,32})[》」』”]""")
SOURCE_CREDIT = re.compile(r"(?im)^\s*(?:本家|原曲|原唱|原作|原视频|灵感来源|参考原作)\s*[:：]\s*([^\r\n]{2,100})")
PRODUCTION_CREDIT = re.compile(r"(?im)^\s*(?:翻唱|改词|填词|混音|调音|演奏|配音|手绘|演唱|编舞|翻跳|后期|制作)\s*[:：]\s*[^\n]{1,50}")
OWN_PRODUCTION = re.compile(r"(?:我|我们|本人)(?:这次|自己|重新|独立|亲自)?(?:唱|录|演奏|做|跳|画|配音|填词|改编|改词)|自录|自调|自唱|自行制作|亲手做")
CHANGE_TARGET = re.compile(r"代入|套(?:用|到|进)|(?:台词|场景|角色|声音|素材|镜头|画面).{0,12}(?:换成|改成|重做)|(?:给|让).{2,16}(?:配音|说这句|演一遍)|把.{1,20}(?:改成|换成|套到|填进|唱给|接到)")
ROLE_SLOT = re.compile(r"(?:^|[，,。！!？?、】\]])[^\W_]{2,20}\s*[:：]\s*$")
ATTENTION_ONLY = re.compile(r"现场反应|观看反应|\breaction\b|原版赏析|歌词解析|剧情解说|赛后分析|单曲纯享|全程录屏")
GENERIC_RESPONSE = re.compile(
    r"^(?:[哈啊哇哦嗯嘿呜嘻]+|[wW]{3,}|[hH]{3,}|[6]{3,}|[好太真超]?好听(?:啊|了)?|绝了|笑死(?:了|我了)?|"
    r"前排|来了|打卡|好看|加油|谢谢分享|辛苦了|学到了|看完了|泪目)[\s！？!?。～~…]*$"
)
FACTUAL_QUERY = re.compile(
    r"(?i)^(?:请问[\s，,：:]*)?(?:(?:求|想知道)(?:歌名|曲名|bgm|作品名|出处|原版链接)|"
    r"(?:这(?:个|段|首|部|场)?|片头|片尾|这里的)(?:视频|歌|曲子|作品|节目|bgm|配乐|素材)?"
    r"(?:是|叫|出自|用的)?(?:什么(?:歌|曲子|作品|节目|歌名|bgm|配乐)|哪(?:一)?[部集场期首]))"
    r"[\s啊呀呢！？!?。～~…]*$"
)
QUERY_SUBJECT = re.compile(r"歌名|曲名|bgm|作品名|出处|原版|视频|节目|配乐|素材|什么歌|第?哪(?:一)?(?:期|集|首)")


def normal(text):
    return unicodedata.normalize("NFKC", text or "").casefold()


@lru_cache(maxsize=16384)
def candidate_pattern(candidate):
    plain = COMPACT.sub("", normal(candidate))
    if len(plain) < 2 or len(plain) > 100:
        return None
    return re.compile(r"[\W_]{0,2}".join(map(re.escape, plain)))


def overlap(left, right):
    left, right = COMPACT.sub("", left), COMPACT.sub("", right)
    phrases = {left[i:i + 3] for i in range(len(left) - 2)}
    if not phrases:
        return 0.0
    return sum(phrase in right for phrase in phrases) / len(phrases)


def metadata(row):
    tags = row.get("tags") or ""
    return " ".join(tags) if isinstance(tags, list) else tags


def evidence_basis(row):
    if row.get("source_relation") in COPY_RELATIONS:
        return ""
    channel = row["channel"]
    title = normal(row.get("title"))
    notes = normal(row.get("description"))
    body = title if channel == "video" else MENTION.sub("", normal(row["text"]))
    host = " ".join((title, notes, normal(metadata(row)), normal(row.get("topic"))))
    if CLIP.search(title) or ATTENTION_ONLY.search(body) or GENERIC_RESPONSE.fullmatch(body):
        return ""
    if channel == "video" and SOURCE_CREDIT.search(notes):
        if OWN_PRODUCTION.search(notes) or PRODUCTION_CREDIT.search(notes):
            return "注明原作并提供新创作署名或制作过程"
    pattern = candidate_pattern(row["candidate"])
    if not pattern:
        return ""
    match = pattern.search(body)
    if not match:
        return ""
    residual = pattern.sub(" ", body)
    if CHANGE_TARGET.search(residual + (" " + notes if channel == "video" else "")):
        return "原文写明改写对象或迁移场景"
    different_host = channel != "video" and not pattern.search(host) and bool(title)
    if (different_host or channel == "video") and (
        ROLE_SLOT.search(body[:match.start()]) or (
            len(COMPACT.sub("", residual)) >= 8 and
            (EXPRESSION.search(residual) or (PLAY.search(residual) and different_host))
        )
    ):
        return "原文把表达用于具体角色或新场景"
    return ""


def direct_rejection(row):
    if row.get("source_relation") in COPY_RELATIONS:
        return "mechanical" if row["channel"] == "video" else "watching"
    if row["channel"] != "video":
        if GENERIC_RESPONSE.fullmatch(MENTION.sub("", normal(row["text"])).strip()):
            return "ordinary_reaction"
        if not any(row.get(field) for field in ("title", "description", "tags", "topic")):
            return "insufficient"
    return ""


def use_features(row):
    channel = row["channel"]
    body = MENTION.sub("", normal(row["text"]))[:300]
    title = normal(row.get("title"))[:145]
    notes = normal(row.get("description"))[:400]
    tags = normal(metadata(row))[:180]
    topic = normal(row.get("topic"))[:120]
    if channel == "video":
        body = title or body.split("\n", 1)[0]

    pattern = candidate_pattern(row["candidate"])
    host = " ".join((title, notes, tags, topic))
    candidate_in_body = bool(pattern and pattern.search(body))
    candidate_in_title = bool(pattern and pattern.search(title))
    candidate_in_notes = bool(pattern and pattern.search(" ".join((notes, tags, topic))))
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
        "production_attribution": float(bool(SOURCE_CREDIT.search(notes))),
        "production_credits": min(len(PRODUCTION_CREDIT.findall(notes)) / 3, 1.0),
        "ordinary_short_response": float(bool(GENERIC_RESPONSE.fullmatch(body))),
        "factual_source_query": float(bool(FACTUAL_QUERY.fullmatch(body))),
        "same_origin": float(row.get("source_relation") in COPY_RELATIONS),
        "exact_quote_without_context": float(candidate_in_body and len(COMPACT.sub("", pattern.sub("", body))) < 3),
        "document_scene_change": float(bool(CHANGE_TARGET.search(body + " " + notes))),
    }

    def mask(value):
        if pattern:
            value = pattern.sub(" ", value)
        return EXPLICIT.sub(" ", LINK.sub(" ", value))

    body, title, notes, tags, topic = map(mask, (body, title, notes, tags, topic))
    host = " ".join((title, notes, tags, topic))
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


def _identity(value):
    return COMPACT.sub("", normal(value))


def _reserved():
    panel = json.loads(REFERENCE.read_text(encoding="utf-8"))
    cases = panel["cases"] + panel.get("independent_cases", [])
    identities = {name for case in cases for name in (
        case["candidate"], *case["terms"], case.get("archive_keyword", "")
    )}
    bvids = {doc["bvid"] for case in cases for doc in case["witnesses"]}
    return {_identity(name) for name in identities if name}, bvids


def _is_reserved(candidate, reserved):
    key = _identity(candidate)
    return key in reserved or any(len(identity) >= 4 and identity in key for identity in reserved)


def _curated_examples():
    from processing.trend_corpus import group_sources

    names, bvids = _reserved()
    rows = json.loads(TRAINING.read_text(encoding="utf-8"))["examples"]
    eligible = [row for row in rows if row["bvid"] not in bvids and not _is_reserved(row["candidate"], names)]
    families = group_sources(eligible)
    for row in eligible:
        family = families[row["bvid"]]
        row.update(family)
        if row["channel"] != "video" and _identity(row["candidate"]) not in _identity(
            " ".join(row.get(key) or "" for key in ("title", "description", "topic"))
        ):
            row["source_relation"] = "unknown"
    return eligible


def use_training_revision(run):
    checksum = hashlib.blake2s(digest_size=12)
    for path in (TRAINING, REFERENCE, Path(__file__)):
        checksum.update(path.read_bytes())
    checksum.update(run.signature.encode())
    checksum.update(",".join(run.months).encode())
    return checksum.hexdigest()


def _weak_video(row):
    from processing.trend_corpus import source_info

    title, _, notes = row["text"].partition("\n")
    candidate = WORK_TITLE.search(title)
    if not candidate:
        return None
    row = {**row, "candidate": candidate[1], "title": title, "description": notes}
    row.update(source_info(row))
    title, notes = normal(title), normal(notes)
    source = SOURCE_CREDIT.search(notes)
    new_work = bool(PRODUCTION_CREDIT.search(notes) or OWN_PRODUCTION.search(notes))
    attention = bool(ATTENTION_ONLY.search(title))
    if row["source_relation"] in COPY_RELATIONS and not new_work:
        return {**row, "label": "mechanical", "reason": "原版或转载标识与视频来源一致"}
    if attention and not new_work:
        return {**row, "label": "watching", "reason": "题名明确说明围观、解说或反应"}
    if source and new_work and not attention and not CLIP.search(title) and row["source_relation"] == "unknown":
        if _identity(candidate[1]) in _identity(source[1]) or LINK.search(source[1]):
            return {**row, "label": "participation", "reason": "题名作品、原作出处和独立制作署名可交叉核对"}
    return None


def _weak_interaction(row, host):
    from processing.trend_corpus import source_info

    text = MENTION.sub("", normal(row["text"])).strip()
    if not host or not host.get("title") or host["published"] > row["date"]:
        return None
    if GENERIC_RESPONSE.fullmatch(text):
        label, reason, candidate = "ordinary_reaction", "纯笑声、短应答或一般观看反应，保留独立宿主", text
    elif FACTUAL_QUERY.fullmatch(text):
        label, reason = "watching", "在实际宿主下询问作品名、曲目或原始出处"
        subject = QUERY_SUBJECT.search(text)
        candidate = subject[0] if subject else text
    else:
        return None
    row = {**row, **host, "candidate": candidate, "label": label, "reason": reason}
    row.update(source_info(row))
    row["source_relation"] = "unknown"
    return row


def build_use_training(run):
    """Mine discovery rows with observed source and behavior evidence."""
    import polars as pl
    from processing.trend_corpus import host_context, read_json, write_json

    revision = use_training_revision(run)
    cache = run.work / "use_training.json"
    if cache.exists():
        previous = read_json(cache)
        if previous.get("revision") == revision:
            return previous
    gold = _curated_examples()
    reserved, reserved_bvs = _reserved()
    reserved.update(_identity(row["candidate"]) for row in gold)
    reserved_bvs.update(row["bvid"] for row in gold)
    reserved_families = {row["source_group"] for row in gold}
    archive = run.store.data_root / "processed" / "video_quality" / "partition_removals" / "videos"
    archived = sorted(archive.glob("*.parquet"))
    if archived:
        gold_bvids = pl.Series([row["bvid"] for row in gold], dtype=pl.String).implode()
        excluded = set(pl.scan_parquet(archived).select("bvid").filter(pl.col("bvid").is_in(gold_bvids))
                       .collect(engine="streaming")["bvid"])
        gold = [row for row in gold if row["bvid"] not in excluded]
    groups = defaultdict(list)
    seen = set()
    clip_sample = r"转载|搬运|切片|官方原版|官方首发|原片首发"
    video_query = "|".join((clip_sample, ATTENTION_ONLY.pattern, SOURCE_CREDIT.pattern.replace("(?im)", "(?im:") + ")"))
    interactions = []
    for month in run.months:
        path = run.corpus / f"{month}.lexical.parquet"
        docs = (pl.scan_parquet(path).filter(
            ~pl.col("bvid").is_in(list(reserved_bvs)) & ~run.split() &
            pl.when(pl.col("channel") == "video")
            .then(pl.col("text").str.contains(video_query))
            .otherwise(pl.col("text").str.contains(GENERIC_RESPONSE.pattern + "|" + FACTUAL_QUERY.pattern))
        ).select("bvid", "date", "region", "channel", "text").collect(engine="streaming"))
        for raw in docs.iter_rows(named=True):
            if raw["bvid"] in seen:
                continue
            if raw["channel"] != "video":
                raw["behavior"] = "query" if FACTUAL_QUERY.fullmatch(normal(raw["text"]).strip()) else "response"
                interactions.append(raw)
                seen.add(raw["bvid"])
                continue
            row = _weak_video(raw)
            if not row or row["source_group"] in reserved_families or _is_reserved(row["candidate"], reserved):
                continue
            scene = (_identity(row["candidate"]), row["label"])
            seen.add(row["bvid"])
            if len(groups[scene]) < 5 and all(old["source_group"] != row["source_group"] for old in groups[scene]):
                groups[scene].append(row)
    # Prefer multiple independently observed groups and retain the chronology of each stratum.
    videos = [row for group in groups.values() for row in group]
    years = sorted({str(row["date"])[:4] for row in [*videos, *interactions]})
    interaction_examples = []
    for year in years:
        for behavior in ("response", "query"):
            subset = [row for row in interactions if str(row["date"])[:4] == year and row["behavior"] == behavior]
            subset.sort(key=lambda row: hashlib.blake2s(row["bvid"].encode(), digest_size=8).digest())
            interaction_examples.extend(subset[:80])
    hosts = host_context(run, {row["bvid"] for row in interaction_examples})
    rows = []
    for row in interaction_examples:
        enriched = _weak_interaction(row, hosts.get(row["bvid"]))
        if enriched and enriched["source_group"] not in reserved_families:
            rows.append(enriched)
    for year in years:
        for label in ("participation", "mechanical", "watching"):
            subset = [row for row in videos if str(row["date"])[:4] == year and row["label"] == label]
            subset.sort(key=lambda row: hashlib.blake2s(row["bvid"].encode(), digest_size=8).digest())
            rows.extend(subset[:240])
    result = {"revision": revision, "gold": gold, "weak": rows}
    write_json(cache, result, compact=True)
    return result


class UseFeatures:
    def __init__(self, dense_encoder, community_model):
        self.dense = dense_encoder
        self.community = community_model
        self.dense_cache = OrderedDict()

    @lru_cache(maxsize=16384)
    def community_vector(self, value):
        from processing.trend_semantic import word_tokens

        tokens = [token for token in dict.fromkeys(word_tokens(value)) if token in self.community]
        if value in self.community and value not in tokens:
            tokens.append(value)
        if not tokens:
            return None
        vector = self.community[tokens].mean(axis=0)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def dense_vectors(self, snippets):
        missing = [text for text in snippets if text not in self.dense_cache]
        if missing:
            self.dense_cache.update(zip(missing, self.dense.encode(missing), strict=True))
        vectors = {}
        for text in snippets:
            vectors[text] = self.dense_cache[text]
            self.dense_cache.move_to_end(text)
        while len(self.dense_cache) > 16384:
            self.dense_cache.popitem(last=False)
        return vectors

    def __call__(self, rows, *, semantic=False):
        features = [use_features(row) for row in rows]
        if self.community is None and self.dense is None:
            return features
        candidate = [normal(row["candidate"]) for row in rows]
        if self.community is not None:
            for (body, host, measures), term in zip(features, candidate, strict=True):
                term_vector = self.community_vector(term)
                if term_vector is None:
                    continue
                for field, value in (("body", body), ("host", host)):
                    vector = self.community_vector(value[:180])
                    if vector is not None:
                        measures["community_term_" + field] = float(term_vector @ vector)
        if self.dense is not None:
            # Dense evaluation is reserved for nominated semantic matches and
            # evidence reservoirs. The full archive replay also has a calibrated
            # operating point with sparse features alone.
            eligible = [i for i, row in enumerate(rows) if row.get("semantic_match") or (semantic and evidence_basis(row))]
            if eligible:
                snippets = list(dict.fromkeys(
                    value for i in eligible for value in (candidate[i], features[i][0][:120], features[i][1][:220])
                    if value.strip()
                ))
                vectors = self.dense_vectors(snippets)
                for i in eligible:
                    body, host, measures = features[i]
                    pairs = (("body_host", body[:120], host[:220]), ("term_host", candidate[i], host[:220]),
                             ("term_body", candidate[i], body[:120]))
                    for field, left, right in pairs:
                        if left in vectors and right in vectors:
                            measures["dense_" + field] = float(vectors[left] @ vectors[right])
        return features


class UseModel:
    def __init__(self, features, labels, weights):
        body, host, measures = zip(*features)
        self.body = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        self.host = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        self.measures = DictVectorizer()
        design = hstack((self.body.fit_transform(body), self.host.fit_transform(host),
                         self.measures.fit_transform(measures)), format="csr")
        self.model = LogisticRegression(max_iter=600, C=3).fit(design, labels, sample_weight=weights)
        self.threshold = 0.5
        self.interaction_threshold = 0.5
        self.release_threshold = None
        self.audit = {}

    def probabilities(self, features):
        body, host, measures = zip(*features)
        design = hstack((self.body.transform(body), self.host.transform(host),
                         self.measures.transform(measures)), format="csr")
        probs = self.model.predict_proba(design)
        return probs, probs[:, np.isin(self.model.classes_, list(ACTIVE_USES))].sum(axis=1)

    def predict(self, rows, *, semantic=False):
        out = [None] * len(rows)
        pending, positions = [], []
        for i, row in enumerate(rows):
            rejection = direct_rejection(row)
            if rejection:
                out[i] = {"label": rejection, "active": False, "score": 0.0,
                          "use_evidence": evidence_basis(row), "release_witness": False}
            else:
                pending.append(row)
                positions.append(i)
        if not pending:
            return out

        probabilities, scores = self.probabilities(self.features(pending, semantic=semantic))
        labels = self.model.classes_
        active_classes = np.isin(labels, list(ACTIVE_USES))
        for i, row, values, score in zip(positions, pending, probabilities, scores, strict=True):
            score = float(score)
            threshold = self.threshold if row["channel"] == "video" else self.interaction_threshold
            active = score >= threshold
            allowed = active_classes if active else ~active_classes
            label = str(labels[allowed][np.argmax(values[allowed])])
            basis = evidence_basis(row)
            out[i] = {"label": label, "active": active, "score": score, "use_evidence": basis,
                      "release_witness": bool(active and basis and self.release_threshold is not None
                                              and score >= self.release_threshold)}
        return out


def calibration_result(actual, scores, threshold):
    accepted = scores >= threshold
    return {"positive": int(actual.sum()), "positive_correct": int((actual & accepted).sum()),
            "negative": int((~actual).sum()), "negative_correct": int((~actual & ~accepted).sum())}


def _active_threshold(actual, scores):
    def operating_point(threshold):
        counts = calibration_result(actual, scores, threshold)
        tp, tn = counts["positive_correct"], counts["negative_correct"]
        recall = tp / max(1, counts["positive"])
        specificity = tn / max(1, counts["negative"])
        return min(recall, specificity), recall + specificity, specificity, float(threshold)

    return float(max(np.unique(np.r_[0.5, scores]), key=operating_point))


def _surface_thresholds(actual, scores, interaction):
    pooled = _active_threshold(actual, scores)
    thresholds = []
    for subset in (~interaction, interaction):
        # A sparse surface borrows the pooled rule until both behaviors have
        # enough reviewed examples for a surface-specific operating point.
        sufficient = min(int((subset & actual).sum()), int((subset & ~actual).sum())) >= 5
        thresholds.append(_active_threshold(actual[subset], scores[subset]) if sufficient else pooled)
    return thresholds


def _release_threshold(actual, scores, groups, basis, active_threshold):
    # Weak labels never select or assess this threshold. Require multiple distinct
    # reviewed phenomena and high observed precision on out-of-fold decisions.
    for threshold in np.unique(np.r_[active_threshold, scores[scores >= active_threshold]]):
        selected = basis & (scores >= threshold)
        tp, fp = int((actual & selected).sum()), int((~actual & selected).sum())
        if tp >= 6 and len(set(groups[actual & selected])) >= 3 and tp / (tp + fp) >= .9:
            return float(threshold)
    return None


def _connected_groups(examples):
    """Unite labels for the same phenomenon or known source family."""
    parents = {}

    def root(value):
        while value in parents:
            value = parents[value]
        return value

    keys = []
    for row in examples:
        phenomenon = "phenomenon:" + row.get("phenomenon", _identity(row["candidate"]))
        keys.append(phenomenon)
        for value in ("term:" + _identity(row["candidate"]), "bv:" + row["bvid"],
                      "source:" + row["source_group"], "reference:" + (row.get("source_reference") or "")):
            if value == "reference:":
                continue
            start, end = root(value), root(phenomenon)
            if start != end:
                parents[start] = end
    return np.array([root(key) for key in keys])


def heldout_predictions(features, labels, weights, groups, reviewed_features, documents, test, excluded=()):
    reserved = set(groups[test]) | set(excluded)
    train = np.flatnonzero(~np.isin(groups, list(reserved)))
    model = UseModel([features[i] for i in train], labels[train], weights[train])
    probabilities, scores = model.probabilities([reviewed_features[i] for i in test])
    behavior = model.model.classes_[np.argmax(probabilities, axis=1)]
    for position, index in enumerate(test):
        rejection = direct_rejection(documents[index])
        if rejection:
            scores[position] = 0
            behavior[position] = rejection
    return scores, behavior


def fit_use_model(run=None, *, dense_encoder=None, community_model=None, use_dense=True):
    """Train with weak supervision and calibrate against raw, reviewed judgments."""
    data = build_use_training(run) if run is not None else {"gold": _curated_examples(), "weak": []}
    if run is not None:
        if community_model is None and (run.work / "skipgram.kv").exists():
            from processing.trend_semantic import configure_text_cache, load_community

            configure_text_cache(run)
            community_model = load_community(run)
        semantic = run.cfg["discovery"]["semantic"]
        model_dir = run.base / "model"
        if (use_dense and dense_encoder is None and semantic.get("cpu_weights") and
                (model_dir / "tokenizer.json").is_file() and (model_dir / semantic["cpu_weights"]).is_file()):
            from processing.trend_semantic import load_encoder

            dense_encoder = load_encoder(run)
    gold, weak = data["gold"], data["weak"]
    rows = [*gold, *weak]
    extractor = UseFeatures(dense_encoder, community_model)
    features = [item for offset in range(0, len(rows), 128)
                for item in extractor(rows[offset:offset + 128], semantic=True)]
    labels = np.array([row["label"] for row in rows])
    weights = np.r_[np.ones(len(gold)), np.full(len(weak), 0.18)]
    groups = _connected_groups(rows)
    actual = np.isin(labels[:len(gold)], list(ACTIVE_USES))
    basis = np.array([bool(evidence_basis(row)) for row in gold])
    gold_groups = groups[:len(gold)]
    channels = np.array([row["channel"] for row in gold])
    interactions = channels != "video"
    sparse = []
    extra = []
    for index, (body, host, measures) in enumerate(features):
        measures_without_dense = {key: value for key, value in measures.items() if not key.startswith("dense_")}
        sparse.append((body, host, measures_without_dense))
        if len(measures_without_dense) != len(measures):
            extra.append(index)
    if extra:
        weights[extra] *= .5
        weights = np.r_[weights, weights[extra]]
        labels = np.r_[labels, labels[extra]]
        groups = np.r_[groups, groups[extra]]
        features.extend(sparse[i] for i in extra)
    scores = np.zeros(len(gold))
    behavior = np.empty(len(gold), dtype=labels.dtype)
    folds = GroupKFold(n_splits=min(5, len(set(gold_groups))))
    crossfit_active, crossfit_release = np.zeros(len(gold), dtype=bool), np.zeros(len(gold), dtype=bool)
    for calibrate, test in folds.split(gold, labels[:len(gold)], gold_groups):
        scores[test], behavior[test] = heldout_predictions(features, labels, weights, groups, sparse, rows, test)
        inner_scores = np.zeros(len(calibrate))
        inner = GroupKFold(n_splits=min(3, len(set(gold_groups[calibrate]))))
        for _, inner_test in inner.split(calibrate, groups=gold_groups[calibrate]):
            inner_scores[inner_test], _ = heldout_predictions(
                features, labels, weights, groups, sparse, rows, calibrate[inner_test], gold_groups[test]
            )
        video, interaction = _surface_thresholds(actual[calibrate], inner_scores, interactions[calibrate])
        qualified = basis[calibrate] & (inner_scores >= np.where(interactions[calibrate], interaction, video))
        release = _release_threshold(actual[calibrate], inner_scores, gold_groups[calibrate], qualified,
                                     min(video, interaction))
        crossfit_active[test] = scores[test] >= np.where(interactions[test], interaction, video)
        if release is not None:
            crossfit_release[test] = crossfit_active[test] & (scores[test] >= release) & basis[test]
    model = UseModel(features, labels, weights)
    model.features = extractor
    model.threshold, model.interaction_threshold = _surface_thresholds(actual, scores, interactions)
    qualified = basis & (scores >= np.where(interactions, model.interaction_threshold, model.threshold))
    model.release_threshold = _release_threshold(actual, scores, gold_groups, qualified,
                                                 min(model.threshold, model.interaction_threshold))
    release_audit = calibration_result(actual, crossfit_release.astype(float), .5)
    release_tp = release_audit["positive_correct"]
    release_fp = release_audit["negative"] - release_audit["negative_correct"]
    if release_tp < 6 or len(set(gold_groups[actual & crossfit_release])) < 3 or release_tp / (release_tp + release_fp) < .9:
        model.release_threshold = None
    model.audit = {
        "training_rows": len(rows), "reviewed_rows": len(gold), "weak_rows": len(weak),
        "groups": len(set(groups)), "reviewed_groups": len(set(gold_groups)),
        "label_counts": dict(Counter(row["label"] for row in rows)),
        "weak_label_counts": dict(Counter(row["label"] for row in weak)),
        "split": "nested GroupKFold by reviewed phenomenon and source family; weak labels excluded from assessment",
        "folds": folds.n_splits, "explicit_words_masked": EXPLICIT.pattern, "active_threshold": model.threshold,
        "interaction_threshold": model.interaction_threshold,
        "calibration": calibration_result(actual, crossfit_active.astype(float), .5),
        "release_threshold": model.release_threshold, "release_calibration": release_audit,
        "release_calibration_groups": len(set(gold_groups[actual & crossfit_release])),
        "exact_behavior_correct": int((behavior == labels[:len(gold)]).sum()),
        "by_phenomenon": {str(group): calibration_result(actual[gold_groups == group],
                                                           crossfit_active[gold_groups == group].astype(float), .5)
                          for group in sorted(set(gold_groups))},
        "by_channel": {str(channel): calibration_result(actual[channels == channel],
                                                       crossfit_active[channels == channel].astype(float), .5)
                       for channel in sorted(set(channels))},
        "semantic_features": {"BGE-M3": dense_encoder is not None, "Word2Vec": community_model is not None},
        "dense_training_rows": len(extra), "calibration_features": "sparse archive replay",
        "revision": data.get("revision"),
    }
    return model


if __name__ == "__main__":
    import argparse
    from processing.trend_corpus import Run

    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="full", choices=("pilot", "full"))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    run = Run(args.preset)
    if args.prepare_only:
        data = build_use_training(run)
        print(json.dumps({"reviewed_rows": len(data["gold"]), "weak_rows": len(data["weak"])}, ensure_ascii=False))
    else:
        print(json.dumps(fit_use_model(run).audit, ensure_ascii=False, indent=2))
