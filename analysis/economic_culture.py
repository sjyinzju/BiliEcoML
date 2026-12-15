"""Find commerce-related Bilibili evidence and match it to dated product titles."""

import json
import re
from collections import Counter, defaultdict
from statistics import median
from zlib import crc32

import numpy as np
import polars as pl
import yaml
from ahocorasick_rs import BytesAhoCorasick, MatchKind
from gensim.models import KeyedVectors, Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from processing.culture_corpus import compact, match_utf8_documents, text_expr, words

COMMERCE = (
    r"联名|联动|开箱|试吃|晒单|吃谷|购入|买到|入手|抢到|排队|测评|实测|探店|跟风|复刻|制作|做法|"
    r"周边|手办|立牌|吧唧|徽章|盲盒|毛绒|卡牌|挂件|痛包|小卡|专辑|捏捏|同款|谷子|见面会|快闪"
)
PARTICIPATION = (
    r"开箱|试吃|晒单|吃谷|购入|买到|入手|抢到|排队|测评|实测|探店|跟风|复刻|自制|做法|"
    r"展示|交换|拼团|到手|拆谷|收到了|购买|安利|好喝|好吃|体验|教程|打卡|逛展|上手|实拍"
)
AD = (
    r"旗舰店正品|官方自营旗舰|马上抢购|点击下方|拍一发一|无脑冲|链接在评论区|全网最低|"
    r"哪个值得买|哪款值得买|产品选购指南|【.{0,12}推荐】|[Vv]\d+_[Ee]\d+_"
)
NOT_PRODUCT = r"代练|代肝|代打|代充|租号|初始号|游戏账号|游戏点卡|会员充值|外服充值|网盘资源|教程资料|电子版|激活码"
MERCH = (
    r"周边|手办|模型|模玩|徽章|立牌|吧唧|卡牌|盲盒|毛绒|挂件|摆件|玩偶|公仔|礼盒|贴纸|谷子|痛包|"
    r"COS服|纪念|同款|联名|联动款|官方商品|漫画|画册|插画集|设定集|图书|书籍|专辑|唱片|黑胶"
)
SUFFIX = r"联名|手办|周边|盲盒|吧唧|立牌|痛包|同款"
GENERIC = re.compile(
    r"^(?:[a-z0-9]+|[0-9一二三四五六七八九十]+月|其他|亲子|明星|男女|冠军|官方|商场|店铺|门店|定制|"
    r"城市|婚礼|春晚|视频|线下|线下商场|全套|附近|医院|古风|生日|经典|随机|动漫|卡通|二次元|"
    r"新品|典藏|同人|原创|沉浸式|开箱|联动|热门|周边|收藏|谷子|盲盒|联名|专辑|冷门|真爱|原创手工|正版|"
    r"做的|的小|我的|系列|大家|看看|喜欢|终于|第一次|以为|来自|你们|整个|史上|新品推荐|免费|越看|"
    r"今天|开心|周年|国庆|五一|六一|平价|情侣|时尚|一番|儿童|礼盒|惊喜|今年|这是|实体|日本|国产)"
)
PROVEN_USE = re.compile(PARTICIPATION)
MERCH_RE = re.compile(MERCH, re.I)
EXCLUDE_PRODUCT = re.compile(NOT_PRODUCT, re.I)
COLLAB = re.compile(r"(?<!非)(?<!无)(?:联名|联动款|联动限定)")
ACCESSORY = re.compile(r"娃衣|谷子收纳|徽章收纳|吧唧收纳|吧唧自封袋|卡膜保护套|卡册内页|卡砖|防尘展示盒|手办展示盒|公仔保护套")
VIRTUAL = re.compile(r"皮肤|抽卡|实机|养成攻略|角色测评|强度测评|配队|无伤通关|官服")
GENERIC_OPEN = re.compile(
    r"机器人|行李箱|人民医院|岁生日|鞋男女|衣男女|羽绒服男女|挂件|新赛季|道联动|手办ai|"
    r"^(?:的|款|小区|三甲|一起|如何|粉丝|同款|落地|绝美|专业|母婴|值得|清仓|联名|联动)$"
)


def files_for(directory, months):
    return [path for month in months if (path := directory / f"{month}.parquet").is_file()]


def names_from_model(work, months):
    inventory = work / "full" / "inventory.parquet"
    if not inventory.is_file():
        return {}
    candidates = (pl.scan_parquet(inventory)
        .filter(pl.col("month").is_in(months) & (pl.col("title") >= 12))
        .select("term", "title", "month", "support")
        .with_columns(pl.col("term").str.extract(rf"^(.{{3,14}}?)({SUFFIX})$").alias("name"),
                      pl.col("term").str.extract(rf"({SUFFIX})$").alias("cue"))
        .filter(pl.col("name").is_not_null() & ~pl.col("name").str.contains(GENERIC.pattern))
        .sort(["support", "title", "term"], descending=[True, True, False])
        .group_by("month", "cue", maintain_order=True).head(5)
        .collect())
    result = defaultdict(list)
    for term, month, name in candidates.select("term", "month", "name").iter_rows():
        result[name].append({"term": term, "month": month, "source": "inventory"})
    return result


def model_contexts(work, directory):
    references = defaultdict(list)
    for path in (work / "full" / "release_sample.json", work / "focused.json"):
        if not path.is_file():
            continue
        for candidate in json.loads(path.read_text(encoding="utf-8")):
            for quote in (candidate.get("quotes") or ()):
                if quote.get("bvid") and quote.get("text") and quote.get("date"):
                    references[compact(quote.get("term"))].append(
                        {**quote, "cluster": candidate["cluster"], "source": path.name})
    catalogue = sorted((directory / "processed" / "culture_catalog").glob("*.parquet"))
    formal = defaultdict(list)
    if catalogue:
        data = pl.read_parquet(catalogue, columns=["phenomenon_id", "name", "keywords", "peak_date"])
        for pid, name, aliases, peak in data.iter_rows():
            for alias in {compact(word) for word in [name, *aliases]}:
                formal[alias].append({"phenomenon_id": pid, "peak_month": peak.isoformat()[:7]})
    return references, formal


class TitleIndex:
    def __init__(self, aliases):
        self.aliases = sorted(key for key in aliases if len(key) >= 2)
        self.matcher = BytesAhoCorasick([word.encode() for word in self.aliases],
                                        matchkind=MatchKind.Standard)

    def find(self, texts):
        if not texts or not self.aliases:
            return
        _, indices, hits = match_utf8_documents(texts, self.matcher, overlapping=True)
        for i, (term, _, _) in zip(indices, hits):
            yield int(i), self.aliases[term]


def culture_targets(root):
    path = root / "configs" / "economic_culture_targets.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def event_candidates(root, months):
    directory = root / "BilibiliData"
    work = directory / ".state" / "culture-run"
    config = culture_targets(root)
    config.pop("launches", None)
    seeds = {name: (kind, tuple(dict.fromkeys(aliases if kind == "collaboration" else [name, *aliases])))
             for kind, group in config.items() for name, aliases in group.items()}
    model_names = names_from_model(work, months)
    refs, formal = model_contexts(work, directory)
    occupied = {compact(alias) for _, aliases in seeds.values() for alias in aliases}
    for name, proposals in sorted(model_names.items(), key=lambda item: -len(item[1])):
        key = compact(name)
        if (not GENERIC_OPEN.search(name) and key not in occupied
                and not any(key in x or x in key for x in occupied if len(x) >= 3)):
            cues = {proposal["term"] for proposal in proposals}
            kind = "ip" if any(re.search(r"周边|手办|吧唧|立牌|盲盒", cue) for cue in cues) else "product"
            seeds[name] = (kind, (name,))
            occupied.add(key)
    members = defaultdict(list)
    for name, (_, aliases) in seeds.items():
        for alias in aliases:
            members[compact(alias)].append(name)
    index = TitleIndex(members)
    counts = defaultdict(Counter)
    evidence = defaultdict(lambda: defaultdict(list))
    totals = {}
    for path in files_for(directory / "raw" / "videos", months):
        raw = pl.scan_parquet(path)
        month = path.stem
        totals[month] = raw.select(pl.len()).collect().item()
        batch = (raw.filter(pl.col("title").str.contains(COMMERCE) & ~pl.col("title").str.contains(AD))
                 .select("bvid", "title", "publish_date", "category",
                         text_expr(pl.col("title")).alias("normalized"))
                 .filter(pl.col("publish_date").dt.strftime("%Y-%m") == month)
                 .unique(subset=["normalized"]).collect())
        hits = defaultdict(lambda: defaultdict(set))
        for row, alias in index.find(batch["normalized"].to_list()):
            for name in members[alias]:
                hits[row][name].add(alias)
        for row, names in hits.items():
            bvid, title, day, category, normalized = batch.row(row)
            used = bool(PROVEN_USE.search(title))
            for name, aliases in names.items():
                kind, expressions = seeds[name]
                if kind == "collaboration" and (len(aliases) != len(expressions) or not COLLAB.search(title)):
                    continue
                if kind == "ip" and (not MERCH_RE.search(title) or VIRTUAL.search(title)):
                    continue
                if name not in config.get(kind, {}) and not any(
                    proposal["term"] in normalized for proposal in model_names.get(name, ())
                ):
                    continue
                counts[name][month] += 1
                sample = evidence[name][month]
                rank = (not used, len(title), bvid)
                if len(sample) < 6 or rank < sample[-1][0]:
                    sample.append((rank, {"bvid": bvid, "date": day.isoformat(), "title": title,
                                          "channel": "video", "category": category, "participation": used}))
                    sample.sort(key=lambda example: example[0])
                    del sample[6:]
        print(f"B站商品语境 {month}，{len(hits):,} 个去重标题命中", flush=True)

    events = []
    typical = median(totals.values())
    for name, (kind, aliases) in seeds.items():
        empirical = counts[name]
        mined = bool(name not in config.get(kind, {}))
        participating = [month for month in empirical
                         if any(example["participation"] for _, example in evidence[name][month])]
        if not participating:
            continue
        peak = max(participating, key=lambda month: (empirical[month] / max(totals[month], typical / 4),
                                                     empirical[month], month))
        if empirical[peak] < (12 if mined else 4):
            continue
        strongest = [peak] + sorted((m for m in participating if m != peak),
                                    key=empirical.get, reverse=True)[:2]
        keys = {compact(alias) for alias in aliases}
        selected_quotes = [quote for key in sorted(keys) for quote in refs[key]
                           if quote["date"][:7] in empirical and re.search(COMMERCE, quote["text"])]
        linked = {(entry["phenomenon_id"], entry["peak_month"]) for key in keys for entry in formal[key]}
        events.append({
            "name": name, "aliases": aliases, "kind": kind, "event_month": peak, "open_candidate": mined,
            "monthly_title_counts": dict(sorted(empirical.items())),
            "event_titles": empirical[peak], "inventory_terms": model_names.get(name, ()),
            "catalogue_links": [{"phenomenon_id": pid, "peak_month": month} for pid, month in sorted(linked)],
            "evidence": [item for month in strongest for _, item in evidence[name][month]],
            "model_quotes": selected_quotes[:8],
        })
    events.sort(key=lambda event: (event["open_candidate"], -event["event_titles"], event["name"]))
    return {"events": events, "observed_titles": totals}


FOOD_PREPARATION_CATEGORIES = {
    "奶皮子糖葫芦": {"厨房/烹饪用具", "烘焙原料", "奶皮", "再制奶酪"},
    "迪拜巧克力": {"粮油调味", "烘焙原料"},
    "黄油年糕": {"烧烤/烘焙用具", "低温乳类烘焙原料"},
}


def is_food_preparation_product(event_name, category_path):
    categories = FOOD_PREPARATION_CATEGORIES.get(event_name)
    return categories is not None and not categories.isdisjoint(category_path)


def title_matches(events, catalogue):
    members = defaultdict(dict)
    specs = {event["name"]: event for event in events}
    for event in events:
        for alias in event["aliases"]:
            members[compact(alias)][event["name"]] = alias
    titles, rows = [], []
    for key, versions in catalogue.items():
        for item in versions:
            if item.get("title"):
                rows.append((key, item))
                titles.append(compact(item["title"]) + " " + compact(item.get("ip_name")))

    results = defaultdict(dict)
    matched = defaultdict(dict)
    for index, alias in TitleIndex(members).find(titles):
        for name, expression in members[alias].items():
            matched[index].setdefault(name, {})[alias] = expression
    for index, items in matched.items():
        key, row = rows[index]
        title = row["title"]
        path = " ".join(row["path"])
        if EXCLUDE_PRODUCT.search(title) or EXCLUDE_PRODUCT.search(path):
            continue
        for name, expressions in items.items():
            spec = specs[name]
            if name == "世界杯" and (edition := re.search(r"(20\d{2})年?(?:卡塔尔|俄罗斯|巴西|美加墨)?世界杯", title)):
                if edition[1] != spec["event_month"][:4]:
                    continue
            label = max(expressions.values(), key=len)
            role = "direct"
            if spec["kind"] == "ip":
                if not (MERCH_RE.search(title) or MERCH_RE.search(path)):
                    continue
                role = "derivative"
            if spec["kind"] == "collaboration":
                if len(expressions) != len(spec["aliases"]) or not COLLAB.search(title):
                    continue
                role = "collaboration"
                label = " × ".join(spec["aliases"])
            if spec["open_candidate"] and spec["kind"] == "product" and not (
                MERCH_RE.search(title) or any(p["term"] in compact(title) for p in spec["inventory_terms"])
            ):
                continue
            if spec["kind"] != "collaboration" and (
                ACCESSORY.search(title) or "京东卡" in path
                or is_food_preparation_product(name, row["path"])
                or (name == "Switch 2" and "游戏机" not in row["path"])
            ):
                role = "complement"
            current = results[name].get(key)
            quality = (len(compact(label)), bool(row.get("published")), row.get("month", ""))
            if not current or quality > current["quality"]:
                results[name][key] = {"role": role, "alias": label, "item": row, "quality": quality}
    return results


class ProductSimilarity:
    """Rank local comparisons by title and category, without using economic outcomes."""

    def __init__(self, root, events, items):
        self.keys = sorted(items)
        texts = [" ".join([items[key].get("title") or "", *items[key]["path"]]) for key in self.keys]
        self.positions = {key: pos for pos, key in enumerate(self.keys)}
        if not texts:
            return
        self.tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), dtype=np.float32)
        self.text = self.tfidf.fit_transform(compact(text) for text in texts)

        work = root / "BilibiliData" / ".state" / "culture-run"
        saved = next((path for path in (work / "full" / "word2vec.kv", work / "word2vec.kv") if path.is_file()), None)
        if saved:
            model = KeyedVectors.load(str(saved), mmap="r")
            self.semantic_source = str(saved.relative_to(root))
        else:
            evidence = [words(compact(q["title"])) for event in events for q in event["evidence"]]
            sentences = evidence + [words(compact(text)) for text in texts]
            model = Word2Vec(sentences=sentences, vector_size=32, window=6, min_count=4,
                             epochs=3, workers=1, seed=665, hashfxn=word_hash).wv
            self.semantic_source = "同一分词的本地原文与商品标题"
        self.mean = model.vectors.mean(axis=0)
        self.model = model
        self.vectors = self.embed(texts)

    def embed(self, texts):
        model = self.model
        matrix = np.zeros((len(texts), model.vector_size), dtype=np.float32)
        for index, text in enumerate(texts):
            indices = {model.key_to_index[token] for token in words(compact(text)) if token in model}
            if indices:
                matrix[index] = model.vectors[list(indices)].mean(axis=0) - self.mean
        return normalize(matrix)

    def scores(self, references, candidates):
        if not references or not candidates:
            return {}
        texts = [compact(ref) for ref in references]
        positions = [self.positions[key] for key in candidates]
        lexical = (self.text[positions] @ self.tfidf.transform(texts).T).toarray().max(axis=1)
        vector = (self.vectors[positions] @ self.embed(texts).T).max(axis=1)
        return dict(zip(candidates, lexical + 0.20 * np.maximum(vector, 0)))


def word_hash(token):
    return crc32(token.encode("utf-8"))
