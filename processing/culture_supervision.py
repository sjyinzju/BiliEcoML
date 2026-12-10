"""Align frozen annotation families to raw proposals and evaluate end-to-end recall."""

from collections import Counter, defaultdict
from itertools import combinations
import json
import re

import numpy as np
from openpyxl import load_workbook
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from processing.culture_corpus import compact


LABELS = ["普通主题", "普通热点", "小众文化现象", "机械传播", "热梗", "潮流"]
POSITIVE = {"热梗", "潮流"}
ID = re.compile(r"\bBV[A-Za-z0-9]{10}\b")


def workbook_rows(path):
    with path.open("rb") as stream:
        workbook = load_workbook(stream, read_only=True, data_only=True)
        table = workbook["标注样本"]
        values = table.iter_rows(min_row=5, values_only=True)
        names = next(values)
        indices = {key: names.index(key) for key in
                   ("年份", "候选名称", "分类标签", "传播时期", "关联关键词及变体",
                    "代表性原文 1", "代表性原文 2", "代表性原文 3")}
        records = []
        for row in values:
            get = lambda name: row[indices[name]]
            if get("年份") is None:
                continue
            title = get("候选名称")
            sources = [get(f"代表性原文 {k}") or "" for k in range(1, 4)]
            aliases = sorted({compact(title), *(compact(x) for x in get("关联关键词及变体").split("、"))} - {""})
            record = {
                "id": len(records), "year": int(get("年份")), "name": title,
                "label": get("分类标签"), "period": get("传播时期"),
                "aliases": aliases, "bvids": sorted({b for s in sources for b in ID.findall(s.split("\n", 1)[0])}),
                "witnesses": [compact(s.split("\n", 1)[1]) for s in sources if "\n" in s],
            }
            records.append(record)
        workbook.close()
    return records


def grams(value, size):
    return {value[i:i + size] for i in range(len(value) - size + 1)}


def seal_split(path, directory):
    """Use label names and source references solely to keep related annotations in one split."""
    folder = directory / "annotation_split"
    files = [folder / f"{name}.json" for name in ("train", "validation", "test")]
    if all(file.is_file() for file in files) and "witnesses" in load_partition(files[0])[0]:
        return files
    records = workbook_rows(path)
    keys = []
    for row in records:
        phrases = set(row["aliases"]) | {compact(row["name"])}
        trigrams = {unit for phrase in phrases for unit in grams(phrase, 3)}
        keys.append((phrases, trigrams, set(row["bvids"])))
    document_freq = Counter(gram for _, grams_, _ in keys for gram in grams_)
    links = []
    for i, j in combinations(range(len(records)), 2):
        left, a, bvids = keys[i]
        right, b, other_bvs = keys[j]
        common = {g for g in a & b if 1 < document_freq[g] <= 9}
        if bvids & other_bvs or any(len(term) >= 3 for term in left & right) or (
                len(common) >= 2 and any(common & grams(value, 3) for value in left)
                and any(common & grams(value, 3) for value in right)):
            links.append((i, j))
    adjacency = sparse.csr_matrix(
        (np.ones(len(links)), tuple(zip(*links))) if links else ([], ([], [])),
        shape=(len(records), len(records)),
    )
    _, groups = connected_components(adjacency, directed=False)
    classes = np.array([record["label"] for record in records])
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=765)
    partitions = list(folds.split(np.zeros(len(records)), classes, groups))
    test, validation = (split[1] for split in partitions[:2])
    train = np.setdiff1d(np.arange(len(records)), np.r_[test, validation])
    folder.mkdir(parents=True, exist_ok=True)
    for file, indices in zip(files, (train, validation, test)):
        data = [{**records[k], "family": int(groups[k])} for k in indices]
        file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return files


def load_partition(path):
    return json.loads(path.read_text(encoding="utf-8"))


def window_subset(records, months):
    active = set(months)
    selected = []
    for row in records:
        period = re.search(r"\d{4}\.(\d{2})(?:—(\d{2}))?", row["period"])
        if period and not any(f"{row['year']}-{month:02}" in active
                              for month in range(int(period[1]), int(period[2] or period[1]) + 1)):
            continue
        selected.append(row)
    return selected


def lexical_matches(nodes, annotations):
    phrases = defaultdict(dict)
    index = defaultdict(list)
    for node, year, term in nodes.select("node", "year", "term").iter_rows():
        phrases[year][term] = node
        for part in grams(term, 4):
            index[(year, part)].append((node, term))
    results = {}
    for row in annotations:
        candidates = {}
        year = row["year"]
        witness = row["witnesses"]
        if len(witness) >= 2:
            common_parts = Counter(part for text in witness for part in grams(text, 4))
            terms = {entry for part, n in common_parts.items() if n >= 2 for entry in index[(year, part)]}
            for node, expression in terms:
                repeated = sum(expression in text for text in witness)
                if repeated >= 2 and len(expression) >= 4:
                    candidates[node] = 0.83 + min(0.18, len(expression) * 0.017) + 0.035 * (repeated - 2)
        for term in row["aliases"]:
            exact = phrases[year].get(term)
            if exact is not None and (len(term) >= 3 or (len(term) == 2 and sum(term in s for s in witness) >= 2)):
                candidates[exact] = 1.0 + min(0.14, len(term) * 0.012)
            elif len(term) >= 4 and any(term in text for text in witness):
                for nearby in (year - 1, year + 1):
                    previous = phrases[nearby].get(term)
                    if previous is not None:
                        candidates[previous] = 0.94 + min(0.10, len(term) * 0.01)
            local = {entry for part in grams(term, 4) for entry in index[(year, part)]}
            for node, expression in local:
                shorter, longer = sorted((term, expression), key=len)
                if len(shorter) >= 4 and len(shorter) / len(longer) >= 0.64 and shorter in longer:
                    value = 0.64 + 0.34 * len(shorter) / len(longer)
                    if value > candidates.get(node, 0):
                        candidates[node] = value
        results[row["id"]] = candidates
    return results


def align(annotations, lexical, membership, examples, node_words, *, training=False, eligible=None):
    sources = defaultdict(set)
    by_source = defaultdict(set)
    for cluster, bvid in examples.select("cluster", "bvid").unique().iter_rows():
        sources[cluster].add(bvid)
        by_source[bvid].add(cluster)
    matches = []
    for row in annotations:
        by_cluster = defaultdict(dict)
        for node, score in lexical[row["id"]].items():
            cluster = int(membership[node])
            if eligible is not None and (cluster not in eligible or score < 0.94):
                continue
            phrase = node_words[node]
            by_cluster[cluster][phrase] = max(score, by_cluster[cluster].get(phrase, 0))
        repeated_source = Counter(cluster for bvid in row["bvids"] for cluster in by_source[bvid])
        for cluster, count in repeated_source.items():
            if count >= 2 and cluster not in by_cluster and (eligible is None or cluster in eligible):
                by_cluster[cluster] = {"": 0.77}
        ranking = []
        for cluster, aliases in by_cluster.items():
            bvs = len(sources[cluster].intersection(row["bvids"]))
            strength = max(aliases.values()) + min(0.18, (len(aliases) - 1) * 0.045) + 0.24 * bvs
            ranking.append((strength, cluster, list(aliases)))
        if not ranking:
            matches.append(dict(row, cluster=None, terms=[], aligned_score=None))
            continue
        ranking.sort(reverse=True)
        top = ranking[0][0]
        primary = ranking[:1]
        if training:
            primary.extend((score, cluster, terms) for score, cluster, terms in ranking[1:]
                           if score >= max(1.03, top - 0.24)
                           and (set(terms).intersection(row["aliases"]) or repeated_source[cluster] >= 2))
        for score, cluster, references in primary:
            matches.append(dict(row, cluster=cluster, terms=references, aligned_score=score,
                                fit_weight=1 / len(primary)))
    return matches


def metrics(matched, scores, cutoff, *, accepted=None):
    positives = [r for r in matched if r["label"] in POSITIVE]
    negatives = [r for r in matched if r["label"] not in POSITIVE]
    hits = lambda rows: sum(bool(r["cluster"] is not None and scores[r["cluster"]] >= cutoff) for r in rows)
    scored = matched if accepted is None else accepted
    called_positive = [r for r in scored if r["label"] in POSITIVE]
    called_negative = [r for r in scored if r["label"] not in POSITIVE]
    tp, fp = hits(called_positive), hits(called_negative)
    matching = defaultdict(set)
    for row in scored:
        if row["cluster"] is not None:
            matching[row["cluster"]].add(row["family"])
    mixed = [r for r in called_positive if r["cluster"] is not None and len(matching[r["cluster"]]) > 1]
    tp -= hits(mixed)
    found = sum(r["cluster"] is not None for r in positives)
    return {
        "positive": len(positives), "negative": len(negatives), "positive_proposed": found,
        "negative_matched": sum(r["cluster"] is not None for r in negatives),
        "true_positive": tp, "false_positive": fp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / len(positives) if positives else None,
        "mixed_family_positives": len(mixed),
        "variant_merges": sum(len(r["terms"]) > 1 for r in positives if r["cluster"] is not None),
    }
