"""Align frozen annotation families to raw proposals and evaluate end-to-end recall."""

from collections import Counter, defaultdict
from itertools import combinations
import json
import re

import numpy as np
from openpyxl import load_workbook
import polars as pl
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


def surrounding_grams(text, phrase):
    return set().union(*(grams(part, 4) for part in text.split(phrase)))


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


def final_audit_ids(clusters):
    population = np.asarray(sorted(set(clusters)), dtype=np.int32)
    sampled = np.random.default_rng(18031).choice(population, min(60, len(population)), replace=False)
    return set(sampled.tolist())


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
    phrases = defaultdict(list)
    index = defaultdict(list)
    aliases = {term for row in annotations for term in row["aliases"]}
    short = {term for alias in aliases if len(alias) >= 4 for k in (2, 3)
             for term in grams(alias, k) if len(term) >= len(alias) / 2}
    targets = {part for term in aliases for part in grams(term, 4)}
    for row in annotations:
        counted = Counter(part for original in row["witnesses"] for part in grams(original, 4))
        targets.update(part for part, count in counted.items() if count >= 2)
    intersect = (nodes.select("node", "year", "term", pl.col("term")
                              .str.extract_many(sorted(targets), overlapping=True).list.unique().alias("parts"))
                 .filter((pl.col("parts").list.len() > 0) | pl.col("term").is_in(sorted(aliases | short))))
    for node, year, term, parts in intersect.iter_rows():
        if term in aliases or term in short:
            phrases[(year, term)].append(node)
        for part in parts:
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
            exact = phrases.get((year, term), ())
            if exact and (len(term) >= 3 or (len(term) == 2 and sum(term in s for s in witness) >= 2)):
                for node in exact:
                    candidates[node] = 1.0 + min(0.14, len(term) * 0.012)
            elif len(term) >= 4 and any(term in text for text in witness):
                for nearby in (year - 1, year + 1):
                    for previous in phrases.get((nearby, term), ()):
                        candidates[previous] = 0.94 + min(0.10, len(term) * 0.01)
            local = {entry for part in grams(term, 4) for entry in index[(year, part)]}
            for node, expression in local:
                shorter, longer = sorted((term, expression), key=len)
                if len(shorter) >= 4 and len(shorter) / len(longer) >= 0.64 and shorter in longer:
                    value = 0.64 + 0.34 * len(shorter) / len(longer)
                    if value > candidates.get(node, 0):
                        candidates[node] = value
            for size in (2, 3):
                for part in grams(term, size).intersection(short):
                    if len(part) / len(term) >= 0.5:
                        for node in phrases.get((year, part), ()):
                            candidates.setdefault(node, 0.65 + 0.24 * len(part) / len(term))
        results[row["id"]] = candidates
    return results


def align(annotations, lexical, membership, examples, node_words, node_volume, *, training=False, eligible=None):
    # Only inspect raw representatives of already proposed communities.
    interesting = {int(membership[i]) for aliases in lexical.values() for i in aliases}
    relevant = {bvid for record in annotations for bvid in record["bvids"]}
    evidence = (examples.filter(pl.col("cluster").is_in(sorted(interesting)) | pl.col("bvid").is_in(sorted(relevant)))
                .select("cluster", "bvid", "text", "term", "literal").collect(engine="streaming"))
    quotes = defaultdict(list)
    by_source = defaultdict(set)
    for cluster, bvid, text, term, literal in evidence.iter_rows():
        quotes[cluster].append((bvid, compact(text), term, literal))
        if bvid in relevant:
            by_source[bvid].add(cluster)
    mass = np.bincount(membership, weights=node_volume)
    matches = []
    for row in annotations:
        references = set(row["bvids"])
        explicit_aliases = set(row["aliases"])
        original = row["witnesses"]
        by_cluster = defaultdict(dict)
        supported = Counter()
        for node, score in lexical[row["id"]].items():
            cluster = int(membership[node])
            if eligible is not None and cluster not in eligible:
                continue
            phrase = node_words[node]
            by_cluster[cluster][phrase] = max(score, by_cluster[cluster].get(phrase, 0))
            if score >= 0.9:
                supported[cluster] += node_volume[node]
        repeated_source = Counter(cluster for bvid in references for cluster in by_source[bvid])
        for cluster, count in repeated_source.items():
            if count >= 2 and cluster not in by_cluster and (eligible is None or cluster in eligible):
                by_cluster[cluster] = {"": 0.77}
        ranking = []
        witness_context = {}
        for cluster, phrase_scores in by_cluster.items():
            exact = explicit_aliases.intersection(phrase_scores)
            preferred = {a for a, weight in phrase_scores.items() if weight >= 0.92 and a}
            anchored, characteristic, instances = set(), set(), set()
            for bvid, text, term, literal in quotes[cluster]:
                if bvid in references and (term in phrase_scores or not preferred):
                    anchored.add(bvid)
                if not literal or term not in phrase_scores:
                    continue
                if term in preferred:
                    instances.add(bvid)
                if any(a in text for a in explicit_aliases):
                    characteristic.add(bvid)
                elif term in text:
                    if term not in witness_context:
                        witness_context[term] = [surrounding_grams(witness, term) for witness in original]
                    surrounding = surrounding_grams(text, term)
                    if any(len(surrounding & reference) >= 3 for reference in witness_context[term]):
                        characteristic.add(bvid)
            witnesses = sum(any(a in text for a in preferred) for text in original)
            separate = {a for a in exact if not any(a != b and a in b for b in exact)}
            purity = min(1, supported[cluster] / max(1, mass[cluster]))
            confirmed = (len(anchored) >= 2 or (anchored and (exact or characteristic))
                         or (exact and (len(characteristic) >= 2 or (len(instances) >= 2 and witnesses >= 2)))
                         or (len(separate) >= 2 and witnesses >= 2 and purity >= 0.25)
                         or (len(characteristic) >= 2 and witnesses >= 2 and preferred))
            if not confirmed and (training or eligible is not None or not (exact and instances)):
                continue
            strength = (max(phrase_scores.values()) + 0.28 * bool(exact) + 0.23 * len(anchored)
                        + 0.12 * min(3, len(characteristic)) + 0.05 * min(3, witnesses) + 0.27 * purity)
            ranking.append((strength, cluster, sorted(preferred or set(phrase_scores))))
        if not ranking:
            matches.append(dict(row, cluster=None, terms=[], aligned_score=None))
            continue
        ranking.sort(reverse=True)
        top = ranking[0][0]
        primary = ranking[:1]
        if training:
            primary.extend((score, cluster, terms) for score, cluster, terms in ranking[1:]
                           if score >= top - 0.19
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
        "variant_merges": sum(any(a not in b and b not in a for a, b in combinations(r["terms"], 2))
                              for r in positives if r["cluster"] is not None),
    }
