"""Align frozen annotation families to raw proposals and evaluate end-to-end recall."""

from collections import Counter, defaultdict
from itertools import combinations
import json
import re
from pathlib import Path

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


def field_cases():
    """Cases reference observed uses, never vocabulary or proposal inputs."""
    path = Path(__file__).resolve().parents[1] / "analysis" / "culture_cases.jsonl"
    cases = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 10000):
        row = json.loads(line)
        cases.append(dict(row, id=i, family=i, period=str(row["year"]), witnesses=[]))
    return cases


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


def repeated_cores(row):
    """Short stems independently witnessed in different completions of a name."""
    if len(row["bvids"]) < 2:
        return set()
    title = compact(row["name"])
    common = {p for n in (2, 3) for p in grams(title, n) if not p.isascii()
              and sum(p in witness for witness in row["witnesses"]) >= 2
              and sum(p in alias for alias in row["aliases"]) >= 2}
    return {p for p in common if not any(p != other and p in other for other in common)}


def quoted_patterns(row):
    """Retain a quoted name or both ends of a repeatedly witnessed expression."""
    if row.get("source") or len(row["bvids"]) < 2:
        return None
    forms = set()
    for term in row["aliases"]:
        hits = sum(term in s for s in row["witnesses"])
        if not hits:
            continue
        if hits >= 2 and term == compact(row["name"]) and len(term) >= 3:
            forms.add(term)
        # Repeating the same quotation changes its duration, not its subject.
        cycle = (term + term).find(term, 1)
        if len(term) >= 4 and cycle < len(term):
            forms.add(term + "(?:" + term[:cycle] + ")*")
        # Leave at least three characters on one side and an indexed
        # four-character span on the other. Permit one variable slot.
        for i in range(3, len(term) - 2):
            for end in (i, i + 1):
                if len(term) - end >= 3 and i + len(term) - end >= 7:
                    frame = term[:i] + ".{0,4}" + term[end:]
                    if hits >= 2 or sum(bool(re.search(frame, s)) for s in row["witnesses"]) >= 2:
                        forms.add(frame)
    return re.compile("|".join(sorted(forms))) if forms else None


def lexical_matches(nodes, annotations, *, patterns=None):
    phrases = defaultdict(list)
    index = defaultdict(list)
    aliases = {term for row in annotations for term in row["aliases"]}
    short = {term for alias in aliases if len(alias) >= 4 for k in (2, 3)
             for term in grams(alias, k) if len(term) >= len(alias) / 2}
    cores = {row["id"]: repeated_cores(row) for row in annotations} if patterns else {}
    short.update(part for parts in cores.values() for part in parts)
    targets = {part for term in aliases for part in grams(term, 4)}
    names = {compact(row["name"]) for row in annotations if patterns and patterns[row["id"]]}
    targets.update(t for t in names if len(t) == 3)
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
        year = row["year"]
        candidates = {node: 0.8 for part in cores.get(row["id"], ()) for node in phrases.get((year, part), ())}
        witness = row["witnesses"]
        matcher = patterns and patterns[row["id"]]
        if len(witness) >= 2:
            common_parts = Counter(part for text in witness for part in grams(text, 4))
            terms = {entry for part, n in common_parts.items() if n >= 2 for entry in index[(year, part)]}
            for node, expression in terms:
                repeated = sum(expression in text for text in witness)
                if repeated >= 2 and len(expression) >= 4:
                    candidates[node] = 0.83 + min(0.18, len(expression) * 0.017) + 0.035 * (repeated - 2)
        for term in row["aliases"]:
            exact = phrases.get((year, term), ())
            if exact and (len(term) >= 3 or (len(term) == 2 and (row.get("source") or sum(term in s for s in witness) >= 2))):
                for node in exact:
                    candidates[node] = 1.0 + min(0.14, len(term) * 0.012)
            if (patterns or not exact) and len(term) >= 4 and sum(term in text for text in witness) >= (2 if exact else 1):
                for nearby in (year - 1, year + 1):
                    for previous in phrases.get((nearby, term), ()):
                        candidates[previous] = 0.94 + min(0.10, len(term) * 0.01)
            parts = {term} if len(term) == 3 and term in names else grams(term, 4)
            local = {entry for part in parts for entry in index[(year, part)]}
            for node, expression in local:
                if matcher and (span := matcher.search(expression)) and 2 * len(span.group()) >= len(expression):
                    candidates[node] = max(candidates.get(node, 0), 0.92)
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


def shared_frame(stem, witnessed, originals, quotes):
    """Count one maximal completion per quote, even when several aliases overlap."""
    forms = sorted((a for a in witnessed if stem in a), key=lambda a: (-len(a), a))

    def completion(text):
        return next((a for a in forms if a in text), None)

    if len({completion(s) for s in originals} - {None}) < 2:
        return False
    used = {(bv, a) for bv, text, _ in quotes if (a := completion(text))}
    return len({a for _, a in used}) >= 2 and len({bv for bv, _ in used}) >= 2


def align(annotations, mapping, examples):
    """Choose one observed group per annotation, independently of model scores."""
    patterns = {r["id"]: quoted_patterns(r) for r in annotations}
    lexical = lexical_matches(mapping, annotations, patterns=patterns)
    membership = mapping["cluster"].to_numpy()
    node_words = mapping["term"]
    interesting = sorted({int(membership[i]) for aliases in lexical.values() for i in aliases})
    subset = mapping.filter(pl.col("cluster").is_in(interesting))
    volume = defaultdict(dict)
    for cluster, term, n in subset.group_by("cluster", "term").agg(pl.col("n").sum()).sort("term").iter_rows():
        volume[cluster][term] = n
    evidence = (examples.filter(pl.col("cluster").is_in(interesting) & pl.col("literal"))
                .select("cluster", "bvid", "text", "term").collect(engine="streaming"))
    quotes = defaultdict(list)
    for cluster, bvid, text, term in evidence.iter_rows():
        quotes[cluster].append((bvid, compact(text), term))
    # An explicit negative review belongs to the observed group. Resolve it
    # before projecting a workbook family onto competing candidate groups.
    matches = {}
    reviewed_negative = set()

    def negative_review(row):
        return row.get("source") in ("feedback", "cluster") and row["label"] not in POSITIVE

    for row in sorted(annotations, key=negative_review, reverse=True):
        pattern = patterns[row["id"]]
        references = set(row["bvids"])
        aliases = set(row["aliases"])
        originals = row["witnesses"]
        witnessed = {a for a in aliases if any(a in text for text in originals)}
        # Independent parts on either side of a variable slot can corroborate
        # a phrase. Overlapping substrings of the anchor are not corroboration.
        title = compact(row["name"])
        cores = repeated_cores(row)
        named = {term for term in aliases if len(term) >= 4 and term in title}
        # Keep the common frame of different recorded completions. A truncated
        # node must recur with that whole frame in its own independent quotes.
        frames = Counter(g for text in originals for g in grams(text, 4))
        frames = {g for g, n in frames.items() if n >= 2 and any(g in a for a in aliases)}
        context = {}
        by_cluster = defaultdict(dict)
        for node, score in lexical[row["id"]].items():
            term = node_words[node]
            if term not in aliases and score < 0.92 and sum(term in text for text in originals) < 2:
                continue
            if term not in context and any(term in a for a in aliases):
                recurring = Counter(g for t in originals if term in t for g in grams(t.replace(term, " "), 3))
                context[term] = {g for g, n in recurring.items() if n >= 2 and " " not in g}
            by_cluster[int(membership[node])][term] = score
        ranking = []
        for cluster, phrases in by_cluster.items():
            anchors, uses, related, complete = set(), set(), set(), set()
            seen, grounded = Counter(), Counter()
            exact = aliases.intersection(phrases)
            # A full alternative wording can recur alongside a distinct, witnessed name.
            jointly_used = set()
            recurring = set()
            for bv, text, term in quotes[cluster]:
                if term not in text:
                    continue
                seen[term] += 1
                direct = any(a in text for a in aliases)
                match = pattern and pattern.search(text)
                if match and 2 * len(match.group()) >= len(term) and (
                        match.group() in term or any(g in match.group() for g in grams(term, 4))):
                    direct = True
                    recurring.add(bv)
                if direct:
                    complete.add(bv)
                    if term in exact and any(a not in term and term not in a and a in text
                                             for a in witnessed):
                        jointly_used.add(bv)
                if not direct and term in phrases:
                    direct = any(term != g and term in g and g in text for g in frames)
                if not direct and term in phrases and context.get(term):
                    direct = any(g in text.replace(term, " ") for g in context[term])
                if direct:
                    grounded[term] += 1
                    related.add(bv)
                if term in phrases and (direct or bv in references):
                    uses.add(bv)
                    if bv in references:
                        anchors.add(bv)
                        if term in cores and not direct:
                            grounded[term] += 1
            if row.get("source"):
                confirmed = row["name"] in exact and anchors
            else:
                if len(recurring) >= 2:
                    uses.update(recurring)
                confirmed = anchors or len(recurring) >= 2 or (len(related) >= 2 and (
                    (exact & (named | witnessed)) or len(exact) >= 2 or len(jointly_used) >= 2 or any(
                        sum(t in text for text in originals) >= 2 for t in phrases)))
            # A short form can inherit the label only if independent uses
            # actually supply its missing words or the original cited works.
            primary = max(volume[cluster], key=volume[cluster].get)
            cited_core = primary in cores and primary in phrases and len(anchors) >= 2
            if not confirmed or (not exact and len(complete) < 2 and not cited_core):
                continue
            # Partially matching forms count only to the extent that their literal
            # uses actually contain the labelled expression. Pool recurring periods.
            mass = volume[cluster]
            support = sum(n * grounded[t] / max(1, seen[t]) for t, n in mass.items())
            purity = support / max(1, sum(mass.values()))
            if title in exact and len(exact) == 1:
                # The intact phrase and its component nodes can share one work.
                # Use the fraction of distinct works that contain the whole phrase.
                purity = max(purity, len(complete) / max(1, len({bv for bv, _, _ in quotes[cluster]})))
            # A review of a former group may now describe just one minor
            # neighbour. Such a review cannot label the whole merged group.
            if row.get("source") and primary not in exact and purity < 0.5:
                continue
            # A shared core can lead its full wording after merging. Compare
            # their volumes and require the full reading on distinct works.
            coupled = (not row.get("source") and primary not in exact and
                       sum(primary in t for t in originals) >= 2 and
                       any(primary in t and t in witnessed and 2 * mass[t] >= mass[primary]
                           and grounded[t] >= 2 for t in exact) and len(complete) >= 2)
            if row["label"] in POSITIVE:
                if len(uses) < 2:
                    continue
                if purity < 0.5:
                    intact = coupled or primary in exact or (primary in phrases and primary in title and
                                                  shared_frame(primary, witnessed, originals, quotes[cluster]))
                    if not intact or seen[primary] < 2:
                        continue
            specificity = max((len(t) for t in exact & (named | witnessed)), default=0)
            strength = (max(phrases.values()) + 0.3 * bool(anchors) + 0.3 * np.log1p(specificity)
                        + 0.3 * (primary in exact or coupled) + 0.6 * (primary in named) + 0.6 * (title in exact)
                        + 0.4 * purity + 0.08 * np.log1p(len(related)))
            # A second choice needs its own repeated use of the full form or
            # of the frame shared by multiple documented completions.
            standalone = any(primary in text and not any(
                primary != a and primary in a and a in text for a in aliases) for text in originals)
            complete_anchor = (primary in exact and standalone and seen[primary] >= 2 and len(complete) >= 2
                               and (len(exact) >= 2 or len(anchors) >= 2 or any(g in primary for g in frames)))
            # Only a cluster with predominantly complete uses can compete
            # with a separately reviewed, ordinary reading of the name.
            variant = (len(recurring) >= 2 and purity >= 0.5 and grounded[primary] >= 2
                       and pattern.fullmatch(primary) is not None)
            ranking.append((float(strength), cluster, sorted(t for t in phrases if grounded[t]), complete_anchor or variant))
        chosen = max(ranking, default=(None, None, [], False))
        if not row.get("source") and row["label"] in POSITIVE and chosen[1] in reviewed_negative:
            # Never transfer the positive label to a secondary fragment.
            chosen = max((r for r in ranking if r[3] and r[1] not in reviewed_negative),
                         default=(None, None, [], False))
        score, cluster, terms, _ = chosen
        if negative_review(row) and cluster is not None:
            reviewed_negative.add(cluster)
        matches[row["id"]] = dict(row, cluster=cluster, terms=terms, aligned_score=score)
    return [matches[row["id"]] for row in annotations]


def mixed_clusters(matched):
    matching = defaultdict(set)
    for row in matched:
        if row["cluster"] is not None:
            matching[row["cluster"]].add(row["family"])
    return {cluster for cluster, families in matching.items() if len(families) > 1}


def metrics(matched, scores, cutoff):
    positives = [r for r in matched if r["label"] in POSITIVE]
    negatives = [r for r in matched if r["label"] not in POSITIVE]
    hits = lambda rows: sum(bool(r["cluster"] is not None and scores[r["cluster"]] >= cutoff) for r in rows)
    tp, fp = hits(positives), hits(negatives)
    shared = mixed_clusters(matched)
    mixed = [r for r in positives if r["cluster"] is not None and r["cluster"] in shared]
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
