"""Generate contextual rules from discovery BV and replay them across the archive."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
import hashlib
from itertools import combinations
import math
import re
import time
from zoneinfo import ZoneInfo

import polars as pl

from processing.trend_corpus import (
    DEPTH_STRATUM, DOC, REPLY_PREFIX, Run, interaction_depth, normalize, read_json, usable,
    write_json, write_parquet,
)
from processing.trend_lexical import REMAKE, admissible, exact_words, make_automaton
from processing.trend_semantic import configure_text_cache, normalized, word_tokens

COUNT_SCHEMA = {"key": pl.String, "date": pl.Date, "region": pl.String, "channel": pl.String,
                "holdout": pl.Boolean, "depth": pl.UInt8, "c": pl.UInt64, "independent_c": pl.UInt64}
CUE = r"出处|是什么梗|什么意思|名场面|空耳|谐音|翻拍|翻跳|仿妆|二创|改编|复刻|鬼畜|接龙|模仿|解读|挑战|同款|跟拍|打卡|开箱|试吃|翻唱|恶搞|致敬|梗来源|梗的由来"
QUOTED = re.compile(r'[「“『《【"]([^」”』》】"\n]{4,28})[」”』》】"]')
SIGNATURE_NOISE = re.compile(r"第[\d一二三四五六七八九十百]+[集期弹话章节]|[\W_]+|[0-9]+", re.UNICODE)


def excerpt(text, term, size=110):
    i = normalized(text).find(term)
    if i < 0:
        return text[:2 * size]
    return text[max(0, i-size):i+len(term)+size]


def key_text(text, channel):
    """Identify duplicated video headlines while preserving independent reaction BV."""
    value = normalized(text)
    if channel == "comment":
        value = re.sub(REPLY_PREFIX, "", value)
    title = value.split("\n", 1)[0] if channel == "video" else value
    form = SIGNATURE_NOISE.sub("", title)[:96] or title
    return form


def rows_for_run(run, month):
    for batch in run.video_batches(month):
        yield usable(batch).with_columns(run.split(), run.reference())
    interaction, _ = run.interaction_month(month)
    yield interaction


def choose_probes(run):
    """Pick distinct evidence units under an adaptive, observable working budget."""
    lexical = read_json(run.work / "lexical_candidates.json")["candidates"]
    strata = defaultdict(list)
    omitted, used, windows = Counter(), set(), defaultdict(set)
    for candidate in lexical:
        term = candidate["term"]
        for source in candidate["sources"]:
            month, channel, source_name = (source[k] for k in ("month", "channel", "source"))
            length = min(len(term), 18)
            # Rank time localization and corpus specificity. Retain short
            # expressions separately from long formulas and quoted clauses.
            if source_name == "full_clauses":
                concentration = source["peak_n"] / max(1, source["n"])
                contrast = math.log1p(max(0., source["contrast"]))
                signal = contrast * (0.5 + concentration**.45) * (1 + math.log1p(length) / 5)
            else:
                signal = source["contrast"] * (1 + math.log1p(length) / 6)
                if source["sample_bv"] < 3:
                    omitted["sample_single_region_insufficient_support"] += 1
                    continue
            # 2-4 chars remain eligible for conditional or narrow usage.
            size_band = 0 if length <= 4 else 1 if length <= 9 else 2
            strata[month, channel, source_name, size_band].append((signal, candidate["id"], term))
    groups = defaultdict(list)
    for (month, channel, method, _), items in strata.items():
        items.sort(key=lambda x: (-x[0], x[2]))
        # Resolution grows with the observed diversity of the source. This
        # sampling limit applies to short verbatim excerpts awaiting review.
        capacity = max(2, round(5.2 * len(items)**.36))
        kept = []
        for score, identifier, term in items:
            # Collapse obvious substring probes at this same nominated time;
            # this optimization claims no equality of meanings.
            if len(term) > 3 and any(term in selected or selected in term for selected in kept[-32:]
                                      if abs(len(term) - len(selected)) <= 2):
                omitted["nested_probe_same_nominated_period"] += 1
                continue
            if len(kept) >= capacity:
                omitted["below_context_sampling_resolution"] += 1
                continue
            kept.append(term)
            groups[term].append({"id": identifier, "month": month, "channel": channel,
                                 "method": method, "priority": score})
            windows[month].add(term)
            used.add(identifier)
    # Every evidence unit gets a same-regime comparison lookup. Keep historical
    # time and source in the examples so common words can split into usages.
    for term, records in groups.items():
        observed = sorted({row["month"] for row in records})
        for month in observed:
            pos = run.months.index(month)
            alternatives = [i for i in (pos - 2, pos + 2, pos - 1, pos + 1)
                            if 0 <= i < len(run.months) and run.months[i] not in observed]
            if alternatives:
                windows[run.months[alternatives[0]]].add(term)
    write_json(run.work / "retrieval_index.json", {
        "groups": groups, "windows": {month: sorted(v) for month, v in windows.items()},
        "summary": {"nominated_terms": len(lexical), "selected_distinct_probes": len(used),
                    "other_signals": dict(omitted)},
    })
    return groups, windows


def candidate_month(run, month, terms):
    path = run.work / "retrieval" / f"{month}.parquet"
    if path.exists():
        return
    started = time.perf_counter()
    terms = sorted(terms)
    size = run.cfg["discovery"]["evidence"]["examples_per_query"]
    results = []
    schema = {
        "term": pl.String, "channel": pl.String, "examples": pl.List(pl.Struct({
            "bvid": pl.String, "region": pl.String, "date": pl.Date, "text": pl.String,
            "weight": pl.UInt64, "cue": pl.Boolean,
        }))
    }
    if terms:
        for raw in rows_for_run(run, month):
            rows = raw.filter(~pl.col("holdout"))
            found = (
                rows.select("bvid", "region", "date", "channel", "text", normalize(pl.col("text")).alias("value"))
                .with_columns(pl.col("value").str.extract_many(terms, overlapping=True).list.unique().alias("term"))
                .filter(pl.col("term").list.len() > 0)
                .explode("term")
                .with_columns(pl.struct("bvid", "date", "term").hash(seed=891).alias("weight"),
                              pl.col("value").str.contains(CUE).alias("cue"))
                .group_by("term", "channel")
                .agg(pl.struct("bvid", "region", "date", "text", "weight", "cue")
                     .bottom_k_by("weight", k=size).alias("random"),
                     pl.struct("bvid", "region", "date", "text", "weight", "cue")
                     .filter(pl.col("cue")).bottom_k_by(pl.col("weight").filter(pl.col("cue")), k=4).alias("usage"))
                .select("term", "channel", pl.concat_list("random", "usage").alias("examples"))
            )
            results.append(found)
    if results:
        combined = pl.concat(results).group_by("term", "channel").agg(pl.col("examples").explode())
        docs = combined.explode("examples").unnest("examples").filter(pl.col("bvid").is_not_null())
        docs = docs.sort("weight").unique(subset=["term", "channel", "bvid"], keep="first")
        random = docs.sort("weight").group_by("term", "channel", maintain_order=True).head(size)
        usage = docs.filter(pl.col("cue")).sort("weight").group_by("term", "channel", maintain_order=True).head(4)
        final = pl.concat([random, usage]).unique(subset=["term", "channel", "bvid"]).group_by("term", "channel").agg(
            pl.struct("bvid", "region", "date", "text", "weight", "cue").alias("examples")
        ).select(list(schema))
    else:
        final = pl.DataFrame(schema=schema)
    write_parquet(path, final)
    print(f"Context {month}: {len(terms):,} probes, {final.height:,} term-channels, "
          f"{time.perf_counter()-started:.1f}s", flush=True)


def retrieve(run):
    # Review contexts are selected from discovery BV and from multiple
    # nomination/comparison months. Frozen rules later scan every month.
    index = run.work / "retrieval_index.json"
    if index.exists():
        windows = read_json(index)["windows"]
    else:
        _, windows = choose_probes(run)
    for month in run.months:
        candidate_month(run, month, windows.get(month, ()))


def order_doc(row):
    return (str(row["date"]), row["bvid"], row["channel"])


def long_shingles(value):
    text = SIGNATURE_NOISE.sub("", normalized(value))
    return {text[i:i+9] for i in range(len(text)-8)} if len(text) >= 72 else set()


def separate_copies(examples):
    kept, video_forms = [], []
    for doc in examples:
        if doc["channel"] == "video":
            signal = long_shingles(doc["text"])
            if any(len(signal & prior) >= .72 * min(len(signal), len(prior))
                   for prior in video_forms if signal and prior):
                continue
            video_forms.append(signal)
        kept.append(doc)
    return kept



def diverse_docs(rows, limit, *, term=""):
    docs = []
    bvs, forms = set(), set()
    for row in rows:
        form = key_text(row["text"], row["channel"])
        if row["bvid"] in bvs or not form or form in forms:
            continue
        bvs.add(row["bvid"])
        forms.add(form)
        doc = {k: row[k] for k in ("bvid", "date", "region", "channel", "text")}
        doc["text"] = excerpt(doc["text"], term, 110) if term else doc["text"][:300]
        docs.append(doc)
        if len(docs) == limit:
            break
    return docs


def prepare_review(run, lexical_only=False):
    lexical_path = run.work / "review_lexical.json"
    path = lexical_path if lexical_only else run.work / "review_inputs.json"
    if path.exists():
        return read_json(path)
    if lexical_path.exists():
        base = read_json(lexical_path)
        cases, fates, summary = base["cases"], base["pre_review"], base["retrieval_summary"]
    else:
        index = read_json(run.work / "retrieval_index.json")
        records = defaultdict(list)
        for month in run.months:
            for term, channel, examples in pl.read_parquet(run.work / "retrieval" / f"{month}.parquet").iter_rows():
                for row in examples:
                    records[term].append({**row, "channel": channel, "month": month})
        cases, fates = [], {}
        for term, sources in sorted(index["groups"].items()):
            by_year = defaultdict(list)
            for row in sources:
                by_year[row["month"][:4]].append(row)
            for year, nominated in sorted(by_year.items()):
                identifier = f"{nominated[0]['id']}-{year}"
                month_set = {row["month"] for row in nominated}
                nearby = [row for row in records[term] if row["month"] in month_set]
                comparison = [row for row in records[term] if row["month"] not in month_set]
                # Present both a sample of recurring use and a different place or
                # time to the reviewer. None of these texts came from holdout.
                cues = sorted(nearby, key=lambda row: (not row["cue"], row["weight"]))
                primary = sorted(nearby, key=lambda row: row["weight"])
                contrast = sorted(comparison, key=lambda row: (row["month"][:4] != year, row["weight"]))
                docs = diverse_docs([*primary[:4], *cues[:5], *contrast[:3], *primary[4:]], 9, term=term)
                if len(docs) < 2:
                    fates[identifier] = {"status": "insufficient", "reason": "fewer_than_two_distinct_contexts",
                                         "term": term}
                    continue
                cases.append({"id": identifier, "hint": term, "terms": [term], "source": "lexical",
                              "origins": list(dict.fromkeys(row["id"] for row in nominated)),
                              "months": sorted(month_set), "examples": docs})
        summary = index["summary"]
        write_json(lexical_path, {"cases": cases, "pre_review": fates, "retrieval_summary": summary})
    if lexical_only:
        print(f"Review input: {len(cases):,} lexical groups, {len(fates):,} without independent excerpts", flush=True)
        return {"cases": cases, "pre_review": fates, "retrieval_summary": summary}
    topics = read_json(run.work / "semantic_candidates.json")
    for topic in topics["topics"]:
        terms = [term for term in topic["terms"] if admissible(term)]
        cases.append({"id": topic["id"], "hint": " / ".join(terms[:7]), "terms": terms,
                      "source": "semantic", "origins": [topic["id"]],
                      "months": sorted({row["month"] for row in topic["strata"]}),
                      "examples": diverse_docs(topic["examples"], 9)})
    write_json(path, {"cases": cases, "pre_review": fates, "retrieval_summary": summary})
    print(f"Review input: {len(cases):,} case groups with separate context evidence; "
          f"{len(fates):,} had too few distinct excerpts", flush=True)
    return read_json(path)


def contextual_resamples(run):
    """Separate a term's specific usage when its recurring context changes."""
    configure_text_cache(run)
    index = read_json(run.work / "retrieval_index.json")
    all_terms = {
        term: rows for term, rows in index["groups"].items()
        if len({row["month"] for row in rows}) > 1
    }
    observed = defaultdict(lambda: defaultdict(list))
    for month in run.months:
        frame = pl.read_parquet(run.work / "retrieval" / f"{month}.parquet")
        frame = frame.filter(pl.col("term").is_in(list(all_terms)))
        for term, channel, examples in frame.iter_rows():
            observed[term][month].extend({**doc, "channel": channel} for doc in examples)
    extra = []
    for term, phases in observed.items():
        nominations = defaultdict(list)
        for info in all_terms[term]:
            nominations[info["month"]].append(info)
        samples = {}
        tokens = {}
        for period, group in phases.items():
            docs = diverse_docs(sorted(group, key=lambda d: (not d["cue"], d["weight"])), 10, term=term)
            docs = separate_copies(docs)
            if len(docs) < 2:
                continue
            samples[period] = docs
            terms = []
            for doc in docs:
                value = normalized_doc(doc).replace(term, "")
                terms.append({word for word in word_tokens(value) if len(word) >= 3 and admissible(word)})
            tokens[period] = terms
        total = Counter(word for chunk in tokens.values() for words in chunk for word in words)
        n = sum(len(chunk) for chunk in tokens.values())
        previous_pivots = set()
        for period, choices in sorted(nominations.items()):
            if period not in samples:
                continue
            local = tokens[period]
            outside = n - len(local)
            if outside < 2:
                continue
            present = Counter(word for words in local for word in words)
            found = []
            for word, occurrences in present.items():
                if occurrences < 2 or word in previous_pivots:
                    continue
                elsewhere = total[word] - occurrences
                excess = (occurrences + .5) / (len(local) + 1) - (elsewhere + .5) / (outside + 1)
                if excess > 0 and occurrences > elsewhere:
                    found.append((excess * math.sqrt(occurrences) * math.log1p(len(word)), word))
            if not found:
                continue
            _, pivot = max(found)
            active = [doc for doc, words in zip(samples[period], local) if pivot in words]
            controls = [doc for other, docs in samples.items() if other != period
                        for doc, words in zip(docs, tokens[other]) if pivot not in words]
            contrasts = diverse_docs(controls, 3)
            if not contrasts:
                continue
            previous_pivots.add(pivot)
            mixed = [*active[:3], *contrasts[:2], *active[3:], *contrasts[2:]]
            identifier = choices[0]["id"]
            extra.append({"id": f"{identifier}-{period}-usage", "hint": f"{term} / {pivot}",
                          "anchor": term, "terms": [term, pivot], "source": "lexical",
                          "origins": [identifier], "months": [period], "examples": mixed[:8]})
    write_json(run.work / "review_drift.json", {"cases": extra})
    print(f"Context change: {len(extra):,} automatically separated term/period uses", flush=True)
    return extra





class Rules:
    def __init__(self, records, context):
        self.records = records
        self.context = context
        self.terms = sorted({term for rule in records for branch in rule["branches"] for term in branch})
        self.probe_anchors = sorted({branch[0] for rule in records for branch in rule["branches"]})
        self.anchors = sorted({max(branch, key=len) for rule in records for branch in rule["branches"]})
        self.matchers = make_automaton(self.terms)
        index = {term: i for i, term in enumerate(self.terms)}
        self.by_anchor = defaultdict(list)
        for rule in records:
            for branch_number, branch in enumerate(rule["branches"]):
                indices = [index[term] for term in branch]
                self.by_anchor[indices[0]].append((
                    rule["key"], indices, rule.get("channels"), rule.get("cross_field", False), branch_number,
                ))

    def check(self, text, channel, *, branch_info=False):
        if channel == "comment":
            text = re.sub(REPLY_PREFIX, "", text)
        offsets = defaultdict(list)
        for index, start, end in exact_words(self.matchers, text):
            offsets[index].append((start, end))
        accepted, queried = defaultdict(list), {}
        for anchor in offsets.keys() & self.by_anchor.keys():
            for key, branch, channels, cross_field, branch_number in self.by_anchor[anchor]:
                if channels and channel not in channels:
                    continue
                queried[key] = self.terms[anchor]
                if not all(index in offsets for index in branch):
                    continue
                for start, end in offsets[anchor]:
                    left, right = max(0, start-self.context), min(len(text), end+self.context)
                    if not cross_field:
                        left = max(left, text.rfind("\n", 0, start) + 1)
                        delimiter = text.find("\n", end)
                        if delimiter != -1:
                            right = min(right, delimiter)
                    if all(any(left <= a and b <= right for a, b in offsets[i]) for i in branch[1:]):
                        accepted[key].append(branch_number)
                        break
        if branch_info:
            return dict(accepted), queried
        return dict.fromkeys(accepted), queried


def priority(bvid, day, key):
    return hashlib.blake2s(f"{bvid}|{day}|{key}".encode(), digest_size=8).digest()




def indexes(values, size):
    if isinstance(values, str):
        values = [int(value) for value in re.findall(r"[1-9]", values)]
    return sorted({i-1 for i in values if type(i) is int and 1 <= i <= size}) if isinstance(values, list) else []


def normalized_doc(doc):
    text = normalized(doc["text"])
    return re.sub(REPLY_PREFIX, "", text) if doc["channel"] == "comment" else text


def matches_branch(branch, doc, context):
    text = normalized_doc(doc)
    for field in text.splitlines():
        pos = field.find(branch[0])
        while pos >= 0:
            zone = field[max(0, pos-context):pos+len(branch[0])+context]
            if all(word in zone for word in branch[1:]):
                return True
            pos = field.find(branch[0], pos + 1)
    return False


def observed_aliases(rule, branches, ordinary, context):
    """Expose independently attested spellings within an already validated matcher."""
    delimiters = r'[。！？、：；!?|,，“”「」『』》《（）【】/\[\]\r\n]+'
    controls = rule["control_examples"] + [row["example"] for row in ordinary if row["label"] == "B"]
    aliases = {}
    for item in branches:
        branch = item["terms"]
        progress = {"discovery": defaultdict(set), "holdout": defaultdict(set)}
        cohorts = {
            "discovery": rule["discovery_examples"],
            "holdout": [row["example"] for row in item["support"] if row["label"] == "A"],
        }
        for cohort, docs in cohorts.items():
            for doc in docs:
                if not matches_branch(branch, doc, context):
                    continue
                for line in re.split(delimiters, normalized_doc(doc)):
                    value = line.strip(" -_~")
                    for word in branch:
                        if (value not in branch and len(word) < len(value) <= len(word) + 4
                            and (value.startswith(word) or value.endswith(word)) and admissible(value)
                            and not any(char in value for char in "[]#~")):
                            progress[cohort][value].add(doc["bvid"])
        for alias in progress["discovery"].keys() & progress["holdout"].keys():
            if any(matches_branch([alias, *branch], doc, context) for doc in controls):
                continue
            discovery, holdout = progress["discovery"][alias], progress["holdout"][alias]
            if len(holdout) < 2 and len(discovery) < 2:
                continue
            aliases[alias] = {"text": alias, "within_verified_branch": branch,
                              "discovery_bvids": sorted(discovery), "holdout_bvids": sorted(holdout)}
    return [aliases[word] for word in sorted(aliases)]



def review_records(path):
    from processing.trend_association import existing

    return existing(path)


def learn_branches(case, name, positives, other_docs, context):
    """Extract a small covering set of rules supported by two independent BV."""
    from processing.trend_lexical import ngrams

    conjecture = normalized(name)
    hints = [term for term in case["terms"] if admissible(term)]
    if admissible(conjecture):
        hints.insert(0, conjecture)
    original = normalized(case.get("anchor", case["hint"])) if case["source"] == "lexical" else ""
    inherited = set(hints[:8])
    action = {term for term in word_tokens(name) if admissible(term)}
    anchors = tuple(dict.fromkeys([conjecture, *sorted(action)]))
    if original:
        anchors = (original,)
    candidates = set(inherited) | action | set(anchors)
    spec = {"character_ngrams": [2, 8], "word_ngrams": [1, 3]}
    texts = [normalized_doc(doc) for doc in positives]
    other = [normalized_doc(doc) for doc in other_docs]
    for value in texts:
        candidates.update(ngrams(value, spec))
        candidates.update(word for word in QUOTED.findall(value) if admissible(word))
    options, presence = [], {}
    for term in candidates:
        positives_hit = {i for i, text in enumerate(texts) if term in text}
        if len(positives_hit) < 2:
            continue
        ordinary_hit = {i for i, text in enumerate(other) if term in text}
        presence[term] = (positives_hit, ordinary_hit)
        # Prefer corpus-specific observed forms to very short fragments,
        # while a known ambiguous anchor remains eligible for conjunctions.
        value = math.log1p(len(term)) + (term in inherited) * 1.6
        if case.get("source_use") and term in hints:
            value += 2.0
        tied = (original in term or term == conjecture) if original else (
            term == conjecture or any(token in term for token in action)
        )
        if tied and not ordinary_hit and (len(term) > 2 or term == conjecture):
            options.append((value + len(positives_hit)**.5, (term,), positives_hit))
    qualifiers = sorted(presence, key=lambda word: (
        -(len(presence[word][0]) / (1 + len(presence[word][1]))),
        -(word in inherited), -min(len(word), 14), word
    ))[:32]
    substantive = {piece for value in texts for piece in word_tokens(value) if admissible(piece)}
    for term in anchors:
        if term not in presence:
            continue
        for qualifier in qualifiers:
            if qualifier not in substantive or term == qualifier or term in qualifier or qualifier in term:
                continue
            clause = (term, qualifier)
            possible = presence[term][0] & presence[qualifier][0]
            if len(possible) < 2 or any(matches_branch(clause, doc, context) for doc in other_docs):
                continue
            proof = {i for i in possible if matches_branch(clause, positives[i], context)}
            if len(proof) >= 2:
                options.append((1.6 + math.log1p(len(term)+len(qualifier)) + len(proof)**.5,
                                clause, proof))
    selected, evidence = [], []
    remaining = set(range(len(positives)))
    for _, clause, uses in sorted(options, key=lambda item: (-item[0], item[1])):
        if not (uses & remaining):
            continue
        selected.append(list(clause))
        evidence.append({"branch": list(clause), "bvids": [positives[i]["bvid"] for i in sorted(uses)]})
        remaining -= uses
        if not remaining:
            break
    return selected, evidence


def make_rule(case, review, context):
    proposal = review.get("proposal", [])
    if len(proposal) != 6 or not all(isinstance(proposal[i], str) for i in (0, 1, 2, 5)):
        return None, "ordinary_or_repeated_copy" if review["label"] == "B" else "no_grounded_rule"
    name, definition, category = (value.strip() for value in proposal[:3])
    yes, no, bridge = proposal[3:]
    if not all((name, definition, category)) or len(definition) < 4 or definition == name:
        return None, "missing_concrete_description"
    docs = case["examples"][:8]
    positive_indices = indexes(yes, len(docs))
    negative_indices = indexes(no, len(docs))
    positives = [docs[i] for i in positive_indices if i not in negative_indices]
    if len(positives) < 2:
        return None, "one_independent_example_of_use"
    positives = separate_copies(positives)
    if len(positives) < 2:
        return None, "copied_descriptions_or_serial_uploads"
    controls = [docs[i] for i in negative_indices]
    other = [doc for doc in docs if doc not in positives]
    branches, branch_proofs = learn_branches(case, name, positives, other, context)
    if not branches:
        return None, "ordinary_context_or_no_verified_literal"
    rule = {
        "key": case["id"], "name": name.strip(" \n《》「」")[:48], "definition": definition[:250],
        "category": category[:20], "branches": branches, "branch_proofs": branch_proofs,
        "primary": branches[0][0], "variant_basis": bridge[:250],
        "origins": case["origins"], "path": case["source"],
        "nominated_months": case["months"],
        "discovery_examples": positives, "control_examples": controls,
        "review_confidence": review["probabilities"][0],
    }
    return rule, None




def draft_rules(run):
    path = run.work / "draft_rules.json"
    if path.exists():
        return read_json(path)
    configure_text_cache(run)
    inputs = read_json(run.work / "review_inputs.json")
    feedback = review_records(run.work / "proposal_reviews.jsonl")
    extra = run.work / "review_drift.json"
    if extra.exists():
        inputs["cases"].extend(read_json(extra)["cases"])
        feedback.update(review_records(run.work / "drift_reviews.jsonl"))
    if len(feedback) != len(inputs["cases"]):
        raise ValueError(f"Review incomplete: {len(feedback):,}/{len(inputs['cases']):,}")
    rules, disposition = [], inputs["pre_review"]
    context = run.cfg["discovery"]["evidence"]["context_chars"]
    for case in inputs["cases"]:
        result, reason = make_rule(case, feedback[case["id"]], context)
        if result is None:
            disposition[case["id"]] = {
                "status": "excluded" if reason in {"ordinary_or_repeated_copy", "copied_descriptions_or_serial_uploads"}
                else "insufficient",
                "reason": reason, "hint": case["hint"], "path": case["source"],
            }
        else:
            rules.append(result)
    payload = {"rules": rules, "disposition": disposition}
    write_json(path, payload)
    print(f"Grounded rules: {len(rules):,}; case groups without a rule: {len(disposition):,}", flush=True)
    return payload



def source_rule(case, review, term, context):
    """Try the attributed phrase when a general contextual rule was too narrow."""
    proposal = review.get("proposal", [])
    if len(proposal) != 6 or review["probabilities"][0] < .78 or not 4 <= len(term) <= 24:
        return None
    name, definition, category, yes, no, bridge = (part.strip() for part in proposal)
    if not definition or not category or re.search(r'[#\[\]【】「」》《：“”|]', term):
        return None
    if re.sub(r"\W", "", normalized(name)) != re.sub(r"\W", "", term):
        return None
    docs = case["examples"]
    positives = separate_copies([docs[i] for i in indexes(yes, len(docs))])
    headings = [(doc, normalized(doc["text"].split("\n", 1)[0])) for doc in positives]
    negatives = [docs[i] for i in indexes(no, len(docs))]
    consistent = [(doc, heading) for doc, heading in headings if term in heading]
    if len(consistent) < 2:
        return None
    explained = re.compile(re.escape(term) + r"[\s】》”！？?]*\s*(?:是|到底)?(?:什么梗|啥梗|梗的|梗来源)")
    if case["source_use"].get("explained", 0) >= 2 and any(explained.search(title) for _, title in consistent):
        choices = [[term]]
    else:
        actions = Counter(word for _, title in consistent for word in set(REMAKE.findall(title)))
        choices = [[term, word] for word, n in sorted(actions.items(), key=lambda item: (-item[1], item[0]))
                   if n >= 2 and word not in term]
    proofs = []
    for branch in choices:
        if any(matches_branch(branch, bad, context) for bad in negatives):
            continue
        witnesses = [doc["bvid"] for doc, _ in consistent if matches_branch(branch, doc, context)]
        if len(witnesses) >= 2:
            proofs.append({"branch": branch, "bvids": witnesses})
    if not proofs:
        return None
    return {
        "key": case["id"], "name": name, "definition": definition, "category": category,
        "branches": [p["branch"] for p in proofs], "branch_proofs": proofs, "primary": term,
        "variant_basis": bridge[:250], "origins": case["origins"], "path": "named_use",
        "source_use": case["source_use"], "nominated_months": case["months"],
        "discovery_examples": [doc for doc, _ in consistent], "control_examples": negatives,
        "review_confidence": review["probabilities"][0], "name_grounding": "attributed_source_phrase",
    }



def named_rules(run):
    target = run.work / "named_rules.json"
    if target.exists():
        previous = read_json(target)
        if previous.get("source_phrase_retrieval"):
            return previous
    configure_text_cache(run)
    source = read_json(run.work / "review_named_uses.json")
    labels = review_records(run.work / "proposal_named_reviews.jsonl")
    if len(labels) != len(source["cases"]):
        raise ValueError("Named-use review is incomplete")
    context = run.cfg["discovery"]["evidence"]["context_chars"]
    rules, disposition = [], {}
    established = {(normalized(rule["name"]), tuple(tuple(branch) for branch in rule["branches"]))
                   for rule in freeze(run)["rules"] if rule["path"] != "named_use"}
    for case in source["cases"]:
        term = normalized(case["hint"]).strip()
        grounded = {**case, "hint": term, "terms": [term]}
        rule, reason = make_rule(grounded, labels[case["id"]], context)
        if rule:
            branches = [
                clause for clause in rule["branches"]
                if term in clause[0] or (len(clause[0]) >= 4 and clause[0] in term)
                or term in clause[1:]
            ]
            uses = rule["discovery_examples"]
            if not case["source_use"].get("explained"):
                actions = sorted({action for doc in uses for action in REMAKE.findall(doc["text"])})
                branches = [branch for clause in branches for branch in (
                    [clause] if any(REMAKE.search(word) for word in clause) else
                    [list(dict.fromkeys([*clause, action])) for action in actions]
                ) if len({doc["bvid"] for doc in uses if matches_branch(branch, doc, context)}) >= 2]
            branches = [list(clause) for clause in dict.fromkeys(tuple(clause) for clause in branches)]
            if not branches:
                rule, reason = None, "named_use_lacks_grounded_anchor"
            elif (normalized(rule["name"]), tuple(tuple(branch) for branch in branches)) in established:
                rule, reason = None, "named_use_already_replayed"
            else:
                proofs = [{"branch": branch, "bvids": [
                    doc["bvid"] for doc in uses if matches_branch(branch, doc, context)
                ]} for branch in branches]
                rule.update({"path": "named_use", "branches": branches, "primary": branches[0][0],
                             "branch_proofs": proofs, "source_use": case["source_use"]})
        if rule is None and reason != "named_use_already_replayed":
            extra = source_rule(grounded, labels[case["id"]], term, context)
            if extra and (normalized(extra["name"]), tuple(tuple(branch) for branch in extra["branches"])) not in established:
                rule = extra
        if rule:
            rules.append(rule)
            established.add((normalized(rule["name"]), tuple(tuple(branch) for branch in rule["branches"])))
        else:
            status = "merged" if reason == "named_use_already_replayed" else "insufficient"
            disposition[case["id"]] = {"status": status, "reason": reason,
                                       "hint": case["hint"], "path": "named_use"}
    result = {"rules": rules, "disposition": disposition, "source_phrase_retrieval": True}
    write_json(target, result)
    print(f"Named-use rules with matched discovery originals: {len(rules):,}", flush=True)
    return result


def integrate_named_uses(run):
    base = freeze(run)
    named = named_rules(run)
    if not all((run.work / "matched" / "named" / f"{month}.json").exists() for month in run.months):
        raise ValueError("Named-use replay is incomplete")
    rules = [rule for rule in base["rules"] if rule["path"] != "named_use"] + named["rules"]
    disposition = base["disposition"] | named["disposition"]
    write_json(run.work / "frozen_rules.json", {**base, "rules": rules, "disposition": disposition})
    print(f"Frozen rules after named-use replay: {len(rules):,}", flush=True)


def pair_candidates(run):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    drafts = draft_rules(run)["rules"]
    outfile = run.work / "pair_inputs.json"
    if outfile.exists():
        return
    if len(drafts) < 2:
        write_json(outfile, {"cases": []})
        return
    labels = [
        normalized(rule["name"]) + " " + " ".join(branch[0] for branch in rule["branches"])
        + " " + " ".join(value for doc in rule["discovery_examples"]
                         for value in QUOTED.findall(normalized(doc["text"])))
        for rule in drafts
    ]
    x = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True).fit_transform(labels)
    distance, indices = NearestNeighbors(n_neighbors=min(7, len(drafts)), metric="cosine", n_jobs=3).fit(x).kneighbors(x)
    pairs = {}
    for i, (errors, neighbors) in enumerate(zip(distance, indices)):
        for error, j in zip(errors, neighbors):
            if i == j or error > .68:
                continue
            a, b = sorted((i, int(j)))
            left, right = drafts[a], drafts[b]
            key = f"{left['key']}|{right['key']}"
            pairs[key] = {
                "id": key, "similarity": 1 - float(error),
                "left": {k: left[k] for k in ("key", "name", "definition")} | {"examples": left["discovery_examples"][:4]},
                "right": {k: right[k] for k in ("key", "name", "definition")} | {"examples": right["discovery_examples"][:4]},
            }
    write_json(outfile, {"cases": list(pairs.values())})
    print(f"Candidate pairs for direct usage checks: {len(pairs):,}", flush=True)


def direct_support(left, right, context):
    left_bvs = {doc["bvid"] for doc in left["discovery_examples"]}
    right_bvs = {doc["bvid"] for doc in right["discovery_examples"]}
    if not (left_bvs - right_bvs and right_bvs - left_bvs):
        return []
    evidences = []
    # A shared distinctive matching branch or nonliteral cross-use in the
    # other rule's originals supplies independent evidence of identity.
    for source, target in ((left, right), (right, left)):
        for clause in source["branches"]:
            if len(clause[0]) < 4 and len(clause) == 1:
                continue
            uses = [x for x in target["discovery_examples"] if matches_branch(clause, x, context)]
            evidence = {"branch": clause, "bvids": [x["bvid"] for x in uses]}
            if evidence["bvids"] and evidence not in evidences:
                evidences.append(evidence)
    left_quotes, right_quotes = defaultdict(set), defaultdict(set)
    for rule, target in ((left, left_quotes), (right, right_quotes)):
        for doc in rule["discovery_examples"]:
            for quote in QUOTED.findall(normalized(doc["text"])):
                if admissible(quote):
                    target[quote].add(doc["bvid"])
    for quote in sorted(left_quotes.keys() & right_quotes.keys()):
        bvs = left_quotes[quote] | right_quotes[quote]
        if len(bvs) > 1 and left_quotes[quote] != right_quotes[quote]:
            evidences.append({"shared_quote": quote, "bvids": sorted(bvs)})
    return evidences


def freeze(run):
    destination = run.work / "frozen_rules.json"
    if destination.exists():
        return read_json(destination)
    candidates = draft_rules(run)
    rules = {row["key"]: row for row in candidates["rules"]}
    context = run.cfg["discovery"]["evidence"]["context_chars"]
    pair_inputs = read_json(run.work / "pair_inputs.json")["cases"]
    feedback = review_records(run.work / "pair_reviews.jsonl")
    if len(pair_inputs) != len(feedback):
        raise ValueError(f"Pair review incomplete {len(feedback):,}/{len(pair_inputs):,}")
    neighbors, related = defaultdict(dict), []
    for pair in pair_inputs:
        verdict = feedback[pair["id"]]
        a, b = (pair[k]["key"] for k in ("left", "right"))
        if verdict["label"] == "A" and verdict["probabilities"][0] >= .62:
            ground = direct_support(rules[a], rules[b], context)
            if len({bvid for item in ground for bvid in item["bvids"]}) >= 2:
                neighbors[a][b] = neighbors[b][a] = ground
        elif verdict["label"] == "B" and verdict["probabilities"][1] > .65:
            grounds = direct_support(rules[a], rules[b], context)
            if len({bvid for item in grounds for bvid in item["bvids"]}) >= 2:
                related.append({"left": a, "right": b, "evidence": grounds,
                                "decision": "related_concrete_uses", "probability": verdict["probabilities"][1]})
    ordered = sorted(rules, key=lambda rid: (-len(rules[rid]["discovery_examples"]),
                                             -rules[rid]["review_confidence"], rid))
    removed, merged_into, selected = set(), {}, []
    for key in ordered:
        if key in removed:
            continue
        rule = rules[key]
        for other_key, grounds in neighbors[key].items():
            if other_key in removed or other_key in {row["key"] for row in selected}:
                continue
            other = rules[other_key]
            # Test each partner against the original rule. A↔B and B↔C
            # cannot cause A↔C by transitive closure.
            if any(matches_branch(branch, bad, context) for branch in other["branches"] for bad in rule["control_examples"]):
                continue
            for branch in other["branches"]:
                if branch not in rule["branches"]:
                    rule["branches"].append(branch)
            rule["branch_proofs"].extend(other["branch_proofs"])
            rule["origins"] = sorted(set(rule["origins"]) | set(other["origins"]))
            rule["discovery_examples"] = diverse_docs(rule["discovery_examples"] + other["discovery_examples"], 12)
            rule["control_examples"] = diverse_docs(rule["control_examples"] + other["control_examples"], 8)
            rule["nominated_months"] = sorted(set(rule["nominated_months"]) | set(other["nominated_months"]))
            merged_into[other_key] = key
            removed.add(other_key)
            candidates["disposition"][other_key] = {"status": "merged", "into": key, "evidence": grounds}
        selected.append(rule)
    relations = [row for row in related if row["left"] not in removed and row["right"] not in removed]
    when = datetime.now(ZoneInfo(run.study["timezone"])).isoformat(timespec="seconds")
    payload = {"frozen_at": when, "rules": selected, "relations": relations, "disposition": candidates["disposition"]}
    write_json(destination, payload)
    print(f"Frozen {len(selected):,} distinct-use rules and {len(relations):,} verified direct links", flush=True)
    return payload




def literal_pattern(term):
    left = r"(^|[^a-z0-9])" if term[0].isascii() and term[0].isalnum() else ""
    right = r"($|[^a-z0-9])" if term[-1].isascii() and term[-1].isalnum() else ""
    return left + re.escape(term) + right


def replay_index(matcher, channel):
    query_records = []
    for rule in matcher.records:
        if rule.get("channels") and channel not in rule["channels"]:
            continue
        if rule.get("cross_field"):
            raise ValueError("Compiled replay requires same-field contextual branches")
        for number, branch in enumerate(rule["branches"]):
            query_records.append({
                "key": rule["key"], "branch": number, "anchor": branch[0],
                "anchor_pattern": literal_pattern(branch[0]),
                "left_word": branch[0][0].isascii() and branch[0][0].isalnum(),
                "right_word": branch[0][-1].isascii() and branch[0][-1].isalnum(),
                "required": [literal_pattern(term) for term in branch[1:]],
                "multi": len(rule["branches"]) > 1,
            })
    return pl.DataFrame(query_records, schema={
        "key": pl.String, "branch": pl.Int32, "anchor": pl.String, "anchor_pattern": pl.String,
        "left_word": pl.Boolean, "right_word": pl.Boolean, "required": pl.List(pl.String),
        "multi": pl.Boolean,
    })


def anchor_hits(frame, lookups):
    anchors = sorted(set(lookups["anchor"]))
    if not anchors:
        return None
    data = (frame.with_columns(pl.col("value").str.extract_many(anchors, overlapping=True)
                              .list.unique().alias("anchor"))
            .filter(pl.col("anchor").list.len() > 0).explode("anchor").join(lookups, on="anchor"))
    return data


def contextual_hits(data, span):
    simple = data.filter(pl.col("required").list.len() == 0)
    # Most Chinese literal anchors need no second boundary check.
    direct = simple.filter(~(pl.col("left_word") | pl.col("right_word"))
                           | pl.col("value").str.contains(pl.col("anchor_pattern")))
    conditional = data.filter(pl.col("required").list.len() > 0)
    if conditional.is_empty():
        return direct
    ordinary_cols = conditional.columns
    fields = (
        conditional.with_columns(pl.col("value").str.split("\n").alias("field"))
        .explode("field").filter(pl.col("field").str.contains(pl.col("anchor"), literal=True))
        .with_columns(pl.col("field").str.split(pl.col("anchor")).alias("pieces"))
        .with_columns(
            pl.col("pieces").list.eval(pl.element().str.len_chars().cum_sum())
            .list.slice(0, pl.col("pieces").list.len() - 1).alias("offset"),
            pl.int_ranges(0, pl.col("pieces").list.len() - 1).alias("ordinal"),
        ).explode(["offset", "ordinal"]).with_columns(
            (pl.col("offset") + pl.col("ordinal") * pl.col("anchor").str.len_chars()).alias("head")
        ).with_columns(
            pl.col("field").str.slice(pl.max_horizontal(pl.col("head").cast(pl.Int64) - span, 0),
                                      pl.min_horizontal(pl.col("head"), span)).alias("before"),
            pl.col("field").str.slice(pl.col("head") + pl.col("anchor").str.len_chars(), span).alias("after"),
        ).filter(
            (~pl.col("left_word") | ~pl.col("before").str.contains(r"[a-z0-9]$"))
            & (~pl.col("right_word") | ~pl.col("after").str.contains(r"^[a-z0-9]"))
        ).with_columns(pl.concat_str("before", "anchor", "after").alias("nearby"))
        .with_row_index("_occurrence")
    )
    valid = fields.explode("required").with_columns(
        pl.col("nearby").str.contains(pl.col("required")).alias("_has")
    ).filter(pl.col("_has").all().over("_occurrence") & pl.col("_has")).select("_occurrence").unique()
    actual = fields.join(valid, on="_occurrence", how="semi").select(ordinary_cols)
    # Occurrences and overlapping text fields only count once per rule branch.
    actual = actual.unique(subset=["_document", "key", "branch"])
    return pl.concat([direct, actual], how="vertical_relaxed")


def match_month(run, month, matcher, signature, *, named=False):
    folder = run.work / "matched"
    path = (folder / "named" if named else folder) / f"{month}.json"
    if path.exists() and read_json(path)["signature"] == signature:
        return
    started = time.perf_counter()
    size = run.cfg["discovery"]["evidence"]["examples_per_query"]
    chunks, witnesses = [], []
    lookups = {channel: replay_index(matcher, channel) for channel in ("video", "comment", "danmaku")}
    interaction, _ = run.interaction_month(month)
    depth = interaction_depth(interaction.filter(~pl.col("reference"))).drop("messages")
    ids = ["key", "bvid", *STRATUM_FOR_MATCH]
    samples_cols = ["_document", "key", "branch", "bvid", "date", "region", "channel", "cohort", "anchor", "text"]
    strata = ["key", "cohort", "channel", "branch"]
    split_witnesses = ["evidence_region", "evidence_week"] if named else []
    strata.extend(split_witnesses)

    def sample_witnesses():
        return (pl.concat(witnesses).sort("_priority").unique(subset=[*strata, "bvid"], maintain_order=True)
                .group_by(strata, maintain_order=True).head(size))

    def collect(rows, channel):
        lookup = lookups[channel]
        if rows.is_empty() or lookup.is_empty():
            return
        data = anchor_hits(rows.select(*DOC, "reference").with_row_index("_document")
                           .with_columns(normalize(pl.col("text")).alias("value")), lookup)
        if data is None or data.is_empty():
            return
        found = contextual_hits(data, matcher.context)
        if found.is_empty():
            return
        if channel == "video":
            headline = pl.col("value").str.split_exact("\n", 1).struct.field("field_0")
            stripped = headline.str.replace_all(SIGNATURE_NOISE.pattern, "")
            identity = pl.when(stripped.str.len_chars() > 0).then(stripped).otherwise(headline)
        else:
            identity = pl.col("bvid")
        observations = found.filter(~pl.col("reference")).with_columns(
            identity.hash(seed=91).alias("form")
        )
        raw = observations.select(*ids, "form").unique(subset=ids)
        branches = observations.filter(pl.col("multi")).with_columns(
            pl.concat_str("key", pl.col("branch").cast(pl.String), separator="~").alias("key")
        ).select(*ids, "form").unique(subset=ids)
        counted = pl.concat([raw, branches])
        if channel != "video":
            counted = counted.join(depth, on=["bvid", *STRATUM_FOR_MATCH], how="inner")
        else:
            counted = counted.with_columns(pl.lit(0, dtype=pl.UInt8).alias("depth"))
        chunks.append(counted.group_by("key", *DEPTH_STRATUM).agg(
            pl.col("bvid").n_unique().cast(pl.UInt64).alias("c"), pl.col("form").unique().alias("forms"),
        ))
        # Quantities use all matching rows. Raw text evidence uses independent
        # BV samples per branch and an anchor-matched ordinary comparison.
        cohort = pl.when(pl.col("reference")).then(pl.lit("reference")).when(pl.col("holdout"))
        cohort = cohort.then(pl.lit("holdout")).otherwise(pl.lit("discovery")).alias("cohort")
        uses = found.with_columns(cohort).select(samples_cols)
        negatives = data.filter(pl.col("holdout") & ((pl.col("bvid").hash(seed=917) % 19) == 0)).join(
            found.select("_document", "key").unique(), on=["_document", "key"], how="anti",
        ).with_columns(cohort, pl.lit(-1, dtype=pl.Int32).alias("branch")).select(samples_cols)
        selection = pl.concat([uses, negatives]).with_columns(
            pl.struct("bvid", "date", "key").hash(seed=177).alias("_priority")
        )
        if named:
            scoped = (pl.col("cohort") == "holdout") & (pl.col("branch") >= 0)
            selection = selection.with_columns(
                pl.when(scoped).then(pl.col("region")).otherwise(pl.lit("")).alias("evidence_region"),
                pl.when(scoped).then((pl.col("date").dt.day() - 1) // 7).otherwise(0).alias("evidence_week"),
            )
            if channel != "video":
                selection = selection.sort("_priority").unique(subset=[*strata, "bvid"], maintain_order=True)
        selected = selection.group_by(strata).agg(
            pl.struct("bvid", "date", "region", "anchor", "text", "_priority")
            .bottom_k_by("_priority", k=size).alias("rows")
        ).explode("rows").unnest("rows")
        witnesses.append(selected)
        if len(witnesses) >= 12:
            witnesses[:] = [sample_witnesses()]

    for batch in run.video_batches(month):
        collect(usable(batch).with_columns(run.split(), run.reference()), "video")
    for channel in run.cfg["inputs"]["interactions"]["channels"]:
        collect(interaction.filter(pl.col("channel") == channel), channel)
    if chunks:
        result = pl.concat(chunks).group_by("key", *DEPTH_STRATUM).agg(
            pl.col("c").sum(), pl.col("forms").explode().n_unique().cast(pl.UInt64).alias("independent_c"),
        ).select(list(COUNT_SCHEMA)).sort("key", "date", "region", "channel")
    else:
        result = pl.DataFrame(schema=COUNT_SCHEMA)
    samples = defaultdict(list)
    if witnesses:
        for row in sample_witnesses().drop("_priority", *split_witnesses).iter_rows(named=True):
            text, term = row["text"], row["anchor"]
            visible = excerpt(text, term)
            if row["channel"] == "video" and visible[:30] != text[:30]:
                visible = text.split("\n", 1)[0][:85] + "\n" + visible
            row["text"] = visible
            samples[row.pop("key")].append(row)
    write_parquet(path.with_suffix(".parquet"), result)
    write_json(path, {"signature": signature, "examples": [
        {"key": key, "rows": rows} for key, rows in samples.items()
    ]})
    print(f"Rule replay {month}: {result.height:,} nonempty cells, {result['c'].sum():,} matched BV-days, "
          f"{time.perf_counter()-started:.1f}s", flush=True)

STRATUM_FOR_MATCH = ("date", "region", "channel", "holdout")


def validate(run, *, named=False):
    payload = named_rules(run) if named else freeze(run)
    rules = payload["rules"] if named else [rule for rule in payload["rules"] if rule["path"] != "named_use"]
    if not rules:
        raise ValueError("No contextual rules to replay")
    frozen_time = "named_use" if named else payload["frozen_at"]
    engine = Rules(rules, run.cfg["discovery"]["evidence"]["context_chars"])
    clauses = [(rule["key"], rule["branches"], rule.get("channels")) for rule in rules]
    identity = repr(clauses) + frozen_time + run.signature
    signature = hashlib.sha256(identity.encode()).hexdigest()
    for month in run.months:
        match_month(run, month, engine, signature, named=named)


def match_files(run, suffix, *, named_only=False):
    folder = run.work / "matched"
    paths = [] if named_only else [folder / f"{month}.{suffix}" for month in run.months]
    named_paths = [folder / "named" / f"{month}.{suffix}" for month in run.months]
    if named_only or all(path.exists() for path in named_paths):
        paths.extend(named_paths)
    return paths


def get_examples(run, keys=None, cohorts=None, *, named_only=False):
    collection = defaultdict(list)
    for path in match_files(run, "json", named_only=named_only):
        for item in read_json(path)["examples"]:
            if keys is not None and item["key"] not in keys:
                continue
            rows = item["rows"]
            collection[item["key"]].extend(row for row in rows if cohorts is None or row["cohort"] in cohorts)
    return collection


def within_window(doc, windows):
    return any(w["start"] <= str(doc["date"]) <= w["last_active"] and doc["channel"] == w["channel"]
               and doc["region"] in w["regions"] for w in windows)




def verified_pair_inputs(run):
    """Find independent source references between validated concrete uses."""
    study = read_json(run.work / "decisions.json")
    context = run.cfg["discovery"]["evidence"]["context_chars"]
    cases = {}
    quotes, shared = defaultdict(lambda: defaultdict(set)), defaultdict(set)
    for item in study["confirmed"]:
        rule = item["rule"]
        uses = [entry["example"] for branch in item["branches"] for entry in branch["support"]
                if entry["label"] == "A"]
        controls = rule["control_examples"] + [entry["example"] for entry in item["ordinary_controls"]
                                               if entry["label"] == "B"]
        cases[rule["key"]] = {**rule, "branches": [branch["terms"] for branch in item["branches"]],
                              "discovery_examples": diverse_docs(uses + rule["discovery_examples"], 20),
                              "control_examples": controls}
    engine = Rules(list(cases.values()), context)
    for key, rule in cases.items():
        ordinary = [normalized(row["text"]) for row in rule["control_examples"]]
        for row in rule["discovery_examples"]:
            text = normalized(row["text"])
            matches, _ = engine.check(text, row["channel"])
            for other in matches.keys() - {key}:
                shared[tuple(sorted((key, other)))].add(row["bvid"])
            for quote in QUOTED.findall(text):
                if admissible(quote) and not any(quote in value for value in ordinary):
                    quotes[quote][key].add(row["bvid"])
    needed = {pair for pair, bvs in shared.items() if len(bvs) >= 2}
    for sources in quotes.values():
        if 2 <= len(sources) <= 8:
            needed.update((a, b) for a, b in combinations(sorted(sources), 2)
                          if len(sources[a] | sources[b]) >= 2)
    existing = {tuple(sorted((row["left"], row["right"]))) for row in study["relations"]}
    ready = []
    for a, b in sorted(needed - existing):
        left, right = cases[a], cases[b]
        grounds = direct_support(left, right, context)
        bvs = {bvid for ground in grounds for bvid in ground["bvids"]}
        if len(bvs) < 2:
            continue
        sides = {}
        for label, rule in (("left", left), ("right", right)):
            examples = sorted(rule["discovery_examples"], key=lambda row: row["bvid"] not in bvs)
            sides[label] = {k: rule[k] for k in ("key", "name", "definition")} | {"examples": examples[:4]}
        ready.append({"id": f"{a}|{b}", **sides, "evidence": grounds})
    write_json(run.work / "verified_pair_inputs.json", {"cases": ready})
    print(f"Validated-use pairs with cross-BV bridge evidence: {len(ready):,}", flush=True)


def verified_pair_results(run):
    study = read_json(run.work / "decisions.json")
    trials = read_json(run.work / "verified_pair_inputs.json")["cases"]
    feedback = review_records(run.work / "verified_pair_reviews.jsonl")
    expected = {trial["id"] for trial in trials}
    if expected - feedback.keys():
        raise ValueError(f"Related-use review incomplete: {len(expected - feedback.keys()):,} missing pairs")
    ambiguous, checked = [], []
    path = run.work / "relation_adjudications.json"
    reviewed = read_json(path) if path.exists() else {}
    known = {frozenset((item["left"], item["right"])) for item in study["relations"]}
    for trial in trials:
        verdict = feedback[trial["id"]]
        item = {"left": trial["left"]["key"], "right": trial["right"]["key"], "evidence": trial["evidence"]}
        pair = frozenset((item["left"], item["right"]))
        decision = reviewed.get(trial["id"], {})
        checked.append({**item, "verdict": verdict["label"], "scores": verdict["probabilities"],
                        "originals": {side: trial[side]["examples"] for side in ("left", "right")},
                        "review": decision})
        cross_match = any("branch" in evidence and len(set(evidence["bvids"])) >= 2
                          for evidence in trial["evidence"])
        if decision.get("status") == "related_concrete_uses" and pair not in known:
            study["relations"].append({**item, **decision, "decision": "related_concrete_uses"})
            known.add(pair)
        elif not decision and cross_match:
            if verdict["label"] == "B" and verdict["probabilities"][1] > .65 and pair not in known:
                study["relations"].append({**item, "decision": "related_concrete_uses",
                                           "probability": verdict["probabilities"][1]})
                known.add(pair)
            elif verdict["label"] == "A" and verdict["probabilities"][0] >= .62:
                ambiguous.append({**item, "decision": "possible_shared_use_requires_joint_rule"})
    study["possible_same_use"] = ambiguous
    study["relation_verification"] = checked
    study["relation_adjudications"] = reviewed
    write_json(run.work / "decisions.json", study)
    print(f"{len(study['relations']):,} related-use links; {len(ambiguous):,} possible shared uses to inspect", flush=True)


def verification_windows(windows):
    """Sample the spread boundaries and the most strongly replicated episodes."""
    if not windows:
        return []
    first = min(windows, key=lambda row: (row["start"], row["holdout_q"], row["last_active"]))
    last_day = max(row["last_active"] for row in windows)
    last = min((row for row in windows if row["last_active"] == last_day),
               key=lambda row: (row["holdout_q"], row["start"]))
    strongest = sorted(windows, key=lambda row: (row["holdout_q"], row["start"], row["channel"]))
    ordered = [first] if first == last else [first, last]
    for window in strongest:
        if any(prior["channel"] == window["channel"] and prior["start"] <= window["last_active"]
               and prior["last_active"] >= window["start"] for prior in ordered):
            continue
        ordered.append(window)
    return ordered


def fill_window_witnesses(run, rules, active, observations):
    """Recover independent validation texts in sparsely sampled active windows."""
    requests = defaultdict(set)
    for key, result in active.items():
        heldout = [row for row in observations[key] if row["branch"] >= 0]
        for window in verification_windows(result["active_windows"])[:8]:
            present = {row["bvid"] for row in heldout if within_window(row, [window])}
            if len(present) >= 3:
                continue
            first, last = (date.fromisoformat(window[k]) for k in ("start", "last_active"))
            for offset in range((last - first).days + 1):
                day = first + timedelta(days=offset)
                requests[day.strftime("%Y-%m")].update(
                    (key, day, region, window["channel"]) for region in window["regions"]
                )
    added = 0
    context = run.cfg["discovery"]["evidence"]["context_chars"]
    for month, dates in sorted(requests.items()):
        target = pl.DataFrame(sorted(dates), schema={
            "key": pl.String, "date": pl.Date, "region": pl.String, "channel": pl.String,
        }, orient="row")
        keys = set(target["key"])
        engine = Rules([rule for rule in rules if rule["key"] in keys], context)
        interactions = None
        for (channel,), requested in target.group_by("channel"):
            index = replay_index(engine, channel).filter(pl.col("key").is_in(requested["key"].unique().implode()))
            if index.is_empty():
                continue
            scope = requested.select("date", "region").unique()
            if channel == "video":
                docs = run.videos(month).filter(
                    run.split() & ~run.reference() & pl.col("date").is_in(scope["date"].implode())
                ).join(scope.lazy(), on=["date", "region"], how="semi")
                batches = docs.collect_batches(chunk_size=run.runtime["batch_rows"], engine="streaming")
            else:
                if interactions is None:
                    interactions, _ = run.interaction_month(month)
                batches = [interactions.filter(
                    (pl.col("channel") == channel) & pl.col("holdout") & ~pl.col("reference")
                ).join(scope, on=["date", "region"], how="semi")]
            pieces = []
            strata = ["key", "branch", "region"]
            columns = ["bvid", "date", "channel", "anchor", "text", "_priority"]
            for batch in batches:
                data = anchor_hits(
                    usable(batch).select("bvid", "date", "region", "channel", "text").with_row_index("_document")
                    .with_columns(normalize(pl.col("text")).alias("value")), index,
                )
                if data is None or data.is_empty():
                    continue
                actual = contextual_hits(data, context).join(
                    requested, on=["key", "date", "region", "channel"], how="semi",
                ).with_columns(pl.struct("bvid", "date", "text").hash(seed=177).alias("_priority"))
                pieces.append(actual.select(*strata, *columns).sort("_priority").unique(
                    subset=[*strata, "bvid"], maintain_order=True
                ).group_by(strata, maintain_order=True).head(6))
            if not pieces:
                continue
            samples = pl.concat(pieces).sort("_priority").unique(
                subset=[*strata, "bvid"], maintain_order=True
            ).group_by(strata, maintain_order=True).head(6)
            for row in samples.drop("_priority").iter_rows(named=True):
                row["date"] = row["date"].isoformat()
                row["cohort"] = "holdout"
                text, term = row["text"], row["anchor"]
                row["text"] = excerpt(text, term)
                if channel == "video" and row["text"][:30] != text[:30]:
                    row["text"] = text.split("\n", 1)[0][:85] + "\n" + row["text"]
                observations[row.pop("key")].append(row)
                added += 1
    print(f"Supplemental active-window witnesses: {added:,} across {len(requests):,} months", flush=True)


def verification_inputs(run, *, named_only=False):
    frozen = freeze(run)
    propagation = read_json(run.work / "propagation.json")
    active = {rule["key"]: propagation["candidates"][rule["key"]] for rule in frozen["rules"]
              if propagation["candidates"][rule["key"]].get("active_windows")
              and (rule["path"] == "named_use") == named_only}
    observations = get_examples(run, set(active), {"holdout"}, named_only=named_only)
    fill_window_witnesses(run, frozen["rules"], active, observations)
    cases = []
    for rule in frozen["rules"]:
        key = rule["key"]
        if key not in active:
            continue
        windows = active[key]["active_windows"]
        rows = observations[key]
        matched = [doc for doc in rows if doc["branch"] >= 0]
        common = [doc for doc in rows if doc["branch"] < 0]
        for i in range(-1, len(rule["branches"])):
            items = common if i == -1 else [row for row in matched if row["branch"] == i]
            items.sort(key=lambda row: (not within_window(row, windows), priority(row["bvid"], row["date"], key)))
            if i >= 0:
                preferred = []
                for window in verification_windows(windows)[:8]:
                    by_bv = {}
                    for row in items:
                        if within_window(row, [window]):
                            by_bv.setdefault(row["bvid"], row)
                            if len(by_bv) >= 3:
                                break
                    preferred.extend(by_bv.values())
                items = preferred + items
            used_bv, forms = set(), set()
            selected = 0
            for row in items:
                form = key_text(row["text"], row["channel"])
                if row["bvid"] in used_bv or (row["channel"] == "video" and form in forms):
                    continue
                used_bv.add(row["bvid"])
                forms.add(form)
                cases.append({
                    "id": f"{key}|{i}|{row['bvid']}", "key": key, "branch": i,
                    "name": rule["name"], "definition": rule["definition"], "example": row,
                    "basis": rule["discovery_examples"][:2],
                    "in_window": within_window(row, windows),
                })
                selected += 1
                if selected >= (6 if i < 0 else 12):
                    break
    filename = "verify_named_inputs.json" if named_only else "verify_inputs.json"
    write_json(run.work / filename, {"cases": cases})
    print(f"Contextual replication test: {len(cases):,} independent rule/document pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("retrieve", "review-lexical", "review-inputs", "review-drift", "draft", "freeze", "validate", "verify-inputs", "verified-pair-inputs", "verified-pair-results", "named-draft", "validate-named", "integrate-named", "verify-named-inputs"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    run = Run(args.preset)
    {"retrieve": retrieve, "review-lexical": lambda r: prepare_review(r, lexical_only=True), "review-inputs": prepare_review, "draft": pair_candidates,
     "review-drift": contextual_resamples, "freeze": freeze, "validate": validate, "verify-inputs": verification_inputs,
     "verified-pair-inputs": verified_pair_inputs, "verified-pair-results": verified_pair_results,
     "named-draft": named_rules, "validate-named": lambda r: validate(r, named=True),
     "integrate-named": integrate_named_uses, "verify-named-inputs": lambda r: verification_inputs(r, named_only=True)}[args.stage](run)
