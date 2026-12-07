"""Discover candidates, retain their observed context, and replay grounded rules."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import polars as pl

from processing.trend_corpus import (
    DELIMITERS, DEPTH_STRATUM, REPLY_PREFIX, Run, group_sources, host_context, interaction_depth, normalize,
    read_json, source_info, usable, write_json, write_parquet,
)
from processing.trend_lexical import admissible, exact_words, make_automaton, make_candidates
from processing.trend_semantic import normalized

COUNT_SCHEMA = {"key": pl.String, "date": pl.Date, "region": pl.String, "channel": pl.String,
                "holdout": pl.Boolean, "depth": pl.UInt8, "c": pl.UInt64, "independent_c": pl.UInt64}
CHANNELS = ("video", "comment", "danmaku")
REPLAY_REVISION = "context-adoption-complete-use-2026-12-07"


def rows_for_run(run, month, interaction=None):
    videos = run.videos(month, context=True).with_columns(pl.col("title").alias("text"))
    for batch in videos.collect_batches(chunk_size=run.runtime["batch_rows"], maintain_order=False, engine="streaming"):
        yield usable(batch).with_columns(run.split(), run.reference()), "video"
    if interaction is None:
        interaction, _ = run.interaction_month(month)
    for channel in CHANNELS[1:]:
        yield interaction.filter(pl.col("channel") == channel), channel


def video_context(doc):
    if not doc.get("title"):
        doc["title"], _, remainder = doc["text"].partition("\n")
        if remainder and not doc.get("description"):
            doc["description"] = remainder


def training_revision():
    return hashlib.blake2s(Path(__file__).with_name("trend_use_training.json").read_bytes()).hexdigest()

def term_key(term):
    return "L" + hashlib.blake2s(term.encode(), digest_size=8).hexdigest()


def proposals(run):
    lexical = make_candidates(run)
    by_term = {}
    for row in lexical["candidates"]:
        term = row["term"]
        by_term[term] = {"key": term_key(term), "term": term, "sources": row["sources"], "score": row["score"]}
    semantic = run.work / "semantic_candidates.json"
    if semantic.exists():
        for cluster in read_json(semantic)["topics"]:
            for term in cluster["terms"]:
                term = normalized(term)
                if not admissible(term) or (len(term) < 4 and term not in by_term):
                    continue
                for stratum in cluster["strata"]:
                    if stratum["len"] < 2:
                        continue
                    row = by_term.setdefault(term, {"key": term_key(term), "term": term, "sources": [], "score": 0})
                    row["sources"].append({"source": "semantic", "cluster": cluster["id"],
                                           "month": stratum["month"], "channel": stratum["channel"],
                                           "region": stratum["region"]})
    return by_term


def retrieve(run):
    """Search every nominated month. Sample evidence after chunk-level aggregation by BV."""
    candidates = proposals(run)
    exact, sampled = defaultdict(set), defaultdict(set)
    for term, row in candidates.items():
        for source in row["sources"]:
            group = exact if source["source"] == "full_clauses" else sampled
            group[source["month"], source["channel"]].add(term)
    size = run.cfg["discovery"]["evidence"]["examples_per_query"]
    for month in run.months:
        path = run.work / "retrieval" / f"{month}.parquet"
        if path.exists():
            continue
        parts = []

        def pack(parts):
            data = pl.concat(parts).group_by("term", "channel").agg(
                pl.col("attention").sum(), pl.col("examples").explode(),
            )
            docs = (data.explode("examples").unnest("examples")
                    .sort("sample").unique(subset=["term", "channel", "bvid"], maintain_order=True)
                    .group_by("term", "channel", maintain_order=True).head(size))
            return docs.group_by("term", "channel").agg(
                pl.col("attention").first(), pl.struct("bvid", "date", "region", "text", "sample",
                                                       "title", "description", "tags", "topic").alias("examples"),
            )

        def witness(rows, channel, terms, exact_clause):
            if rows.is_empty() or not terms:
                return
            metadata = ["title", "description", "tags", "topic"]
            for name in metadata:
                if name not in rows.columns:
                    dtype = pl.List(pl.String) if name == "tags" else pl.String
                    rows = rows.with_columns(pl.lit(None, dtype).alias(name))
            field = pl.coalesce("title", "text") if channel == "video" else pl.col("text")
            value = normalize(field)
            if exact_clause:
                hits = value.str.replace_all(DELIMITERS, "\n").str.split("\n").list.eval(
                    pl.element().str.strip_chars()
                )
            else:
                hits = value.str.extract_many(sorted(terms), overlapping=True).list.unique()
            selected = (rows.select("bvid", "date", "region", "channel", field.alias("text"),
                                    pl.col("title"), pl.col("description").str.slice(0, 400), "tags", "topic",
                                    hits.alias("term")).filter(pl.col("term").list.len() > 0).explode("term"))
            if exact_clause:
                selected = selected.join(pl.DataFrame({"term": sorted(terms)}), on="term", how="semi")
            selected = (selected.with_columns(pl.struct("bvid", "term").hash(seed=891).alias("sample"))
                        .unique(subset=["term", "bvid"], keep="any"))
            sample = selected.group_by("term", "channel").agg(
                pl.len().alias("attention"),
                pl.struct("bvid", "date", "region", "text", "sample", "title", "description", "tags", "topic")
                .bottom_k_by("sample", k=size).alias("examples"),
            )
            parts.append(sample)
            if len(parts) >= 10:
                parts[:] = [pack(parts)]

        for raw, channel in rows_for_run(run, month):
            witness(raw.filter(~pl.col("holdout")), channel, exact[month, channel], True)
        drawn = pl.concat([pl.read_parquet(run.corpus / f"{month}.{label}.parquet")
                           for label in ("lexical", "semantic")]).unique(subset=["bvid", "channel", "text"])
        for channel in CHANNELS:
            # These matches are a sample count for n-grams and semantic probes,
            # not a count imputed to the archive.
            witness(drawn.filter(pl.col("channel") == channel), channel, sampled[month, channel] - exact[month, channel], False)
        if parts:
            data = pack(parts)
        else:
            data = pl.DataFrame(schema={"term": pl.String, "channel": pl.String, "attention": pl.UInt32,
                                        "examples": pl.List(pl.Struct({"bvid": pl.String, "date": pl.Date,
                                                                      "region": pl.String, "text": pl.String, "sample": pl.UInt64, "title": pl.String, "description": pl.String,
                                                                      "tags": pl.List(pl.String), "topic": pl.String}))})
        write_parquet(path, data)
        print(f"Context {month} {data.height:,} supported term/channel pairs", flush=True)


def this_candidate_source(row):
    info = source_info(row)
    # Reposting the host does not establish that an interaction is reacting
    # to this candidate's original. Keep the host family, test the use separately.
    if row["channel"] != "video" and normalized(row["candidate"]) not in normalized(
        " ".join(row.get(key) or "" for key in ("title", "description", "topic"))
    ):
        info["source_relation"] = "unknown"
    return info


def keep_example(picked, row):
    """Keep a small excerpt reservoir; support counts have no reservoir limit."""
    slot = hashlib.blake2s(row["source_group"].encode(), digest_size=1).digest()[0] % 5
    scene = row["channel"], str(row["date"])[:7], row["region"], row["active"], slot
    previous = picked.get(scene)
    if previous is None or (row["active"] and row["score"] > previous["score"]):
        picked[scene] = row
    if len(picked) > 24:
        for key in sorted(picked, key=lambda key: (not picked[key]["active"], -picked[key]["score"], key))[20:]:
            del picked[key]


@lru_cache(maxsize=1)
def context_model():
    from processing.trend_association import fit_use_model
    return fit_use_model()


def score_context_month(preset, month, revision):
    """Score one disjoint input month with the same frozen development model."""
    run = Run(preset)
    path = run.work / "retrieval" / f"{month}.parquet"
    output = run.work / "context_use" / f"{month}-{revision}.json.gz"
    if output.exists():
        return output
    frame = (pl.scan_parquet(path).join(pl.scan_parquet(run.work / "context_support.parquet").select("term"),
                                      on="term", how="semi").collect(engine="streaming"))
    shortlisted = frame.to_dicts()
    bvids = {doc["bvid"] for row in shortlisted if row["channel"] != "video" for doc in row["examples"]}
    context = host_context(run, bvids)
    model = context_model()
    sample_sizes, positives, evidence = Counter(), defaultdict(set), defaultdict(dict)
    for offset in range(0, len(shortlisted), 600):
        docs = []
        for group in shortlisted[offset:offset+600]:
            for doc in group["examples"]:
                doc.pop("sample", None)
                doc.update(channel=group["channel"], candidate=group["term"])
                doc.update(context.get(doc["bvid"], {}))
                if doc["channel"] == "video":
                    video_context(doc)
                doc.update(this_candidate_source(doc))
                docs.append(doc)
        for row, result in zip(docs, model.predict(docs), strict=True):
            row.update(result)
            term = row["candidate"]
            sample_sizes[term] += 1
            if row["active"]:
                positives[term].add(row["source_group"])
            if positives.get(term):
                keep_example(evidence[term], row)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=2) as stream:
        for term, n in sample_sizes.items():
            row = term, n, sorted(positives.get(term, ())), list(evidence.get(term, {}).values())
            stream.write(json.dumps(row, ensure_ascii=False, default=str, separators=(",", ":")) + "\n")
    temporary.replace(output)
    print(f"Context use {month}: {len(shortlisted):,} term/channel samples", flush=True)
    return output


def review_inputs(run):
    """Aggregate context judgments across batches before screening support."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from processing.trend_evidence import score_context_month

    target = run.work / "review_inputs.json"
    version = training_revision()
    if target.exists():
        result = read_json(target)
        if result.get("signature") == run.signature and result.get("training_revision") == version:
            return result
    candidates = proposals(run)
    min_bv = run.cfg["propagation"]["min_adoption_families"]
    months = [month for month in run.months if (run.work / "retrieval" / f"{month}.parquet").exists()]
    if run.preset == "full" and months != run.months:
        raise ValueError("Discovery retrieval must cover the full period before training-data replay")
    paths = [run.work / "retrieval" / f"{month}.parquet" for month in months]
    support = (pl.scan_parquet(paths).select("term", "attention").group_by("term")
               .agg(pl.col("attention").cast(pl.UInt64).sum()).collect(engine="streaming"))
    attention = dict(support.iter_rows())
    supported = support.filter(pl.col("attention") >= min_bv)
    targets = None
    manual = run.work / "context_decisions.json"
    if run.preset == "pilot" and manual.exists():
        targets = {key for entry in read_json(manual) for key in entry["candidate_keys"]}
        names = [term for term in supported["term"] if term_key(term) in targets]
        supported = supported.filter(pl.col("term").is_in(names))
    write_parquet(run.work / "context_support.parquet", supported)
    revision = hashlib.blake2s((run.signature + version + (manual.read_text(encoding="utf-8")
                                 if targets is not None else "context-adoption-2026-12-07")).encode(), digest_size=8).hexdigest()
    sample_positive, sample_sizes = defaultdict(set), Counter()
    decode = json.JSONDecoder().raw_decode

    def collect(path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                term, offset = decode(line, 1)
                n, offset = decode(line, offset + 1)
                groups, _ = decode(line, offset + 1)
                sample_sizes[term] += n
                if groups:
                    sample_positive[term].update(groups)

    cached = [run.work / "context_use" / f"{month}-{revision}.json.gz" for month in months]
    if all(path.exists() for path in cached):
        for path in cached:
            collect(path)
    elif run.preset == "full":
        # Features use Python text logic, so separate processes can use the
        # available cores while reading disjoint month partitions.
        os.environ["POLARS_MAX_THREADS"] = "2"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("spawn")) as pool:
            for path in pool.map(score_context_month, [run.preset] * len(months), months, [revision] * len(months)):
                collect(path)
    else:
        for month in months:
            collect(score_context_month(run.preset, month, revision))
    review, dispositions = [], []
    for term, candidate in candidates.items():
        positives = len(sample_positive.get(term, ()))
        seen = attention.get(term, 0)
        summary = {"key": candidate["key"], "name": term, "sources": sorted({s["source"] for s in candidate["sources"]}),
                   "attention": seen, "sample_adoption_groups": positives, "reviewed_excerpts": sample_sizes[term]}
        if seen < min_bv:
            reason = "nomination_month_has_too_few_observed_bvs"
        elif targets is not None and candidate["key"] not in targets:
            reason = "not_part_of_representative_month_comparison"
        elif positives < 2:
            reason = "sample_lacks_two_contextual_adoptions"
        else:
            reason = "common_use_requires_grounded_description"
        dispositions.append({**summary, "status": "pending", "reason": reason})
        if positives >= 2:
            review.append(summary)
    report = {"signature": run.signature, "training_revision": version, "cases": sorted(review, key=lambda row: (
        -row["sample_adoption_groups"], -row["attention"], row["name"])),
        "candidate_disposition": dispositions, "classifier": context_model().audit}
    write_json(target, report, compact=True)
    return report


def reviewed_contexts(run, names, decisions):
    from processing.trend_association import fit_use_model

    evidence = defaultdict(list)
    lookup = {name: key for key, name in names.items()}
    paths = [run.work / "retrieval" / f"{month}.parquet" for month in run.months]
    frame = pl.scan_parquet([path for path in paths if path.is_file()]).filter(
        pl.col("term").is_in(list(lookup))
    ).collect(engine="streaming")
    for row in frame.iter_rows(named=True):
        key = lookup[row["term"]]
        for doc in row["examples"]:
            doc.pop("sample", None)
            evidence[key].append({**doc, "channel": row["channel"], "candidate": row["term"]})
    # A source confirmed from a fresh probe can be outside the display reservoir.
    # Verify declared discovery witnesses directly against their original partition.
    queries = defaultdict(list)
    for decision in decisions:
        for ref in decision.get("witnesses", []):
            if ref.get("date"):
                queries[ref["date"][:7], ref.get("channel", "video")].append((decision["candidate_keys"], ref))
    for (month, channel), items in queries.items():
        bvids = {ref["bvid"] for _, ref in items}
        if channel == "video":
            raw = run.videos(month, context=True).filter(pl.col("bvid").is_in(list(bvids)) & ~run.split())
            found = raw.select("bvid", "date", "region", "channel", "text", "title",
                               "description", "tags", "topic").collect(engine="streaming")
        else:
            frame, _ = run.interaction_month(month)
            found = frame.filter(pl.col("channel").eq(channel) & pl.col("bvid").is_in(list(bvids)) & ~pl.col("holdout"))
        originals = defaultdict(list)
        for doc in found.iter_rows(named=True):
            originals[doc["bvid"]].append(doc)
        for keys, ref in items:
            for doc in originals[ref["bvid"]]:
                if str(doc["date"]) == ref["date"] and ref["quote"] in doc["text"]:
                    for key in keys:
                        evidence[key].append({**doc, "candidate": names[key]})

    model = fit_use_model()
    docs = [row for group in evidence.values() for row in group]
    context = host_context(run, {doc["bvid"] for doc in docs if doc["channel"] != "video"})
    for doc in docs:
        doc.update(context.get(doc["bvid"], {}))
        if doc["channel"] == "video":
            video_context(doc)
        doc.update(this_candidate_source(doc))
    for doc, prediction in zip(docs, model.predict(docs), strict=True):
        doc.update(prediction)
    return evidence


def freeze(run):
    """Use only direct, quoted judgments on this run's discovery-side raw works."""
    path = run.work / "context_decisions.json"
    decisions = read_json(path) if path.exists() else []
    input_signature = hashlib.sha256(json.dumps(
        [run.signature, training_revision(), REPLAY_REVISION, decisions], sort_keys=True
    ).encode()).hexdigest()
    target = run.work / "frozen_rules.json"
    if target.exists():
        saved = read_json(target)
        if saved.get("input_signature") == input_signature:
            return saved
    reviewed = review_inputs(run)
    cases = {case["key"]: case for case in reviewed["cases"]}
    rules, excluded = [], []
    supplements = []
    if decisions:
        requested = {key for decision in decisions for key in decision["candidate_keys"]}
        indexed = {row["key"]: row for row in reviewed["candidate_disposition"] if row["key"] in requested}
        # Keep inspectable repeated clauses eligible when the broad statistical
        # prescreen could not establish enough support. Names in an old catalog
        # or a judgment file alone cannot nominate a candidate.
        reservoir_terms = {term_key(normalized(term)): normalized(term)
                           for entry in decisions for term in entry.get("observed_terms", [])}
        absent = {key: reservoir_terms[key] for key in requested - indexed.keys() if key in reservoir_terms}
        if absent:
            paths = [run.corpus / f"{month}.clauses.parquet" for month in run.months]
            observed = (pl.scan_parquet(paths).filter(pl.col("term").is_in(list(absent.values())))
                        .group_by("term").agg(pl.col("n").sum().alias("attention")).collect(engine="streaming"))
            for term, support in observed.iter_rows():
                key = term_key(term)
                row = {"key": key, "name": term, "sources": ["corpus_clause_reservoir"],
                       "attention": support, "status": "pending", "reason": "direct_raw_review_from_repeated_clause"}
                indexed[key] = row
                supplements.append(row)
        missing = requested - indexed.keys()
        if missing:
            raise ValueError(f"Judgment refers to {len(missing)} terms missing from this run's corpus nominations")
        direct = reviewed_contexts(run, {key: row["name"] for key, row in indexed.items()}, decisions)
    for decision in decisions:
        aliases = [{**indexed[key], "examples": direct[key]} for key in decision["candidate_keys"]]
        if decision["status"] != "adoption":
            excluded.append(decision)
            rules.append({**decision, "key": aliases[0]["key"],
                          "branches": decision.get("branches", [[aliases[0]["name"]]]),
                          "witnesses": [], "sources": aliases[0]["sources"]})
            continue
        if not decision.get("definition") or len(decision.get("witnesses", [])) < 2:
            raise ValueError("Every accepted common use needs a concrete definition and two quoted discovery works")
        witnesses = {(doc["bvid"], doc["text"]) for alias in aliases for doc in alias["examples"]}
        if any(not any(ref["bvid"] == bv and ref["quote"] in text for bv, text in witnesses)
               for ref in decision["witnesses"]):
            raise ValueError(f"Decision quotes are missing from discovery evidence: {decision['name']}")
        examples = [doc for alias in aliases for doc in alias["examples"]]
        proof_bvs = {ref["bvid"] for ref in decision["witnesses"]}
        if len({doc["source_group"] for doc in examples if doc["bvid"] in proof_bvs}) < 2:
            raise ValueError(f"Description relies on one source: {decision['name']}")
        branch_terms = [[normalized(word) for word in branch] for branch in decision["branches"]]
        for branch in branch_terms:
            verified = [doc for doc in examples if all(word in normalized(doc["text"]) for word in branch)]
            if len({doc["source_group"] for doc in verified}) < 2:
                raise ValueError(f"Branch lacks two discovery source families: {branch}")
        rules.append({**decision, "key": aliases[0]["key"], "branches": branch_terms,
                      "sources": sorted({src for candidate in aliases for src in candidate["sources"]})})
    processed = {key for decision in decisions for key in decision["candidate_keys"]}
    if run.preset == "full":
        from scipy.stats import binom, false_discovery_control

        calibration = reviewed["classifier"]["calibration"]
        negative_rate = 1 - calibration["negative_correct"] / calibration["negative"]
        options = [case for key, case in cases.items() if key not in processed
                   and case["sample_adoption_groups"] >= run.cfg["propagation"]["min_adoption_families"] - 2
                   and "full_clauses" in case["sources"] and len(case["name"]) >= 6
                   and not re.match(r"^20[0-9]{2}年", case["name"])]
        # A bare fragment or a repeated posting template cannot form a frozen
        # rule from probabilities alone. Look for the same complete cue in
        # two channels during one period. Direct scene evidence above is the
        # route for conditional, short and single-channel uses.
        paths = sorted((run.work / "retrieval").glob("*.parquet"))
        supported = (pl.scan_parquet(paths, include_file_paths="_month")
                     .select("term", "channel", "attention", "_month")
                     .filter(pl.col("term").is_in([case["name"] for case in options]))
                     .group_by("term", "_month").agg(pl.col("channel").n_unique().alias("channels"),
                                                    pl.col("attention").sum())
                     .filter((pl.col("channels") >= 2) & (pl.col("attention") >= 10))
                     .select("term").unique().collect(engine="streaming"))
        present = set(supported["term"])
        options = [case for case in options if case["name"] in present]
        if options:
            # Screen unlabeled probes against the observed development error
            # rate. Corroboration and actual meaning are checked downstream.
            pvalues = binom.sf([case["sample_adoption_groups"] - 1 for case in options],
                              [case["reviewed_excerpts"] for case in options], negative_rate)
            adjusted = false_discovery_control(pvalues, method="bh")
            for case, q in zip(options, adjusted, strict=True):
                if q <= run.cfg["propagation"]["false_discovery_rate"]:
                    key = case["key"]
                    rules.append({"key": key, "name": case["name"], "branches": [[case["name"]]], "witnesses": [],
                                  "candidate_keys": [key], "sources": case["sources"], "status": "candidate",
                                  "context_screen_q": float(q)})
    result = {"signature": run.signature, "input_signature": input_signature,
              "training_revision": training_revision(), "rules": rules, "excluded": excluded, "supplements": supplements}
    write_json(target, result)
    return result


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


def replay_verdict(row, rule, prediction):
    if rule["status"] == "attention_only":
        return {**prediction, "label": "watching", "active": False}
    if row["channel"] == "video":
        headline = normalized(row.get("title") or "")
        if row["candidate"] not in headline or any(
            normalized(term) in headline for term in rule.get("original_attention_title", ())
        ):
            return {**prediction, "label": "watching", "active": False}
    return prediction


def replay(run, month, matcher, model):
    count_parts, adopted_parts, family_rows, proof = [], [], [], defaultdict(dict)
    interactions, _ = run.interaction_month(month)
    depth = interaction_depth(interactions.filter(~pl.col("reference"))).drop("messages")
    lookups = {channel: replay_index(matcher, channel) for channel in CHANNELS}
    rules = {row["key"]: row for row in matcher.records}
    size = run.cfg["discovery"]["evidence"]["examples_per_query"]
    group_keys = ["key", "bvid", *DEPTH_STRATUM]
    for raw, channel in rows_for_run(run, month, interactions):
        lookup = lookups[channel]
        if raw.is_empty() or lookup.is_empty():
            continue
        found = anchor_hits(raw.with_row_index("_document")
                            .with_columns(normalize(pl.col("text")).alias("value")), lookup)
        if found is None or found.is_empty():
            continue
        found = contextual_hits(found, matcher.context)
        if found.is_empty():
            continue
        if channel == "video":
            found = found.with_columns(pl.lit(0, dtype=pl.UInt8).alias("depth"))
        else:
            found = (found.join(depth, on=["bvid", "date", "region", "channel", "holdout"], how="left")
                     .with_columns(pl.col("depth").fill_null(0)))
        count_parts.append(found.filter(~pl.col("reference")).select(group_keys).unique())
        found = found.unique(subset=["key", "_document", "branch"]).drop("value")
        contexts = host_context(run, set(found["bvid"])) if channel != "video" else {}
        docs = found.select("key", "bvid", "date", "region", "channel", "text", "depth",
                            "reference", "holdout", "branch", *(
                                ["title", "description", "tags", "topic"] if channel == "video" else []
                            )).to_dicts()
        for row in docs:
            row.update(contexts.get(row["bvid"], {}))
            row["candidate"] = rules[row["key"]]["branches"][row["branch"]][0]
        grouped = group_sources(docs)
        for row in docs:
            row.update(grouped[row["bvid"]])
            if channel != "video":
                row["source_relation"] = this_candidate_source(row)["source_relation"]
        for row, prediction in zip(docs, model.predict(docs), strict=True):
            row["classifier_label"] = prediction["label"]
            row.update(replay_verdict(row, rules[row["key"]], prediction))
            review = next((item for item in rules[row["key"]]["witnesses"]
                           if row["bvid"] == item["bvid"] and item["quote"] in row["text"]), None)
            if review and not row["holdout"] and not row["reference"] and row["source_relation"] != "mechanical":
                row.update(label="adoption", active=True)
            cohort = "reference" if row["reference"] else ("holdout" if row["holdout"] else "discovery")
            row["cohort"] = cohort
            if not row["reference"] and rules[row["key"]]["status"] != "candidate":
                family_rows.append({key: row[key] for key in
                                    ("key", "bvid", "date", "region", "channel", "source_group", "source_relation")})
            if row["active"] and not row["reference"] and rules[row["key"]]["status"] != "attention_only":
                adopted_parts.append({key: row[key] for key in [*group_keys, "source_group", "branch"]})
            week = (row["date"].day - 1) // 7
            bucket = proof[row["key"], cohort, channel, row["branch"], bool(row["active"]), week]
            rank = hashlib.blake2s(f'{row["bvid"]} {row["date"]} {row["text"]}'.encode(), digest_size=8).digest()
            previous = bucket.get(row["bvid"])
            if previous is None or rank < previous[0]:
                bucket[row["bvid"]] = rank, row
            if len(bucket) > size:
                del bucket[max(bucket, key=lambda bvid: bucket[bvid][0])]
    counts = (pl.concat(count_parts).unique().group_by("key", *DEPTH_STRATUM)
              .agg(pl.len().cast(pl.UInt64).alias("c")).sort("key", "date")
              if count_parts else pl.DataFrame(schema={k: v for k, v in COUNT_SCHEMA.items() if k != "independent_c"}))
    adopted = (pl.DataFrame(adopted_parts).cast({"depth": pl.UInt8}).unique()
               if adopted_parts else pl.DataFrame(schema={
                   **{key: COUNT_SCHEMA[key] for key in ["key", *DEPTH_STRATUM]}, "bvid": pl.String,
                   "source_group": pl.String, "branch": pl.Int64,
               }))
    folder = run.work / "matched"
    write_parquet(folder / f"{month}.parquet", counts)
    write_parquet(folder / f"{month}.adopted.parquet", adopted)
    family_schema = {"key": pl.String, "bvid": pl.String, "date": pl.Date, "region": pl.String, "channel": pl.String,
                     "source_group": pl.String, "source_relation": pl.String}
    write_parquet(folder / f"{month}.families.parquet", pl.DataFrame(family_rows, schema=family_schema).unique())
    write_json(folder / f"{month}.json", [item for rows in proof.values() for _, item in rows.values()])
    print(f"Replay {month}: {int(counts['c'].sum()):,} observed BV-days; "
          f"{adopted.height:,} adoption records", flush=True)


def validate(run):
    from processing.trend_association import fit_use_model

    frozen = freeze(run)
    print(f"Frozen {len(frozen['rules']):,} contextual rules", flush=True)
    model = fit_use_model()
    matcher = Rules(frozen["rules"], run.cfg["discovery"]["evidence"]["context_chars"])
    stamp = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    marker = run.work / "matched" / "signature.json"
    done = read_json(marker) if marker.exists() else {}
    done = done.get("months", []) if done.get("signature") == stamp else []
    for month in run.months:
        if month not in done:
            replay(run, month, matcher, model)
            done.append(month)
            write_json(marker, {"signature": stamp, "months": done})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("retrieve", "review-inputs", "draft", "validate"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    {"retrieve": retrieve, "review-inputs": review_inputs, "draft": freeze, "validate": validate}[args.stage](
        Run(args.preset)
    )
