"""Discover candidates, retain their observed context, and replay grounded rules."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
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
from processing.trend_semantic import configure_text_cache, normalized

COUNT_SCHEMA = {"key": pl.String, "date": pl.Date, "region": pl.String, "channel": pl.String,
                "holdout": pl.Boolean, "depth": pl.UInt8, "c": pl.UInt64, "independent_c": pl.UInt64}
CHANNELS = ("video", "comment", "danmaku")
CANDIDATE_REVISION = "multi-context-candidates-v2"
CONTEXT_REVIEW_REVISION = "bounded-context-proof-v1"
RULE_SCREEN_REVISION = "recurrent-lexical-background-v1"
FROZEN_RULES_REVISION = "phenomenon-adoption-v7"
REPLAY_REVISION = "phenomenon-adoption-v8"
REPLAY_URL = r"https?://[^\s\u3400-\u9fff，。；！？、）】]+"


def rows_for_run(run, month, interaction=None):
    videos = run.videos(month, context=True)
    for batch in videos.collect_batches(chunk_size=run.runtime["batch_rows"], maintain_order=False, engine="streaming"):
        yield usable(batch, video=True).with_columns(run.split(), run.reference()), "video"
    if interaction is None:
        interaction, _ = run.interaction_month(month)
    for channel in CHANNELS[1:]:
        messages = interaction.filter(pl.col("channel") == channel)
        for batch in messages.iter_slices(run.runtime["batch_rows"]):
            yield batch, channel


def video_context(doc):
    if not doc.get("title"):
        doc["title"], _, remainder = doc["text"].partition("\n")
        if remainder and not doc.get("description"):
            doc["description"] = remainder


def term_key(term):
    return "L" + hashlib.blake2s(term.encode(), digest_size=8).hexdigest()


def archive_nominations(run):
    """Use a deterministic discovery/reference split of historical search terms."""
    spec = run.cfg["inputs"]["hot_search"]
    if spec.get("use") == "independent_audit_after_freeze":
        return []
    table = run.store.scan(spec["table"])
    audit_path = Path(__file__).with_name("trend_audit_cases.json")
    audit = read_json(audit_path)
    reserved = [normalized(case["archive_keyword"]) for case in audit["cases"] if case.get("archive_keyword")]
    retained = (
        table.with_columns(normalize(pl.col("keyword")).alias("term"))
        .filter((pl.col("best_rank") <= 10) & ~pl.col("term").is_in(reserved))
        .filter((pl.col("term").hash(seed=run.cfg["split"]["seed"]) % 5) != 0)
        .with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
        .filter(pl.col("month").is_in(run.months))
        .group_by("term", "month").agg(pl.col("best_rank").min().alias("rank"))
        .collect(engine="streaming")
    )
    return [{"term": row["term"], "month": row["month"], "channel": "video",
             "source": "hot_search", "rank": row["rank"]} for row in retained.iter_rows(named=True)
            if admissible(row["term"])]


def semantic_candidates(run):
    path = run.work / "semantic_candidates.json"
    if not path.is_file():
        return {}
    artifact = read_semantic(path, path.stat().st_mtime_ns)
    if artifact.get("signature") != run.signature:
        return {}
    return artifact


@lru_cache(maxsize=1)
def read_semantic(path, revision):
    return read_json(path)


def proposals(run, semantic=None):
    lexical = make_candidates(run)
    by_term = {
        row["term"]: {"key": term_key(row["term"]), "term": row["term"], "sources": row["sources"],
                      "score": row["score"]}
        for row in lexical["candidates"]
    }
    if semantic is None:
        semantic = semantic_candidates(run)

    def add(term, source):
        row = by_term.setdefault(term, {"key": term_key(term), "term": term, "sources": [], "score": 0})
        row["sources"].append(source)

    for cluster in semantic.get("topics", ()):
        for term in map(normalized, cluster["terms"]):
            if not admissible(term):
                continue
            for stratum in cluster["strata"]:
                if stratum["len"] >= 2:
                    add(term, {"source": "semantic", "cluster": cluster["id"], "month": stratum["month"],
                               "channel": stratum["channel"], "region": stratum["region"],
                               "cluster_docs": stratum["len"]})
    for term, edges in semantic.get("term_links", {}).items():
        if term not in by_term:
            continue
        for edge in edges:
            neighbor = normalized(edge["term"])
            if not admissible(neighbor):
                continue
            observed = {(str(doc["date"])[:7], doc["channel"]) for doc in edge["examples"]}
            for month, channel in observed:
                add(neighbor, {"source": "community_association", "month": month, "channel": channel,
                               "related_term": term})
    for row in archive_nominations(run):
        add(row["term"], row)
    return by_term


def retrieval_revision(run, *, with_semantic=True):
    path = run.work / "semantic_candidates.json"
    revision = path.stat().st_mtime_ns if with_semantic and semantic_candidates(run) else None
    return hashlib.blake2s(json.dumps([run.signature, CANDIDATE_REVISION, revision]).encode(),
                           digest_size=10).hexdigest()


def retrieve(run):
    """Recover raw witnesses by month, after sparse nomination and support screening."""
    target = run.work / "retrieval"
    marker = target / "signature.json"
    revision = retrieval_revision(run)
    baseline = retrieval_revision(run, with_semantic=False)
    stamp = read_json(marker) if marker.is_file() else {}
    same_revision = stamp.get("signature") == revision
    done = set(stamp["months"]) if same_revision else set()
    if same_revision:
        lexical_only = set(stamp.get("lexical_only", ()))
    elif stamp.get("signature") == baseline:
        lexical_only = set(stamp["months"])
    else:
        lexical_only = set()
    if done == set(run.months):
        return
    candidates = proposals(run)
    exact, targeted, semantic_queries = defaultdict(set), defaultdict(set), defaultdict(set)
    hot_search = defaultdict(set)
    minimum = run.cfg["propagation"]["min_adoption_families"]
    for term, row in candidates.items():
        for source in row["sources"]:
            cell = source["month"], source["channel"]
            if source["source"] == "full_clauses":
                if source["n"] >= minimum:
                    exact[cell].add(term)
            elif source["source"] == "hot_search":
                for channel in CHANNELS:
                    targeted[source["month"], channel].add(term)
                    hot_search[source["month"], channel].add(term)
            elif source["source"] in {"semantic", "community_association"}:
                semantic_queries[cell].add(term)
            else:
                targeted[cell].add(term)
    del candidates

    # Discovery queries use a small witness sample; full replay collects
    # more contexts, including model-uncertain and holdout works.
    size = min(run.cfg["discovery"]["evidence"]["examples_per_query"], minimum + 2)
    schema = {"term": pl.String, "channel": pl.String, "attention": pl.UInt64,
              "examples": pl.List(pl.Struct({"bvid": pl.String, "date": pl.Date, "region": pl.String,
                                               "text": pl.String, "sample": pl.UInt64, "title": pl.String,
                                               "description": pl.String, "tags": pl.List(pl.String),
                                               "topic": pl.String}))}
    for month in run.months:
        if month in done:
            continue
        path = target / f"{month}.parquet"
        enrich = month in lexical_only
        parts = [pl.read_parquet(path)] if enrich else []
        coverage = read_json(run.corpus / f"{month}.json")
        # The directed archive pass recovers enough original contexts for
        # disambiguation. Equalized sampling keeps dense periods from buying
        # vastly more discovery chances. Full replay uses the entire archive.
        directed_stride = math.ceil(max(1, coverage["video_rows"] / 1_200_000))

        def pack(items):
            data = pl.concat(items, how="vertical_relaxed").group_by("term", "channel").agg(
                pl.col("attention").sum(), pl.col("examples").explode(),
            )
            docs = (data.explode("examples").unnest("examples")
                    .sort("sample").unique(subset=["term", "channel", "bvid"], maintain_order=True)
                    .group_by("term", "channel", maintain_order=True).head(size))
            return docs.group_by("term", "channel").agg(
                pl.col("attention").first(), pl.struct("bvid", "date", "region", "text", "sample",
                                                       "title", "description", "tags", "topic").alias("examples"),
            )

        def hits(rows, terms, *, exact_clause=False):
            if not terms or rows.is_empty():
                return None
            metadata = {"title": pl.String, "description": pl.String, "tags": pl.List(pl.String),
                        "topic": pl.String}
            rows = rows.with_columns([pl.lit(None, dtype).alias(name) for name, dtype in metadata.items()
                                      if name not in rows.columns])
            field = pl.coalesce("title", "text") if exact_clause else pl.col("text")
            value = normalize(field)
            if exact_clause:
                terms_expr = value.str.replace_all(DELIMITERS, "\n").str.split("\n").list.eval(
                    pl.element().str.strip_chars()
                )
                # A complete-clause match belongs to this original field.
                # Keep that passage plus host metadata without also storing a
                # second copy of every field in the text column.
                selected = (rows.select("bvid", "date", "region", "channel", field.alias("text"), *metadata,
                                        terms_expr.alias("term")).explode("term")
                            .join(pl.DataFrame({"term": terms}), on="term", how="semi"))
                return selected
            selected = (rows.select("bvid", "date", "region", "channel", "text", *metadata,
                                    value.alias("_value"))
                        .with_columns(pl.col("_value").str.extract_many(terms, overlapping=True)
                                      .list.unique().alias("term"))
                        .filter(pl.col("term").list.len() > 0).explode("term"))
            boundary = pl.col("term").str.contains(r"^[a-z0-9]|[a-z0-9]$")
            latin = selected.filter(boundary)
            if not latin.is_empty():
                regex = {term: literal_pattern(term) for term in latin["term"].unique()}
                latin = latin.filter(pl.col("_value").str.contains(
                    pl.col("term").replace_strict(regex, return_dtype=pl.String)
                ))
                selected = pl.concat([selected.filter(~boundary), latin])
            return selected.drop("_value")

        def witness(selected):
            if selected is None or selected.is_empty():
                return
            # Keep real passages with the match in the stored text. Retain
            # metadata separately for classifying a matched description/tag.
            selected = (selected.with_columns(pl.struct("bvid", "term").hash(seed=891).alias("sample"),
                                              pl.col("description").str.slice(0, 400))
                        .unique(subset=["term", "bvid"], keep="any"))
            sample = selected.group_by("term", "channel").agg(
                pl.len().cast(pl.UInt64).alias("attention"),
                pl.struct("bvid", "date", "region", "text", "sample", "title", "description", "tags", "topic")
                .bottom_k_by("sample", k=size).alias("examples"),
            )
            parts.append(sample)
            if len(parts) >= 8:
                parts[:] = [pack(parts)]

        draws = [pl.read_parquet(run.corpus / f"{month}.{label}.parquet",
                                 columns=["bvid", "date", "region", "channel", "text"])
                 for label in ("lexical", "semantic")]
        semantic_sample = run.work / "semantic_samples" / f"{month}.parquet"
        if any(semantic_queries[month, channel] for channel in CHANNELS) and semantic_sample.is_file():
            # Reuse conditionally drawn original documents that supplied the
            # semantic clusters, including their host fields for interactions.
            draws.insert(0, pl.read_parquet(semantic_sample, columns=[
                "bvid", "date", "region", "channel", "text", "title", "description", "tags", "topic",
            ]))
        drawn = pl.concat(draws, how="diagonal_relaxed").unique(
            subset=["bvid", "channel", "text"], keep="first",
        )
        query = {}
        for channel in CHANNELS:
            cell = month, channel
            hints = semantic_queries[cell] - targeted[cell] if enrich else semantic_queries[cell] | targeted[cell]
            exact_cell = set() if enrich else exact[cell]
            source = drawn.filter(pl.col("channel") == channel)
            sample_hits = hits(source, sorted(hints))
            # Rare observed strings get a targeted raw pass when the sample
            # already reproduces them on distinct BVs. A common fragment can
            # instead enter as a full clause or condition in its own cluster.
            full = set()
            if sample_hits is not None and not sample_hits.is_empty():
                distinct = sample_hits.group_by("term").agg(pl.col("bvid").n_unique().alias("bvs"))
                full.update(distinct.filter((pl.col("bvs") >= 2)
                            & (pl.col("bvs") <= max(minimum, source["bvid"].n_unique() * .015)))["term"])
            full.update(hints & hot_search[cell])
            if sample_hits is not None:
                # This count is a discovery support proxy. Raw statistical
                # evidence and exposure are recomputed in all-period replay.
                excluded = exact_cell | (full if directed_stride == 1 or channel != "video" else set())
                witness(sample_hits.filter(~pl.col("term").is_in(excluded)))
            query[channel] = sorted(full), sorted(exact_cell - full)

        planned = sum(len(terms) + len(clause) for terms, clause in query.values())
        if planned:
            for raw, channel in rows_for_run(run, month):
                terms, clause_only = query[channel]
                discovery = raw.filter(~pl.col("holdout"))
                witness(hits(discovery, clause_only, exact_clause=True))
                directed = discovery if channel != "video" or directed_stride == 1 else discovery.filter(
                    pl.col("bvid").hash(seed=931) % directed_stride == 0
                )
                witness(hits(directed, terms))
        if not enrich or len(parts) > 1 or planned:
            write_parquet(path, pack(parts) if parts else pl.DataFrame(schema=schema))
        done.add(month)
        lexical_only.discard(month)
        write_json(marker, {"signature": revision, "months": sorted(done), "lexical_only": sorted(lexical_only)})
        print(f"Context {month}: {planned:,} raw {'semantic supplements' if enrich else 'search cues'}", flush=True)


def this_candidate_source(row, source=None):
    info = source_info(row) if source is None else source.copy()
    # Reposting the host does not establish that an interaction is reacting
    # to this candidate's original. Keep the host family, test the use separately.
    tags = row.get("tags") or ()
    if row["channel"] != "video" and normalized(row["candidate"]) not in normalized(
        " ".join([*(row.get(key) or "" for key in ("title", "description", "topic")),
                  tags if isinstance(tags, str) else " ".join(tags)])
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
    if len(picked) > 10:
        for key in sorted(picked, key=lambda key: (not picked[key]["active"], -picked[key]["score"], key))[8:]:
            del picked[key]


@lru_cache(maxsize=1)
def context_model(run):
    from processing.trend_association import fit_use_model
    configure_text_cache(run)
    return fit_use_model(run)


def review_month(run, month, supported, model, contextual_terms):
    """Score one archive month and return its compact family-level summary."""
    path = run.work / "retrieval" / f"{month}.parquet"
    frame = (pl.scan_parquet(path).filter(pl.col("term").is_in(supported.implode()))
             .collect(engine="streaming"))
    interaction_bvs = (frame.filter(pl.col("channel") != "video").select(
        pl.col("examples").explode().struct.field("bvid").drop_nulls().unique()
    )["bvid"].to_list())
    hosts = host_context(run, interaction_bvs)
    sizes, positive, strong, observed_use = Counter(), defaultdict(set), defaultdict(set), defaultdict(set)
    families, variation, evidence = defaultdict(set), defaultdict(set), defaultdict(dict)

    def record(docs, predictions):
        for row, result in zip(docs, predictions, strict=True):
            row.update(result)
            term, group = row["candidate"], row["source_group"]
            sizes[term] += 1
            if row["active"]:
                positive[term].add(group)
            if row.get("release_witness"):
                strong[term].add(group)
            if row.get("use_evidence"):
                observed_use[term].add(group)
            if row.get("use_evidence") or (term in contextual_terms and row["active"]):
                keep_example(evidence[term], row)

    for chunk in frame.iter_slices(300):
        initial, remainder = [], defaultdict(list)
        for term, channel, _, examples in chunk.iter_rows():
            chosen = set()
            for doc in sorted(examples, key=lambda item: (item["sample"], item["bvid"])):
                del doc["sample"]
                doc.update(channel=channel, candidate=term)
                doc.update(hosts.get(doc["bvid"], {}))
                if channel == "video":
                    video_context(doc)
                doc.update(this_candidate_source(doc))
                if doc["source_relation"] in {"mechanical", "original"}:
                    sizes[term] += 1
                    continue
                group = doc["source_group"]
                families[term].add(group)
                scene = re.sub(r"[\W_]+", "", normalized(doc.get("title") or doc["text"]).replace(term, ""))
                if len(scene) >= 3 and len(variation[term]) < 2:
                    variation[term].add(scene[:100])
                if len(chosen) < 3 and group not in chosen:
                    initial.append(doc)
                    chosen.add(group)
                else:
                    remainder[term].append(doc)
        predictions = model.predict(initial)
        record(initial, predictions)
        # Inspect the remaining contexts when the first distinct works show
        # adoption or uncertainty. Raw independent work support survives a
        # confident negative and can qualify a burst for the full replay.
        expanded = {doc["candidate"] for doc in initial
                    if doc["active"] or abs(doc["score"] - model.threshold) <= .12}
        supplemental = [doc for term in sorted(expanded) for doc in remainder.get(term, ())]
        record(supplemental, model.predict(supplemental))
    print(f"Context use {month}: {frame.height:,} supported term/channel samples", flush=True)
    return sizes, families, variation, positive, strong, observed_use, evidence


def context_score_path(run, month, revision):
    return run.work / "context_use" / f"{month}-{revision}.json.gz"


def score_month_to_file(run, month, supported, model, contextual_terms, revision):
    path = context_score_path(run, month, revision)
    if path.is_file():
        return path
    summary = review_month(run, month, supported, model, contextual_terms)
    sizes, families, scenes, positive, strong, observed, excerpts = summary
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with gzip.open(partial, "wt", encoding="utf-8", compresslevel=2) as stream:
        for term, n in sizes.items():
            row = [term, n, *(sorted(items.get(term, ())) for items in (families, scenes, positive, strong, observed)),
                   list(excerpts.get(term, {}).values())]
            stream.write(json.dumps(row, ensure_ascii=False, default=str, separators=(",", ":")) + "\n")
    partial.replace(path)
    return path


def start_review_worker(preset, terms, predictor, community, contextual_terms, revision):
    global _review_worker
    run = Run(preset)
    configure_text_cache(run)
    if community:
        from processing.trend_semantic import load_community
        predictor.features.community = load_community(run)
    _review_worker = run, terms, predictor, contextual_terms, revision


def review_worker(month):
    run, terms, predictor, contextual_terms, revision = _review_worker
    return score_month_to_file(run, month, terms, predictor, contextual_terms, revision)


def scored_months(run, supported, model, contextual_terms, revision):
    missing = []
    for month in run.months:
        path = context_score_path(run, month, revision)
        if path.is_file():
            yield path
        else:
            missing.append(month)
    if not missing:
        return
    if run.preset != "full":
        for month in missing:
            yield score_month_to_file(run, month, supported, model, contextual_terms, revision)
        return

    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from copy import copy
    from processing.trend_evidence import review_worker, start_review_worker

    # Serialize the fitted sparse coefficients and vocabulary only. Dense
    # encoding belongs to semantic retrieval and targeted adjudication, and
    # each worker loads community vectors from the existing model artifact.
    worker_model = copy(model)
    worker_model.features = copy(model.features)
    worker_model.features.dense = None
    worker_model.features.dense_cache = {}
    community = worker_model.features.community is not None
    worker_model.features.community = None
    os.environ["POLARS_MAX_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    workers = min(len(missing), run.runtime["local"].get("context_workers", 3))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=start_review_worker,
                             initargs=(run.preset, supported, worker_model, community, contextual_terms, revision)) as pool:
        for job in as_completed(pool.submit(review_worker, month) for month in missing):
            yield job.result()


def review_inputs(run):
    """Process supported raw contexts in batches; retain uncertainty for replay."""
    from processing.trend_association import use_training_revision

    retrieve(run)
    target = run.work / "review_inputs.json"
    version = hashlib.blake2s(
        (retrieval_revision(run) + use_training_revision(run) + CONTEXT_REVIEW_REVISION).encode(), digest_size=12
    ).hexdigest()
    if target.exists():
        result = read_json(target)
        if result.get("input_signature") == version:
            return result

    model = context_model(run)
    candidates = proposals(run)
    paths = [run.work / "retrieval" / f"{month}.parquet" for month in run.months]
    minimum = run.cfg["propagation"]["min_adoption_families"]
    support = (pl.scan_parquet(paths).select("term", "attention").group_by("term")
               .agg(pl.col("attention").sum()).collect(engine="streaming"))
    attention = dict(support.iter_rows())
    contextual_terms = set()
    for term, candidate in candidates.items():
        nominations = candidate.pop("sources")
        sources = {row["source"] for row in nominations}
        candidate.update(sources=sorted(sources),
                         exact_peak=max((row["n"] for row in nominations if row["source"] == "full_clauses"), default=0),
                         sampled_peak=max((row.get("sample_bv", 0) for row in nominations), default=0),
                         clusters=sorted({row["cluster"] for row in nominations if "cluster" in row}))
        if sources & {"semantic", "community_association", "hot_search"}:
            contextual_terms.add(term)
    supported = support.filter((pl.col("attention") >= minimum) | (
        (pl.col("attention") >= 2) & pl.col("term").is_in(list(contextual_terms))
    ))["term"]
    reviewed, positives, strong = Counter(), defaultdict(set), defaultdict(set)
    evidence = defaultdict(dict)
    observed_use, source_groups, variation = defaultdict(set), defaultdict(set), defaultdict(set)

    def retain_families(stored, new, enough):
        if new and len(stored) < enough:
            # The discovery certificate only establishes a minimum number
            # of distinct families. Full replay computes the exact counts.
            stored.update((group for group in new if group not in stored and len(stored) < enough))

    score_revision = hashlib.blake2s(
        json.dumps([version, model.audit], sort_keys=True, default=str).encode(), digest_size=10
    ).hexdigest()
    score_paths = []
    for path in scored_months(run, supported, model, contextual_terms, score_revision):
        score_paths.append(path)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                term, n, families, scenes, active, reliable, use, excerpts = json.loads(line)
                reviewed[term] += n
                if families:
                    retain_families(source_groups[term], families, minimum)
                if scenes:
                    retain_families(variation[term], scenes, 2)
                if active:
                    retain_families(positives[term], active, minimum)
                if reliable:
                    retain_families(strong[term], reliable, minimum)
                if use:
                    retain_families(observed_use[term], use, minimum)
                for row in excerpts:
                    keep_example(evidence[term], row)

    cases, dispositions = [], []
    for term, candidate in candidates.items():
        seen = attention.get(term, 0)
        sources = candidate["sources"]
        independent = len(source_groups.get(term, ()))
        scenes = len(variation.get(term, ()))
        active = len(positives.get(term, ()))
        verified = len(strong.get(term, ()))
        observed = len(observed_use.get(term, ()))
        semantic = candidate["clusters"]
        robust_signal = (candidate["exact_peak"] >= 2 * minimum or candidate["sampled_peak"] >= minimum
                         ) and candidate["score"] >= 2 * minimum
        extra_evidence = term in contextual_terms
        summary = {"key": candidate["key"], "name": term, "sources": sources,
                   "attention": seen, "sample_adoption_groups": active, "observed_use_groups": observed,
                   "reviewed_excerpts": reviewed[term]}
        # Statistical bursts and contextual nominations can proceed even when
        # the adoption classifier remains uncertain. Proof is required later.
        if seen < minimum and not (extra_evidence and seen >= 2):
            status, reason = "insufficient_evidence", "nomination_has_too_few_observed_bvs"
        elif independent < 2 and reviewed[term] >= minimum:
            status, reason = "excluded", "observed_contexts_repeat_one_source_or_are_mechanical"
        elif independent < (2 if extra_evidence else 3) or scenes < 2:
            status, reason = "insufficient_evidence", "sample_lacks_distinct_contexts"
        elif (verified >= 2 or (observed >= 2 and (active >= 1 or robust_signal or extra_evidence))
              or (extra_evidence and active >= 2)):
            status, reason = "eligible", "observed_independent_contexts_for_full_replay"
            cases.append({**summary, "strong_groups": verified, "independent_groups": independent,
                          "contrast": candidate["score"], "clusters": semantic,
                          "examples": [evidence[term][scene] for scene in sorted(evidence[term])]})
        else:
            status, reason = "insufficient_evidence", "sample_lacks_corroborated_cultural_use_or_burst"
        dispositions.append({**summary, "status": status, "reason": reason})

    report = {"signature": run.signature, "input_signature": version,
              "training_revision": use_training_revision(run), "cases": sorted(cases, key=lambda row: (
                  -row["strong_groups"], -row["sample_adoption_groups"], -row["contrast"], row["name"])),
              "candidate_disposition": dispositions, "classifier": model.audit, "witness_count_floor": minimum}
    write_json(target, report, compact=True)
    for path in score_paths:
        path.unlink(missing_ok=True)
    print(f"Context review: {len(cases):,} supported cues / {len(dispositions):,} nominations", flush=True)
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

    model = fit_use_model(run)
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


def observed_month_exposure(run, month):
    video = pl.scan_parquet(run.corpus / f"{month}.exposure.parquet").filter(
        pl.col("channel") == "video"
    ).select(pl.col("n").sum()).collect(engine="streaming").item()
    interaction = usable(run.interactions(month).filter(
        (pl.col("date") >= pl.col("published")) & ~run.reference()
    )).group_by("channel").agg(pl.col("bvid").n_unique()).collect(engine="streaming")
    return {"video": video, **dict(interaction.iter_rows())}


def background_prevalence(run, terms, estimated_matches=None):
    """Find literal cues that repeatedly match the stratified discovery reservoir."""
    if not terms:
        return {}
    spec = run.cfg["discovery"]["evidence"]
    minimum = run.cfg["propagation"]["min_adoption_families"]
    share_floor = spec.get("background_prevalence_min", .001)
    reservoir_name = spec.get("background_reservoir", "lexical")
    month_floor = 2 if len(run.months) < 12 else 3
    span_floor = spec.get("background_span_months", 4)
    anchors = sorted(terms)
    boundaries = pl.DataFrame({"term": anchors}).with_columns(
        pl.col("term").str.contains(r"^[a-z0-9]|[a-z0-9]$").alias("_bounded"),
        pl.col("term").map_elements(literal_pattern, return_dtype=pl.String).alias("_pattern"),
    )
    frequent = defaultdict(list)
    for month in run.months:
        reservoir = pl.read_parquet(run.corpus / f"{month}.{reservoir_name}.parquet",
                                    columns=["bvid", "channel", "text"])
        available = dict(reservoir.group_by("channel").agg(pl.col("bvid").n_unique()).iter_rows())
        found = (reservoir.with_columns(normalize(pl.col("text")).str.replace_all(REPLAY_URL, " ").alias("_value"))
                 .with_columns(pl.col("_value").str.extract_many(anchors, overlapping=True)
                               .list.unique().alias("term"))
                 .filter(pl.col("term").list.len() > 0).explode("term").join(boundaries, on="term"))
        counts = (found.filter(~pl.col("_bounded") | pl.col("_value").str.contains(pl.col("_pattern")))
                  .group_by("term", "channel").agg(pl.col("bvid").n_unique().alias("n")))
        archive = observed_month_exposure(run, month) if estimated_matches is not None else {}
        for term, channel, n in counts.iter_rows():
            exposure = available[channel]
            if estimated_matches is not None:
                estimated_matches[term, channel] += n / exposure * archive.get(channel, 0)
            if n >= minimum and exposure >= 20 * minimum and n / exposure >= share_floor:
                frequent[term, channel].append((month, n / exposure))
    background = defaultdict(dict)
    for (term, channel), observations in frequent.items():
        first, last = observations[0][0], observations[-1][0]
        months_apart = (int(last[:4]) - int(first[:4])) * 12 + int(last[5:]) - int(first[5:])
        if len(observations) >= month_floor and months_apart >= span_floor:
            rates = sorted(rate for _, rate in observations)
            peak = max(observations, key=lambda item: item[1])
            background[term][channel] = {"recurrent_months": len(observations), "first_month": first,
                                         "last_month": last, "typical_share": round(rates[len(rates)//2], 5),
                                         "peak_month": peak[0], "peak_share": round(peak[1], 5)}
    print(f"Background prevalence: {len(background):,} recurrent broad cues across {len(run.months)} months",
          flush=True)
    return dict(background)


def classification_fractions(branches, scopes, estimated_matches, target):
    totals = Counter()
    for branch, channels in zip(branches, scopes, strict=True):
        for channel in channels:
            totals[channel] += min(estimated_matches.get((term, channel), 0) for term in branch)
    fractions = {channel: round(target / estimate, 8) for channel, estimate in totals.items() if estimate > target}
    return fractions, totals


def narrow_branches(branches, docs, background):
    """Keep a witnessed carrier or qualifier when the bare cue has a broad background."""
    accepted, scopes = [], []
    for branch in branches:
        broad = background.get(branch[0], {})
        if not broad:
            channels = list(CHANNELS)
        elif len(branch) > 1:
            channels = [channel for channel in CHANNELS
                        if channel not in broad or channel not in background.get(branch[1], {})]
        else:
            groups = defaultdict(set)
            for doc in docs:
                if (doc["candidate"] == branch[0] and doc["channel"] not in broad
                    and (doc["active"] or doc.get("use_evidence"))):
                    groups[doc["channel"]].add(doc["source_group"])
            channels = [channel for channel in CHANNELS if len(groups[channel]) >= 2]
        if channels:
            accepted.append(branch)
            scopes.append(channels)
    return accepted, scopes


def automatic_rules(run, cases, reserved, unresolved=None, sampling_summary=None):
    """Compress overlapping probes and test contextual links before grouping."""
    options = [case for case in cases if case["key"] not in reserved]
    by_name = {case["name"]: case for case in options}
    estimated_matches = defaultdict(float)
    broad_background = background_prevalence(run, by_name, estimated_matches)
    classification_target = run.cfg["discovery"]["evidence"].get(
        "classification_match_target", 100 * run.cfg["propagation"]["min_adoption_families"]
    )
    if sampling_summary is None:
        sampling_summary = Counter()
    if unresolved is None:
        unresolved = []
    semantic = semantic_candidates(run)
    topics = {cluster["id"]: cluster for cluster in semantic.get("topics", ())}
    links = semantic.get("term_links", {})
    terms = sorted(by_name)
    matcher = make_automaton(terms)
    grouped = set()
    rules = []
    context_chars = run.cfg["discovery"]["evidence"]["context_chars"]
    normalized_context = lru_cache(maxsize=8192)(normalized)

    def groups(examples):
        return {doc["source_group"] for doc in examples}

    def attested(term, doc):
        return bool(term in normalized_context(doc["text"]))

    def context_proof(left, right):
        docs = {doc["source_group"]: doc for side in (left, right) for doc in side["examples"]
                if attested(left["name"], doc) and attested(right["name"], doc)}
        return list(docs.values())

    topic_neighbors = {cluster: [item["id"] for item in topic.get("neighbors", ())]
                       for cluster, topic in topics.items()}
    topic_terms = {cluster: tuple(map(normalized, topic["terms"])) for cluster, topic in topics.items()}

    @lru_cache(maxsize=8192)
    def original_source_count(name):
        return len(groups(by_name[name]["examples"]))

    @lru_cache(maxsize=8192)
    def witnessed_cues(name):
        hits = set()
        for doc in by_name[name]["examples"]:
            text = normalized_context(doc["text"])
            if name in text:
                # context_proof compares literal substrings, including those
                # embedded in a larger token. Match that contract here.
                hits.update(cue for _, (_, cue) in matcher.iter(text))
        return frozenset(hits)

    def link_examples(docs):
        fields = ("bvid", "date", "channel", "source_group", "source_reference", "text", "use_evidence")
        return [{field: doc[field] for field in fields if field in doc} for doc in docs[:2]]

    for index, case in enumerate(options, 1):
        if index % 5000 == 0:
            print(f"Context grouping: {index:,}/{len(options):,} cues; {len(rules):,} rules, "
                  f"{len(unresolved):,} context abstentions", flush=True)
        term = case["name"]
        if term in grouped:
            continue
        docs = list(case["examples"])
        anchor_groups = groups(docs)
        active_group_count = len(groups(doc for doc in docs if doc["active"]))
        possibilities = set()
        cluster_ids = case["clusters"]
        # Sparse matches in the actual excerpts supply substring candidates.
        # Each compared term must already have a separate observed nomination.
        for doc in docs:
            possibilities.update(terms[index] for index, _, _ in exact_words(matcher, normalized_context(doc["text"])))
        related_topics = set(cluster_ids)
        related_topics.update(neighbor for cluster in cluster_ids for neighbor in topic_neighbors[cluster])
        for cluster in related_topics:
            possibilities.update(topic_terms.get(cluster, ()))
        community = {edge["term"]: edge for edge in links.get(term, ())}
        possibilities.update(community)
        co_use = witnessed_cues(term) if len(possibilities) > 2 * len(case["examples"]) else None
        names = [term]
        aliases = []
        nearby_uses = []
        branches = [[term]]
        conditioned = []
        for other in sorted(possibilities):
            if other == term or other in grouped or other not in by_name:
                continue
            neighbor = by_name[other]
            can_share = co_use is None or other in co_use or term in witnessed_cues(other)
            shared = context_proof(case, neighbor) if can_share else []
            nested = term in other or other in term
            topic_overlap = not nested and not related_topics.isdisjoint(neighbor["clusters"])
            edge = community.get(other, {})
            if len(shared) < 2:
                if not nested and topic_overlap and edge.get("skipgram", 0) >= .65:
                    uses = [[doc for doc in item["examples"] if doc["active"] and doc.get("use_evidence")]
                            for item in (case, neighbor)]
                    if all(len(groups(side)) >= 2 for side in uses):
                        nearby_uses.append({"text": other, "role": "semantic_neighbor",
                                            "skipgram": edge["skipgram"],
                                            "shared_origin": sorted({doc["source_reference"] for doc in uses[0]
                                                                     if doc.get("source_reference")} &
                                                                    {doc["source_reference"] for doc in uses[1]
                                                                     if doc.get("source_reference")}),
                                            "examples": [link_examples(side) for side in uses]})
                continue
            corpus_link = edge.get("observed", 0) >= max(2, edge.get("expected", 0) * 2)
            neighbor_sources = original_source_count(other)
            smaller = max(1, min(len(anchor_groups), neighbor_sources))
            larger = max(1, max(len(anchor_groups), neighbor_sources))
            if nested:
                if len(shared) / larger < .65:
                    continue
            elif not (corpus_link and ((topic_overlap and len(shared) / smaller >= .35)
                                       or (edge.get("skipgram", 0) >= .7 and len(shared) / smaller >= .65))):
                # Keep direct co-use available to inspect. Co-use alone does
                # not identify interchangeable cultural behavior.
                aliases.append({"text": other, "role": "related_context",
                                "source_groups": len(shared), "examples": link_examples(shared)})
                continue
            association = {name: edge[name] for name in ("term", "skipgram", "observed", "expected") if name in edge}
            separate = [doc for doc in neighbor["examples"] if not attested(term, doc) and doc["active"]]
            if not nested and len(groups(separate)) < 2:
                neighborhood = [doc for doc in shared if doc["candidate"] == term and any(
                    term in line and other in line and abs(line.index(term) - line.index(other)) <= context_chars
                    for line in normalized_context(doc["text"]).splitlines()
                )]
                positive_pairs = groups([doc for doc in neighborhood if doc["active"]])
                negative_pairs = groups([doc for doc in neighborhood if not doc["active"]])
                if len(positive_pairs) >= max(2, active_group_count * .75) and len(negative_pairs) <= 1:
                    conditioned.append((len(positive_pairs), other))
                aliases.append({"text": other, "role": "conditional_context",
                                "source_groups": len(shared), "examples": link_examples(shared),
                                "community_association": association})
                continue
            names.append(other)
            narrower_use = (nested and term in other and term in broad_background and other not in broad_background
                            and len(groups([doc for doc in shared if doc["active"]])) >= 2)
            role = ("variant" if len(groups(separate)) >= 2 else
                    "specific_use" if narrower_use else "overlapping_probe")
            aliases.append({"text": other, "role": role, "source_groups": len(shared), "examples": link_examples(shared),
                            "community_association": association or None})
            if role == "variant" or narrower_use:
                branches.append([other])
                added = neighbor["examples"] if narrower_use else separate
                docs.extend(added)
                anchor_groups.update(groups(added))

        if conditioned and len(branches) == 1:
            specific = [(n, clue) for n, clue in conditioned if clue not in broad_background]
            if specific or term not in broad_background:
                branches = [[term, max(specific or conditioned)[1]]]
        proposed_branches = branches
        branches, scopes = narrow_branches(branches, docs, broad_background)
        if not branches:
            unresolved.append({"key": case["key"], "name": term, "status": "insufficient_evidence",
                               "reason": "recurrent_background_requires_specific_use",
                               "background_prevalence": broad_background.get(term, {})})
            continue
        selected = {branch[0] for branch in branches}
        removed = {branch[0] for branch in proposed_branches} - selected
        names = [name for name in names if name == term or name not in removed]
        grouped.update(names)

        verified = {}
        for doc in sorted(docs, key=lambda row: (not row.get("release_witness", False), -row["score"])):
            if doc["active"]:
                verified.setdefault(doc["source_group"], doc)
        representatives = list(verified.values())[:8]
        witnesses = [{"bvid": doc["bvid"], "date": str(doc["date"]), "channel": doc["channel"],
                      "quote": next((line for line in doc["text"].splitlines()
                                     if any(name in normalized_context(line) for name in names)), doc["text"][:300])}
                     for doc in representatives]
        fractions, matches = classification_fractions(branches, scopes, estimated_matches, classification_target)
        sampling_summary["estimated_archive_match_bvs"] += round(sum(matches.values()))
        sampling_summary["estimated_classifier_sample_bvs"] += round(sum(
            min(classification_target, n) for n in matches.values()
        ))
        sampling_summary["sampled_rule_carriers"] += len(fractions)
        rule = {"key": case["key"], "name": branches[0][0], "branches": branches,
                "branch_channels": scopes,
                "classification_fraction": fractions,
                "broad_anchors": {word: sorted(broad_background[word]) for branch in branches
                                  for word in branch if word in broad_background},
                "candidate_keys": [by_name[name]["key"] for name in names],
                "sources": sorted({source for name in names for source in by_name[name]["sources"]}),
                "status": "candidate", "witnesses": witnesses, "discovery_examples": representatives,
                "aliases": aliases + sorted(nearby_uses, key=lambda row: -row["skipgram"])[:4],
                "cluster_ids": cluster_ids}
        rules.append(rule)
    return rules


def freeze(run):
    """Freeze discovery-side contextual rules before held-out replay."""
    from processing.trend_association import use_training_revision

    path = run.work / "context_decisions.json"
    decisions = read_json(path) if path.exists() else []
    input_signature = hashlib.sha256(json.dumps(
        [retrieval_revision(run), use_training_revision(run), CONTEXT_REVIEW_REVISION, RULE_SCREEN_REVISION,
         FROZEN_RULES_REVISION, decisions], sort_keys=True
    ).encode()).hexdigest()
    target = run.work / "frozen_rules.json"
    if target.exists():
        saved = read_json(target)
        if saved.get("input_signature") == input_signature:
            return saved
    reviewed = review_inputs(run)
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
    unresolved, sampling_summary = [], Counter()
    rules.extend(automatic_rules(run, reviewed["cases"], processed, unresolved, sampling_summary))
    result = {"signature": run.signature, "input_signature": input_signature,
              "training_revision": use_training_revision(run), "rules": rules, "excluded": excluded, "supplements": supplements,
              "unresolved_context": unresolved,
              "background_screen": {
                  "reservoir": run.cfg["discovery"]["evidence"].get("background_reservoir", "lexical"),
                  "min_monthly_share": run.cfg["discovery"]["evidence"].get("background_prevalence_min", .001),
                  "min_distinct_bvs": run.cfg["propagation"]["min_adoption_families"],
                  "min_months": 2 if len(run.months) < 12 else 3,
                  "min_span_months": run.cfg["discovery"]["evidence"].get("background_span_months", 4),
              },
              "classification_sampling": {
                  **sampling_summary,
                  "expected_match_target_per_rule_carrier": run.cfg["discovery"]["evidence"].get(
                      "classification_match_target", 100 * run.cfg["propagation"]["min_adoption_families"]
                  ),
                  "method": "monthly literal BV share times observed distinct BVs; sum permitted branches; "
                            "conditional estimates use the rarest required cue; fraction is min(1, target/estimate)",
              }}
    write_json(target, result, compact=True)
    print(f"Context groups: {len(rules):,} replay rules / {len(reviewed['cases']):,} supported cues", flush=True)
    return result


TRIAGE_REVISION = "bound-documentary-use-v1"
PERSONAL_USE = re.compile(
    r"(?:我|我们|本人)(?:亲自|特地|专门|第一次|终于|今天|昨天|这次|已经)?"
    r"(?:去了|去过|买了|做了|跳了|唱了|试了|体验了|参加了|复刻了)|(?:参赛记录|体验日记|打卡实录|制作实录)"
)


def json_array_records(path, field, metadata=None, *, include_tail=True):
    """Read one compact JSON array incrementally, retaining surrounding metadata on request."""
    marker = re.compile(rf'"{re.escape(field)}"\s*:\s*\[')
    chunk_size = 1 << 20
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        buffer = stream.read(chunk_size)
        while (match := marker.search(buffer)) is None:
            part = stream.read(chunk_size)
            if not part:
                raise ValueError(f"{path.name} has no {field} array")
            if metadata is not None:
                raise ValueError(f"{path.name} has an unexpected {field} header")
            buffer = buffer[-128:] + part
        if metadata is not None:
            metadata.update(json.loads(buffer[:match.start()].rstrip().rstrip(",") + "}"))
        position = match.end()
        while True:
            if position >= len(buffer):
                buffer = stream.read(chunk_size)
                position = 0
                if not buffer:
                    raise ValueError(f"Incomplete {field} array in {path.name}")
            token = buffer[position]
            if token == "]":
                if metadata is not None and include_tail:
                    tail = (buffer[position+1:] + stream.read((32 << 20) + 1)).lstrip()
                    if len(tail) > 32 << 20:
                        raise ValueError(f"Metadata after {field} exceeds 32 MiB in {path.name}")
                    metadata.update(json.loads("{" + tail.lstrip(",")))
                return
            if token in " ,\r\n\t":
                position += 1
                continue
            while True:
                try:
                    record, position = decoder.raw_decode(buffer, position)
                    break
                except json.JSONDecodeError:
                    part = stream.read(chunk_size)
                    if not part:
                        raise
                    buffer = buffer[position:] + part
                    position = 0
                    if len(buffer) > 32 << 20:
                        raise ValueError(f"One {field} record exceeds 32 MiB in {path.name}")
            yield record


@lru_cache(maxsize=32768)
def documentary_pattern(term):
    return re.compile(literal_pattern(term))


def documentary_receipt(doc, branch, channels, branch_index, origin):
    """Find a cue-bound original passage with observable use or new production."""
    from processing.trend_association import (
        ATTENTION_ONLY, CHANGE_TARGET, CLIP, COPY_RELATIONS, EXPRESSION, GENERIC_RESPONSE, MENTION,
        OWN_PRODUCTION, PRODUCTION_CREDIT, ROLE_SLOT, SOURCE_CREDIT, evidence_basis,
    )

    channel = doc["channel"]
    if channel not in channels or doc.get("source_relation") in COPY_RELATIONS:
        return None
    primary = branch[0]
    if origin != "supplement" and doc.get("candidate") != primary:
        return None
    row = doc
    if origin == "supplement":
        if channel != "video" and not (doc.get("title") or doc.get("source_group")):
            return None
        row = {**doc, "candidate": primary}
        if channel == "video":
            video_context(row)
        source = this_candidate_source(row)
        if doc.get("source_group"):
            source["source_group"] = doc["source_group"]
        row.update(source)
        row["use_evidence"] = evidence_basis(row)
        row["release_witness"] = False
    if row.get("source_relation") in COPY_RELATIONS or not row.get("source_group"):
        return None
    title = row.get("title") or ""
    notes = row.get("description") or ""
    body = title if channel == "video" else MENTION.sub("", row["text"])
    if CLIP.search(normalized(title)) or ATTENTION_ONLY.search(normalized(body)) or GENERIC_RESPONSE.fullmatch(normalized(body)):
        return None
    clean_notes = normalized(notes)
    production = (channel == "video" and SOURCE_CREDIT.search(clean_notes)
                  and (OWN_PRODUCTION.search(clean_notes) or PRODUCTION_CREDIT.search(clean_notes)))
    cited = [line for line in notes.splitlines() if SOURCE_CREDIT.search(normalized(line))] if production else []
    for original in [*body.splitlines(), *cited]:
        line = re.sub(REPLAY_URL, " ", normalized(original))
        match = documentary_pattern(primary).search(line)
        if not match:
            continue
        start, stop = max(0, match.start() - 100), match.end() + 100
        left, right = line[start:match.start()], line[match.end():stop]
        nearby = line[start:stop]
        if not all(documentary_pattern(term).search(nearby) for term in branch[1:]):
            continue
        if production:
            reason = "锚词见于标题或出处说明，并有独立创作署名"
        elif PERSONAL_USE.search(nearby):
            reason = "锚词语境中有第一人称实际参与或制作记录"
        elif CHANGE_TARGET.search(left + " " + right):
            reason = "锚词附近写明迁移或改写对象"
        elif row.get("use_evidence") and (EXPRESSION.search(left + " " + right) or ROLE_SLOT.search(left)):
            reason = "锚词附近有可辨认的具体角色或使用场景"
        else:
            continue
        return {"bvid": row["bvid"], "date": str(row["date"]), "channel": channel,
                "source_group": row["source_group"], "branch": branch_index, "candidate": primary,
                "quote": original, "documentary_basis": reason, "evidence_origin": origin,
                "score_backed": bool(row.get("release_witness", False))}
    return None


def distinct_documentary_pair(by_branch, related=()):
    for evidence in by_branch.values():
        records = list(evidence.values())
        if len(records) >= 2:
            return records[:2]
    pooled = {}
    for branch, evidence in by_branch.items():
        if branch in related:
            for key, item in evidence.items():
                if key not in pooled and all(doc["bvid"] != item["bvid"] for doc in pooled.values()):
                    pooled[key] = item
                    if len(pooled) == 2:
                        return list(pooled.values())
    return []


def register_documentary_route(by_branch, receipt):
    if receipt is None:
        return
    target = by_branch[receipt["branch"]]
    group = receipt["source_group"]
    if group in target:
        if receipt["score_backed"] and not target[group]["score_backed"]:
            target[group] = receipt
    elif len(target) < 2 and all(item["bvid"] != receipt["bvid"] for item in target.values()):
        target[group] = receipt


def triage(run):
    """In-place evidence admission for a completed frozen candidate ledger."""
    from processing.trend_association import use_training_revision

    target = run.work / "frozen_rules.json"
    review = run.work / "review_inputs.json"
    meta, review_meta = {}, {}
    entries, plans, related_branches = [], defaultdict(list), {}
    proofs = defaultdict(lambda: defaultdict(dict))
    score_sources = defaultdict(set)
    legal_alias_roles = {"variant", "specific_use"}

    def observe(index, receipt):
        register_documentary_route(proofs[index], receipt)
        if receipt is not None and receipt["score_backed"]:
            score_sources[index].add(receipt["source_group"])

    for index, rule in enumerate(json_array_records(target, "rules", meta)):
        scopes = rule.get("branch_channels") or [rule.get("channels") or CHANNELS for _ in rule["branches"]]
        branches = [(tuple(terms), frozenset(scope)) for terms, scope in zip(rule["branches"], scopes, strict=True)]
        entries.append((rule["key"], rule["name"], rule["status"], tuple(rule.get("cluster_ids", ())), branches))
        directly_related = {rule["name"], *(item["text"] for item in rule.get("aliases", ())
                           if item["role"] in legal_alias_roles and item.get("source_groups", 0) >= 2)}
        related_branches[index] = {branch for branch, (terms, _) in enumerate(branches)
                                   if terms[0] in directly_related}
        for branch, (terms, scope) in enumerate(branches):
            plans[term_key(terms[0])].append((index, branch, terms, scope))
            for doc in rule.get("discovery_examples", ()):
                observe(index, documentary_receipt(doc, terms, scope, branch, "frozen_discovery"))
    if meta["signature"] != run.signature or meta["training_revision"] != use_training_revision(run):
        raise ValueError("The frozen rules do not correspond to the current corpus and adoption model")
    triage_signature = hashlib.blake2s(json.dumps([
        TRIAGE_REVISION, meta["input_signature"], meta["training_revision"],
    ]).encode(), digest_size=16).hexdigest()
    previous = meta.get("documentary_triage")
    if previous:
        if previous["signature"] == triage_signature:
            print(f"Evidence triage already applied: {previous}", flush=True)
            return previous
        raise ValueError("Evidence triage already used a different revision; regenerate the frozen draft first")
    for case in json_array_records(review, "cases", review_meta, include_tail=False):
        for index, branch, terms, scope in plans.get(case["key"], ()):
            for doc in case["examples"]:
                observe(index, documentary_receipt(doc, terms, scope, branch, "reviewed_discovery"))
    if (review_meta.get("signature") != meta["signature"]
        or review_meta.get("training_revision") != meta["training_revision"]):
        raise ValueError("The review ledger and frozen rules use different inputs")
    del plans
    manual_or_control = {index for index, entry in enumerate(entries) if entry[2] != "candidate"}
    initial = {index for index in proofs if distinct_documentary_pair(proofs[index], related_branches[index])}
    supplement = {
        index for index, entry in enumerate(entries) if entry[3] and index not in initial
        and index not in manual_or_control and len({
            group for items in proofs[index].values() for group in items
        }) == 1
    }
    needed_topics = {cluster for index in supplement for cluster in entries[index][3]}
    semantic = run.work / "semantic_candidates.json"
    topic_examples = {}
    if needed_topics and semantic.is_file():
        for topic in json_array_records(semantic, "topics"):
            if topic["id"] in needed_topics:
                topic_examples[topic["id"]] = topic["examples"]
    del needed_topics

    def extra_docs(rule, clusters):
        for cluster in clusters:
            yield from topic_examples.get(cluster, ())
        for relation in rule.get("aliases", ()):
            if (relation.get("source_groups", 0) >= 2
                or (relation.get("community_association") or {}).get("observed", 0) >= 2):
                yield from relation["examples"]

    unresolved = meta.pop("unresolved_context", [])
    summary = {"signature": triage_signature, "revision": TRIAGE_REVISION, "rules_reviewed": len(entries),
               "initial_documentary_rules": len(initial), "supplement_candidates": len(supplement),
               "supplemented_rules": 0, "kept_rules": 0, "rules_with_two_score_backed_sources": 0,
               "documentary_abstentions": 0, "expected_classifier_budget_ceiling": 0,
               "sampled_rule_carriers": 0, "manual_or_control_rules": len(manual_or_control)}
    target_per_carrier = run.cfg["discovery"]["evidence"].get(
        "classification_match_target", 100 * run.cfg["propagation"]["min_adoption_families"]
    )
    partial = target.with_suffix(".triage.tmp")
    append = json.JSONEncoder(ensure_ascii=False, default=str, separators=(",", ":")).encode
    first = True
    with partial.open("w", encoding="utf-8") as output:
        output.write('{"rules":[')
        for index, rule in enumerate(json_array_records(target, "rules")):
            key, name, status, clusters, branches = entries[index]
            if index in supplement:
                seen = set()
                for row in extra_docs(rule, clusters):
                    identity = row["bvid"], row["channel"], str(row["date"]), row["text"]
                    if identity in seen:
                        continue
                    seen.add(identity)
                    for branch, (terms, scope) in enumerate(branches):
                        observe(index, documentary_receipt(row, terms, scope, branch, "supplement"))
                    if len(seen) >= 20 or distinct_documentary_pair(proofs[index], related_branches[index]):
                        break
            accepted = distinct_documentary_pair(proofs[index], related_branches[index])
            score_count = len(score_sources.get(index, ()))
            documentary_count = len({group for items in proofs[index].values() for group in items})
            if not accepted and index not in manual_or_control:
                summary["documentary_abstentions"] += 1
                unresolved.append({"key": key, "name": name, "status": "insufficient_evidence",
                                   "reason": "too_few_cue_bound_documentary_discovery_sources",
                                   "documentary_source_groups": documentary_count,
                                   "score_backed_source_groups": score_count})
                continue
            if index in supplement and accepted:
                summary["supplemented_rules"] += 1
            summary["kept_rules"] += 1
            summary["rules_with_two_score_backed_sources"] += score_count >= 2
            summary["expected_classifier_budget_ceiling"] += (
                target_per_carrier * len({channel for _, scope in branches for channel in scope})
            )
            summary["sampled_rule_carriers"] += len(rule.get("classification_fraction", {}))
            rule["candidate_keys"] = list(dict.fromkeys(rule["candidate_keys"]))
            rule["aliases"] = [item for item in rule.get("aliases", ())
                               if term_key(item["text"]) != key]
            if accepted:
                rule["documentary_witnesses"] = accepted
                rule["documentary_source_groups"] = documentary_count
                rule["score_backed_source_groups"] = score_count
            if not first:
                output.write(",")
            output.write(append(rule))
            first = False
        meta["unresolved_context"] = unresolved
        meta["documentary_triage"] = summary
        if "classification_sampling" in meta:
            meta["classification_sampling"]["before_documentary_triage"] = True
        output.write("]," + append(meta)[1:])
    partial.replace(target)
    print(f"Evidence triage: {summary}", flush=True)
    return summary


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
                allowed = rule.get("branch_channels")
                channels = allowed[branch_number] if allowed is not None else rule.get("channels")
                self.by_anchor[indices[0]].append((
                    rule["key"], indices, channels, rule.get("cross_field", False), branch_number,
                ))

    def check(self, text, channel, *, branch_info=False):
        text = re.sub(REPLAY_URL, " ", text)
        if channel == "comment":
            text = re.sub(REPLY_PREFIX, "", text)
        offsets = defaultdict(list)
        for index, start, end in exact_words(self.matchers, text):
            offsets[index].append((start, end))
        accepted, queried = defaultdict(list), {}
        for anchor in offsets.keys() & self.by_anchor.keys():
            for key, branch, channels, cross_field, branch_number in self.by_anchor[anchor]:
                if channels is not None and channel not in channels:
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
            allowed = rule.get("branch_channels")
            if allowed is not None and channel not in allowed[number]:
                continue
            broad = channel in rule.get("broad_anchors", {}).get(branch[0], ())
            cue = max(branch[1:], key=len) if broad and len(branch) > 1 else max(branch, key=len)
            query_records.append({
                "key": rule["key"], "branch": number, "anchor": branch[0], "cue": cue,
                "anchor_pattern": literal_pattern(branch[0]),
                "left_word": branch[0][0].isascii() and branch[0][0].isalnum(),
                "right_word": branch[0][-1].isascii() and branch[0][-1].isalnum(),
                "required": [literal_pattern(term) for term in branch[1:]],
                "multi": len(rule["branches"]) > 1,
                "classification_limit": round(rule.get("classification_fraction", {}).get(channel, 1) * (1 << 32)),
            })
    return pl.DataFrame(query_records, schema={
        "key": pl.String, "branch": pl.Int32, "anchor": pl.String, "cue": pl.String, "anchor_pattern": pl.String,
        "left_word": pl.Boolean, "right_word": pl.Boolean, "required": pl.List(pl.String),
        "multi": pl.Boolean, "classification_limit": pl.UInt64,
    })


def anchor_hits(frame, lookups):
    cues = sorted(set(lookups["cue"]))
    if not cues:
        return None
    data = (frame.with_columns(pl.col("value").str.extract_many(cues, overlapping=True)
                              .list.unique().alias("cue"))
            .filter(pl.col("cue").list.len() > 0).explode("cue").join(lookups, on="cue"))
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
    if rule["status"] not in {"adoption", "candidate"}:
        return {**prediction, "label": "watching", "active": False, "release_witness": False}
    if row["channel"] == "video":
        headline = normalized(row.get("title") or "")
        usage = normalized("\n".join((row.get("title") or "", row.get("description") or "")))
        matched_use = row["candidate"] in usage or (
            prediction.get("release_witness", False) and row["candidate"] in normalized(row["text"])
        )
        if not matched_use or any(
            normalized(term) in headline for term in rule.get("original_attention_title", ())
        ):
            return {**prediction, "label": "watching", "active": False, "release_witness": False}
    return prediction


def replay(run, month, matcher, model):
    from pyarrow.parquet import ParquetWriter

    from processing.trend_association import evidence_basis

    proof = defaultdict(dict)
    interactions, _ = run.interaction_month(month)
    hosts = host_context(run, interactions["bvid"].unique()) if not interactions.is_empty() else {}
    interaction_sources = {}
    batches = ((part, channel) for rows, channel in rows_for_run(run, month, interactions)
               for part in rows.iter_slices(run.runtime["batch_rows"]))
    depth = interaction_depth(interactions.filter(~pl.col("reference"))).drop("messages")
    lookups = {channel: replay_index(matcher, channel) for channel in CHANNELS}
    rules = {row["key"]: row for row in matcher.records}
    size = min(run.cfg["discovery"]["evidence"]["examples_per_query"],
               3 * run.cfg["propagation"]["min_holdout_families"])
    group_keys = ["key", "bvid", *DEPTH_STRATUM]
    folder = run.work / "matched"
    folder.mkdir(parents=True, exist_ok=True)
    family_path = folder / f"{month}.families.parquet"
    adopted_path = folder / f"{month}.adopted.parquet"
    temporary_family = family_path.with_suffix(".tmp")
    temporary_adopted = adopted_path.with_suffix(".tmp")
    temporary_attention = folder / f"{month}.attention.tmp"
    temporary_branches = folder / f"{month}.branches.tmp"
    attention_schema = {key: COUNT_SCHEMA[key] if key in COUNT_SCHEMA else pl.String for key in group_keys}
    branch_schema = {**attention_schema, "branch": pl.Int32}
    family_schema = {"key": pl.String, "bvid": pl.String, "date": pl.Date, "region": pl.String, "channel": pl.String,
                     "source_group": pl.String, "source_relation": pl.String, "holdout": pl.Boolean, "depth": pl.UInt8,
                     "branch": pl.Int64}
    adoption_schema = {**{key: COUNT_SCHEMA[key] for key in ["key", *DEPTH_STRATUM]}, "bvid": pl.String,
                       "source_group": pl.String, "branch": pl.Int64}
    total_adopted = 0
    with (ParquetWriter(temporary_family, pl.DataFrame(schema=family_schema).to_arrow().schema,
                        compression="zstd") as families,
          ParquetWriter(temporary_adopted, pl.DataFrame(schema=adoption_schema).to_arrow().schema,
                        compression="zstd") as adoptions,
          ParquetWriter(temporary_attention, pl.DataFrame(schema=attention_schema).to_arrow().schema,
                        compression="zstd") as attention,
          ParquetWriter(temporary_branches, pl.DataFrame(schema=branch_schema).to_arrow().schema,
                        compression="zstd") as branch_attention):
        for raw, channel in batches:
            lookup = lookups[channel]
            if raw.is_empty() or lookup.is_empty():
                continue
            raw = raw.filter(~pl.col("reference"))
            if channel != "video":
                raw = raw.unique(subset=["bvid", "date", "text"])
            match_text = pl.col("text")
            if channel == "comment":
                match_text = match_text.str.replace(REPLY_PREFIX, "")
            found = anchor_hits(raw.with_row_index("_document")
                                .with_columns(normalize(match_text).str.replace_all(REPLAY_URL, " ").alias("value")), lookup)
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
            attention.write_table(found.select(group_keys).unique().to_arrow())
            shared = found.filter(pl.col("multi")).select(*group_keys, "branch")
            if not shared.is_empty():
                branch_attention.write_table(shared.unique().to_arrow())
            # Cohort assignment and this inclusion draw use different seeds.
            # Every branch of a phenomenon uses the same draw within a channel.
            found = found.filter(
                pl.col("bvid").hash(seed=run.cfg["split"]["seed"] + 97) % (1 << 32) < pl.col("classification_limit")
            ).unique(subset=["key", "_document", "branch"]).drop("value")
            if found.is_empty():
                continue
            contexts = hosts if channel != "video" else {}
            docs = found.select("key", "bvid", "date", "region", "channel", "text", "depth",
                                "reference", "holdout", "branch", *(
                                    ["title", "description", "tags", "topic"] if channel == "video" else []
                                )).to_dicts()
            source_cache = interaction_sources if channel != "video" else {}
            pending, positions = [], []
            predictions = [None] * len(docs)
            for i, row in enumerate(docs):
                row.update(contexts.get(row["bvid"], {}))
                rule = rules[row["key"]]
                row["candidate"] = rule["branches"][row["branch"]][0]
                bv = row["bvid"]
                if bv not in source_cache:
                    source_cache[bv] = source_info(row)
                source = source_cache[bv]
                row.update(this_candidate_source(row, source) if channel != "video" else source)
                direct_attention = rule["status"] not in {"adoption", "candidate"}
                basis = evidence_basis(row) if not direct_attention else ""
                if basis and channel == "video":
                    title = normalized(row.get("title") or "")
                    direct_attention = any(normalized(term) in title for term in rule.get("original_attention_title", ()))
                if direct_attention or not basis:
                    predictions[i] = {"label": "watching" if direct_attention else "insufficient",
                                      "active": False, "score": 0.0, "release_witness": False, "use_evidence": ""}
                else:
                    pending.append(row)
                    positions.append(i)
            for i, prediction in zip(positions, model.predict(pending), strict=True):
                predictions[i] = prediction
            family_rows, adopted_parts = [], []
            for row, prediction in zip(docs, predictions, strict=True):
                row["classifier_label"] = prediction["label"]
                row.update(replay_verdict(row, rules[row["key"]], prediction))
                review = next((item for item in rules[row["key"]]["witnesses"]
                               if row["bvid"] == item["bvid"] and item["quote"] in row["text"]), None) if rules[row["key"]]["status"] == "adoption" else None
                if review and not row["holdout"] and not row["reference"] and row["source_relation"] != "mechanical":
                    row.update(label="adoption", active=True)
                cohort = "reference" if row["reference"] else ("holdout" if row["holdout"] else "discovery")
                row["cohort"] = cohort
                if not row["reference"]:
                    family_rows.append({key: row[key] for key in
                                        ("key", "bvid", *DEPTH_STRATUM, "source_group", "source_relation", "branch")})
                if row["active"] and not row["reference"] and rules[row["key"]]["status"] in {"adoption", "candidate"}:
                    adopted_parts.append({key: row[key] for key in [*group_keys, "source_group", "branch"]})
                week = (row["date"].day - 1) // 7
                bucket = proof[row["key"], cohort, channel, row["branch"], bool(row["active"]), week]
                rank = (not row.get("release_witness", False), hashlib.blake2s(f'{row["bvid"]} {row["date"]} {row["text"]}'.encode(), digest_size=8).digest())
                identity = row["source_group"]
                previous = bucket.get(identity)
                if previous is None or rank < previous[0]:
                    bucket[identity] = rank, row
                keep = size if row["active"] else min(size, 2)
                if len(bucket) > keep:
                    del bucket[max(bucket, key=lambda group: bucket[group][0])]
            if family_rows:
                families.write_table(pl.DataFrame(family_rows, schema=family_schema).unique().to_arrow())
            if adopted_parts:
                adopted = pl.DataFrame(adopted_parts, schema=adoption_schema).unique()
                total_adopted += adopted.height
                adoptions.write_table(adopted.to_arrow())
    temporary_family.replace(family_path)
    temporary_adopted.replace(adopted_path)
    counts = (pl.scan_parquet(temporary_attention).select(group_keys).unique().group_by("key", *DEPTH_STRATUM)
              .agg(pl.len().cast(pl.UInt64).alias("c")).sort("key", "date").collect(engine="streaming"))
    write_parquet(folder / f"{month}.parquet", counts)
    temporary_attention.unlink()
    temporary_branches.replace(folder / f"{month}.branches.parquet")
    target = folder / f"{month}.json.gz"
    partial = target.with_suffix(".tmp")
    with gzip.open(partial, "wt", encoding="utf-8", compresslevel=1) as stream:
        for rows in proof.values():
            for _, item in rows.values():
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")
    partial.replace(target)
    print(f"Replay {month}: {int(counts['c'].sum()):,} observed BV-days; "
          f"{total_adopted:,} adoption records", flush=True)


def matched_examples(run, month):
    with gzip.open(run.work / "matched" / f"{month}.json.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def complete_discovery_branches(record, *, minimum=2, radius=32):
    """Propose literal completions using only the retained discovery quotations."""
    from itertools import combinations
    from os.path import commonprefix

    rule = record["rule"]
    docs = [*rule.get("discovery_examples", ()),
            *record.get("heldout_description", {}).get("discovery_witnesses", ())]
    known_groups = {doc["bvid"]: doc["source_group"] for doc in docs if doc.get("source_group")}
    punctuation = " \t\r\n，,。！？!?；;：:、…-—《》「」『』【】[]()（）“”\""
    proposals = []
    for approved in record["branches"]:
        index, terms = approved["branch_index"], approved["terms"]
        cue = terms[0]
        contexts = {}
        for doc in docs:
            if doc.get("source_relation") in {"mechanical", "original"}:
                continue
            body = doc.get("title") if doc.get("channel") == "video" else doc.get("text")
            value = re.sub(REPLAY_URL, " ", normalized(body or doc.get("quote") or ""))
            source = known_groups.get(doc["bvid"], doc["bvid"])
            for line in value.splitlines():
                for match in re.finditer(re.escape(cue), line):
                    contexts[(source, doc["bvid"], line, match.start(), match.end())] = None
        phrases = set()
        for left, right in combinations(contexts, 2):
            if left[0] == right[0]:
                continue
            prefix = commonprefix([item[2][max(0, item[3]-radius):item[3]][::-1] for item in (left, right)])[::-1]
            suffix = commonprefix([item[2][item[4]:item[4]+radius] for item in (left, right)])
            phrase = (prefix + cue + suffix).strip(punctuation)
            if cue in phrase and phrase != cue and phrase.count("[") == phrase.count("]"):
                phrases.add(phrase)
        for phrase in phrases:
            witnessed = {}
            left_chars, right_chars = set(), set()
            closed = set()
            for group, bvid, line, start, end in contexts:
                offset = line.rfind(phrase, max(0, start-radius), min(len(line), end+radius))
                if offset < 0 or offset > start or end > offset + len(phrase):
                    continue
                before, after = line[offset-1:offset] if offset else "", line[offset+len(phrase):offset+len(phrase)+1]
                left_chars.add(before)
                right_chars.add(after)
                if (not before or not before.isalnum()) and (not after or not after.isalnum()):
                    closed.add(group)
                witnessed.setdefault(group, bvid)
            if len(witnessed) >= minimum and (len(closed) >= minimum or len(left_chars) > 1 and len(right_chars) > 1):
                proposals.append({"key": rule["key"], "branch_index": index, "terms": [phrase, *terms[1:]],
                                  "discovery_families": len(witnessed), "bounded_families": len(closed),
                                  "discovery_bvids": list(witnessed.values())})
    return sorted(proposals, key=lambda item: (
        item["branch_index"], -item["bounded_families"], -item["discovery_families"],
        -len(item["terms"][0]), item["terms"][0],
    ))


def iter_narrow_recheck(run, replacements, *, months=None):
    """Yield exact original matches for narrower branches on their existing sampled BV frame.

    replacements maps (rule key, old branch index) to the stricter branch terms.
    The caller can classify the yielded original documents and refit sampled
    propagation. No matched partitions or rolling estimates are rewritten here.
    """
    checks = {(key, branch): f"{key}/{branch}" for key, branch in replacements}
    matcher = Rules([{"key": checks[pair], "branches": [terms]} for pair, terms in replacements.items()],
                    run.cfg["discovery"]["evidence"]["context_chars"])
    wanted = pl.DataFrame(list(replacements), schema={"key": pl.String, "branch": pl.Int64}, orient="row")
    row_keys = ["bvid", "date", "channel"]
    for month in run.months if months is None else months:
        sampled = (
            pl.scan_parquet(run.work / "matched" / f"{month}.families.parquet")
            .filter(pl.col("key").is_in(wanted["key"].unique().implode()))
            .join(wanted.lazy(), on=["key", "branch"], how="semi").unique().collect(engine="streaming")
        )
        if sampled.is_empty():
            continue
        matched = []
        for channel in CHANNELS:
            candidates = sampled.filter(pl.col("channel") == channel)
            if candidates.is_empty():
                continue
            eligible = pl.col("bvid").is_in(candidates["bvid"].unique().implode())
            if channel == "video":
                original = run.videos(month, context=True).filter(eligible).select(
                    *row_keys, "text", "title", "description", "tags", "topic"
                )
                hosts = {}
            else:
                original = usable(run.interactions(month).filter(
                    eligible & (pl.col("date") >= pl.col("published")) & pl.col("channel").eq(channel)
                )).select(*row_keys, "text")
                hosts = host_context(run, candidates["bvid"].unique())
            joined = original.join(candidates.lazy(), on=row_keys, how="inner").collect(engine="streaming")
            for row in joined.iter_rows(named=True):
                pair = row["key"], row["branch"]
                found, _ = matcher.check(normalized(row["text"]), channel)
                if checks[pair] not in found:
                    continue
                row.update(hosts.get(row["bvid"], {}))
                row["candidate"] = replacements[pair][0]
                row["reference"] = False
                row["cohort"] = "holdout" if row["holdout"] else "discovery"
                matched.append(row)
        yield month, matched


def replay_revision(frozen, classifier):
    return hashlib.sha256(json.dumps([REPLAY_REVISION, frozen, classifier], sort_keys=True).encode()).hexdigest()


def start_replay_worker(model, records, community, work):
    from processing.trend_semantic import load_community

    global REPLAY_WORKER
    run = Run("full")
    if community:
        model.features.community = load_community(run)
    run.work = work
    REPLAY_WORKER = run, Rules(records, run.cfg["discovery"]["evidence"]["context_chars"]), model


def replay_worker(month):
    run, matcher, model = REPLAY_WORKER
    replay(run, month, matcher, model)
    return month


def replay_months(run, months, matcher, model):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from copy import copy
    import multiprocessing
    import os
    from processing.trend_evidence import replay_worker, start_replay_worker

    if run.preset == "full" and len(months) > 1:
        # Each worker writes just its own monthly replay files.
        # The resident working set remains bounded by document batches.
        worker = copy(model)
        worker.features = copy(model.features)
        worker.features.dense = None
        worker.features.dense_cache = {}
        community = worker.features.community is not None
        worker.features.community = None
        os.environ["POLARS_MAX_THREADS"] = "3"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=start_replay_worker,
                                 initargs=(worker, matcher.records, community, run.work)) as pool:
            for future in as_completed([pool.submit(replay_worker, month) for month in months]):
                yield future.result()
        return
    for month in months:
        replay(run, month, matcher, model)
        yield month


def validate(run):
    frozen = freeze(run)
    print(f"Frozen {len(frozen['rules']):,} contextual rules", flush=True)
    model = context_model(run)
    stamp = replay_revision(frozen, model.audit)
    fields = {"key", "branches", "status", "witnesses", "channels", "branch_channels", "broad_anchors",
              "classification_fraction", "cross_field", "original_attention_title"}
    records = [{key: value for key, value in rule.items() if key in fields} for rule in frozen["rules"]]
    del frozen
    read_semantic.cache_clear()
    matcher = Rules(records, run.cfg["discovery"]["evidence"]["context_chars"])
    marker = run.work / "matched" / "signature.json"
    done = read_json(marker) if marker.exists() else {}
    done = done.get("months", []) if done.get("signature") == stamp else []
    pending = [month for month in run.months if month not in done]
    for month in replay_months(run, pending, matcher, model):
        done.append(month)
        write_json(marker, {"signature": stamp, "months": done, "classifier": model.audit})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("retrieve", "review-inputs", "draft", "triage", "validate"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    {"retrieve": retrieve, "review-inputs": review_inputs, "draft": freeze, "triage": triage, "validate": validate}[args.stage](
        Run(args.preset)
    )
