"""Discover candidates, retain their observed context, and replay grounded rules."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import mmap
import re
from datetime import date, timedelta
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from functools import lru_cache
from itertools import chain, combinations, groupby, islice
from pathlib import Path
from sys import intern
from tempfile import TemporaryDirectory

import polars as pl

from processing.trend_corpus import (
    DELIMITERS, DEPTH_STRATUM, REPLY_PREFIX, Run, group_sources, host_context, interaction_depth, normalize,
    read_json, reservoir_key, sample_week, source_info, usable, write_json, write_parquet,
)
from processing.trend_lexical import admissible, exact_words, make_automaton, make_candidates
from processing.trend_semantic import configure_text_cache, normalized, semantic_context_groups

COUNT_SCHEMA = {"key": pl.String, "date": pl.Date, "region": pl.String, "channel": pl.String,
                "holdout": pl.Boolean, "depth": pl.UInt8, "c": pl.UInt64, "independent_c": pl.UInt64}
RETRIEVAL_SCHEMA = {"term": pl.String, "channel": pl.String, "attention": pl.UInt64,
                    "examples": pl.List(pl.Struct({"bvid": pl.String, "date": pl.Date, "region": pl.String,
                                                  "text": pl.String, "sample": pl.UInt64, "title": pl.String,
                                                  "description": pl.String, "tags": pl.List(pl.String),
                                                  "topic": pl.String}))}
CHANNELS = ("video", "comment", "danmaku")
CANDIDATE_REVISION = "joint-use-nominations-v1"
CONTEXT_REVIEW_REVISION = "joint-use-review-v1"
RULE_SCREEN_REVISION = "recurrent-lexical-background-v1"
FROZEN_RULES_REVISION = "joint-use-phenomena-v4"
REPLAY_REVISION = "joint-use-replay-v1"
CONTEXT_JOIN = "\u241f"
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


def representative_cue(terms):
    return min(terms, key=lambda cue: (-len(cue), cue))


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


def proposals(run, semantic=None, *, with_context=True):
    from processing.trend_lexical import context_nominations

    if semantic is None:
        semantic = semantic_candidates(run)
    contextual = context_nominations(run, semantic) if with_context else ()
    lexical = make_candidates(run)
    by_term = {
        row["term"]: {"key": term_key(row["term"]), "term": row["term"], "sources": row["sources"],
                      "score": row["score"]}
        for row in lexical["candidates"]
    }
    del lexical

    def add(term, source):
        row = by_term.setdefault(term, {"key": term_key(term), "term": term, "sources": [], "score": 0})
        row["sources"].append(source)

    for cluster in semantic_context_groups(semantic):
        local = defaultdict(dict)
        terms = [term for raw in cluster["terms"] if admissible(term := normalized(raw))]
        for doc in cluster["members"]:
            body = normalized(doc["text"])
            observed = [term for term in terms if documentary_pattern(term).search(body)]
            scene = str(doc["date"])[:7], doc["channel"]
            for term in observed:
                local[term, *scene][doc["bvid"]] = doc
        for (term, month, channel), docs in local.items():
            add(term, {"source": "semantic_member", "cluster": cluster["id"], "month": month,
                       "channel": channel, "observed": len(docs), "examples": list(docs.values())})
        for term in terms:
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
    for nomination in contextual:
        branch = tuple(sorted(nomination["terms"]))
        term = CONTEXT_JOIN.join(branch)
        candidate = by_term.setdefault(term, {
            "key": term_key(term), "term": term, "terms": branch, "sources": [], "score": 0,
        })
        candidate["score"] = max(candidate["score"], nomination["score"])
        candidate["sources"].append({
            "source": "joint_context", "month": nomination["month"], "channel": nomination["channel"],
        })
    return by_term


def retrieval_revision(run, *, with_semantic=True):
    from processing.trend_lexical import CONTEXT_NOMINATION_REVISION

    path = run.work / "semantic_candidates.json"
    revision = path.stat().st_mtime_ns if with_semantic and semantic_candidates(run) else None
    sources = [run.signature, CANDIDATE_REVISION, revision]
    if with_semantic:
        sources.append(CONTEXT_NOMINATION_REVISION)
    return hashlib.blake2s(json.dumps(sources).encode(), digest_size=10).hexdigest()


def retrieve(run, *, lexical_prepass=False):
    """Recover raw witnesses by month, after sparse nomination and support screening."""
    from processing.trend_lexical import context_nominations
    target = run.work / "retrieval"
    marker = target / "signature.json"
    baseline = retrieval_revision(run, with_semantic=False)
    full = retrieval_revision(run)
    revision = baseline if lexical_prepass else full
    stamp = read_json(marker) if marker.is_file() else {}
    if lexical_prepass and stamp.get("signature") == full and set(stamp["months"]) == set(run.months):
        return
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
    semantic = {} if lexical_prepass else semantic_candidates(run)
    candidates = proposals(run, semantic, with_context=False)
    exact, targeted, semantic_queries = defaultdict(set), defaultdict(set), defaultdict(set)
    hot_search, routed = defaultdict(set), defaultdict(list)
    minimum = run.cfg["propagation"]["min_adoption_families"]
    for term, row in candidates.items():
        for source in row["sources"]:
            cell = source["month"], source["channel"]
            if source["source"] == "semantic_member":
                routed[source["month"]].append((term, source))
            elif source["source"] == "full_clauses":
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
    schema = RETRIEVAL_SCHEMA
    joint = () if lexical_prepass else context_nominations(run, semantic)
    joint_months = groupby(joint, key=lambda item: item["month"])
    routed_month, routed_group = next(joint_months, (None, ()))
    for month in run.months:
        if month in done:
            continue
        while routed_month is not None and routed_month < month:
            routed_month, routed_group = next(joint_months, (None, ()))
        joint_sources = ((CONTEXT_JOIN.join(sorted(record["terms"])), record)
                         for record in routed_group) if routed_month == month else ()
        path = target / f"{month}.parquet"
        enrich = month in lexical_only
        parts = [pl.read_parquet(path)] if enrich else []
        member_rows = []
        for term, nomination in chain(routed[month], joint_sources):
            examples = []
            for doc in nomination["examples"]:
                priority = int.from_bytes(hashlib.blake2s(doc["bvid"].encode(), digest_size=8).digest(),
                                          "little") >> 1
                cues = nomination.get("terms")
                if cues and not any(branch_in_passage(cues, passage) for passage in local_use_passages(doc)):
                    priority |= 1 << 63
                examples.append({
                    "bvid": doc["bvid"], "date": date.fromisoformat(str(doc["date"])[:10]),
                    "region": doc["region"], "text": doc["text"], "sample": priority,
                    **{field: doc.get(field) for field in ("title", "description", "tags", "topic")},
                })
            if examples:
                member_rows.append((term, nomination["channel"], nomination["observed"], examples))
        if member_rows:
            parts.append(pl.DataFrame(member_rows, schema=schema, orient="row"))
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


def original_cohort(run, cohort, identity="bvid"):
    if cohort == "discovery":
        return ~run.split(identity)
    if cohort == "holdout":
        return run.split(identity) & ~run.reference(identity)
    raise ValueError(f"Unknown original witness cohort: {cohort}")


def holdout_original_batches(run, month):
    """Project the replay cache once, sharing repeated copies of the same original event."""
    fields = {field.name: field.dtype for field in RETRIEVAL_SCHEMA["examples"].inner.fields}
    schema = {"channel": pl.String, **fields}
    seen, batch = set(), []
    for example in matched_examples(run, month, cohort="holdout"):
        stamp = str(example["date"])[:10]
        identity = hashlib.blake2s(
            f'{example["bvid"]}\0{stamp}\0{example["channel"]}\0{example["text"]}'.encode(), digest_size=16,
        ).digest()
        if identity in seen:
            continue
        seen.add(identity)
        row = {name: example.get(name) for name in schema}
        row.update(date=date.fromisoformat(stamp), sample=0)
        batch.append(row)
        if len(batch) == 10_000:
            yield pl.DataFrame(batch, schema=schema)
            batch.clear()
    if batch:
        yield pl.DataFrame(batch, schema=schema)


def borrowed_clause_witnesses(run, retrieval, candidates, *, limit=None, cohort="discovery", month=None,
                              exact_clauses=False):
    """Rematch one cohort's cached originals and return upsert rows for requested monthly cells.

    A missing retrieval source uses that month's discovery retrieval or holdout replay cache.
    Discovery attention keeps an existing discovery count, then the supplied monthly clause count.
    Holdout attention and unmeasured discovery use the number of retained BVs as a lower bound.
    """
    if limit is None:
        limit = min(run.cfg["discovery"]["evidence"]["examples_per_query"],
                    run.cfg["propagation"]["min_adoption_families"] + 2)
    keys = ["term", "channel"]
    membership = original_cohort(run, cohort)
    if retrieval is None and month is None:
        raise ValueError("The month is required when reading a cached original source")
    if retrieval is None and cohort == "discovery":
        retrieval = pl.scan_parquet(run.work / "retrieval" / f"{month}.parquet")
    source = retrieval.lazy() if isinstance(retrieval, pl.DataFrame) else retrieval
    schema = source.select(*keys, "attention", "examples").collect_schema() if source is not None else RETRIEVAL_SCHEMA
    fields = [field.name for field in schema["examples"].inner.fields]
    measured = (pl.col("n").cast(pl.UInt64) if cohort == "discovery" and "n" in candidates.columns
                else pl.lit(None, dtype=pl.UInt64))
    targets = candidates.select(*keys, measured.alias("_measured")).group_by(keys).agg(pl.col("_measured").max())
    if targets.is_empty():
        return pl.DataFrame(schema=schema)
    requested = targets.select(keys)

    def retain(items):
        selected = (pl.concat(items).sort(["_exact", "_rank", "_rich", "_form"],
                                         descending=[True, False, True, False])
                    .unique([*keys, "bvid"], keep="first", maintain_order=True))
        distinct = pl.col("_form").is_first_distinct().over(keys)
        repeat_offset = (~distinct).cast(pl.UInt64) * pl.lit(1 << 63, dtype=pl.UInt64)
        contained_offset = (~pl.col("_exact")).cast(pl.UInt64) * pl.lit(1 << 62, dtype=pl.UInt64)
        return (selected.with_columns((pl.col("_rank") + repeat_offset + contained_offset).alias("sample"))
                .sort("sample").group_by(keys, maintain_order=True).head(limit))

    title = pl.coalesce(pl.col("title").replace("", None), pl.col("text").str.split("\n").list.first())
    if cohort == "holdout":
        title = pl.concat_str(title, pl.col("description"), separator="\n", ignore_nulls=True)
    body = normalize(pl.when(pl.col("channel") == "video").then(title).otherwise(pl.col("text")))
    clauses = pl.col("_body").str.replace_all(DELIMITERS, "\n").str.split("\n").list.eval(
        pl.element().str.strip_chars(),
    )
    cues = sorted(set(requested["term"]))
    extract = (clauses if exact_clauses else pl.col("_body").str.extract_many(cues, overlapping=True))
    extract = extract.list.unique().alias("term")
    ascii_edges = [] if exact_clauses else [cue for cue in cues if cue[0].isascii() and cue[0].isalnum()
                                            or cue[-1].isascii() and cue[-1].isalnum()]
    boundaries = pl.DataFrame({"term": ascii_edges, "_pattern": [literal_pattern(cue) for cue in ascii_edges]},
                              schema={"term": pl.String, "_pattern": pl.String})
    pieces = []
    if source is None:
        batches = holdout_original_batches(run, month)
    else:
        nested = source.select("channel", "examples").collect_batches(chunk_size=10_000, engine="streaming")
        batches = (batch.explode("examples").unnest("examples") for batch in nested)
    for batch in batches:
        hits = (batch.filter(membership).with_columns(body.alias("_body")).with_columns(extract).explode("term")
                .join(requested, on=keys, how="semi"))
        if ascii_edges:
            hits = (hits.join(boundaries, on="term", how="left")
                    .filter(pl.col("_pattern").is_null() | pl.col("_body").str.contains(pl.col("_pattern"))))
        if hits.is_empty():
            continue
        pieces.append(hits.select(*keys, *fields,
            (pl.struct("bvid", "term").hash(seed=891) // 4).alias("_rank"),
            (pl.col("title").is_not_null().cast(pl.UInt8)
             + pl.col("description").is_not_null().cast(pl.UInt8)).alias("_rich"),
            (pl.lit(True) if exact_clauses else clauses.list.contains(pl.col("term"))).alias("_exact"),
            pl.struct(pl.col("_body").alias("body"), normalize(pl.col("title")).alias("title"),
                      normalize(pl.col("description")).alias("description")).hash(seed=297).alias("_form"),
        ))
        if len(pieces) >= 8:
            pieces[:] = [retain(pieces)]
    if not pieces:
        return pl.DataFrame(schema=schema)

    result = retain(pieces).group_by(keys, maintain_order=True).agg(
        pl.struct(fields).alias("examples"), pl.len().cast(pl.UInt64).alias("_retained"),
    ).join(targets, on=keys, how="left")
    counts = ["_measured", "_retained"]
    if cohort == "discovery":
        membership = original_cohort(run, cohort, pl.element().struct.field("bvid"))
        previous = (source.join(requested.lazy(), on=keys, how="semi")
                    .filter(pl.col("examples").list.eval(membership).list.all())
                    .group_by(keys).agg(pl.col("attention").max().alias("_previous")).collect(engine="streaming"))
        result = result.join(previous, on=keys, how="left")
        counts.insert(0, "_previous")
    return result.select(*keys, pl.coalesce(counts).alias("attention"), "examples")


def original_fields(row):
    text = row.get("text") or ""
    if row["channel"] != "video":
        return (("text", re.sub(REPLY_PREFIX, "", text)),)
    return (("title", row.get("title") or text.split("\n", 1)[0]), ("description", row.get("description") or ""))


def candidate_original(row, terms, span, limit):
    """Find a bounded verbatim title, description line, or interaction passage."""
    step = max(1, limit - 2 * span - max(map(len, terms)))
    for field, value in original_fields(row):
        for line in value.splitlines():
            if not branch_in_passage(terms, line, span):
                continue
            if len(line) <= limit:
                return field, line
            for start in range(0, len(line), step):
                quote = line[start:start + limit]
                if branch_in_passage(terms, quote, span):
                    return field, quote
    return None


def original_passage_record(row, field, quote, limit, source):
    title = (row.get("title") or "")[:limit]
    description = (row.get("description") or "")[:limit]
    stamp, channel = str(row["date"]), row["channel"]
    identity = [row["bvid"], stamp, channel, field, quote]
    proof_key = hashlib.blake2s(json.dumps(identity, ensure_ascii=False).encode(), digest_size=16).hexdigest()
    return {"proof_key": proof_key, "bvid": row["bvid"], "date": stamp, "channel": channel,
            "source_group": source["source_group"], "source_relation": source["source_relation"], "field": field,
            "text": quote, "title": title if title != quote else "", "description": description if description != quote else ""}


def candidate_passage_pairs(run, month, retrieval, candidates, *, model=None, cohort="discovery", exact_clauses=False):
    """Yield candidate packs with unique passages and ordered independent pair indices."""
    keys = ["term", "channel"]
    requested = candidates.select(keys).unique()
    if requested.is_empty():
        return
    if retrieval is None and cohort == "discovery":
        retrieval = pl.scan_parquet(run.work / "retrieval" / f"{month}.parquet")
    source = retrieval.lazy() if isinstance(retrieval, pl.DataFrame) else retrieval
    membership = original_cohort(run, cohort, pl.element().struct.field("bvid"))
    direct = pl.DataFrame(schema=RETRIEVAL_SCHEMA)
    if source is not None and not exact_clauses:
        original_count = (pl.when(pl.col("examples").list.eval(membership).list.all()).then(pl.col("attention"))
                          if cohort == "discovery" else pl.lit(None, dtype=pl.UInt64))
        direct = (source.join(requested.lazy(), on=keys, how="semi").with_columns(original_count.alias("attention"))
                  .with_columns(pl.col("examples").list.eval(pl.element().filter(membership)))
                  .collect(engine="streaming"))
    borrowed = borrowed_clause_witnesses(run, retrieval, candidates.filter(
        ~pl.col("term").str.contains(CONTEXT_JOIN, literal=True),
    ), cohort=cohort, month=month, exact_clauses=exact_clauses)
    examples = defaultdict(list)
    attention = {}
    for frame in (direct, borrowed):
        for row in frame.iter_rows(named=True):
            cell = row["term"], row["channel"]
            examples[cell].extend(row["examples"])
            if row["attention"] is not None:
                attention.setdefault(cell, row["attention"])

    hosts = host_context(run, {row["bvid"] for (_, channel), docs in examples.items()
                               if channel != "video" for row in docs})

    def context_quality(row):
        title, description, text = (row.get(field) or "" for field in ("title", "description", "text"))
        return bool(title), len(description), title, description, text

    family_rows = {}
    for (_, channel), docs in examples.items():
        for row in docs:
            row["channel"] = channel
            row.update(hosts.get(row["bvid"], {}))
            previous = family_rows.get(row["bvid"])
            if previous is None or context_quality(row) > context_quality(previous):
                family_rows[row["bvid"]] = row
    families = group_sources(family_rows.values())
    span = run.cfg["discovery"]["evidence"]["context_chars"]
    limit = run.runtime["working_text_chars"]

    cells = iter(sorted(examples))
    while batch := list(islice(cells, 256)):
        grouped = {}
        for term, channel in batch:
            terms = term.split(CONTEXT_JOIN)
            docs = {}
            for row in examples[term, channel]:
                if (matched := candidate_original(row, terms, span, limit)) is None:
                    continue
                field, quote = matched
                row["candidate"] = representative_cue(terms)
                row.update(this_candidate_source(row, families[row["bvid"]]))
                # The same cached original can occur under several routes.
                identity = row["bvid"], str(row["date"]), field, quote
                previous = docs.get(identity)
                if previous is None or context_quality(row) > context_quality(previous[0]):
                    docs[identity] = row, field, quote
            if len({row["source_group"] for row, _, _ in docs.values()}) >= 2:
                grouped[term, channel] = list(docs.values())
        originals = [row for docs in grouped.values() for row, _, _ in docs]
        if not originals:
            continue
        if model is None:
            model = context_model(run)
        for offset in range(0, len(originals), 2_048):
            part = originals[offset:offset + 2_048]
            _, scores = model.probabilities(model.features(part))
            for row, score in zip(part, scores, strict=True):
                row["_rank"] = float(score)

        for (term, channel), docs in grouped.items():
            ranked = sorted(docs, key=lambda item: (-item[0]["_rank"], item[0]["bvid"], str(item[0]["date"]),
                                                     item[1], item[2]))
            passages, contexts, taken = [], [], set()
            for row, field, quote in ranked:
                family = row["source_group"]
                if family in taken:
                    continue
                taken.add(family)
                title = (row.get("title") or "")[:limit]
                description = (row.get("description") or "")[:limit]
                contexts.append(tuple(map(normalized, (title, description, quote))))
                passages.append(original_passage_record(row, field, quote, limit, row))
            pairs = sorted(combinations(range(len(passages)), 2), key=lambda pair: (
                contexts[pair[0]] == contexts[pair[1]], pair[1], pair[0],
            ))
            measure = attention.get((term, channel), len({row["bvid"] for row, _, _ in docs}))
            pack = {"key": term_key(term), "term": term, "terms": term.split(CONTEXT_JOIN), "month": month,
                    "channel": channel, "attention": measure, "passages": passages, "pairs": pairs}
            if cohort == "holdout":
                pack["cohort"] = cohort
            yield pack


def context_rank_calendar(directory):
    paths = {path.stem: path for path in sorted(Path(directory).glob("????-??.parquet"))}
    months = list(paths)
    stamps = [date.fromisoformat(f"{month}-01") for month in months]
    adjacent = {month: [months[j] for j in (i - 1, i + 1)
                        if 0 <= j < len(months) and abs((stamps[j] - stamps[i]).days) <= 31]
                for i, month in enumerate(months)}
    return paths, adjacent


def contextual_proposal_batches(rank_directory, *, months=None):
    """Rank each distinct original pair once and retain its repeated nomination count."""
    paths, adjacent = context_rank_calendar(rank_directory)
    wanted = None if months is None else set(months)

    @lru_cache(maxsize=3)
    def groups(month):
        return pl.read_parquet(paths[month], columns=["group"]).get_column("group").unique().implode()

    for month, path in paths.items():
        if wanted is not None and month not in wanted:
            continue
        reuse = [pl.col("group").is_in(groups(neighbor)).cast(pl.UInt8) for neighbor in adjacent[month]]
        repeated = pl.sum_horizontal(reuse) if reuse else pl.lit(0, dtype=pl.UInt8)
        ranked = pl.read_parquet(path)
        nominations = ranked.group_by("pair_key").agg(
            pl.struct("id", "group", "terms", "channel").alias("source_nominations"),
            pl.len().alias("nomination_count"),
        )
        yield (ranked
               .with_columns(pl.lit(month).alias("month"), repeated.alias("adjacent_months"))
               .sort(["priority_logit", "adjacent_months", "contrast", "source_pairs", "id"],
                     descending=[True, True, True, True, False], nulls_last=True)
               .unique("pair_key", keep="first", maintain_order=True)
               .join(nominations, on="pair_key", how="left", maintain_order="left")
               .with_columns(pl.int_range(pl.len()).over("channel").alias("channel_rank")))


def selected_context_archive(path, selection):
    """Seek directly to monthly gzip members and decode only requested nominations."""
    from processing.trend_lexical import read_context_archive

    member = re.compile(rb'\x1f\x8b\x08\x08......(20\d\d-\d\d)\.jsonl\.tmp\x00', re.S)
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as archive:
        offsets = {match[1].decode(): match.start() for match in member.finditer(archive)}
    if not selection.keys() <= offsets.keys():
        yield from read_context_archive(path, indexed=True)
        return
    with path.open("rb") as stream:
        for month, keys in sorted(selection.items()):
            prefixes = {json.dumps(order, ensure_ascii=False, separators=(",", ":")).encode()
                        for terms, _ in keys for order in (terms, terms[::-1])}
            stream.seek(offsets[month])
            with gzip.GzipFile(fileobj=stream) as shard:
                start = json.loads(next(shard))
                if start != {"month": month}:
                    raise ValueError(f"Context archive member does not match {month}")
                yield start
                for line in shard:
                    if line.startswith(b'{"month":'):
                        break
                    if line.startswith(b'{"terms":') and line.split(b',"month":', 1)[0][9:] not in prefixes:
                        continue
                    yield json.loads(line)


def contextual_episode_packets(run, archive=None, *, months=None, include_alternates=False, selection=None):
    """Stream original-backed monthly co-use offers for the shared episode judge."""
    from processing.trend_lexical import read_context_archive

    path = Path(archive) if archive is not None else run.work / "context_nominations.jsonl.gz"
    wanted = set(selection) if selection is not None else None
    if months is not None:
        wanted = set(months) if wanted is None else wanted & set(months)
    if wanted == set():
        return
    observation = run.cfg["observation"]
    video_break = observation["video_break"][:7]
    interaction_breaks = [value[:7] for value in observation["interaction_collection_boundaries"]]

    def month_packets(month, witnesses, nominations):
        bvids = pl.DataFrame({"bvid": list({doc["bvid"] for doc in witnesses})}, schema={"bvid": pl.String})
        admitted = set(bvids.filter(original_cohort(run, "discovery"))["bvid"])
        docs = {doc["bvid"]: doc for doc in witnesses if doc["bvid"] in admitted}
        hosts = host_context(run, {bvid for bvid, doc in docs.items()
                                   if doc["channel"] != "video" and not doc.get("title")})
        source_rows = {bvid: {**doc, **hosts.get(bvid, {})} for bvid, doc in docs.items()}
        families = group_sources(source_rows.values())
        views = [None] * len(witnesses)
        span = run.cfg["discovery"]["evidence"]["context_chars"]
        limit = run.runtime["working_text_chars"]

        for terms, channel, observed, expected, score, indices in nominations:
            sources = {}
            for index in indices:
                doc = witnesses[index]
                bvid = doc["bvid"]
                if bvid not in admitted or doc["channel"] != channel:
                    continue
                if views[index] is None:
                    views[index] = [(field, line, re.sub(REPLAY_URL, " ", normalized(line)))
                                    for field, value in original_fields(doc) for line in value.splitlines()]
                for field, quote, value in views[index]:
                    if not all(cue in value for cue in terms) or not branch_in_normalized_passage(terms, value, span):
                        continue
                    if len(quote) > limit:
                        bounded = candidate_original(doc, terms, span, limit)
                        if bounded is None:
                            continue
                        field, quote = bounded
                    family = families[bvid]["source_group"]
                    selected = (doc["date"], bvid, field, quote, value)
                    if family not in sources or selected < sources[family]:
                        sources[family] = selected
                    break
            if len(sources) < 2:
                continue

            def similarity(pair):
                a, b = pair
                return (a[4] == b[4], max(a[0], b[0]), min(a[0], b[0]), a[1:4], b[1:4])

            first, second = min(combinations(sorted(sources.values()), 2), key=similarity)

            def passage(original):
                stamp, bvid, field, quote, _ = original
                return original_passage_record({**source_rows[bvid], "date": stamp, "channel": channel},
                                               field, quote, limit, families[bvid])

            passages = [passage(first), passage(second)]
            ids = " ".join(sorted(item["proof_key"] for item in passages))
            pair_key = hashlib.blake2s(ids.encode(), digest_size=16).hexdigest()
            key = term_key(CONTEXT_JOIN.join(terms))
            routes = len(sources) * (len(sources) - 1) // 2
            observed_days = [item[0] for item in sources.values()]
            regime = int(month >= video_break)
            if channel != "video":
                regime += sum(month >= cutoff for cutoff in interaction_breaks)
            packet = {"id": f"co-use:{month}:{channel}:{key}", "group": key, "candidate": " + ".join(terms),
                      "terms": list(terms), "source": "contextual_co_use", "year": month[:4], "month": month,
                      "channel": channel, "regime": regime, "first_observed": min(observed_days),
                      "last_observed": max(observed_days),
                      "monthly": [{"month": month, "n": observed, "count_scope": "archive_reservoir",
                                   "expected_co_use": expected, "contrast": score, "source_pairs": routes}],
                      "source_pairs": routes, "multiple_routes": routes > 1, "pair_key": pair_key, "passages": passages}
            if include_alternates:
                packet["alternates"] = [passage(original) for original in sorted(sources.values())
                                        if original not in (first, second)]
            yield packet

    month, keep = None, False
    witnesses, nominations = [], []
    archive_rows = (read_context_archive(path, indexed=True) if selection is None
                    else selected_context_archive(path, {month: selection[month] for month in wanted}))
    for row in archive_rows:
        if "terms" in row:
            if keep:
                terms, channel = tuple(sorted(row["terms"])), row["channel"]
                if selection is None or (terms, channel) in selection[month]:
                    nominations.append((terms, channel, row["observed"], row["expected"], row["score"], row["examples"]))
        elif "bvid" in row:
            if keep:
                witnesses.append(row)
        else:
            if keep:
                yield from month_packets(month, witnesses, nominations)
            month = row["month"]
            if wanted is not None and month > max(wanted):
                return
            keep = wanted is None or month in wanted
            witnesses, nominations = [], []
    if keep:
        yield from month_packets(month, witnesses, nominations)


def contextual_proposal_packets(run, rank_directory, selected, *, archive=None):
    """Materialize a ranking batch with independent originals from each observed episode."""
    primary = {row["id"]: row for row in selected}
    if not primary:
        return
    paths, _ = context_rank_calendar(rank_directory)
    selected_groups = sorted({row["group"] for row in primary.values()})
    recurrence = (
        pl.scan_parquet(list(paths.values()), include_file_paths="_source")
        .filter(pl.col("group").is_in(selected_groups))
        .with_columns(pl.col("_source").str.extract(r"(\d{4}-\d{2})\.parquet$").alias("month"))
        .select("id", "group", "pair_key", "terms", "channel", "month", "source_pairs", "contrast", "priority_logit")
        .sort(["source_pairs", "contrast", "priority_logit", "id"], descending=[True, True, True, False])
        .collect(engine="streaming")
    )
    by_group = defaultdict(list)
    for row in recurrence.iter_rows(named=True):
        by_group[row["group"]].append(row)

    linked_ids, selection = {}, defaultdict(set)
    for key, row in primary.items():
        selection[row["month"]].add((tuple(sorted(row["terms"])), row["channel"]))
        related = [other for other in by_group[row["group"]] if other["pair_key"] != row["pair_key"]]
        earlier = next((other for other in related if other["month"] < row["month"]), None)
        later = next((other for other in related if other["month"] > row["month"]), None)
        strongest = related[0] if related else None
        preferred = {value for value in row.get("preferred_origins", ())}
        chosen = {}
        for other in chain((offer for offer in related if offer["id"] in preferred), (earlier, later, strongest)):
            if other is not None and other["pair_key"] not in chosen:
                chosen[other["pair_key"]] = other["id"]
                selection[other["month"]].add((tuple(sorted(other["terms"])), other["channel"]))
        linked_ids[key] = list(chosen.values())

    archive_packets = {packet["id"]: packet for packet in contextual_episode_packets(
        run, archive, selection=selection, include_alternates=True,
    )}
    for key, row in primary.items():
        original = archive_packets.get(key)
        if original is None or original["pair_key"] != row["pair_key"]:
            raise ValueError(f"Original pair changed for {key}; rebuild its context ranking")
        linked = [archive_packets[neighbor] for neighbor in linked_ids[key] if neighbor in archive_packets]
        passages, origins, seen = [], [], set()

        def add(offer, documents, limit):
            end = min(6, len(passages) + limit)
            for doc in documents:
                if len(passages) == end:
                    break
                sources = {doc["bvid"], doc["source_group"]}
                if not sources & seen:
                    seen.update(sources)
                    passages.append(doc)
                    origins.append(offer["id"])

        # Each documented episode can contribute an independent example
        # before any one nomination fills the remaining context slots.
        add(original, original["passages"], 2)
        for other in linked:
            add(other, (*other["passages"], *other["alternates"]), 1)
        add(original, original["alternates"], 6)
        for other in linked:
            add(other, (*other["passages"], *other["alternates"]), 6)
        yield {**{name: value for name, value in original.items() if name not in ("passages", "alternates")},
               "passages": passages, "passage_origins": origins,
               "nomination_count": row["nomination_count"], "adjacent_months": row["adjacent_months"],
               "source_nominations": row.get("source_nominations", ()),
               "priority_logit": row["priority_logit"]}


def motif_expansion_windows(run, candidates):
    """Start expansion after the second independent discovery original."""
    horizon = timedelta(days=max(run.cfg["propagation"]["time_windows"]))
    windows = {}
    for row in candidates:
        if row["status"] != "shared_use":
            continue
        sources = set()
        for doc in sorted(row["discovery_passages"], key=lambda item: (item["date"], item["bvid"])):
            identity = {doc["bvid"], doc["source_group"]}
            if doc.get("cohort", "discovery") != "discovery" or identity & sources:
                continue
            if sources:
                day = date.fromisoformat(str(doc["date"])[:10])
                windows[row["id"]] = day, day + horizon
                break
            sources.update(identity)
    return windows


def contextual_expansion_offers(run, rank_directory, candidates, *, seen_ids=(), seen_pairs=(), semantic_groups=()):
    """Offer new partners after confirmation, alongside explicit semantic neighbors."""
    active = {row["id"]: row for row in candidates if row["status"] == "shared_use"}
    windows = motif_expansion_windows(run, active.values())
    owners = defaultdict(lambda: defaultdict(set))
    forms = {}
    paths, _ = context_rank_calendar(rank_directory)
    seen_ids, seen_pairs = set(seen_ids), set(seen_pairs)
    for key, (first, last) in windows.items():
        row = active[key]
        terms = set(chain.from_iterable(row.get("branches", ())))
        terms.update(form for doc in row["discovery_passages"] if date.fromisoformat(str(doc["date"])[:10]) <= first
                     for form in doc.get("motif_use", {}).get("forms", ()))
        forms[key] = {term for text in terms if (term := normalized(text))}
        for month in paths:
            if first.strftime("%Y-%m") <= month <= last.strftime("%Y-%m"):
                for term in forms[key]:
                    owners[month][term].add(key)

    for month, anchors in sorted(owners.items()):
        ranked = (pl.scan_parquet(paths[month])
                  .filter(pl.col("terms").list.eval(pl.element().is_in(list(anchors))).list.any())
                  .collect(engine="streaming"))
        for row in ranked.iter_rows(named=True):
            if len(row["terms"]) != 2 or row["id"] in seen_ids or row["pair_key"] in seen_pairs:
                continue
            for cue, partner in (row["terms"], row["terms"][::-1]):
                for key in sorted(anchors.get(cue, ())):
                    if partner not in forms[key]:
                        yield {**row, "source": "contextual_co_use", "parent": key, "month": month,
                               "anchor": cue, "partner": partner,
                               "nested": any(term in partner or partner in term for term in forms[key])}

    groups = {group["id"]: group for group in semantic_groups}
    cluster_owners, source_owners = defaultdict(set), defaultdict(set)
    for key in windows:
        row = active[key]
        for group in (row["id"], row.get("origin", {}).get("group")):
            if group in groups:
                cluster_owners[group].add(key)
        for doc in row["discovery_passages"]:
            source_owners[doc["bvid"]].add(key)
    emitted = set()
    for group, row in groups.items():
        known = cluster_owners[group].union(*(source_owners.get(doc["bvid"], ()) for doc in row["members"]))
        for edge in row.get("edges", ()):
            neighbor = groups.get(edge["id"])
            if neighbor is None:
                continue
            for key in sorted(known - cluster_owners[neighbor["id"]]):
                identity = key, neighbor["id"]
                if identity in emitted:
                    continue
                first, last = windows[key]
                documents = [doc for doc in neighbor["members"]
                             if first <= date.fromisoformat(str(doc["date"])[:10]) <= last]
                if documents:
                    emitted.add(identity)
                    yield {"id": neighbor["id"], "source": "semantic_neighbor", "parent": key,
                           "documents": documents, "cosine": edge.get("cosine")}


def contextual_expansion_packets(run, candidates, offers, *, seen_sources=(), archive=None):
    """Build direct-use comparisons from one known original and a fresh source."""
    cores = {row["id"]: row for row in candidates if row["status"] == "shared_use"}
    windows = motif_expansion_windows(run, cores.values())
    offers = list(offers)
    excluded = set(seen_sources)
    selection = defaultdict(set)
    semantic_bvs = set()
    for row in offers:
        if row["source"] == "contextual_co_use":
            selection[row["month"]].add((tuple(sorted(row["terms"])), row["channel"]))
        else:
            semantic_bvs.update(doc["bvid"] for doc in row["documents"])
    admitted = set(pl.DataFrame({"bvid": list(semantic_bvs)}, schema={"bvid": pl.String})
                   .filter(original_cohort(run, "discovery"))["bvid"])
    archived = {row["id"]: row for row in contextual_episode_packets(
        run, archive, selection=selection, include_alternates=True,
    )}
    for row in offers:
        key = row["parent"]
        first, last = windows[key]
        known = [doc for doc in cores[key]["discovery_passages"] if doc.get("cohort", "discovery") == "discovery"]
        if row["source"] == "contextual_co_use":
            original = archived.get(row["id"])
            if original is None or original["pair_key"] != row["pair_key"]:
                raise ValueError(f"Original pair changed for {row['id']}; rebuild its context ranking")
            documents = (*original["passages"], *original["alternates"])
        else:
            documents = [doc for doc in row["documents"] if doc["bvid"] in admitted]
        used = {doc[field] for doc in known for field in ("bvid", "source_group")}
        fresh = []
        for doc in documents:
            identity = {doc["bvid"], doc["source_group"]}
            if not (identity & excluded or identity & used) and first <= date.fromisoformat(str(doc["date"])[:10]) <= last:
                fresh.append({**doc, "association_candidate": row["id"], "cohort": "discovery"})
                used.update(identity)
        if not fresh:
            continue
        early = [doc for doc in known if date.fromisoformat(str(doc["date"])[:10]) <= first]
        representative = next((doc for doc in early if doc.get("motif_use", {}).get("form_kind") == "core"), early[0])
        identity = hashlib.blake2s(json.dumps([key, row["id"]]).encode(), digest_size=12).hexdigest()
        yield {"id": f"motif-expansion:{identity}", "association": True, "candidates": [key, row["id"]],
               "basis": [row["source"]], "passages": [{**representative, "association_candidate": key}, fresh[0]],
               "alternates": fresh[1:], "origin": {name: value for name, value in row.items() if name != "documents"}}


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
    from threadpoolctl import threadpool_limits
    from processing.trend_association import fit_use_model

    configure_text_cache(run)
    # Keep classifier calibration and checkpoint identities stable across worker pools.
    with threadpool_limits(limits=1):
        return fit_use_model(run)


def review_month(run, month, supported, model, contextual_terms):
    """Yield score rows in bounded scoring batches, in archive order."""
    path = run.work / "retrieval" / f"{month}.parquet"
    frame = pl.scan_parquet(path).filter(pl.col("term").is_in(supported.implode()))
    interaction_bvs = (frame.filter(pl.col("channel") != "video").select(
        pl.col("examples").explode().struct.field("bvid").drop_nulls().unique()
    ).collect(engine="streaming")["bvid"].to_list())

    def chunks():
        pending = None
        for batch in frame.collect_batches(chunk_size=6000, maintain_order=True, engine="streaming"):
            if pending is not None and not pending.is_empty():
                batch = pending.vstack(batch)
            complete = batch.height - batch.height % 300
            yield from batch.head(complete).iter_slices(300)
            pending = batch.slice(complete)
        if pending is not None and not pending.is_empty():
            yield pending
    hosts = host_context(run, interaction_bvs)
    def record(docs, predictions):
        expanded = set()
        for row, result in zip(docs, predictions, strict=True):
            term = row.pop("nomination")
            if CONTEXT_JOIN in term:
                result = joint_use(row, term.split(CONTEXT_JOIN), result, model.release_threshold)
            row.update(result)
            if row["active"] or abs(row["score"] - model.threshold) <= .12:
                expanded.add(term)
            group = row["source_group"]
            sizes[term] += 1
            if row["active"]:
                positive[term].add(group)
            if row.get("release_witness"):
                strong[term].add(group)
            if row.get("use_evidence"):
                observed_use[term].add(group)
            if row.get("use_evidence") or ((CONTEXT_JOIN in term or term in contextual_terms) and row["active"]):
                evidence[term].append(row)
        return expanded

    processed = 0
    for chunk in chunks():
        processed += chunk.height
        sizes = Counter()
        families, variation = defaultdict(set), defaultdict(set)
        positive, strong, observed_use = defaultdict(set), defaultdict(set), defaultdict(set)
        evidence = defaultdict(list)
        initial, remainder = [], defaultdict(list)
        for term, channel, _, examples in chunk.iter_rows():
            chosen = set()
            for doc in sorted(examples, key=lambda item: (item["sample"], item["bvid"])):
                del doc["sample"]
                cues = term.split(CONTEXT_JOIN)
                anchor = representative_cue(cues)
                doc.update(channel=channel, candidate=anchor, nomination=term)
                doc.update(hosts.get(doc["bvid"], {}))
                if channel == "video":
                    video_context(doc)
                doc.update(this_candidate_source(doc))
                if doc["source_relation"] in {"mechanical", "original"}:
                    sizes[term] += 1
                    continue
                group = doc["source_group"]
                families[term].add(group)
                scene = normalized(doc.get("title") or doc["text"])
                for cue in cues:
                    scene = scene.replace(cue, "")
                scene = re.sub(r"[\W_]+", "", scene)
                if len(scene) >= 3 and len(variation[term]) < 2:
                    variation[term].add(scene[:100])
                if len(chosen) < 3 and group not in chosen:
                    initial.append(doc)
                    chosen.add(group)
                else:
                    remainder[term].append(doc)
        expanded = record(initial, model.predict(initial))
        # Inspect the remaining contexts when the first distinct works show
        # adoption or uncertainty. Raw independent work support survives a
        # confident negative and can qualify a burst for the full replay.
        supplemental = [doc for term in sorted(expanded) for doc in remainder.get(term, ())]
        record(supplemental, model.predict(supplemental))
        for term, n in sizes.items():
            yield [term, n, *(sorted(items.get(term, ()))
                              for items in (families, variation, positive, strong, observed_use)),
                   evidence.get(term, [])]
    print(f"Context use {month}: {processed:,} supported term/channel samples", flush=True)


def context_score_path(run, month, revision):
    return run.work / "context_use" / f"{month}-{revision}.json.gz"


def score_month_to_file(run, month, supported, model, contextual_terms, revision):
    path = context_score_path(run, month, revision)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with gzip.open(partial, "wt", encoding="utf-8", compresslevel=2) as stream:
        for row in review_month(run, month, supported, model, contextual_terms):
            stream.write(json.dumps(row, ensure_ascii=False, default=str, separators=(",", ":")) + "\n")
    partial.replace(path)
    return path


class ArchiveTfidf:
    """Count fitted character features in one scan, then use their fitted weights."""

    def __init__(self, vectorizer):
        import ahocorasick

        self.vectorizer = vectorizer
        self.preprocess = vectorizer.build_preprocessor()
        self.matcher = ahocorasick.Automaton(ahocorasick.STORE_INTS)
        for term, column in vectorizer.vocabulary_.items():
            self.matcher.add_word(term, column)
        self.matcher.make_automaton()

    def transform(self, documents):
        from array import array
        from operator import itemgetter

        import numpy as np
        from scipy.sparse import csr_matrix

        vectorizer = self.vectorizer
        clean = self.preprocess
        collapse = vectorizer._white_spaces.sub
        column_of = itemgetter(1)
        columns = array("i")
        offsets = array("i", [0])
        counts = array("i")
        for raw in documents:
            text = collapse(" ", clean(vectorizer.decode(raw)))
            features = Counter(map(column_of, self.matcher.iter(text)))
            columns.extend(features)
            counts.extend(features.values())
            offsets.append(len(columns))
        matrix = csr_matrix(
            (np.frombuffer(counts, dtype=np.intc), np.frombuffer(columns, dtype=np.intc),
             np.frombuffer(offsets, dtype=np.intc)),
            shape=(len(offsets) - 1, len(vectorizer.vocabulary_)), dtype=vectorizer.dtype,
        )
        matrix.sort_indices()
        return vectorizer._tfidf.transform(matrix, copy=False)


def start_review_worker(preset, terms, predictor, community, contextual_terms, revision):
    global _review_worker
    run = Run(preset)
    configure_text_cache(run)
    if community:
        from processing.trend_semantic import load_community
        predictor.features.community = load_community(run)
    predictor.body = ArchiveTfidf(predictor.body)
    predictor.host = ArchiveTfidf(predictor.host)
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


def score_prefix(line, decode):
    values, position = [], 1
    for _ in range(7):
        while line[position].isspace():
            position += 1
        value, end = decode(line, position)
        values.append(value)
        position = end + 1
    while line[position].isspace():
        position += 1
    return values, position


def share_proof_fields(fields):
    shared = {}
    for key, value in fields:
        if isinstance(value, str):
            value = intern(value)
        elif isinstance(value, list):
            value = [intern(item) if isinstance(item, str) else item for item in value]
        shared[intern(key)] = value
    return shared



def retain_proof_month(evidence, rows, repeated):
    picked = defaultdict(dict) if repeated else evidence
    for term, documents in rows:
        for doc in documents:
            keep_example(picked[term], doc)
    if repeated:
        for term, examples in picked.items():
            for doc in examples.values():
                keep_example(evidence[term], doc)


def review_proofs(score_paths, cases):
    evidence = defaultdict(dict)
    decode = json.JSONDecoder().raw_decode
    decode_proofs = json.JSONDecoder(object_pairs_hook=share_proof_fields).raw_decode

    def documents(stream):
        for line in stream:
            term, _ = decode(line, 1)
            if term in cases:
                _, start = score_prefix(line, decode)
                yield term, decode_proofs(line, start)[0]

    for path, repeated in sorted(score_paths):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            retain_proof_month(evidence, documents(stream), repeated)
    return evidence


REVIEW_PROOF_BLOCK = 16_384


def review_case_rank(case):
    return (-case["strong_groups"], -case["sample_adoption_groups"], -case["contrast"], case["name"])


def blocked_review_cases(root, score_paths, cases):
    """Spool proof payloads once, then reduce and emit modest sorted blocks."""
    order = sorted(cases, key=lambda term: review_case_rank(cases[term]))
    width = max(REVIEW_PROOF_BLOCK, (len(order) + 127) // 128)
    for offset, term in enumerate(order):
        cases[term]["_proof_block"] = offset // width
    decode = json.JSONDecoder().raw_decode
    decode_proof = json.JSONDecoder(object_pairs_hook=share_proof_fields).decode
    months = sorted(score_paths)

    with TemporaryDirectory(prefix="review-proof-", dir=root) as temporary:
        folder = Path(temporary)
        paths = [folder / f"{number}.json.gz" for number in range((len(order) + width - 1) // width)]
        with ExitStack() as stack:
            streams = [None] * len(paths)
            for month, (path, _) in enumerate(months):
                with gzip.open(path, "rt", encoding="utf-8") as source:
                    for line in source:
                        term, end = decode(line, 1)
                        case = cases.get(term)
                        if case is None:
                            continue
                        _, start = score_prefix(line, decode)
                        payload = line[start:line.rfind("]")]
                        if payload == "[]":
                            continue
                        block = case["_proof_block"]
                        stream = streams[block]
                        if stream is None:
                            stream = stack.enter_context(gzip.open(paths[block], "wt", encoding="utf-8",
                                                                  compresslevel=1))
                            streams[block] = stream
                        stream.write(f"{month}\t{line[1:end]}\t{payload}\n")

        for number, path in enumerate(paths):
            evidence = defaultdict(dict)
            if path.is_file():
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    for month, records in groupby((line.split("\t", 2) for line in stream), key=lambda row: row[0]):
                        rows = ((decode(term)[0], decode_proof(documents)) for _, term, documents in records)
                        retain_proof_month(evidence, rows, months[int(month)][1])
                path.unlink()
            for term in order[number * width:(number + 1) * width]:
                case = cases.pop(term)
                case.pop("_proof_block")
                examples = evidence.pop(term, {})
                case["examples"] = [examples[scene] for scene in sorted(examples)]
                yield case



REVIEW_STREAM_BYTES = 1 << 30


class ReviewRows:
    """Repeatable streaming view of a committed review array."""

    def __init__(self, path, field, count=None):
        self.path, self.field, self.count = path, field, count

    def __iter__(self):
        count = 0
        for row in json_array_records(self.path, self.field, object_pairs_hook=share_proof_fields):
            count += 1
            yield row
        self.count = count

    def __len__(self):
        if self.count is None:
            raise TypeError("Review row count is available after the first complete pass")
        return self.count


def streamed_review(path, metadata):
    counts = metadata.get("review_counts", {})
    return {**metadata, **{field: ReviewRows(path, field, counts.get(field))
                           for field in ("cases", "candidate_disposition")}}


def legacy_review_trailer(path):
    """Read the small classifier metadata after the legacy review arrays."""
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - (1 << 20)))
        tail = stream.read()
    match = re.search(rb'\]\s*,\s*(?="classifier"\s*:)', tail)
    if match is None:
        raise ValueError(f"{path.name} is missing its legacy classifier metadata")
    return json.loads(b"{" + tail[match.end():])


def write_blocked_review(target, metadata, score_paths, cases, dispositions):
    counts = {"cases": len(cases), "candidate_disposition": len(dispositions)}
    header = {**metadata, "review_counts": counts}
    encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), default=str).encode
    partial = target.with_suffix(".tmp")
    try:
        with partial.open("w", encoding="utf-8") as stream:
            stream.write(encode(header)[:-1])
            stream.write(',"cases":[\n')
            with closing(blocked_review_cases(target.parent, score_paths, cases)) as candidates:
                for index, case in enumerate(candidates):
                    if index:
                        stream.write(",\n")
                    stream.write(encode(case))
            stream.write('],"candidate_disposition":[\n')
            for index, row in enumerate(dispositions):
                if index:
                    stream.write(",\n")
                stream.write(encode(row))
            stream.write("]}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return streamed_review(target, header)



def review_inputs(run):
    """Process supported raw contexts in batches; retain uncertainty for replay."""
    from processing.trend_association import use_training_revision

    retrieve(run)
    target = run.work / "review_inputs.json"
    version = hashlib.blake2s(
        (retrieval_revision(run) + use_training_revision(run) + CONTEXT_REVIEW_REVISION).encode(), digest_size=12
    ).hexdigest()
    if target.exists():
        result = {}
        with closing(json_array_records(target, "cases", result, include_tail=False,
                                        object_pairs_hook=share_proof_fields)) as records:
            first = next(records, None)
            if result.get("input_signature") == version:
                if result.get("review_counts"):
                    return streamed_review(target, result)
                if target.stat().st_size >= REVIEW_STREAM_BYTES:
                    result.update(legacy_review_trailer(target))
                    return streamed_review(target, result)
                result["cases"] = [first, *records] if first is not None else []
                result["candidate_disposition"] = list(json_array_records(
                    target, "candidate_disposition", result, include_head=False,
                    object_pairs_hook=share_proof_fields,
                ))
                return result

    model = context_model(run)
    candidates = proposals(run)
    paths = [run.work / "retrieval" / f"{month}.parquet" for month in run.months]
    minimum = run.cfg["propagation"]["min_adoption_families"]
    support = (pl.scan_parquet(paths).select("term", "attention").group_by("term")
               .agg(pl.col("attention").sum()).collect(engine="streaming"))
    contextual_terms = set()
    for term, candidate in candidates.items():
        nominations = candidate.pop("sources")
        sources = {row["source"] for row in nominations}
        candidate.update(sources=sorted(sources),
                         exact_peak=max((row["n"] for row in nominations if row["source"] == "full_clauses"), default=0),
                         sampled_peak=max((row.get("sample_bv", 0) for row in nominations), default=0),
                         clusters=sorted({row["cluster"] for row in nominations if "cluster" in row}))
        if sources & {"semantic", "semantic_member", "community_association", "hot_search"}:
            contextual_terms.add(term)
    supported = support.filter((pl.col("attention") >= minimum) | (
        (pl.col("attention") >= 2) & (pl.col("term").str.contains(CONTEXT_JOIN, literal=True)
                                     | pl.col("term").is_in(list(contextual_terms)))
    ))["term"]
    reviewed, positives, strong = Counter(), {}, {}
    observed_use, source_groups, variation = {}, {}, {}

    def retain_families(stored, term, values, limit):
        if not values:
            return
        current = stored.get(term)
        if current == limit:
            return
        if current is None:
            current = set()
        for value in values:
            current.add(intern(value))
            if len(current) == limit:
                # After the certificate is complete, its family names are no
                # longer read by this stage. Keep only the capped count.
                stored[term] = limit
                return
        stored[term] = current

    def family_count(stored, term):
        value = stored.get(term, 0)
        return len(value) if isinstance(value, set) else value

    score_revision = hashlib.blake2s(
        json.dumps([version, model.audit], sort_keys=True, default=str).encode(), digest_size=10
    ).hexdigest()
    score_paths = []
    decode = json.JSONDecoder().raw_decode
    for path in scored_months(run, supported, model, contextual_terms, score_revision):
        distinct = set()
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                (term, n, families, scenes, active, reliable, use), _ = score_prefix(line, decode)
                nomination = candidates.get(term)
                if nomination is not None:
                    term = nomination["term"]
                if distinct is not None:
                    if term in distinct:
                        distinct = None
                    else:
                        distinct.add(term)
                reviewed[term] += n
                retain_families(source_groups, term, families, minimum)
                retain_families(variation, term, scenes, 2)
                retain_families(positives, term, active, minimum)
                retain_families(strong, term, reliable, minimum)
                retain_families(observed_use, term, use, minimum)
        score_paths.append((path, distinct is None))
        del distinct

    attention = dict(support.iter_rows())
    del support, supported
    cases, dispositions = {}, []
    for term, candidate in candidates.items():
        seen = attention.get(term, 0)
        sources = candidate["sources"]
        independent = family_count(source_groups, term)
        scenes = family_count(variation, term)
        active = family_count(positives, term)
        verified = family_count(strong, term)
        observed = family_count(observed_use, term)
        semantic = candidate["clusters"]
        robust_signal = (candidate["exact_peak"] >= 2 * minimum or candidate["sampled_peak"] >= minimum
                         ) and candidate["score"] >= 2 * minimum
        extra_evidence = CONTEXT_JOIN in term or term in contextual_terms
        branch = candidate.get("terms")
        summary = {"key": candidate["key"], "name": " + ".join(branch) if branch else term, "sources": sources,
                   "attention": seen, "sample_adoption_groups": active, "observed_use_groups": observed,
                   "reviewed_excerpts": reviewed[term]}
        # Statistical bursts and contextual nominations can proceed even when
        # the adoption classifier remains uncertain. Proof is required later.
        if seen < minimum and not (extra_evidence and seen >= 2):
            status, reason = "insufficient_evidence", "nomination_has_too_few_observed_bvs"
        elif independent < 2 and reviewed[term] >= minimum:
            status, reason = "excluded", "observed_contexts_repeat_one_source_or_are_mechanical"
        elif independent < (2 if extra_evidence else 3) or (scenes < 2 and not branch):
            status, reason = "insufficient_evidence", "sample_lacks_distinct_contexts"
        elif (verified >= 2 or (observed >= 2 and (active >= 1 or robust_signal or extra_evidence))
              or (extra_evidence and active >= 2) or (branch and observed >= 1 and active >= 2)):
            status, reason = "eligible", "observed_independent_contexts_for_full_replay"
            cases[term] = {**summary, "terms": branch, "strong_groups": verified, "independent_groups": independent,
                           "contrast": candidate["score"], "clusters": semantic}
        else:
            status, reason = "insufficient_evidence", "sample_lacks_corroborated_cultural_use_or_burst"
        dispositions.append({**summary, "status": status, "reason": reason})

    del candidates, attention, contextual_terms, reviewed, positives, strong, observed_use, source_groups, variation

    case_count, disposition_count = len(cases), len(dispositions)
    print(f"Context review witness pass: {case_count:,} admitted terms", flush=True)
    metadata = {"signature": run.signature, "input_signature": version,
                "training_revision": use_training_revision(run), "classifier": model.audit,
                "witness_count_floor": minimum}
    if case_count > 4 * REVIEW_PROOF_BLOCK:
        print("Context review: reducing proofs in compressed blocks", flush=True)
        report = write_blocked_review(target, metadata, score_paths, cases, dispositions)
    else:
        evidence = review_proofs(score_paths, cases)
        for term, case in cases.items():
            examples = evidence.pop(term, {})
            case["examples"] = [examples[scene] for scene in sorted(examples)]
        report = {**metadata, "cases": sorted(cases.values(), key=review_case_rank),
                  "candidate_disposition": dispositions}
        write_json(target, report, compact=True)
    for path, _ in score_paths:
        path.unlink(missing_ok=True)
    print(f"Context review: {case_count:,} supported cues / {disposition_count:,} nominations", flush=True)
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
    return classification_draw(totals, target), totals


def classification_draw(totals, target):
    return {channel: round(target / estimate, 8) for channel, estimate in totals.items() if estimate > target}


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



class FollowupArchive:
    """An archive view limited to the original-body cues of witnessed carriers."""

    def __init__(self, run, anchors):
        self.run = run
        self.anchors = anchors
        self.runtime = run.runtime
        self.split = run.split

    def videos(self, month, *, context=False):
        rows = self.run.videos(month, context=context)
        cues = self.anchors.get("video")
        if not cues:
            return rows.limit(0)
        body = pl.concat_str(["title", pl.col("description").str.slice(0, 400)], separator="\n",
                             ignore_nulls=True)
        return rows.filter(normalize(body).str.contains_any(cues))

    def interaction_month(self, month):
        query = [pl.col("channel").eq(channel) & normalize(pl.col("text")).str.contains_any(terms)
                 for channel, terms in self.anchors.items() if channel != "video"]
        if not query:
            return pl.DataFrame(schema={"channel": pl.String, "holdout": pl.Boolean}), {}
        rows, coverage = self.run.interaction_month(month)
        return rows.filter(pl.any_horizontal(query)), coverage


def recover_late_joint_cases(run, cases, dispositions, reserved):
    """Revisit a known partial conjunction only through independently witnessed parent use."""
    from processing.trend_lexical import archive_witnesses

    pending = {}
    for row in dispositions:
        if (row["key"] in reserved or row["status"] != "insufficient_evidence"
                or row["sample_adoption_groups"] != 1 or not row["observed_use_groups"]):
            continue
        terms = tuple(sorted(row["name"].split(" + ")))
        if len(terms) == 2 and term_key(CONTEXT_JOIN.join(terms)) == row["key"]:
            pending[terms] = row
    if not pending:
        return []

    partners = defaultdict(set)
    for left, right in pending:
        partners[left].add(right)
        partners[right].add(left)
    cues = sorted(partners)
    matcher = make_automaton(cues)
    span = run.cfg["discovery"]["evidence"]["context_chars"]
    bridges = {}
    for parent in cases:
        if parent["key"] in reserved:
            continue
        case_terms = set(parent.get("terms") or [parent["name"]])
        anchors = case_terms & partners.keys()
        if not anchors:
            continue
        linked = defaultdict(dict)
        for doc in parent["examples"]:
            if (not doc["active"] or not doc.get("use_evidence") or doc.get("holdout")
                    or doc.get("reference") or doc.get("cohort") in {"holdout", "reference"}
                    or doc.get("source_relation") in {"mechanical", "original"}):
                continue
            for passage in local_use_passages(doc):
                hits = {cues[i] for i, _, _ in exact_words(matcher, normalized(passage))}
                for cue in anchors & hits:
                    for other in (partners[cue] & hits) - case_terms:
                        combined = [cue, *sorted((case_terms | {other}) - {cue})]
                        if branch_in_passage(combined, passage, span):
                            pair = tuple(sorted((cue, other)))
                            linked[pair][doc["source_group"]] = doc
        for pair, originals in linked.items():
            if len({doc["bvid"] for doc in originals.values()}) < 2:
                continue
            current = bridges.get(pair)
            if current is None or (len(originals), parent["key"]) > (len(current[2]), current[0]):
                bridges[pair] = (parent["key"], tuple(sorted(case_terms)), originals)
    if not bridges:
        return []

    model = context_model(run)
    adopted = defaultdict(dict)
    reviewed = Counter()

    def score(items, hosts=None):
        candidates, branches = [], []
        for pair, original in items:
            if (len(adopted[pair]) >= 2 or original.get("holdout") or original.get("reference")
                    or original.get("cohort") in {"holdout", "reference"}):
                continue
            doc = {key: value for key, value in original.items()
                   if key not in {"active", "label", "score", "joint_use", "use_evidence", "release_witness"}}
            doc["candidate"] = representative_cue(pair)
            if hosts:
                doc.update(hosts.get(doc["bvid"], {}))
            if doc["channel"] == "video":
                video_context(doc)
            doc.update(this_candidate_source(doc))
            if doc["source_relation"] in {"mechanical", "original"}:
                continue
            if not any(branch_in_passage(pair, passage, span) for passage in local_use_passages(doc)):
                continue
            candidates.append(doc)
            branches.append(pair)
        for pair, doc, prediction in zip(branches, candidates, model.predict(candidates), strict=True):
            reviewed[pair] += 1
            doc.update(joint_use(doc, pair, prediction, model.release_threshold))
            receipt = documentary_receipt(doc, pair, [doc["channel"]], 0, "related_discovery_original")
            if (doc["active"] and doc.get("joint_use") and receipt and len(adopted[pair]) < 2
                    and all(doc["bvid"] != prior["bvid"] for prior in adopted[pair].values())):
                adopted[pair].setdefault(doc["source_group"], doc)

    original_items = ((pair, doc) for pair, (_, _, originals) in bridges.items() for doc in originals.values())
    while batch := list(islice(original_items, 256)):
        score(batch)

    horizon = timedelta(days=max(run.cfg["propagation"]["time_windows"]))
    schedule = defaultdict(lambda: defaultdict(set))
    for pair, (_, _, originals) in bridges.items():
        if len(adopted[pair]) >= 2:
            continue
        for doc in originals.values():
            observed = date.fromisoformat(str(doc["date"])[:10])
            start, end = observed.isoformat()[:7], (observed + horizon).isoformat()[:7]
            for month in run.months:
                if start < month <= end:
                    schedule[month][pair].add(doc["channel"])

    paths = [run.work / "retrieval" / f"{month}.parquet" for month in schedule]
    paths = [path for path in paths if path.is_file()]
    queried = set()
    if paths:
        terms = pl.Series([CONTEXT_JOIN.join(pair) for pair in bridges], dtype=pl.String)
        rows = (pl.scan_parquet(paths, include_file_paths="_path")
                .filter(pl.col("term").is_in(terms.implode()))
                .select(pl.col("_path").str.extract(r"(\d{4}-\d{2})\.parquet$", 1).alias("month"),
                        "term", "channel").collect(engine="streaming"))
        queried.update(rows.iter_rows())
    if schedule:
        remaining = sum(len(adopted[pair]) < 2 for pair in bridges)
        print(f"Context follow-up: {remaining:,} linked pairs across up to {len(schedule)} later months", flush=True)
    limit = 3 * run.cfg["propagation"]["min_adoption_families"]
    for month, contenders in sorted(schedule.items()):
        routes = {pair: {channel for channel in channels if (month, CONTEXT_JOIN.join(pair), channel) not in queried}
                  for pair, channels in contenders.items() if len(adopted[pair]) < 2}
        routes = {pair: channels for pair, channels in routes.items() if channels}
        if not routes:
            continue
        anchors = defaultdict(set)
        for pair, channels in routes.items():
            anchor = representative_cue(pair)
            for channel in channels:
                anchors[channel].add(anchor)
        words = sorted({cue for pair in routes for cue in pair})
        index = {cue: i for i, cue in enumerate(words)}
        vocabulary = [(cue, 1, {month: 1}) for cue in words]
        indexed = [tuple(index[cue] for cue in pair) for pair in sorted(routes)]
        source = FollowupArchive(run, {channel: sorted(terms) for channel, terms in anchors.items()})
        originals = []
        for indices, doc in archive_witnesses(source, month, vocabulary, indexed, span, limit):
            pair = tuple(words[i] for i in indices)
            if doc["channel"] in routes[pair]:
                originals.append((pair, doc))
        hosts = host_context(run, {doc["bvid"] for _, doc in originals if doc["channel"] != "video"})
        for offset in range(0, len(originals), 256):
            score(originals[offset:offset + 256], hosts)

    recovered = []
    for pair, (parent, parent_terms, originals) in bridges.items():
        documents = list(adopted[pair].values())
        if len(documents) < 2:
            continue
        row = pending[pair]
        recovered.append({
            **row, "status": "eligible", "reason": "observed_independent_contexts_for_full_replay",
            "sample_adoption_groups": len(documents), "observed_use_groups": len(documents),
            "reviewed_excerpts": row["reviewed_excerpts"] + reviewed[pair],
            "terms": pair, "strong_groups": sum(bool(doc.get("release_witness")) for doc in documents),
            "independent_groups": len(documents), "contrast": 0, "clusters": [], "examples": documents,
            "recovered_parent": parent,
            "recovered_parent_terms": parent_terms,
            "recovered_parent_examples": list(originals.values()),
        })
    return recovered



def witnessed_primary_cases(run, cases):
    """Prioritize discovery cases with independent, cue-bound adoption evidence."""
    from processing.trend_association import CHANGE_TARGET, OWN_PRODUCTION

    minimum = run.cfg["propagation"]["min_adoption_families"]
    span = run.cfg["discovery"]["evidence"]["context_chars"]
    examined = 0
    for case in cases:
        examined += 1
        branch = case.get("terms")
        if branch:
            joint = [doc for doc in case["examples"] if doc.get("joint_use")]
            sources = {doc["source_group"] for doc in joint}
            strong = {doc["source_group"] for doc in joint if doc.get("release_witness")}
            if len(strong) >= 2 or (strong and len(sources) >= minimum):
                yield case
                continue
            enacted = set()
            if len(sources) >= 2:
                for doc in joint:
                    if any((OWN_PRODUCTION.search(normalized(passage)) or CHANGE_TARGET.search(normalized(passage)))
                           and branch_in_passage(branch, passage, span) for passage in local_use_passages(doc)):
                        enacted.add(doc["source_group"])
                        if len(enacted) >= 2:
                            yield case
                            break
        elif case["strong_groups"] >= 2:
            yield case
        else:
            receipts = {receipt["source_group"] for doc in case["examples"]
                        if (receipt := documentary_receipt(doc, [case["name"]], CHANNELS, 0,
                                                           "reviewed_discovery")) is not None}
            if len(receipts) >= 2 or (receipts and case["clusters"]):
                yield case
    print(f"Discovery proof admission examined {examined:,} supported cues", flush=True)


def automatic_rules(run, cases, reserved, unresolved=None, sampling_summary=None):
    """Compress overlapping probes and test contextual links before grouping."""
    options, joint_cases = [], []
    for case in cases:
        if case["key"] not in reserved:
            (joint_cases if case.get("terms") else options).append(case)
    by_name = {case["name"]: case for case in options}
    estimated_matches = defaultdict(float)
    cues = set(by_name).union(cue for case in joint_cases for cue in case["terms"])
    broad_background = background_prevalence(run, cues, estimated_matches)
    classification_target = run.cfg["discovery"]["evidence"].get(
        "classification_match_target", 100 * run.cfg["propagation"]["min_adoption_families"]
    )
    if sampling_summary is None:
        sampling_summary = Counter()
    if unresolved is None:
        unresolved = []
    semantic = semantic_candidates(run)
    topics = {cluster["id"]: cluster for cluster in semantic_context_groups(semantic)}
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

    topic_neighbors = {cluster: [item["id"] for item in topic["edges"]]
                       for cluster, topic in topics.items()}
    topic_terms = {cluster: tuple(map(normalized, topic["terms"])) for cluster, topic in topics.items()}
    origin_links = {cluster: {edge["id"] for edge in topic["edges"] if edge["shared_origin"]}
                    for cluster, topic in topics.items()}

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
        related_topics.update(neighbor for cluster in cluster_ids for neighbor in topic_neighbors.get(cluster, ()))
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
                linked_origin = any(not origin_links.get(cluster, set()).isdisjoint(neighbor["clusters"])
                                    for cluster in cluster_ids)
                if not nested and topic_overlap and (linked_origin or edge.get("skipgram", 0) >= .65):
                    uses = [[doc for doc in item["examples"] if doc["active"] and doc.get("use_evidence")]
                            for item in (case, neighbor)]
                    if all(len(groups(side)) >= 2 for side in uses):
                        common_origins = ({doc["source_reference"] for doc in uses[0] if doc.get("source_reference")} &
                                          {doc["source_reference"] for doc in uses[1] if doc.get("source_reference")})
                        months = [{str(doc["date"])[:7] for doc in side} for side in uses]
                        role = "variant" if common_origins and months[0] & months[1] else "semantic_neighbor"
                        proposal = {"text": other, "role": role, "skipgram": edge.get("skipgram"),
                                    "shared_origin": sorted(common_origins),
                                    "examples": [link_examples(side) for side in uses]}
                        if role == "variant":
                            names.append(other)
                            branches.append([other])
                            docs.extend(uses[1])
                            anchor_groups.update(groups(uses[1]))
                            aliases.append({**proposal, "source_groups": len(groups(uses[1])),
                                            "examples": [doc for side in uses for doc in link_examples(side)]})
                        else:
                            nearby_uses.append(proposal)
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
    attach_joint_branches(rules, joint_cases, broad_background, estimated_matches, classification_target,
                          context_chars, sampling_summary)
    return rules


def attach_joint_branches(rules, cases, background, estimated_matches, classification_target,
                          span, sampling_summary):
    """Use directly witnessed local co-use to attach contextual branches to a phenomenon."""

    def start(case):
        return min(str(doc["date"])[:10] for doc in case["examples"])

    ordered = sorted((case for case in cases if case["examples"]), key=lambda case: (
        bool(case.get("recovered_parent")), start(case), -case["strong_groups"], -case["contrast"], case["key"],
    ))
    if not ordered:
        return

    def routes(words):
        words = sorted(set(words))
        for cue in words:
            pivot = words[1] if len(words) > 1 and cue == words[0] else words[0]
            yield cue, pivot

    wanted = defaultdict(set)
    vocabulary = {cue for rule in rules for cue in rule["branches"][0]}
    for case in ordered:
        vocabulary.update(case["terms"])
        for cue, pivot in routes(case["terms"]):
            wanted[cue].add(pivot)
    matcher = make_automaton(sorted(vocabulary))

    @lru_cache(maxsize=32768)
    def clean(passage):
        return re.sub(REPLAY_URL, " ", normalized(passage))

    @lru_cache(maxsize=32768)
    def literal_cues(passage):
        return frozenset(cue for _, (_, cue) in matcher.iter(clean(passage)))

    def metadata_passages(doc):
        tags = doc.get("tags") or ()
        labels = tags.split() if isinstance(tags, str) else tags
        return [*labels, doc.get("topic") or ""]

    def witnessed_cues(doc):
        passages = local_use_passages(doc)
        if doc.get("joint_use"):
            passages.extend(metadata_passages(doc))
        return set().union(*(literal_cues(part) for part in passages))

    def in_passage(terms, passage):
        return branch_in_normalized_passage(terms, clean(passage), span)

    roots = defaultdict(set)
    overlapping_roots = defaultdict(set)
    originals_index = defaultdict(set)
    parent_index = defaultdict(set)
    by_key = {}

    def index_originals(rule, docs):
        root = set(rule["branches"][0])
        for doc in docs:
            if not doc["active"]:
                continue
            cues = witnessed_cues(doc)
            if not root <= cues:
                continue
            for cue in root:
                for pivot in cues.intersection(wanted.get(cue, ())):
                    originals_index[cue, pivot].add(rule["key"])

    def register(rule):
        key = rule["key"]
        by_key[key] = rule
        for route in routes(rule["branches"][0]):
            roots[route].add(key)
        for pair in combinations(sorted(set(rule["branches"][0])), 2):
            overlapping_roots[pair].add(key)
        for candidate in rule["candidate_keys"]:
            parent_index[candidate].add(key)
        index_originals(rule, rule["discovery_examples"])

    for rule in rules:
        register(rule)

    def candidate_rules(terms, docs):
        required = set(terms)
        possible = set()
        for route in routes(terms):
            possible.update(originals_index.get(route, ()))
        # A direct bridge needs only one cue from a multi-cue overlap.
        for pair in combinations(sorted(required), 2):
            possible.update(overlapping_roots.get(pair, ()))
        for doc in docs:
            if not doc["active"]:
                continue
            cues = witnessed_cues(doc)
            if not required <= cues:
                continue
            for cue in required:
                for pivot in cues:
                    possible.update(roots.get((cue, pivot), ()))
        return possible

    def bridge(left, right, docs):
        common = set(left) & set(right)
        if not common:
            return []
        combined = set(left) | set(right)
        terms = [min(common, key=lambda cue: (-len(cue), cue)), *sorted(combined - common)]
        by_source = {}
        for doc in docs:
            if not doc["active"]:
                continue
            passages = local_use_passages(doc)
            direct = any(in_passage(terms, part) for part in passages)
            if direct:
                by_source.setdefault(doc["source_group"], doc)
                continue
            if not doc.get("joint_use"):
                continue
            metadata = metadata_passages(doc)
            if any(
                any(in_passage(branch, part) for part in passages)
                and all(any(in_passage([cue], field) for field in metadata) for cue in combined - set(branch))
                for branch in (left, right)
            ):
                by_source.setdefault(doc["source_group"], doc)
        return list(by_source.values())

    for index, case in enumerate(ordered, 1):
        if index % 10000 == 0:
            print(f"Branch grouping: {index:,}/{len(ordered):,} combinations, {len(rules):,} rules", flush=True)
        docs = case["examples"]
        proofs = {doc["source_group"] for doc in docs if doc.get("joint_use")}
        if len(proofs) < 2:
            continue
        terms = sorted(case["terms"], key=lambda term: (
            sum(estimated_matches[term, channel] for channel in CHANNELS), -len(term), term,
        ))
        # The observed unit is the conjunction; its components can both be common.
        scopes = [list(CHANNELS)]
        parent = case.get("recovered_parent")
        keys = parent_index.get(parent, ()) if parent else candidate_rules(terms, docs)
        matches = []
        for key in keys:
            rule = by_key[key]
            originals = rule["discovery_examples"]
            root_terms = rule["branches"][0]
            if parent:
                parent_terms = set(case["recovered_parent_terms"])
                attested = next((branch for branch in rule["branches"] if set(branch) == parent_terms), None)
                if attested is None:
                    continue
                root_terms = attested
                shared = bridge(root_terms, terms, case["recovered_parent_examples"])
            else:
                # An ordinary attachment still requires a direct link to the
                # original branch. Only a witnessed follow-up names its parent.
                shared = bridge(root_terms, terms, [*originals, *docs])
            if len(shared) < 2:
                continue
            if len(root_terms) == 1 and not any(
                not any(in_passage(terms, part) for part in local_use_passages(doc))
                for doc in originals
            ):
                continue
            matches.append((len(shared), rule["key"], rule, shared))

        if matches:
            _, _, rule, shared = max(matches, key=lambda item: (item[0], item[1]))
            if set(terms) in [set(branch) for branch in rule["branches"]]:
                continue
            rule.setdefault("branch_roles", ["primary", *(["variant"] * (len(rule["branches"]) - 1))])
            rule["branches"].append(terms)
            rule["branch_channels"].append(scopes[0])
            rule["branch_roles"].append("derivative")
            rule["candidate_keys"].append(case["key"])
            rule["cluster_ids"] = sorted(set(rule["cluster_ids"]) | set(case["clusters"]))
            rule["sources"] = sorted(set(rule["sources"]) | set(case["sources"]))
            relation = {"text": case["name"], "terms": terms, "role": "derivative",
                        "source_groups": len(shared), "examples": shared[:2]}
            if parent:
                relation.update(parent_key=parent, parent_terms=case["recovered_parent_terms"])
            rule["aliases"].append(relation)
        elif parent:
            continue
        else:
            rule = {"key": case["key"], "name": " / ".join(terms), "branches": [terms], "branch_channels": scopes,
                    "branch_roles": ["primary"], "candidate_keys": [case["key"]], "sources": case["sources"],
                    "status": "candidate", "witnesses": [], "discovery_examples": [], "aliases": [],
                    "cluster_ids": case["clusters"], "broad_anchors": {}}
            rules.append(rule)
        for cue in terms:
            if cue in background:
                rule["broad_anchors"][cue] = sorted(background[cue])
        rule["discovery_examples"].extend(docs)
        fractions, totals = classification_fractions(rule["branches"], rule["branch_channels"], estimated_matches,
                                                      classification_target)
        previous = rule.get("classification_fraction", {})
        sampling_summary["sampled_rule_carriers"] += len(fractions) - len(previous)
        if not matches:
            sampling_summary["estimated_archive_match_bvs"] += round(sum(totals.values()))
            sampling_summary["estimated_classifier_sample_bvs"] += round(sum(
                min(classification_target, n) for n in totals.values()
            ))
        rule["classification_fraction"] = fractions
        if matches:
            parent_index[case["key"]].add(rule["key"])
            index_originals(rule, docs)
        else:
            register(rule)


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
    primary_cases = list(witnessed_primary_cases(run, reviewed["cases"]))
    print(f"Discovery proof admission retained {len(primary_cases):,} primary cues", flush=True)
    recovered = recover_late_joint_cases(run, primary_cases, reviewed["candidate_disposition"], processed)
    rules.extend(automatic_rules(run, chain(primary_cases, recovered), processed, unresolved, sampling_summary))
    if recovered:
        recovered_by_key = {case["key"]: case for case in recovered}
        before_followup = len(supplements)
        for rule in rules:
            for key in rule["candidate_keys"]:
                case = recovered_by_key.get(key)
                if case is not None:
                    supplements.append({field: case[field] for field in (
                        "key", "name", "sources", "attention", "sample_adoption_groups", "observed_use_groups",
                        "reviewed_excerpts", "status", "reason",
                    )})
        print(f"Context follow-up: {len(supplements) - before_followup:,} derivatives supplied with independent originals", flush=True)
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


TRIAGE_REVISION = "bound-joint-use-v2"
PERSONAL_USE = re.compile(
    r"(?:我|我们|本人)(?:亲自|特地|专门|第一次|终于|今天|昨天|这次|已经)?"
    r"(?:去了|去过|买了|做了|跳了|唱了|试了|体验了|参加了|复刻了)|(?:参赛记录|体验日记|打卡实录|制作实录)"
)


def json_array_records(path, field, metadata=None, *, include_head=True, include_tail=True, object_pairs_hook=None):
    """Read one compact JSON array incrementally, retaining surrounding metadata on request."""
    marker = re.compile(rf'"{re.escape(field)}"\s*:\s*\[')
    chunk_size = 1 << 20
    decoder = json.JSONDecoder(object_pairs_hook=object_pairs_hook)
    with path.open(encoding="utf-8") as stream:
        buffer = stream.read(chunk_size)
        while (match := marker.search(buffer)) is None:
            part = stream.read(chunk_size)
            if not part:
                raise ValueError(f"{path.name} has no {field} array")
            if metadata is not None and include_head:
                raise ValueError(f"{path.name} has an unexpected {field} header")
            buffer = buffer[-128:] + part
        if metadata is not None and include_head:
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
                    tail = (buffer[position+1:] + stream.read()).lstrip()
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
    if len(branch) == 1 and origin != "supplement" and doc.get("candidate") != primary:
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
    if len(branch) > 1:
        body = "\n".join(part for part in local_use_passages(row) if branch_in_passage(branch, part))
    else:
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
        if len(branch) > 1 and row.get("joint_use"):
            reason = row["joint_use"]
        elif production:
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


def frozen_documentary_inputs(branches, docs):
    """Route original documents before the exact documentary checks."""
    if len(branches) * len(docs) <= 1024:
        for branch, (terms, scope) in enumerate(branches):
            for doc in docs:
                yield branch, terms, scope, doc
        return

    from processing.trend_association import COPY_RELATIONS

    singleton_routes, compound_routes = defaultdict(list), defaultdict(list)
    cue_counts = Counter(cue for terms, _ in branches if len(terms) > 1 for cue in terms)
    matcher = make_automaton(sorted(cue_counts))
    for branch, (terms, scope) in enumerate(branches):
        if len(terms) == 1:
            for channel in scope:
                singleton_routes[channel, terms[0]].append(branch)
        else:
            pivot = min(terms, key=lambda cue: (cue_counts[cue], -len(cue), cue))
            required = frozenset(terms)
            for channel in scope:
                compound_routes[channel, pivot].append((branch, required))
    compound_channels = {channel for channel, _ in compound_routes}

    routed = [[] for _ in branches]
    for doc in docs:
        channel = doc["channel"]
        if doc.get("source_relation") in COPY_RELATIONS or not doc.get("source_group"):
            continue
        for branch in singleton_routes.get((channel, doc.get("candidate")), ()):
            routed[branch].append(doc)
        if channel not in compound_channels:
            continue
        # Video descriptions include the lines eligible for production credit.
        # A union of literal hits is sufficient for screening; the receipt
        # still requires a same-passage match, boundaries, and observed use.
        cues = {
            cue for passage in local_use_passages(doc)
            for _, (_, cue) in matcher.iter(re.sub(REPLAY_URL, " ", normalized(passage)))
        }
        for pivot in cues:
            for branch, required in compound_routes.get((channel, pivot), ()):
                if required <= cues:
                    routed[branch].append(doc)

    for branch, ((terms, scope), originals) in enumerate(zip(branches, routed, strict=True)):
        for doc in originals:
            yield branch, terms, scope, doc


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


LEGACY_CASES_START = b'"cases":['
LEGACY_CASES_RECORD = re.compile(rb'\{"key":"(L[0-9a-f]{16})","name":|\],"candidate_disposition":\[')
REVIEW_CASE_SCAN_BYTES = 8 << 20


def selected_review_records(path, wanted, metadata):
    """Decode only requested keys in the large compact legacy writer's case array."""
    if path.stat().st_size >= REVIEW_STREAM_BYTES:
        with path.open("rb") as stream:
            buffer = stream.read(REVIEW_CASE_SCAN_BYTES)
            start = buffer.find(LEGACY_CASES_START)
            position = start + len(LEGACY_CASES_START)
            first = LEGACY_CASES_RECORD.match(buffer, position) if start != -1 else None
            if first is not None and first[1] is not None:
                header = json.loads(buffer[:start].rstrip().rstrip(b",") + b"}")
                if "review_counts" not in header and "classifier" not in header:
                    legacy_review_trailer(path)
                    metadata.update(header)
                    requested = {key.encode() for key in wanted}
                    selected = None
                    while True:
                        for marker in LEGACY_CASES_RECORD.finditer(buffer, position):
                            if selected is not None:
                                yield json.loads(buffer[selected:marker.start()].rstrip(b",\r\n\t "))
                            if marker[1] is None:
                                return
                            selected = marker.start() if marker[1] in requested else None
                            position = marker.end()
                        # The compact writer's row and array markers fit in 64 bytes.
                        trim = selected if selected is not None else max(position, len(buffer) - 64)
                        more = stream.read(REVIEW_CASE_SCAN_BYTES)
                        if not more:
                            raise ValueError(f"Incomplete cases array in {path.name}")
                        buffer = buffer[trim:] + more
                        if len(buffer) > 32 << 20:
                            raise ValueError(f"One cases record exceeds 32 MiB in {path.name}")
                        position = max(0, position - trim)
                        if selected is not None:
                            selected -= trim

    for case in json_array_records(path, "cases", metadata, include_tail=False):
        if case["key"] in wanted:
            yield case


def triage(run):
    """In-place evidence admission for a completed frozen candidate ledger."""
    from processing.trend_association import use_training_revision

    target = run.work / "frozen_rules.json"
    review = run.work / "review_inputs.json"
    meta, review_meta = {}, {}
    entries, plans, related_branches = [], defaultdict(list), {}
    proofs = defaultdict(lambda: defaultdict(dict))
    score_sources = defaultdict(set)
    legal_alias_roles = {"variant", "specific_use", "derivative"}

    def observe(index, receipt):
        register_documentary_route(proofs[index], receipt)
        if receipt is not None and receipt["score_backed"]:
            score_sources[index].add(receipt["source_group"])

    def observe_original(index, branch, terms, scope, doc, origin):
        if not doc.get("release_witness") and len(proofs[index].get(branch, ())) >= 2:
            return
        observe(index, documentary_receipt(doc, terms, scope, branch, origin))

    for index, rule in enumerate(json_array_records(target, "rules", meta)):
        scopes = rule.get("branch_channels") or [rule.get("channels") or CHANNELS for _ in rule["branches"]]
        branches = [(tuple(terms), frozenset(scope)) for terms, scope in zip(rule["branches"], scopes, strict=True)]
        entries.append((rule["key"], rule["name"], rule["status"], tuple(rule.get("cluster_ids", ())), branches))
        directly_related = {rule["name"], *(item["text"] for item in rule.get("aliases", ())
                           if item["role"] in legal_alias_roles and item.get("source_groups", 0) >= 2)}
        related_branches[index] = {branch for branch, (terms, _) in enumerate(branches)
                                   if len(terms) > 1 or terms[0] in directly_related}
        for branch, (terms, scope) in enumerate(branches):
            plans[term_key(terms[0])].append((index, branch, terms, scope))
            if len(terms) > 1:
                plans[term_key(CONTEXT_JOIN.join(sorted(terms)))].append((index, branch, terms, scope))
        for branch, terms, scope, doc in frozen_documentary_inputs(branches, rule.get("discovery_examples", ())):
            observe_original(index, branch, terms, scope, doc, "frozen_discovery")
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
    for case in selected_review_records(review, plans, review_meta):
        for index, branch, terms, scope in plans.get(case["key"], ()):
            for doc in case["examples"]:
                observe_original(index, branch, terms, scope, doc, "reviewed_discovery")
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
        self.replay_lookups = {}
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


class ReplayLookup:
    """Static per-carrier tables and extraction expression for archival batches."""

    def __init__(self, branches):
        cues = sorted(set(branches["anchor"]) | set(branches["_literals"].explode().drop_nulls()))
        self.extract = pl.col("value").str.extract_many(cues, overlapping=True).list.unique().alias("_found")
        self.simple = branches.filter(pl.col("_guard").is_null()).drop("_guard", "_literals")
        conditional = branches.filter(pl.col("_guard").is_not_null()).with_row_index("_route")
        routes = defaultdict(lambda: defaultdict(list))
        empty = frozenset()
        for route, anchor, guard, literals in conditional.select("_route", "anchor", "_guard", "_literals").iter_rows():
            remaining = frozenset(literals) - {guard} if len(literals) > 1 else empty
            routes[anchor][guard].append((route, remaining))
        self.routes_by_anchor = {anchor: (frozenset(guards), guards) for anchor, guards in routes.items()}
        self.conditional = conditional.drop("_guard", "_literals")

    def is_empty(self):
        return self.simple.is_empty() and self.conditional.is_empty()


def replay_index(matcher, channel):
    cached = getattr(matcher, "replay_lookups", None)
    if cached is not None and channel in cached:
        return cached[channel]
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
            query_records.append({
                "key": rule["key"], "branch": number, "anchor": branch[0], "_literals": branch[1:],
                "anchor_pattern": literal_pattern(branch[0]),
                "left_word": branch[0][0].isascii() and branch[0][0].isalnum(),
                "right_word": branch[0][-1].isascii() and branch[0][-1].isalnum(),
                "required": [literal_pattern(term) for term in branch[1:]],
                "multi": len(rule["branches"]) > 1,
                "classification_limit": round(rule.get("classification_fraction", {}).get(channel, 1) * (1 << 32)),
            })
    frequency = Counter(term for row in query_records for term in row["_literals"])
    for row in query_records:
        row["_guard"] = min(row["_literals"], key=lambda term: (frequency[term], -len(term), term), default=None)
    lookup = ReplayLookup(pl.DataFrame(query_records, schema={
        "key": pl.String, "branch": pl.Int32, "anchor": pl.String, "anchor_pattern": pl.String,
        "_guard": pl.String, "_literals": pl.List(pl.String),
        "left_word": pl.Boolean, "right_word": pl.Boolean, "required": pl.List(pl.String),
        "multi": pl.Boolean, "classification_limit": pl.UInt64,
    }))
    if cached is not None:
        cached[channel] = lookup
    return lookup


def anchor_hits(frame, lookups):
    if lookups.is_empty():
        return None
    observed = frame.select("_document", lookups.extract)
    direct = observed.explode("_found").rename({"_found": "anchor"}).join(lookups.simple, on="anchor")
    if lookups.conditional.is_empty():
        return frame.join(direct, on="_document")

    # Keep one cue set per document and emit only routes whose literals are all present.
    documents, branches = [], []
    for document, found in observed.iter_rows():
        if not found:
            continue
        present = set(found)
        for anchor in found:
            plan = lookups.routes_by_anchor.get(anchor)
            if plan is None:
                continue
            guards, choices = plan
            for guard in guards & present:
                for route, remaining in choices[guard]:
                    if remaining <= present:
                        documents.append(document)
                        branches.append(route)
    matches = pl.DataFrame({"_document": documents, "_route": branches},
                          schema={"_document": frame.schema["_document"], "_route": pl.UInt32})
    conditional = matches.join(lookups.conditional, on="_route").select(direct.columns)
    return frame.join(pl.concat([direct, conditional]), on="_document")


def contextual_hits(data, span):
    simple = data.filter(pl.col("required").list.len() == 0)
    # Most Chinese literal anchors need no second boundary check.
    direct = simple.filter(~(pl.col("left_word") | pl.col("right_word"))
                           | pl.col("value").str.contains(pl.col("anchor_pattern")))
    conditional = data.filter(pl.col("required").list.len() > 0)
    if conditional.is_empty():
        return direct
    ordinary_cols = conditional.columns
    fields = (conditional.with_columns(pl.col("value").str.split("\n").alias("field"))
              .explode("field").filter(pl.col("field").str.contains(pl.col("anchor"), literal=True)))
    # Every unrestricted anchor sees the whole short field, regardless of its offset.
    short_field = (~(pl.col("left_word") | pl.col("right_word"))
                   & (pl.col("field").str.len_chars() <= span)).fill_null(False)
    full_fields = fields.filter(short_field).select(*ordinary_cols, pl.col("field").alias("nearby"))
    windows = (
        fields.filter(~short_field).with_columns(pl.col("field").str.split(pl.col("anchor")).alias("pieces"))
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
        .select(*ordinary_cols, "nearby")
    )
    fields = pl.concat([full_fields, windows]).with_row_index("_occurrence")
    one_qualifier = pl.col("required").list.len() == 1
    actual = fields.filter(one_qualifier & pl.col("nearby").str.contains(pl.col("required").list.first()))
    multiple = fields.filter(~one_qualifier)
    if not multiple.is_empty():
        valid = multiple.explode("required").with_columns(
            pl.col("nearby").str.contains(pl.col("required")).alias("_has")
        ).filter(pl.col("_has").all().over("_occurrence") & pl.col("_has")).select("_occurrence").unique()
        actual = pl.concat([actual, multiple.join(valid, on="_occurrence", how="semi")])
    actual = actual.select(ordinary_cols)
    # Occurrences and overlapping text fields only count once per rule branch.
    actual = actual.unique(subset=["_document", "key", "branch"])
    return pl.concat([direct, actual], how="vertical_relaxed")


def replay_hits(numbered, channel, lookup, span):
    text = pl.col("text")
    if channel == "comment":
        text = text.str.replace(REPLY_PREFIX, "")
    found = anchor_hits(numbered.select(
        "_document", normalize(text).str.replace_all(REPLAY_URL, " ").alias("value"),
    ), lookup)
    if found is None or found.is_empty():
        return found
    return contextual_hits(found, span)


def estimate_replay_sampling(run, rules, *, months=None):
    """Estimate union attention from discovery reservoirs for the replay draw only."""
    spec = run.cfg["discovery"]["evidence"]
    target = spec.get("classification_match_target", 100 * run.cfg["propagation"]["min_adoption_families"])
    months = list(run.months if months is None else months)
    matcher = Rules(list(rules), spec["context_chars"])
    lookups = {channel: replay_index(matcher, channel) for channel in CHANNELS}
    strata = reservoir_key()
    estimates, matches, coverage = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for month in months if matcher.records else ():
        reservoir = pl.read_parquet(run.corpus / f"{month}.lexical.parquet",
                                    columns=["bvid", "region", "channel", "week", "text"])
        exposure = (pl.scan_parquet(run.corpus / f"{month}.exposure.parquet").with_columns(sample_week())
                    .group_by(strata).agg(pl.col("n").sum()).collect())
        denominators = reservoir.group_by(strata).agg(pl.col("bvid").n_unique().alias("sample_bvs"))
        weights = exposure.join(denominators, on=strata).with_columns(
            (pl.col("n") / pl.col("sample_bvs")).alias("weight"),
        )
        for channel, n in exposure.group_by("channel").agg(pl.col("n").sum()).iter_rows():
            coverage[channel]["observed_bv_days"] += n
        for channel, n, size in weights.group_by("channel").agg(pl.col("n", "sample_bvs").sum()).iter_rows():
            coverage[channel].update(covered_bv_days=n, sampled_bvs=size)
        for channel, lookup in lookups.items():
            if lookup.is_empty():
                continue
            numbered = reservoir.filter(pl.col("channel") == channel).with_row_index("_document")
            found = replay_hits(numbered, channel, lookup, matcher.context)
            if found is None or found.is_empty():
                continue
            # A sampled BV contributes once per stratum even if several
            # branches or separate original text fields match the rule.
            union = (found.select("_document", "key").join(numbered.select("_document", "bvid", *strata),
                                                          on="_document")
                     .group_by("key", *strata).agg(pl.col("bvid").n_unique().alias("matched_bvs")))
            totals = (union.join(weights.select(*strata, "weight"), on=strata)
                      .with_columns((pl.col("matched_bvs") * pl.col("weight")).alias("estimate"))
                      .group_by("key").agg(pl.col("matched_bvs", "estimate").sum()))
            for key, n, estimate in totals.iter_rows():
                matches[key][channel] += n
                estimates[key][channel] += estimate
    return {"months": months, "classification_target": target, "coverage": dict(coverage),
            "rules": {row["key"]: {"sample_match_bvs": dict(matches[row["key"]]),
                                    "estimated_match_bv_days": dict(estimates[row["key"]]),
                                    "classification_fraction": classification_draw(estimates[row["key"]], target)}
                      for row in matcher.records}}


def local_use_passages(row):
    if row["channel"] == "video":
        return [row.get("title") or "", *(row.get("description") or "").splitlines()]
    return [re.sub(REPLY_PREFIX, "", row["text"])]


def branch_in_normalized_passage(terms, value, span):
    for match in documentary_pattern(terms[0]).finditer(value):
        nearby = value[max(0, match.start() - span):match.end() + span]
        if all(documentary_pattern(cue).search(nearby) for cue in terms[1:]):
            return True
    return False


def branch_in_passage(terms, passage, span=100):
    return branch_in_normalized_passage(terms, re.sub(REPLAY_URL, " ", normalized(passage)), span)


def joint_use(row, terms, prediction, release_threshold):
    """Support a learned adoption only when the complete use is in the original body."""
    from processing.trend_association import (
        ATTENTION_ONLY, CHANGE_TARGET, CLIP, COPY_RELATIONS, OWN_PRODUCTION, PRODUCTION_CREDIT, REACTION,
    )

    title = normalized(row.get("title") or "")
    passages = [normalized(part) for part in local_use_passages(row) if branch_in_passage(terms, part)]
    passages = [passage for passage in passages if not ATTENTION_ONLY.search(passage)]
    if not passages or CLIP.search(title) or row.get("source_relation") in COPY_RELATIONS:
        return {**prediction, "label": "watching", "active": False, "release_witness": False,
                "use_evidence": ""}
    original_context = "\n".join(passages)
    notes = normalized(row.get("description") or "") if row["channel"] == "video" else ""
    authored = OWN_PRODUCTION.search(original_context) or (
        row["channel"] == "video" and
        (PRODUCTION_CREDIT.search(notes) or OWN_PRODUCTION.search(notes))
    )
    transfer = CHANGE_TARGET.search(original_context)
    if authored or transfer:
        basis = "组合用法出现在制作原文或迁移到新场景的表达中"
        return {**prediction, "label": "participation" if authored else "active_reuse",
                "active": True, "use_evidence": basis, "joint_use": basis}
    if REACTION.search(original_context) and not prediction.get("use_evidence"):
        return {**prediction, "label": "watching", "active": False, "release_witness": False}
    if prediction["active"] and (prediction.get("use_evidence") or (
        release_threshold is not None and prediction["score"] >= release_threshold
    )):
        basis = prediction.get("use_evidence") or "采用模型识别出局部原文中的组合用法"
        return {**prediction, "use_evidence": basis, "joint_use": basis}
    return prediction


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


def predict_replay_adoption(model, rows, rules, document_ids=None):
    """Score source-enriched occurrences for replay and reference readback."""
    from processing.trend_association import evidence_basis

    predictions = [None] * len(rows)
    by_focus = defaultdict(list)
    branches = [rules[row["key"]]["branches"][row["branch"]] for row in rows]
    for i, (row, terms) in enumerate(zip(rows, branches, strict=True)):
        rule = rules[row["key"]]
        direct_attention = rule["status"] not in {"adoption", "candidate"}
        basis = evidence_basis(row) if not direct_attention else ""
        if basis and row["channel"] == "video":
            title = normalized(row.get("title") or "")
            direct_attention = any(normalized(term) in title for term in rule.get("original_attention_title", ()))
        if direct_attention or (len(terms) == 1 and not basis):
            predictions[i] = {"label": "watching" if direct_attention else "insufficient", "active": False,
                              "score": 0.0, "release_witness": False, "use_evidence": ""}
        else:
            document = i if document_ids is None else document_ids[i]
            by_focus[document, row["candidate"]].append(i)
    groups = iter(by_focus.values())
    while batch := list(islice(groups, 2048)):
        for indices, prediction in zip(batch, model.predict([rows[part[0]] for part in batch]), strict=True):
            for i in indices:
                predictions[i] = prediction
    for row, terms, prediction in zip(rows, branches, predictions, strict=True):
        classifier_label = prediction["label"]
        if len(terms) > 1:
            prediction = joint_use(row, terms, prediction, model.release_threshold)
            if prediction["active"] and not prediction.get("joint_use"):
                prediction = {**prediction, "label": "insufficient", "active": False, "release_witness": False}
        yield {**replay_verdict(row, rules[row["key"]], prediction), "classifier_label": classifier_label}


def replay(run, month, matcher, model, *, capture=None, output_folder=None, retain_single_branch_hits=False):
    """Replay the exact routes and optionally deliver each sampled original batch.

    capture(month, rows) receives source-enriched originals before classification.
    A model-free replay writes attention and sampled families to a separate folder.
    """
    from pyarrow.parquet import ParquetWriter

    cached = run.work / "matched"
    folder = cached if output_folder is None else Path(output_folder)
    if model is None and folder.resolve() == cached.resolve():
        raise ValueError("Model-free replay requires a separate matched folder")

    proof = defaultdict(dict)
    interactions, _ = run.interaction_month(month)
    hosts = None
    interaction_sources = {}
    batch_rows = run.runtime["local"].get("replay_batch_rows", run.runtime["batch_rows"])
    batches = ((part, channel) for rows, channel in rows_for_run(run, month, interactions)
               for part in rows.iter_slices(batch_rows))
    depth = interaction_depth(interactions.filter(~pl.col("reference"))).drop("messages")
    lookups = {channel: replay_index(matcher, channel) for channel in CHANNELS}
    rules = {row["key"]: row for row in matcher.records}
    size = min(run.cfg["discovery"]["evidence"]["examples_per_query"],
               3 * run.cfg["propagation"]["min_holdout_families"])
    count_keys = ["key", *DEPTH_STRATUM]
    group_keys = ["key", "bvid", *DEPTH_STRATUM]
    folder.mkdir(parents=True, exist_ok=True)
    family_path = folder / f"{month}.families.parquet"
    adopted_path = folder / f"{month}.adopted.parquet"
    temporary_family = family_path.with_suffix(".tmp")
    temporary_adopted = adopted_path.with_suffix(".tmp")
    temporary_attention = folder / f"{month}.attention.tmp"
    temporary_video_attention = folder / f"{month}.video_attention.tmp"
    temporary_branches = folder / f"{month}.branches.tmp"
    attention_schema = {key: COUNT_SCHEMA[key] if key in COUNT_SCHEMA else pl.String for key in group_keys}
    video_count_schema = {**{key: attention_schema[key] for key in count_keys}, "c": pl.UInt64}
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
          ParquetWriter(temporary_video_attention, pl.DataFrame(schema=video_count_schema).to_arrow().schema,
                        compression="zstd") as video_attention,
          ParquetWriter(temporary_branches, pl.DataFrame(schema=branch_schema).to_arrow().schema,
                        compression="zstd") as branch_attention):
        for raw, channel in batches:
            lookup = lookups[channel]
            if raw.is_empty() or lookup.is_empty():
                continue
            raw = raw.filter(~pl.col("reference"))
            if channel != "video":
                raw = raw.unique(subset=["bvid", "date", "text"])
            numbered = raw.with_row_index("_document")
            found = replay_hits(numbered, channel, lookup, matcher.context)
            if found is None or found.is_empty():
                continue
            found = found.select("_document", "key", "branch", "multi", "classification_limit").join(
                numbered.select("_document", "bvid", "date", "region", "channel", "reference", "holdout"),
                on="_document", maintain_order="left",
            )
            if channel == "video":
                found = found.with_columns(pl.lit(0, dtype=pl.UInt8).alias("depth"))
            else:
                found = (found.join(depth, on=["bvid", "date", "region", "channel", "holdout"], how="left")
                         .with_columns(pl.col("depth").fill_null(0)))
            bv_days = found.select(group_keys).unique()
            if channel == "video":
                # A canonical video BV occurs in only one raw batch.
                batch_counts = bv_days.group_by(count_keys).agg(pl.len().cast(pl.UInt64).alias("c"))
                video_attention.write_table(batch_counts.to_arrow())
            else:
                attention.write_table(bv_days.to_arrow())
            shared = (found if retain_single_branch_hits else found.filter(pl.col("multi")))
            shared = shared.select(*group_keys, "branch")
            if not shared.is_empty():
                branch_attention.write_table(shared.unique().sort("key", "bvid", "branch").to_arrow())
            # Cohort assignment and this inclusion draw use different seeds.
            # Every branch of a phenomenon uses the same draw within a channel.
            found = found.filter(
                pl.col("bvid").hash(seed=run.cfg["split"]["seed"] + 97) % (1 << 32) < pl.col("classification_limit")
            ).unique(subset=["key", "_document", "branch"])
            if found.is_empty():
                continue
            if channel != "video" and hosts is None:
                hosts = host_context(run, interactions["bvid"].unique())
            contexts = hosts if channel != "video" else {}
            text_fields = ["text", "title", "description", "tags", "topic"] if channel == "video" else ["text"]
            docs = (found.join(numbered.select("_document", *text_fields), on="_document", maintain_order="left")
                    .select("_document", "key", "bvid", "date", "region", "channel", "depth", "reference", "holdout",
                            "branch", *text_fields).to_dicts())
            source_cache = interaction_sources if channel != "video" else {}
            document_ids = []
            for row in docs:
                document_ids.append(row.pop("_document"))
                row.update(contexts.get(row["bvid"], {}))
                rule = rules[row["key"]]
                row["candidate"] = representative_cue(rule["branches"][row["branch"]])
                bv = row["bvid"]
                if bv not in source_cache:
                    source_cache[bv] = source_info(row)
                source = source_cache[bv]
                row.update(this_candidate_source(row, source) if channel != "video" else source)
                row["cohort"] = "holdout" if row["holdout"] else "discovery"
            family_rows = [{key: row[key] for key in family_schema} for row in docs]
            families.write_table(pl.DataFrame(family_rows, schema=family_schema).unique().to_arrow())
            if capture is not None:
                capture(month, docs)
            if model is None:
                continue

            adopted_parts = []
            for row, verdict in zip(docs, predict_replay_adoption(model, docs, rules, document_ids), strict=True):
                row.update(verdict)
                review = next((item for item in rules[row["key"]]["witnesses"]
                               if row["bvid"] == item["bvid"] and item["quote"] in row["text"]), None) if rules[row["key"]]["status"] == "adoption" else None
                if review and not row["holdout"] and not row["reference"] and row["source_relation"] != "mechanical":
                    row.update(label="adoption", active=True)
                cohort = row["cohort"]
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
            if adopted_parts:
                adopted = pl.DataFrame(adopted_parts, schema=adoption_schema).unique()
                total_adopted += adopted.height
                adoptions.write_table(adopted.to_arrow())
    temporary_family.replace(family_path)
    temporary_adopted.replace(adopted_path)
    interaction_counts = (pl.scan_parquet(temporary_attention).select(group_keys).unique().group_by(count_keys)
                          .agg(pl.len().cast(pl.UInt64).alias("c")))
    video_counts = pl.scan_parquet(temporary_video_attention).group_by(count_keys).agg(pl.col("c").sum())
    counts = pl.concat([video_counts, interaction_counts]).sort("key", "date").collect(engine="streaming")
    write_parquet(folder / f"{month}.parquet", counts)
    temporary_attention.unlink()
    temporary_video_attention.unlink()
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


def matched_examples(run, month, *, keys=None, cohort=None):
    leading_key = re.compile(r'^\{"key":"(L[0-9a-f]{16})",') if keys is not None else None
    cohort_marker = f'"cohort":"{cohort}"' if cohort is not None else None
    with gzip.open(run.work / "matched" / f"{month}.json.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            if cohort_marker is not None and cohort_marker not in line:
                continue
            match = leading_key.match(line) if leading_key is not None else None
            if match is not None and match[1] not in keys:
                continue
            row = json.loads(line)
            if keys is None or row["key"] in keys:
                yield row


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


def iter_narrow_recheck(run, replacements, *, months=None, periods=None):
    """Yield exact matches on the existing sampled BV frame, with optional candidate date ranges.

    replacements maps (rule key, old branch index) to the stricter branch terms.
    periods maps each requested rule key to inclusive (start, end) pairs as ISO dates or dates.
    The sampled frame excludes reference rows, as in the original replay.
    """
    if not replacements:
        return
    checks = {(key, branch): f"{key}/{branch}" for key, branch in replacements}
    matcher = Rules([{"key": checks[pair], "branches": [terms]} for pair, terms in replacements.items()],
                    run.cfg["discovery"]["evidence"]["context_chars"])
    wanted = pl.DataFrame(list(replacements), schema={"key": pl.String, "branch": pl.Int64}, orient="row")
    if periods is not None:
        ranges = [(key, date.fromisoformat(str(start)), date.fromisoformat(str(end)))
                  for key, bounds in periods.items() for start, end in bounds]
    row_keys = ["bvid", "date", "channel"]

    @lru_cache(maxsize=4096)
    def matching_rules(text, channel):
        return matcher.check(normalized(text), channel)[0]

    for month in run.months if months is None else months:
        selected = wanted
        if periods is not None:
            spans = [(key, start, end) for key, start, end in ranges if str(start)[:7] <= month <= str(end)[:7]]
            if not spans:
                continue
            scope = pl.DataFrame(spans, schema={"key": pl.String, "_start": pl.Date, "_end": pl.Date}, orient="row")
            selected = wanted.join(scope.select("key").unique(), on="key", how="semi")
        if selected.is_empty():
            continue
        families = (
            pl.scan_parquet(run.work / "matched" / f"{month}.families.parquet")
            .filter(pl.col("key").is_in(selected["key"].unique().implode()))
            .join(selected.lazy(), on=["key", "branch"], how="semi")
        )
        if periods is not None:
            families = (families.join(scope.lazy(), on="key", how="inner")
                        .filter(pl.col("date").is_between(pl.col("_start"), pl.col("_end")))
                        .drop("_start", "_end"))
        sampled = families.unique().with_columns(run.reference()).collect(engine="streaming")
        if sampled.is_empty():
            continue

        matched = {channel: [] for channel in CHANNELS}
        for video in (True, False):
            candidates = sampled.filter(pl.col("channel").eq("video") == video)
            if candidates.is_empty():
                continue
            eligible = (pl.col("bvid").is_in(candidates["bvid"].unique().implode())
                        & pl.col("date").is_between(candidates["date"].min(), candidates["date"].max()))
            if video:
                original = run.videos(month, context=True).filter(eligible).select(
                    *row_keys, "text", "title", "description", "tags", "topic"
                )
            else:
                original = usable(run.interactions(month).filter(
                    eligible & (pl.col("date") >= pl.col("published"))
                )).select(*row_keys, "text")
            joined = original.join(candidates.lazy(), on=row_keys, how="inner").collect(engine="streaming")
            for row in joined.iter_rows(named=True):
                pair = row["key"], row["branch"]
                if checks[pair] not in matching_rules(row["text"], row["channel"]):
                    continue
                row["candidate"] = replacements[pair][0]
                row["cohort"] = "reference" if row["reference"] else ("holdout" if row["holdout"] else "discovery")
                matched[row["channel"]].append(row)

        interaction_matches = [row for channel in CHANNELS[1:] for row in matched[channel]]
        if interaction_matches:
            hosts = host_context(run, {row["bvid"] for row in interaction_matches})
            for row in interaction_matches:
                row.update(hosts.get(row["bvid"], {}))
        yield month, [*matched["video"], *interaction_matches]


def replay_revision(frozen, classifier):
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True)
    for chunk in encoder.iterencode([REPLAY_REVISION, frozen, classifier]):
        digest.update(chunk.encode())
    return digest.hexdigest()


def start_replay_worker(model, records, community, work):
    from processing.trend_semantic import load_community

    global REPLAY_WORKER
    run = Run("full")
    configure_text_cache(run)
    if community:
        model.features.community = load_community(run)
    run.work = work
    model.body = ArchiveTfidf(model.body)
    model.host = ArchiveTfidf(model.host)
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
        workers = min(run.runtime["local"].get("replay_workers", 2), len(months))
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=start_replay_worker,
                                 initargs=(worker, matcher.records, community, run.work)) as pool:
            for future in as_completed([pool.submit(replay_worker, month) for month in months]):
                yield future.result()
        return
    for month in months:
        replay(run, month, matcher, model)
        yield month


MOTIF_REPLAY_METHOD = "motif_model_free_v1"
MOTIF_PACKET_SIZE = 6
MOTIF_ORIGINAL_FIELDS = ("key", "bvid", "date", "region", "channel", "depth", "branch", "source_group",
                         "source_relation", "source_basis", "source_reference", "holdout", "reference", "cohort",
                         "title", "text", "description")


def motif_input_records(folder, records):
    if isinstance(records, str):
        from processing.trend_motif import packets

        yield from packets(folder / records)
    else:
        yield from records


def capture_motif_month(run, month, matcher, folder):
    counts, seen = Counter(), set()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{month}.originals.jsonl.gz"
    partial = path.with_suffix(".tmp")

    def capture(_, rows):
        documents, branches = {}, defaultdict(set)
        for row in rows:
            identity = tuple(row[name] for name in ("key", "bvid", "date", "channel", "text"))
            if identity not in documents or row["branch"] < documents[identity]["branch"]:
                documents[identity] = row
            branches[identity].add(row["branch"])
        for identity, row in documents.items():
            digest = hashlib.blake2s(json.dumps(identity, ensure_ascii=False, default=str).encode(),
                                     digest_size=16).digest()
            if digest in seen:
                continue
            seen.add(digest)
            scope = sorted(branches[identity])
            original = {name: row.get(name) for name in MOTIF_ORIGINAL_FIELDS}
            original.update(branch=scope[0], branch_indices=scope)
            counts[row["key"], row["cohort"]] += 1
            stream.write(json.dumps(original, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")

    try:
        with gzip.open(partial, "wt", encoding="utf-8", compresslevel=1) as stream:
            replay(run, month, matcher, None, output_folder=folder, capture=capture, retain_single_branch_hits=True)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    cohorts = Counter()
    for (_, cohort), count in counts.items():
        cohorts[cohort] += count
    return {"originals": sum(counts.values()), "retained_single_branch_hits": True,
            "packets": sum(math.ceil(count / MOTIF_PACKET_SIZE)
                                                             for count in counts.values()), "cohorts": dict(cohorts)}


def validate_motif(run, motif_input, *, months=None):
    folder = Path(motif_input).resolve()
    manifest_path = folder / "manifest.json"
    manifest = read_json(manifest_path)
    output = (folder / manifest.get("replay_work", ".") / "matched").resolve()
    if folder == run.work.resolve() or output == (run.work / "matched").resolve():
        raise ValueError("Use a separate directory for motif input and fitted results")
    chosen = list(run.months if months is None else months)
    if any(month not in run.months for month in chosen):
        raise ValueError("A requested replay month falls outside the current run")
    rules = list(motif_input_records(folder, manifest["rules"]))
    frozen = {"signature": run.signature, "families": list(motif_input_records(folder, manifest["families"])),
              "rules": rules}
    classifier = {"method": MOTIF_REPLAY_METHOD}
    stamp = replay_revision(frozen, classifier)
    marker = output / "signature.json"
    checkpoint = read_json(marker) if marker.exists() else {}
    same_input = manifest.get("replay_signature") == stamp
    if not same_input:
        estimates = estimate_replay_sampling(run, rules)["rules"]
        rules = [{**rule, "classification_fraction": estimates[rule["key"]]["classification_fraction"]}
                 for rule in rules]
        frozen["rules"] = rules
        stamp = replay_revision(frozen, classifier)
        if manifest.get("replay_signature") != stamp:
            manifest.pop("completed_keys", None)
            manifest.pop("witnesses", None)
        # The manifest exposes the effective sampling scopes used for replay.
        manifest.update(rules=rules, replay_signature=stamp, months=run.months)
        write_json(manifest_path, manifest, compact=True)
    if checkpoint.get("signature") != stamp:
        checkpoint = {"signature": stamp, "classifier": classifier, "months": [], "captures": {}}
    matcher = Rules(rules, run.cfg["discovery"]["evidence"]["context_chars"])
    for month in chosen:
        if month not in checkpoint["months"]:
            capture = capture_motif_month(run, month, matcher, output)
            checkpoint["captures"][month] = capture
            checkpoint["months"].append(month)
            checkpoint["months"].sort()
            write_json(marker, checkpoint, compact=True)
            print(f"Motif replay {month}: {capture['originals']:,} originals, {capture['packets']:,} packets",
                  flush=True)
    return checkpoint


def motif_replay_packets(run, motif_input, *, months=None):
    """Stream occurrence packets with frozen discovery prototypes and local provenance."""
    folder = Path(motif_input).resolve()
    manifest = read_json(folder / "manifest.json")
    matched = folder / manifest.get("replay_work", ".") / "matched"
    checkpoint = read_json(matched / "signature.json")
    if checkpoint["signature"] != manifest["replay_signature"]:
        raise ValueError("Motif rules and matching originals must share a replay signature")
    families = {row["id"]: row for row in motif_input_records(folder, manifest["families"])}
    rules = {row["key"]: row for row in motif_input_records(folder, manifest["rules"])}
    prototypes = {key: list({row["source_group"]: row for row in family["discovery_passages"]}.values())[:2]
                  for key, family in families.items()}
    limit = run.runtime["working_text_chars"]
    span = run.cfg["discovery"]["evidence"]["context_chars"]

    def view(row, branches=()):
        text = row.get("text") or ""
        title = row.get("title") or ""
        description = row.get("description") or ""
        if row["channel"] == "video":
            title = title or text.partition("\n")[0]
            text = "" if text == title or text.startswith(title + "\n") else text
        if len(text) + len(title) + len(description) > limit:
            match = next((original for branch in branches
                          if (original := candidate_original(row, branch, span, limit)) is not None), None)
            if match:
                field, quote = match
                if field == "title":
                    title = quote
                else:
                    text = quote
                    if field == "description":
                        description = ""
        text = text[:limit]
        title = title[:max(0, limit - len(text))]
        description = description[:max(0, limit - len(text) - len(title))]
        return {**row, "title": title, "text": text, "description": description}

    chosen = checkpoint["months"] if months is None else list(months)
    if not chosen:
        return
    prefix = f"motif-replay:{chosen[0]}:{chosen[-1]}"
    pending, lengths = defaultdict(list), Counter()
    examples = {key: [view(row) for row in rows] for key, rows in prototypes.items()}
    number = 0

    def packet(owner):
        nonlocal number
        key, _ = owner
        number += 1
        lengths.pop(owner)
        return {"id": f"{prefix}:{number}", "motif": families[key]["motif"],
                "prototypes": examples[key], "passages": pending.pop(owner)}

    for month in chosen:
        with gzip.open(matched / f"{month}.originals.jsonl.gz", "rt", encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                key = row["key"]
                owner = key, row["cohort"]
                branches = rules[key]["branches"]
                doc = view(row, [branches[index] for index in row["branch_indices"]])
                size = sum(len(doc[field]) for field in ("title", "text", "description")) + 24
                if pending[owner] and (len(pending[owner]) >= 12 or lengths[owner] + size > 7 * limit):
                    yield packet(owner)
                pending[owner].append(doc)
                lengths[owner] += size
    for owner in list(pending):
        yield packet(owner)


def import_motif_verdicts(run, motif_input, verdict_paths, id_map_path):
    """Rejoin model results to local originals and record fully reviewed motifs."""
    from processing.trend_motif import routed_adoption_witnesses

    folder = Path(motif_input).resolve()
    manifest_path = folder / "manifest.json"
    manifest = read_json(manifest_path)
    matched = folder / manifest.get("replay_work", ".") / "matched"
    checkpoint = read_json(matched / "signature.json")
    if (checkpoint["signature"] != manifest["replay_signature"] or manifest["months"] != run.months
            or sorted(checkpoint["months"]) != sorted(run.months)):
        raise ValueError("Motif results require the complete matching replay for the current run")
    records = list(motif_input_records(folder, manifest["rules"]))
    frozen = {"signature": run.signature, "families": list(motif_input_records(folder, manifest["families"])),
              "rules": records}
    if replay_revision(frozen, checkpoint["classifier"]) != checkpoint["signature"]:
        raise ValueError("Motif results do not match the current rules and corpus")
    rules = {row["key"]: row for row in records}
    id_map = read_json(id_map_path)
    mapped = set(id_map.values())
    if len(mapped) != len(id_map):
        raise ValueError("The motif result map contains repeated local packet IDs")

    outcomes = {}
    for path in map(Path, verdict_paths):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise
                    break
                identifier = id_map.get(row["id"])
                if identifier is None:
                    raise ValueError(f"Unmapped motif verdict ID in {path.name}: {row['id']}")
                if not row.get("inference_error") or identifier not in outcomes:
                    outcomes[identifier] = {**row, "id": identifier}

    expected, successful = Counter(), Counter()
    failed = written = 0
    witness_path = folder / "witnesses.jsonl"
    partial = witness_path.with_suffix(".tmp")
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as stream:
            for packet in motif_replay_packets(run, folder):
                identifier = packet["id"]
                mapped.discard(identifier)
                originals = packet["passages"]
                key = originals[0]["key"]
                expected[key] += 1
                verdict = outcomes.get(identifier)
                if verdict is None:
                    continue
                required = set(range(1, len(originals) + 1))
                observations = verdict.get("observations", ())
                adoption_ids = verdict.get("adoption_ids")
                if (verdict.get("inference_error") or len(observations) != len(required)
                        or {row["id"] for row in observations} != required
                        or "relation" not in verdict or adoption_ids is None or not set(adoption_ids) <= required):
                    failed += 1
                    continue
                successful[key] += 1
                for witness in routed_adoption_witnesses(packet, verdict, rules[key]):
                    stream.write(json.dumps(witness, ensure_ascii=False, separators=(",", ":")) + "\n")
                    written += 1
        if mapped:
            raise ValueError(f"The result map refers to {len(mapped):,} packets outside the matching replay")
        completed = {key for key, count in expected.items() if successful[key] == count}
        previous = set(manifest.get("completed_keys", ()))
        if previous - completed:
            manifest["completed_keys"] = sorted(previous & completed)
            write_json(manifest_path, manifest, compact=True)
        partial.replace(witness_path)
        manifest.update(witnesses=witness_path.name, completed_keys=sorted(completed))
        write_json(manifest_path, manifest, compact=True)
    finally:
        partial.unlink(missing_ok=True)
    total = sum(expected.values())
    print(f"Motif verdicts: {sum(successful.values()):,}/{total:,} usable packets, "
          f"{failed:,} failed, {total - len(outcomes):,} missing; "
          f"{len(completed):,} complete motifs and {written:,} routed witnesses", flush=True)
    return {"expected_packets": total, "successful_packets": sum(successful.values()), "failed_packets": failed,
            "missing_packets": total - len(outcomes), "completed_keys": sorted(completed), "witness_rows": written}


def validate(run, *, motif_input=None, months=None):
    if motif_input is not None:
        return validate_motif(run, motif_input, months=months)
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
    parser.add_argument("--lexical-prepass", action="store_true")
    parser.add_argument("--motif-input", type=Path)
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--verdicts", type=Path, nargs="+")
    parser.add_argument("--id-map", type=Path)
    args = parser.parse_args()
    if args.motif_input is not None and (args.stage != "validate" or args.lexical_prepass):
        parser.error("--motif-input is only available for validate")
    if args.months and args.motif_input is None:
        parser.error("--months requires --motif-input")
    if (bool(args.verdicts) != bool(args.id_map)
            or (args.verdicts and (args.motif_input is None or args.months))):
        parser.error("--verdicts and --id-map require --motif-input and a complete replay")
    run = Run(args.preset)
    if args.verdicts:
        import_motif_verdicts(run, args.motif_input, args.verdicts, args.id_map)
    elif args.motif_input is not None:
        validate(run, motif_input=args.motif_input, months=args.months)
    elif args.lexical_prepass:
        if args.stage != "retrieve":
            parser.error("--lexical-prepass is only available for retrieve")
        retrieve(run, lexical_prepass=True)
    else:
        {"retrieve": retrieve, "review-inputs": review_inputs, "draft": freeze,
         "triage": triage, "validate": validate}[args.stage](run)
