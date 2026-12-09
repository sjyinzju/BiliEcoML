"""Nominate distinctive n-grams and naturally bounded expressions."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from itertools import chain, groupby, islice
from multiprocessing import get_context

import ahocorasick
import polars as pl

from processing.trend_corpus import REPLY_PREFIX, Run, exposures, normalize, read_json, write_json
from processing.trend_semantic import HAN, SEPARATORS, URL, configure_text_cache, normalized, word_tokens

CONTEXT_NOMINATION_REVISION = "co-use-v12"

LATIN = re.compile(r"^[a-z\d_.+-]+$")
USABLE = re.compile(r"[\u3400-\u9fff]{2}|[a-z]{2,}|[\u3400-\u9fff][a-z\d]")
# IDs, timings and episode counters carry no usable text on their own.
INDEX = re.compile(r"^(?:[a-z]{0,2}\d{2,}|第[\d一二三四五六七八九十百]+[期集话章节天季]|bv[a-z\d]{8,}|https?[:：].*|www\..*)$")


def admissible(term):
    if not 2 <= len(term) <= 48:
        return False
    if "\n" in term or INDEX.fullmatch(term) or len(set(term)) < 2:
        return False
    return bool(USABLE.search(term))


def make_automaton(terms):
    matcher = ahocorasick.Automaton()
    for i, term in enumerate(terms):
        matcher.add_word(term, (i, term))
    if terms:
        matcher.make_automaton()
    return matcher


def exact_words(matcher, text):
    if not len(matcher):
        return
    for end, (i, term) in matcher.iter(text):
        start = end + 1 - len(term)
        if term[0].isascii() and term[0].isalnum() and start and text[start - 1].isascii() and text[start - 1].isalnum():
            continue
        if term[-1].isascii() and term[-1].isalnum() and end + 1 < len(text) and text[end + 1].isascii() and text[end + 1].isalnum():
            continue
        yield i, start, end + 1


def ngrams(text, spec):
    lower, upper = spec["character_ngrams"]
    word_min, word_max = spec["word_ngrams"]
    terms = set()
    for span in SEPARATORS.split(URL.sub(" ", normalized(text))):
        if not span:
            continue
        tokens = word_tokens(span)
        for size in range(word_min, word_max + 1):
            terms.update("".join(tokens[i:i+size]) for i in range(len(tokens)-size+1))
        if HAN.search(span):
            # Character fragments can recover slang broken by dictionary segmentation.
            for size in (lower, (lower + upper) // 2, upper):
                terms.update(span[i:i+size] for i in range(len(span)-size+1))
    return {term for term in terms if admissible(term)}


def sample_terms(run):
    """Estimate n-gram distinction in weekly, regional and channel samples."""
    months = hashlib.blake2s(",".join(run.months).encode(), digest_size=4).hexdigest()
    path = run.work / f"sample_terms-{months}.json"
    if path.exists():
        old = read_json(path)
        if old["signature"] == run.signature:
            return old["nominees"]
    configure_text_cache(run)
    spec = run.cfg["discovery"]["lexical"]
    nominees = []
    for month in run.months:
        source = pl.read_parquet(run.corpus / f"{month}.lexical.parquet")
        # Interleave all observed strata; repeating a message on a BV does not add support.
        data = source.unique(subset=["region", "channel", "week", "bvid"], maintain_order=True)
        local = defaultdict(Counter)
        frequency = defaultdict(Counter)
        totals = Counter()
        for row in data.iter_rows(named=True):
            channel = row["channel"]
            text = row["text"].split("\n", 1)[0] if channel == "video" else row["text"]
            terms = ngrams(text[:160], spec)
            local[channel, row["region"]].update(terms)
            frequency[channel].update(terms)
            totals[channel] += 1
        supported = defaultdict(dict)
        for (channel, region), counts in local.items():
            background = frequency[channel]
            for term, count in counts.items():
                if count < 2:
                    continue
                global_n = background[term]
                # IDF and a cohesion term discourage generic substrings. Keep
                # collocations from different regions and not just global head terms.
                complement = max(background.get(term[1:], 0), background.get(term[:-1], 0), global_n)
                cohesion = global_n / complement
                score = math.sqrt(count) * math.log1p(totals[channel] / global_n) * (.45 + .55 * cohesion)
                if score >= 9.0 and global_n >= 3 and global_n / totals[channel] < .012:
                    prev = supported[channel].get(term)
                    if prev is None or score > prev[0]:
                        supported[channel][term] = (score, region, global_n)
        for channel, terms in supported.items():
            accepted = []
            postings = defaultdict(list)
            for term, (score, region, count) in sorted(terms.items(), key=lambda item: (-item[1][0], item[0])):
                if any(
                    term in other or other in term
                    for start in {term[:2], term[-2:]}
                    for other, n in postings[start]
                    if min(n, count) >= max(n, count) * .8
                ):
                    continue
                accepted.append({"term": term, "month": month, "channel": channel,
                                 "region": region, "sample_bv": count, "contrast": round(score, 3),
                                 "source": "sample_ngrams"})
                for key in {term[:2], term[-2:]}:
                    postings[key].append((term, count))
            nominees.extend(accepted)
        print(f"N-gram {month}: {data.height:,} sampled BV-docs; {len(nominees):,} accumulated nominations", flush=True)
    write_json(path, {"signature": run.signature, "nominees": nominees})
    return nominees


def clause_observations(run):
    values = pl.concat([
        pl.scan_parquet(run.corpus / f"{month}.clauses.parquet").with_columns(pl.lit(month).alias("month"))
        for month in run.months
    ])
    observed = exposures(run).filter(~pl.col("holdout")).with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("month"),
    )
    video_break = run.cfg["observation"]["video_break"][:7]
    interaction_breaks = [value[:7] for value in run.cfg["observation"]["interaction_collection_boundaries"]]
    regime = (pl.col("month") >= video_break).cast(pl.UInt8)
    for boundary in interaction_breaks:
        regime += ((pl.col("channel") != "video") & (pl.col("month") >= boundary)).cast(pl.UInt8)
    return (values.with_columns(regime.alias("regime")), observed.with_columns(regime.alias("regime")))


def compare_clauses(found, observed, *, months=None, floors=None):
    base = ["channel", "regime"]
    keys = ["term", *base]
    coverage = observed.group_by("month", *base).agg(pl.col("n").sum().alias("exposure"))
    capacity = [pl.col("exposure").sum().alias("regime_n")]
    counts = [pl.col("n").sum().alias("regime_c")]
    if floors is not None:
        coverage = coverage.join(floors, on="month")
        found = found.join(floors, on="month", maintain_order="left")
        capacity.append(pl.col("censor").sum().alias("regime_censor"))
        counts.append(pl.col("censor").sum().alias("observed_censor"))
    available = coverage.group_by(base).agg(capacity)
    history = found.group_by(keys).agg(counts)
    selected = found if months is None else found.filter(pl.col("month").is_in(months))
    order = "left" if floors is not None else None
    merged = (selected.join(coverage.select("month", *base, "exposure"), on=["month", *base], maintain_order=order)
              .join(available, on=base, maintain_order=order).join(history, on=keys, maintain_order=order))
    # The prior adds one possible occurrence per current exposure when the
    # monthly count summary is silent. It is a nomination score, not a zero-filled series.
    expected = (pl.col("regime_c") - pl.col("n") + 1) * pl.col("exposure") / (
        pl.col("regime_n") - pl.col("exposure") + pl.col("exposure") / 3
    )
    burst = (pl.col("n") - expected) / (pl.col("n") + expected + 1).sqrt()
    daily = (pl.col("peak_n") - pl.col("n") / 24) / (pl.col("n") / 24 + pl.col("peak_n")).sqrt()
    repeat = pl.col("days").cast(pl.Float64).log1p()
    info = (pl.col("exposure") / pl.col("n")).log()
    score = pl.max_horizontal(burst, daily * .85) * (1 + info.clip(0, 11) / 15) + repeat
    return merged.with_columns(score.alias("contrast"), expected.alias("background"))


def clause_screen():
    exposure = pl.col("exposure").cast(pl.Float64).log()
    return ((pl.col("contrast") >= 9) & (pl.col("n") >= (exposure - 4).clip(4, None))
            & (pl.col("n") / pl.col("exposure") < .012)
            & ((pl.col("days") >= 2) | (pl.col("peak_n") >= exposure * 2)))


def clause_terms(run):
    selected = compare_clauses(*clause_observations(run)).filter(clause_screen()).select(
        "term", "month", "channel", "peak_day", "n", "days", "contrast", "background", "peak_n",
    )

    records = selected.collect(engine="streaming").with_columns(pl.lit("full_clauses").alias("source"))
    return records.to_dicts(), records.height


def temporal_clause_candidates(run, *, months=None):
    """Yield month/row batches of extra clauses qualified to look for original witnesses."""
    from calendar import monthrange

    import numpy as np
    from scipy.stats import binom, false_discovery_control

    if months is not None and not months:
        return
    found, observed = clause_observations(run)
    floors = pl.DataFrame({
        "month": run.months,
        "censor": [read_json(run.corpus / f"{month}.json")["clause_search_resolution"] - 1 for month in run.months],
    }).lazy()
    daily = (observed.group_by("month", "channel", "date").agg(pl.col("n").sum())
             .collect(engine="streaming").partition_by("month", "channel", as_dict=True))
    rows = compare_clauses(found, observed, months=months, floors=floors).select(
        "term", "month", "channel", "n", "days", "start", "last", "peak_day", "peak_n", "contrast", "background",
        "exposure", "regime_n", "regime_c", "regime_censor", "observed_censor", clause_screen().alias("_existing"),
    ).collect_batches(chunk_size=120_000, maintain_order=True, engine="streaming")
    pieces = chain.from_iterable(batch.partition_by("month", as_dict=True, maintain_order=True).items() for batch in rows)
    settings = run.cfg["propagation"]
    for (month,), parts in groupby(pieces, key=lambda item: item[0]):
        year, number = map(int, month.split("-"))
        calendar_days = monthrange(year, number)[1]
        candidates = []
        frame = pl.concat([part for _, part in parts])
        for (channel,), sample in frame.partition_by("channel", as_dict=True).items():
            n = sample["n"].to_numpy().astype(float)
            past = sample["regime_c"].to_numpy().astype(float) - n
            # A missing summary can conceal up to that month's count floor minus one.
            missing = (sample["regime_censor"].to_numpy() - sample["observed_censor"].to_numpy()).clip(0)
            share = sample["exposure"].to_numpy() / sample["regime_n"].to_numpy()
            monthly = binom.sf(n - 1, n + past + missing, share)
            scope = daily[month, channel]
            weights = np.zeros(calendar_days)
            weights[scope["date"].dt.day().to_numpy() - 1] = scope["n"].to_numpy()
            weights /= weights.sum()
            peak = np.count_nonzero(weights) * binom.sf(sample["peak_n"].to_numpy() - 1, n, weights.max())
            span = ((sample["last"] - sample["start"]).dt.total_days().to_numpy() + 1).clip(1, calendar_days)
            mass = np.zeros(calendar_days + 1)
            for width in np.unique(span):
                mass[width] = np.convolve(weights, np.ones(width), "valid").max()
            compact = (calendar_days - span + 1) * np.power(mass[span], n)
            p = np.minimum(1, 3 * np.minimum(np.minimum(monthly, peak), compact))
            q = false_discovery_control(p, method="bh")
            candidates.append(sample.with_columns(pl.Series("nomination_p", p), pl.Series("nomination_q", q)).filter(
                ~pl.col("_existing") & (pl.col("nomination_q") <= settings["false_discovery_rate"])
                & (pl.col("days") >= settings["min_active_days"])
            ))
        result = pl.concat(candidates).filter(pl.col("term").map_elements(admissible, return_dtype=pl.Boolean)).select(
            "term", "month", "channel", "n", "days", "start", "last", "peak_day", "peak_n", "exposure",
            "contrast", "background", "nomination_p", "nomination_q", pl.lit("temporal_clauses").alias("source"),
        )
        yield month, result


def make_candidates(run):
    output = run.work / "lexical_candidates.json"
    if output.exists():
        cached = read_json(output)
        if cached.get("signature") == run.signature and cached.get("months", run.months) == run.months:
            return cached
    started = time.perf_counter()
    from_ngrams = sample_terms(run)
    clauses, scanned_nominations = clause_terms(run)
    from_clauses = [row for row in clauses if admissible(row["term"])]
    terms = defaultdict(list)
    for row in [*from_clauses, *from_ngrams]:
        terms[row["term"]].append(row)
    records = []
    for index, (term, sources) in enumerate(sorted(terms.items())):
        sources.sort(key=lambda row: -row["contrast"])
        # A term can have multiple distinct bursts. Keep the best observation
        # per season/channel and always retain an independent n-gram nomination.
        seasons = {}
        for row in sources:
            season = (row["month"][:4], (int(row["month"][5:]) - 1) // 3, row["channel"], row["source"])
            if season not in seasons:
                seasons[season] = row
        records.append({"id": f"L{index + 1:06d}", "term": term,
                        "sources": list(seasons.values()), "score": sources[0]["contrast"]})
    result = {"signature": run.signature, "months": run.months, "candidates": records,
              "clause_nominations": len(from_clauses),
              "ngram_nominations": len(from_ngrams), "pre_context_clause_signals": scanned_nominations}
    write_json(output, result)
    print(f"Lexical: {len(records):,} distinct probes from {len(from_clauses):,} natural and "
          f"{len(from_ngrams):,} sampled nominations, {time.perf_counter()-started:.1f}s", flush=True)
    return result



def contextual_terms(text, matcher, vocabulary, span, positions=None):
    # Prefer the established shorter form when a longer fragment is mostly a
    # one-off expansion; keep exact positions for the same-context requirement.
    matches = sorted(positions if positions is not None else exact_words(matcher, text), key=lambda hit: (
        -math.log1p(vocabulary[hit[0]][1]) / math.sqrt(hit[2] - hit[1]), hit[1], hit[2],
    ))
    kept = []
    for i, start, stop in matches:
        overlap = sum(start < end and left < stop for _, left, end in kept)
        if overlap >= 2 or (overlap and len(vocabulary[i][2]) < 2):
            continue
        kept.append((i, start, stop))
    kept.sort(key=lambda item: item[1])
    for index, (i, start, stop) in enumerate(kept):
        for j, right, _ in kept[index + 1:]:
            if right - stop > span:
                break
            if i != j and stop <= right and "\n\n" not in text[start:right]:
                yield tuple(sorted((i, j)))


def context_vocabulary(run):
    summaries = pl.concat([
        pl.scan_parquet(run.corpus / f"{month}.clauses.parquet").with_columns(pl.lit(month).alias("month"))
        for month in run.months
    ]).filter(pl.col("days") >= 2, pl.col("term").str.len_chars().is_between(2, 5))
    data = (summaries.group_by("term", "month").agg(pl.col("n").sum())
            .with_columns(pl.col("n").sum().over("term").alias("total"))
            .filter(pl.col("total") >= 16, pl.col("n").max().over("term") >= 7)
            .collect(engine="streaming"))
    recurrent = defaultdict(dict)
    for term, month, count, total in data.iter_rows():
        if admissible(term):
            recurrent[term][month] = count
    terms = [(term, sum(months.values()), months) for term, months in sorted(recurrent.items())]
    return terms


def context_seeds(run, vocabulary, matcher, semantic, span):
    """Find combinations in actual documents, including weak standalone cues."""
    topics = defaultdict(list)
    for topic in semantic.get("topics", ()):
        for doc in topic["examples"]:
            topics[str(doc["date"])[:7]].append(doc)
    qualified = defaultdict(dict)
    concentrated = defaultdict(list)
    month_number = {month: int(month[:4]) * 12 + int(month[5:]) for month in run.months}
    for month in run.months:
        base = pl.concat([pl.read_parquet(run.corpus / f"{month}.{name}.parquet")
                          for name in ("lexical", "semantic")])
        counts, marginal, exposure = Counter(), Counter(), Counter()
        docs = chain(base.iter_rows(named=True), topics.get(month, ()))
        seen, forms = set(), set()
        recent = {}
        for doc in docs:
            channel = doc["channel"]
            identity = doc["bvid"], channel
            if identity in seen:
                continue
            seen.add(identity)
            text = normalized(doc["text"])[:run.runtime["working_text_chars"]]
            form = channel, text
            if form in forms:
                continue
            forms.add(form)
            exposure[channel] += 1
            positions = list(exact_words(matcher, text))
            for i in {i for i, _, _ in positions}:
                marginal[channel, i] += 1
            for pair in set(contextual_terms(text, matcher, vocabulary, min(span, 48), positions)):
                counts[channel, pair] += 1
        for (channel, pair), n in counts.items():
            i, j = pair
            expected = marginal[channel, i] * marginal[channel, j] / exposure[channel]
            strength = n / math.sqrt(marginal[channel, i] * marginal[channel, j])
            if n < 3 * expected + .5 or strength < .22:
                continue
            if n >= 3 and strength >= .4:
                qualified[month, channel][pair] = (n, expected)
                continue
            if max(len(vocabulary[i][0]), len(vocabulary[j][0])) < 3:
                continue
            # Sparse joint uses are held until there is a second date/carrier
            # or contemporaneous, naturally bounded support for both forms.
            for k in pair:
                if k not in recent:
                    recent[k] = max((count for date, count in vocabulary[k][2].items()
                                     if abs(month_number[date] - month_number[month]) <= 3), default=0)
            recent_support = min(recent[k] for k in pair)
            concentrated_form = any(recent[k] >= .3 * vocabulary[k][1] for k in pair)
            if recent_support >= 8 and strength >= .35 and (n >= 2 or concentrated_form):
                qualified[month, channel][pair] = (n, expected)
            elif strength >= .25 or n > 1:
                concentrated[pair].append((month, channel, n, expected))
        print(f"Context seeds {month}: {len(forms):,} independent text samples, "
              f"{sum(len(pairs) for (m, _), pairs in qualified.items() if m == month):,} joint cues", flush=True)
    for pair, observations in concentrated.items():
        if len(observations) >= 2:
            for month, channel, n, expected in observations:
                qualified[month, channel][pair] = (n, expected)

    # Check a nearby month with stronger archive support before considering a
    # sparse hint a late appearance. Full propagation still uses every month.
    for (month, channel), pairs in list(qualified.items()):
        for pair, support in list(pairs.items()):
            i, j = pair
            left, right = vocabulary[i][2], vocabulary[j][2]
            neighbors = {date: min(left[date], right[date]) for date in left.keys() & right.keys()
                         if abs(month_number[date] - month_number[month]) <= 3}
            if neighbors and support[0] <= 2:
                best = max(neighbors, key=lambda date: (neighbors[date], date))
                if best != month and neighbors[best] >= 8:
                    qualified[best, channel].setdefault(pair, support)
    return qualified


def context_document_rows(run, month, channels):
    if "video" in channels:
        rows = run.videos(month, context=True).with_columns(run.split())
        yield from rows.filter(~pl.col("holdout")).drop("holdout").collect_batches(
            chunk_size=run.runtime["batch_rows"], engine="streaming",
        )
    if {"comment", "danmaku"}.intersection(channels):
        rows, _ = run.interaction_month(month)
        yield from rows.filter(~pl.col("holdout") & pl.col("channel").is_in(channels)).iter_slices(
            run.runtime["batch_rows"],
        )



def archive_reservoir(rows, limit):
    order = ["_body", "_near", "_rank", "channel", "_pair", "bvid"]
    return (rows.sort(order, descending=[True, True, False, False, False, False])
            .unique(["channel", "_pair", "bvid"], keep="first", maintain_order=True)
            .group_by("channel", "_pair", maintain_order=True).head(limit).select(rows.columns))


def archive_witnesses(run, month, vocabulary, pairs, span, limit):
    names = [item[0] for item in vocabulary]
    indexed = []
    for number, pair in enumerate(pairs):
        first, second = sorted(pair, key=lambda i: (
            vocabulary[i][2].get(month, 0) or vocabulary[i][1] / len(vocabulary[i][2]),
            vocabulary[i][1], names[i],
        ))
        indexed.append((number, names[first], names[second]))
    queries = pl.DataFrame(indexed, schema={"_pair": pl.UInt32, "_anchor": pl.String, "_other": pl.String},
                          orient="row")
    partners = queries.group_by("_anchor").agg(pl.col("_other").alias("_partners"))
    terms = sorted({term for _, left, right in indexed for term in (left, right)})
    size = run.runtime["working_text_chars"]
    reservoir = []
    for batch in context_document_rows(run, month, {"video", "comment", "danmaku"}):
        if batch.is_empty():
            continue
        missing = {"title": pl.String, "description": pl.String, "tags": pl.List(pl.String), "topic": pl.String}
        docs = batch.with_row_index("_row").with_columns(
            *(pl.lit(None, dtype).alias(name) for name, dtype in missing.items() if name not in batch.columns)
        ).select("_row", "bvid", "date", "region", "channel", "text", "title", "description", "tags", "topic").with_columns(
            pl.col("text").str.slice(0, size), pl.col("description").str.slice(0, 400),
            pl.col("tags").list.head(16),
        )
        compact = docs.select(
            "_row", "bvid", "channel", normalize(pl.col("text")).alias("_text"),
            normalize(pl.col("title")).fill_null("").alias("_title"),
            normalize(pl.col("description")).fill_null("").alias("_description"),
            pl.struct("bvid", "date", "text").hash(seed=311).alias("_rank"),
        ).with_columns(
            pl.col("_text").str.extract_many(terms, overlapping=True).list.unique().alias("_found")
        )
        joined = (compact.filter(pl.col("_found").list.len() >= 2)
                  .with_columns(pl.col("_found").alias("_anchor"))
                  .explode("_anchor").join(partners, on="_anchor")
                  .with_columns(pl.col("_found").list.set_intersection(pl.col("_partners")).alias("_other"))
                  .drop("_found", "_partners").explode("_other").drop_nulls("_other")
                  .join(queries, on=["_anchor", "_other"]))
        p = pl.col
        first, second = p("_anchor"), p("_other")
        body = pl.any_horizontal(
            p("_title").str.contains(first, literal=True) & p("_title").str.contains(second, literal=True),
            p("_description").str.contains(first, literal=True) & p("_description").str.contains(second, literal=True),
            p("channel") != "video",
        )
        near = (p("_text").str.find(first, literal=True).cast(pl.Int64)
                - p("_text").str.find(second, literal=True).cast(pl.Int64)).abs() <= span * 3
        ranked = archive_reservoir(
            joined.select("_row", "bvid", "channel", "_pair", "_rank", body.alias("_body"), near.alias("_near")),
            limit,
        )
        if not ranked.is_empty():
            reservoir.append(ranked.drop("bvid", "channel").join(docs, on="_row").drop("_row"))
        if len(reservoir) >= 5:
            reservoir[:] = [archive_reservoir(pl.concat(reservoir), limit)]
    if not reservoir:
        return
    witnesses = archive_reservoir(pl.concat(reservoir), limit)
    for doc in witnesses.iter_rows(named=True):
        pair = pairs[doc.pop("_pair")]
        for key in ("_body", "_near", "_rank"):
            doc.pop(key)
        yield pair, doc


def contextual_archive(run, seeds, vocabulary, matcher, span):
    names = [item[0] for item in vocabulary]
    limit = run.cfg["propagation"]["min_adoption_families"]
    terms_by_month = defaultdict(dict)
    for (month, channel), pairs in seeds.items():
        terms_by_month[month][channel] = pairs

    def has_close_match(positions, i, j):
        left = [(start, stop) for k, start, stop in positions if k == i]
        right = [(start, stop) for k, start, stop in positions if k == j]
        return any(0 <= r - end <= span or 0 <= l - stop <= span
                   for l, end in left for r, stop in right)

    for month, channels in sorted(terms_by_month.items()):
        all_seeds = {}
        for value in channels.values():
            all_seeds.update(value)
        pairs = sorted(all_seeds)
        all_hits = defaultdict(dict)
        expansions = defaultdict(dict)

        @lru_cache(maxsize=16384)
        def positions(text):
            return tuple(exact_words(matcher, normalized(text)))

        def original_body(doc, cues):
            if doc["channel"] != "video":
                return True
            passages = (doc.get("title") or "", *(doc.get("description") or "").splitlines())
            return any(all(cue in line for cue in cues) for line in map(normalized, passages))

        for pair, doc in archive_witnesses(run, month, vocabulary, pairs, span, 3 * limit):
            if has_close_match(positions(doc["text"]), *pair):
                all_hits[doc["channel"], pair][doc["bvid"]] = doc
        @lru_cache(maxsize=32768)
        def body_hits(text):
            return tuple(exact_words(matcher, text))

        def original_passages(doc):
            if doc["channel"] == "video":
                raw = [doc.get("title") or "", *(doc.get("description") or "").splitlines()]
            else:
                raw = [re.sub(REPLY_PREFIX, "", doc["text"])]
            return [normalized(text) for text in raw if text]

        background = Counter()
        exposure = Counter()
        sample = pl.read_parquet(run.corpus / f"{month}.lexical.parquet")
        for row in sample.unique(["channel", "bvid"], keep="first").iter_rows(named=True):
            channel = row["channel"]
            body = row["text"].split("\n", 1)[0] if channel == "video" else re.sub(REPLY_PREFIX, "", row["text"])
            exposure[channel] += 1
            for i in {i for i, _, _ in exact_words(matcher, normalized(body))}:
                background[channel, i] += 1

        for channel, pair in sorted(all_hits):
            examples = all_hits[channel, pair]
            if len(examples) < 3:
                continue
            shared = defaultdict(dict)
            forms = set()
            scoped = 0
            for identity, doc in examples.items():
                companions = set()
                tied = []
                for body in original_passages(doc):
                    hits = body_hits(body)
                    if not has_close_match(hits, *pair):
                        continue
                    tied.append(body)
                    anchors = [(i, start, stop) for i, start, stop in hits if i in pair]
                    companions.update(j for _, start, stop in anchors for j, left, end in hits
                                      if j not in pair
                                      and (0 <= start - end <= 48 or 0 <= left - stop <= 48)
                                      and all(names[i] not in names[j] and names[j] not in names[i] for i in pair))
                form = tuple(tied)
                if not form or form in forms:
                    continue
                forms.add(form)
                scoped += 1
                for other in companions:
                    shared[other][identity] = doc
            variants = defaultdict(list)
            for other, docs in shared.items():
                if len(docs) < 3:
                    continue
                expectation = scoped * (background[channel, other] + .5) / max(1, exposure[channel])
                if len(docs) <= 2 * expectation + .5:
                    continue
                variants[frozenset(docs)].append(other)
            for alternatives in variants.values():
                distinct = []
                for other in sorted(alternatives, key=lambda j: (-vocabulary[j][1]/math.sqrt(len(names[j])), names[j])):
                    if any(names[i] in names[other] or names[other] in names[i] for i in distinct):
                        continue
                    distinct.append(other)
                    for cue in pair:
                        linked = expansions[channel, tuple(sorted((cue, other)))]
                        for identity, doc in shared[other].items():
                            if len(linked) >= limit:
                                break
                            linked.setdefault(identity, doc)

        for channel, pair in sorted(all_hits.keys() | expansions.keys()):
            examples = {**expansions[channel, pair], **all_hits[channel, pair]}
            if len(examples) < 3:
                continue
            count, expected = channels.get(channel, {}).get(pair, all_seeds.get(pair, (0, 0.0)))
            terms = [names[i] for i in pair]
            witnesses = sorted(examples.values(), key=lambda doc: (not original_body(doc, terms), doc["bvid"]))[:limit]
            yield {"terms": terms, "month": month, "channel": channel,
                   "observed": len(examples), "expected": round(expected, 4),
                   "score": round(math.log1p(len(examples)) * math.log1p((count + 1) / (expected + .25)), 4),
                   "source": "contextual_co_use", "examples": [
                       {**doc, "date": str(doc["date"])} for doc in witnesses
                   ]}
        print(f"Context archive {month}: {len(pairs):,} joint queries", flush=True)




def write_context_month(stream, month, nominations):
    witnesses = {}
    stream.write(json.dumps({"month": month}) + "\n")
    for nomination in nominations:
        references = []
        for witness in nomination["examples"]:
            encoded = json.dumps(witness, ensure_ascii=False, separators=(",", ":"))
            index = witnesses.get(encoded)
            if index is None:
                index = len(witnesses)
                witnesses[encoded] = index
                stream.write(encoded + "\n")
            references.append(index)
        stream.write(json.dumps({**nomination, "examples": references},
                                ensure_ascii=False, separators=(",", ":")) + "\n")


def read_context_archive(path, *, indexed=False):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        next(stream)
        witnesses = []
        for line in stream:
            data = json.loads(line)
            if indexed:
                yield data
            elif "terms" in data:
                data["examples"] = [dict(witnesses[index]) for index in data["examples"]]
                yield data
            elif "bvid" in data:
                witnesses.append(data)
            else:
                witnesses.clear()




def write_archive_month(run, vocabulary, matcher, span, job):
    month, picked, path = job
    partial = path.with_suffix(".tmp")
    try:
        with gzip.open(partial, "wt", encoding="utf-8", compresslevel=2) as stream:
            write_context_month(stream, month, contextual_archive(run, picked, vocabulary, matcher, span))
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def initialize_archive_worker(run, vocabulary, span):
    global _ARCHIVE_WORKER
    _ARCHIVE_WORKER = (run, vocabulary, make_automaton([row[0] for row in vocabulary]), span)


def write_archive_job(job):
    write_archive_month(*_ARCHIVE_WORKER, job)


def run_archive_months(run, vocabulary, span, jobs, *, parallel):
    if not parallel or len(jobs) < 2:
        matcher = make_automaton([row[0] for row in vocabulary])
        for job in jobs:
            write_archive_month(run, vocabulary, matcher, span, job)
        return

    # Windows workers inherit this limit before importing Polars. Each worker
    # receives the vocabulary once and only the current month's pair slice.
    previous = os.environ.get("POLARS_MAX_THREADS")
    os.environ["POLARS_MAX_THREADS"] = "2"
    try:
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn"),
                                 initializer=initialize_archive_worker,
                                 initargs=(run, vocabulary, span)) as workers:
            pending_jobs = iter(jobs)
            active = {workers.submit(write_archive_job, next(pending_jobs)) for _ in range(2)}
            while active:
                finished, active = wait(active, return_when=FIRST_COMPLETED)
                for task in finished:
                    task.result()
                for job in islice(pending_jobs, len(finished)):
                    active.add(workers.submit(write_archive_job, job))
    finally:
        if previous is None:
            os.environ.pop("POLARS_MAX_THREADS", None)
        else:
            os.environ["POLARS_MAX_THREADS"] = previous



def context_nominations(run, semantic=None):
    """Offer independently evidenced combinations alongside literal nominations."""
    semantic = semantic or {}
    source = run.work / "semantic_candidates.json"
    inputs = [run.signature, run.months, source.stat().st_mtime_ns if semantic and source.is_file() else None]
    revision = [CONTEXT_NOMINATION_REVISION, *inputs]
    output = run.work / "context_nominations.jsonl.gz"

    if output.is_file():
        with gzip.open(output, "rt", encoding="utf-8") as stream:
            if json.loads(next(stream)) == revision:
                return read_context_archive(output)
    checkpoints = run.work / "context_archive"
    checkpoints.mkdir(exist_ok=True)
    marker = checkpoints / "revision.json"
    if not marker.is_file() or read_json(marker) != revision:
        for path in checkpoints.glob("20??-??.jsonl.gz"):
            path.unlink()
        write_json(marker, revision)
    vocabulary = context_vocabulary(run)
    span = run.cfg["discovery"]["evidence"]["context_chars"]
    plan_path = checkpoints / "seeds.jsonl.gz"
    seed_revision = ["co-use-seeds-v1", *inputs]
    seeds = None
    if plan_path.is_file():
        with gzip.open(plan_path, "rt", encoding="utf-8") as stream:
            if json.loads(next(stream)) == seed_revision:
                seeds = defaultdict(dict)
                for line in stream:
                    month, channel, left, right, count, expected = json.loads(line)
                    seeds[month, channel][left, right] = (count, expected)
    if seeds is None:
        matcher = make_automaton([row[0] for row in vocabulary])
        seeds = context_seeds(run, vocabulary, matcher, semantic, span)
        del matcher
        partial = plan_path.with_suffix(".tmp")
        try:
            with gzip.open(partial, "wt", encoding="utf-8", compresslevel=2) as stream:
                stream.write(json.dumps(seed_revision) + "\n")
                for (month, channel), pairs in seeds.items():
                    for (left, right), (count, expected) in pairs.items():
                        stream.write(json.dumps([month, channel, left, right, count, expected]) + "\n")
            partial.replace(plan_path)
        finally:
            partial.unlink(missing_ok=True)
    jobs = []
    for month in run.months:
        path = checkpoints / f"{month}.jsonl.gz"
        picked = {(month, channel): seeds.get((month, channel), {})
                  for channel in ("video", "comment", "danmaku")}
        if any(picked.values()) and not path.is_file():
            jobs.append((month, picked, path))
    main = getattr(sys.modules.get("__main__"), "__file__", "")
    parallel = (type(run) is Run and run.preset == "full" and len(run.months) > len(run.runtime["pilot_months"])
                and (os.cpu_count() or 1) >= 6 and main and os.path.isfile(main))
    if jobs:
        run_archive_months(run, vocabulary, span, jobs, parallel=parallel)
    partial = output.with_suffix(".tmp")
    path_list = sorted(checkpoints.glob("20??-??.jsonl.gz"))
    try:
        with gzip.open(partial, "wt", encoding="utf-8", compresslevel=2) as stream:
            stream.write(json.dumps(revision, ensure_ascii=False) + "\n")
        with partial.open("ab") as joined:
            for path in path_list:
                with path.open("rb") as finished:
                    shutil.copyfileobj(finished, joined)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    for path in [*path_list, *checkpoints.glob("20??-??.jsonl.tmp"), marker, plan_path]:
        path.unlink(missing_ok=True)
    checkpoints.rmdir()
    return read_context_archive(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    parser.add_argument("--ngrams-only", action="store_true")
    args = parser.parse_args()
    run = Run(args.preset)
    task = sample_terms if args.ngrams_only else make_candidates
    task(run)
