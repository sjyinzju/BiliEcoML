"""Nominate distinctive n-grams and naturally bounded expressions."""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import time
from collections import Counter, defaultdict

import ahocorasick
import polars as pl

from processing.trend_corpus import Run, exposures, normalize, read_json, write_json, write_parquet
from processing.trend_semantic import HAN, SEPARATORS, URL, configure_text_cache, normalized, word_tokens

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


def clause_terms(run):
    values = pl.concat([
        pl.scan_parquet(run.corpus / f"{month}.clauses.parquet").with_columns(pl.lit(month).alias("month"))
        for month in run.months
    ])
    coverage = (
        exposures(run).filter(~pl.col("holdout")).group_by(
            pl.col("date").dt.strftime("%Y-%m").alias("month"), "channel"
        ).agg(pl.col("n").sum().alias("exposure"))
    )
    video_break = run.cfg["observation"]["video_break"][:7]
    interaction_breaks = [value[:7] for value in run.cfg["observation"]["interaction_collection_boundaries"]]
    regime = (pl.col("month") >= video_break).cast(pl.UInt8)
    for boundary in interaction_breaks:
        regime += ((pl.col("channel") != "video") & (pl.col("month") >= boundary)).cast(pl.UInt8)
    base_keys = ("channel", "regime")
    keys = ("term", *base_keys)
    cov = coverage.with_columns(regime.alias("regime"))
    available = cov.group_by(*base_keys).agg(pl.col("exposure").sum().alias("regime_n"))
    found = values.with_columns(regime.alias("regime"))
    history = found.group_by(*keys).agg(pl.col("n").sum().alias("regime_c"))
    merged = found.join(cov, on=["month", *base_keys]).join(available, on=base_keys).join(history, on=keys)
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
    # This floor screens candidate evidence against collisions, generic words
    # and near-singleton coincidences. A later read uses all 80 months.
    selected = merged.with_columns(score.alias("contrast"), expected.alias("background")).filter(
        (pl.col("contrast") >= 9)
        & (pl.col("n") >= (pl.col("exposure").cast(pl.Float64).log() - 4).clip(4, None))
        & (pl.col("n") / pl.col("exposure") < .012)
        & ((pl.col("days") >= 2) | (pl.col("peak_n") >= (pl.col("exposure").cast(pl.Float64).log() * 2)))
    ).select("term", "month", "channel", "peak_day", "n", "days", "contrast", "background", "peak_n")

    records = selected.collect(engine="streaming").with_columns(pl.lit("full_clauses").alias("source"))
    return records.to_dicts(), records.height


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    parser.add_argument("--ngrams-only", action="store_true")
    args = parser.parse_args()
    run = Run(args.preset)
    task = sample_terms if args.ngrams_only else make_candidates
    task(run)
