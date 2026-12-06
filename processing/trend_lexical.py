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
    if not 2 <= len(term) <= 30:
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
    path = run.work / "sample_terms.json"
    if path.exists():
        return read_json(path)
    configure_text_cache(run)
    spec = run.cfg["discovery"]["lexical"]
    nominees = []
    for month in run.months:
        source = pl.read_parquet(run.corpus / f"{month}.lexical.parquet")
        # Interleave all observed strata; repeating a message on a BV does not add support.
        data = source.sort("week", "bvid").group_by("channel", "region", "week", maintain_order=True).head(6)
        data = data.unique(subset=["channel", "bvid"], maintain_order=True)
        local = defaultdict(Counter)
        frequency = defaultdict(Counter)
        totals = Counter()
        for row in data.iter_rows(named=True):
            channel = row["channel"]
            terms = ngrams(row["text"], spec)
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
                if score >= 8.0 and (global_n >= 3 or len(term) >= 4):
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
    write_json(path, nominees)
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
    bands = ["month", "channel", "length_band"]
    sourced = selected.with_columns(
        pl.col("term").str.len_chars().alias("length")
    ).with_columns(
        pl.when(pl.col("length") <= 4).then(0).when(pl.col("length") <= 9).then(1).otherwise(2).alias("length_band"),
        (pl.col("contrast").log1p() * (.5 + (pl.col("peak_n") / pl.col("n")).pow(.45))
         * (1 + pl.col("length").clip(2, 18).log1p() / 5)).alias("priority"),
    ).with_columns(
        pl.len().over(bands).alias("pool"),
        pl.col("priority").rank(method="ordinal", descending=True).over(bands).alias("rank"),
    ).filter(pl.col("rank") <= (18 * pl.col("pool").pow(.36)).ceil())
    data = sourced.collect(engine="streaming")
    nominated = int(data.select(*bands, "pool").unique()["pool"].sum())
    records = data.drop("length", "length_band", "priority", "pool", "rank").with_columns(
        pl.lit("full_clauses").alias("source")
    ).to_dicts()
    return records, nominated



EXPLAINS = r"是什么梗|是个什么梗|到底什么梗|啥梗|什么梗|梗的出处|梗的由来|梗的起源|梗来源|梗百科|梗科普"
REUSES = r"原梗|名场面复刻|复刻名场面|空耳|舞蹈挑战|模仿挑战|手势舞|仿妆|翻跳|二创|填词|同款挑战"
NAMED = re.compile(r'[「“『《【#]([^】》』”」#\n]{2,26})[】》』”」#]')
TITLE_BREAK = re.compile(r"[!?！？，,。：:；;|\n/｜·]+")
EXPLANATION = re.compile(EXPLAINS)
CREATION = re.compile(REUSES)
STYLE_PREFIX = re.compile(r"^(?:你知道吗|所以|那么|究竟|请问|有人知道|盘点|今天聊|今天讲|这到底|科普|解密|解释|浅谈|来看看|原来)+")
GENERIC_HEADLINE = re.compile(r"^(?:这[个是]?|那[个是]?|他|她|视频|内容|翻跳|舞蹈挑战|表情包|名场面|模仿|空耳|手势舞|仿妆|二创|热门|不知道|挑战|同款|原梗|填词|新梗|一口气看完|链接|各位)$")


def named_phrases(title):
    title = normalized(title)
    explain = EXPLANATION.search(title)
    reuse = CREATION.search(title)
    names = {piece: bool(explain) for piece in NAMED.findall(title)}
    if explain:
        before = TITLE_BREAK.split(title[:explain.start()])[-1].strip(" -_[]【】《》“”#")
        before = STYLE_PREFIX.sub("", before).removesuffix("到底").strip()
        if before:
            names[before] = True
    if reuse and not explain:
        parts = TITLE_BREAK.split(title)
        simple = [part.strip(" -_[]【】《》“”#") for part in parts if not CREATION.search(part)]
        if len(simple) == 1 and len(simple[0]) <= 14:
            names[simple[0]] = False
    return {name: explicit for name, explicit in names.items()
            if admissible(name) and not GENERIC_HEADLINE.fullmatch(name)
            and not EXPLANATION.search(name) and len(name) <= 25}



ARTWORK_TITLE = re.compile(r'[「“『《]([^」”』》]{2,26})[」”』》]')
REMAKE = re.compile(r"翻跳|仿妆|手势舞|同款挑战|复刻|填词|翻唱|空耳|模仿|舞蹈挑战|改编|合唱")


def prioritize_named_uses(rows):
    selected = []
    for case in rows:
        term = case["hint"].strip()
        if case["source_use"].get("explained"):
            selected.append(case)
            continue
        direct = 0
        for doc in case["examples"]:
            title = normalized(doc["text"].split("\n", 1)[0])
            if REMAKE.search(title) and term in {name.strip() for name in ARTWORK_TITLE.findall(title)}:
                direct += 1
        if direct >= 2:
            selected.append(case)
    return selected


def named_use_candidates(run):
    """Use creators' own explanations and named remakes as extra lexical evidence."""
    target = run.work / "review_named_uses.json"
    if target.exists():
        result = read_json(target)
        if "recurring_names" not in result:
            result["recurring_names"] = len(result["cases"])
            result["cases"] = prioritize_named_uses(result["cases"])
            write_json(target, result)
        return result
    examples, strengths = defaultdict(list), defaultdict(Counter)
    spec = run.cfg["inputs"]["videos"]
    title, description = spec["text"][:2]
    for month in run.months:
        shard = run.work / "named_use" / f"{month}.parquet"
        if not shard.exists():
            observed = run.store.scan(spec["table"], month=month).filter(
                pl.col(title).str.contains(f"(?:{EXPLAINS}|{REUSES})") & ~run.split()
            ).select(
                "bvid", pl.col(spec["date"]).alias("date"), run.region(), title,
                pl.col(description).str.slice(0, 190).fill_null("").alias("context"),
            ).collect(engine="streaming")
            write_parquet(shard, observed)
        else:
            observed = pl.read_parquet(shard)
        for bvid, day, region, headline, detail in observed.iter_rows():
            for term, explicit in named_phrases(headline).items():
                counts = strengths[term]
                counts["explained" if explicit else "created"] += 1
                sample = examples[term]
                sample.append({
                    "bvid": bvid, "date": day, "region": region, "channel": "video",
                    "text": headline + ("\n" + detail if detail and detail != headline else ""),
                    "explicit": explicit,
                })
                if len(sample) > 18:
                    # Keep explanations and remakes in the sample as well as different months.
                    order = lambda row: int(hashlib.blake2s(row["bvid"].encode(), digest_size=4).hexdigest(), 16)
                    sample[:] = sorted(sample, key=order)[:9] + sorted(
                        [row for row in sample if row["explicit"]], key=order
                    )[:4]
        if month.endswith(("-01", "-04", "-07", "-10")):
            print(f"Source-use titles through {month}: {len(examples):,} proposed names", flush=True)
    configure_text_cache(run)
    cases = []
    for term, rows in sorted(examples.items()):
        counts = strengths[term]
        if counts["explained"] + counts["created"] < 2:
            continue
        distinct, forms, seen = [], set(), set()
        for row in sorted(rows, key=lambda item: (item["explicit"], item["date"])):
            form = re.sub(r"[\W\d_]+", "", normalized(row["text"].split("\n", 1)[0]))
            if not form or row["bvid"] in seen or form in forms:
                continue
            distinct.append(row)
            forms.add(form)
            seen.add(row["bvid"])
        # Different creators' evidence can qualify within one place and period.
        if len(distinct) < 2 or (counts["explained"] == 0 and len(distinct) < 3):
            continue
        key = "N" + hashlib.blake2s(term.encode(), digest_size=8).hexdigest()
        mix = [row for row in distinct if not row["explicit"]][:5] + [row for row in distinct if row["explicit"]][:3]
        mix = [{k: row[k] for k in ("bvid", "date", "region", "channel", "text")} for row in mix]
        cases.append({"id": key, "hint": term, "terms": [term], "source": "lexical",
                      "origins": [key], "months": sorted({str(row["date"])[:7] for row in distinct}),
                      "examples": mix, "source_use": dict(counts)})
    selected = prioritize_named_uses(cases)
    result = {"cases": selected, "proposed_names": len(examples), "recurring_names": len(cases)}
    write_json(target, result)
    print(f"Named-use proposals with attributed sources or remakes: {len(selected):,}", flush=True)
    return result


def make_candidates(run):
    output = run.work / "lexical_candidates.json"
    if output.exists():
        return read_json(output)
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
    result = {"candidates": records, "clause_nominations": len(from_clauses),
              "ngram_nominations": len(from_ngrams), "pre_context_clause_signals": scanned_nominations}
    write_json(output, result)
    print(f"Lexical: {len(records):,} distinct probes from {len(from_clauses):,} natural and "
          f"{len(from_ngrams):,} sampled nominations, {time.perf_counter()-started:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    parser.add_argument("--ngrams-only", action="store_true")
    parser.add_argument("--named-uses", action="store_true")
    args = parser.parse_args()
    run = Run(args.preset)
    task = named_use_candidates if args.named_uses else (sample_terms if args.ngrams_only else make_candidates)
    task(run)
