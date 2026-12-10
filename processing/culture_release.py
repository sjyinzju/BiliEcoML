"""Measure propagation of the accepted clusters in raw monthly partitions."""

from datetime import timedelta
from hashlib import blake2s
import json
import re

import numpy as np
import polars as pl
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from processing.culture_corpus import compact, raw_texts, source_key, with_normalization
from processing.culture_observations import example_group


def choose_names(selected, representative):
    names = {}
    for (cluster,), nodes in selected.partition_by("cluster", as_dict=True).items():
        gathered = (nodes.group_by("term").agg(pl.col("salience").max(), pl.col("contextual").all(),
                                               pl.col("year").n_unique().alias("years"))
                    .sort(["contextual", "salience", "years", "term"], descending=[False, True, True, False])
                    .head(16))
        phrases = gathered["term"].to_list()
        leaders = gathered.filter(~pl.col("contextual"))["term"].to_list()
        texts = representative[cluster]
        captions = [compact(item["text"]) for item in texts]
        recurrence = {phrase: sum(phrase in title for title in captions) for phrase in leaders}
        intact = [phrase for phrase in leaders if not any(
            phrase != other and phrase in other and recurrence[other] >= 0.55 * max(1, recurrence[phrase])
            for other in leaders)]
        decoded = {}
        for term in phrases:
            for item in texts:
                title = item["text"] or ""
                if term in compact(title):
                    possible = re.findall(r"[\u3400-\u9fffa-zA-Z0-9]+", title)
                    restored = next((word for word in possible if word.lower() == term), term)
                    decoded[term] = restored
                    break
        strongest = max(
            intact, key=lambda phrase: (len(phrase) >= 3, recurrence[phrase] / (1 + 0.06 * len(phrase)),
                                        len(phrase), -phrases.index(phrase)))
        name = decoded.get(strongest, strongest)
        aliases = [name] + [decoded.get(p, p) for p in phrases
                            if p != strongest and not (p in strongest and len(p) < len(strongest))]
        identity = "BC" + blake2s(
            (str(nodes["year"].min()) + "\x00" + "\x00".join(sorted(set(nodes["term"])))).encode(),
            digest_size=7).hexdigest()
        names[cluster] = (identity, name, aliases)
    return names


def replay_month(store, month, association):
    if association.is_empty():
        return None, pl.DataFrame(schema={"date": pl.Date, "channel": pl.String, "len": pl.UInt32})
    source = raw_texts(store, month)
    query = pl.concat(source)
    exposure = (query.filter(pl.col("body").str.contains(r"[\p{L}\p{N}]"))
                .group_by("date", "channel").len().collect(engine="streaming"))
    terms = association["term"].unique().to_list()
    hit = (with_normalization(query).filter(pl.col("surface").str.contains_any(terms))
           .select("bvid", "date", "channel", "category", "source_bvid",
                   source_key().alias("origin"),
                   pl.col("surface").str.extract_many(terms, overlapping=True).list.unique().alias("term"))
           .collect(engine="streaming").with_row_index("row"))
    assigned = (hit.select("row", "term").explode("term").join(association, on="term")
                .group_by("row", "cluster").agg(
                    (~pl.col("contextual")).any().alias("specific"),
                    pl.col("term").unique().sort().alias("variants"),
                ).filter("specific").drop("specific"))
    works = assigned.join(hit.drop("term"), on="row").drop("row")
    return works, exposure


def weekly_life(rows, end_date):
    by_week = {}
    for row in rows:
        day = row["date"]
        monday = day - timedelta(days=day.weekday())
        state = by_week.setdefault(monday, [0, 0, 0, 0])
        state[0] += row["independent_videos"]
        state[1] += row["comments"] + row["danmaku"]
        state[2] += row["video_exposure"] or 0
        state[3] += (row["comment_exposure"] or 0) + (row["danmaku_exposure"] or 0)
    weeks = sorted(by_week)
    frequency = np.array([
        np.log1p(1e6 * v / max(1, ev)) + 0.6 * np.log1p(1e6 * i / max(1, ei))
        for v, i, ev, ei in (by_week[w] for w in weeks)
    ])
    smooth = 0.6 * frequency + 0.4 * median_filter(frequency, size=3, mode="nearest")
    peak = int(np.argmax(smooth))
    reference = 0.28 * smooth[peak]
    active = [i for i, value in enumerate(smooth) if value >= reference and frequency[i] > 0]
    first, last = active[0], active[-1]
    date_in = lambda week: [r for r in rows if 0 <= (r["date"] - weeks[week]).days < 7]
    signal = lambda r: r["independent_videos"] + r["comments"] + r["danmaku"]
    start = min(r["date"] for r in date_in(first) if signal(r))
    maximum = max(date_in(peak), key=lambda r: (r["intensity"] or 0, signal(r), -r["date"].toordinal()))["date"]
    last_active = max(r["date"] for r in date_in(last) if signal(r))
    ongoing = (end_date - last_active).days <= 28
    observed_after = any(r["date"] > last_active and signal(r) == 0 for r in rows[-56:])
    peaks, _ = find_peaks(smooth, distance=4, prominence=max(0.35, float(smooth[peak] * 0.24)))
    revived = any(np.min(smooth[a:b + 1]) < 0.5 * min(smooth[a], smooth[b]) for a, b in zip(peaks, peaks[1:]))
    status = "延续" if ongoing else "回落" if observed_after else "观测至末次出现"
    if revived:
        status = f"复燃后{status}"
    return start, maximum, None if ongoing or not observed_after else last_active, status


def summaries(frame, daily, selected, reps, names, end, novel):
    totals = (frame.group_by("cluster").agg(
        (pl.col("channel") == "video").sum().alias("video_count"),
        pl.col("origin").filter(pl.col("channel") == "video").n_unique().alias("independent_video_count"),
        (pl.col("channel") == "comment").sum().alias("comments"),
        (pl.col("channel") == "danmaku").sum().alias("danmaku"),
        pl.col("category").filter(pl.col("category").ne("")).value_counts(sort=True).head(8).alias("regions"),
    ).sort("cluster").collect(engine="streaming"))
    models = {cluster: (score, type_) for cluster, score, type_ in selected.select("cluster", "score", "type").unique().iter_rows()}
    days = example_group(daily.sort("date"), "cluster")
    rows = []
    for item in totals.iter_rows(named=True):
        cluster = item["cluster"]
        identity, name, aliases = names[cluster]
        score, kind = models[cluster]
        observed = days[cluster]
        start, peak, end_date, status = weekly_life(observed, end)
        near = sorted(reps[cluster], key=lambda r: (-sum(compact(a) in compact(r["text"]) for a in aliases[:8]),
                                                   r["channel"] != "video", len(r["text"] or ""), r["selection"]))
        quotes = {}
        for r in near:
            if r["text"] and r["bvid"] and r["bvid"] not in quotes:
                quotes[r["bvid"]] = (r["channel"], str(r["date"]), r["text"])
            if len(quotes) == 3:
                break
        region_names = [r["category"] for r in item["regions"]]
        titles = [r["text"] for r in near if r["channel"] == "video"
                  and any(compact(a) in compact(r["text"]) for a in aliases[:6])]
        usage = next((t for t in titles if len(compact(t)) > len(compact(name)) + 2), "")
        description = f"「{name}」"
        if usage:
            description += f"在稿件中用于「{usage[:75]}」等语境"
        rows.append({
            "phenomenon_id": identity, "name": name, "type": kind, "description": description,
            "keywords": aliases, "start_date": start, "peak_date": peak, "end_date": end_date,
            "lifecycle": status, "video_count": item["video_count"],
            "independent_video_count": item["independent_video_count"], "comments": item["comments"],
            "danmaku": item["danmaku"], "peak_intensity": next(
                (r["intensity"] for r in observed if r["date"] == peak), None),
            "regions": region_names, "example_bvids": list(quotes),
            "examples": ["\n".join((channel, day, text)) for channel, day, text in quotes.values()],
            "model_score": score, "outside_workbook": cluster in novel,
        })
    return pl.DataFrame(rows).sort(["peak_date", "model_score"], descending=[False, True])


def replay_partitions(store, months, work, selected):
    replay = work / "replay"
    replay.mkdir(exist_ok=True)
    selected = pl.read_parquet(work / "selected.parquet")
    quote_group = example_group(pl.read_parquet(work / "cluster_examples.parquet"), "cluster")
    names = choose_names(selected, quote_group)
    by_year = {year: selected.filter(pl.col("year") == year).select("term", "cluster", "contextual")
               for year in sorted({int(m[:4]) for m in months})}
    for month in months:
        path = replay / f"{month}.parquet"
        exposure = replay / f"{month}.exposure.parquet"
        if exposure.is_file():
            continue
        hits, counts = replay_month(store, month, by_year[int(month[:4])])
        if hits is not None:
            temporary = path.with_suffix(".tmp")
            hits.write_parquet(temporary)
            temporary.replace(path)
        temporary = exposure.with_suffix(".tmp")
        counts.write_parquet(temporary)
        temporary.replace(exposure)
        print(f"{month}: {0 if hits is None else hits.height:,} attributed records", flush=True)
    return replay


def publish(store, months, work, metrics, novel):
    selected = pl.read_parquet(work / "selected.parquet")
    replay = replay_partitions(store, months, work, selected)
    quote_group = example_group(pl.read_parquet(work / "cluster_examples.parquet").join(
        selected.select("cluster").unique(), on="cluster", how="semi"), "cluster")
    names = choose_names(selected, quote_group)
    files = [path for month in months if (path := replay / f"{month}.parquet").is_file()]
    referenced = (pl.scan_parquet(files).select("source_bvid").drop_nulls().unique()
                  .collect(engine="streaming")["source_bvid"])
    known_sources = store.data_root / "processed" / "video_quality" / "source_repetitions.parquet"
    known = (dict(pl.read_parquet(known_sources).select("bvid", "representative_bvid").iter_rows())
             if known_sources.is_file() else {})

    def read_matches(paths):
        return (pl.scan_parquet(paths).with_columns(
            pl.when(pl.col("channel") != "video").then(pl.col("bvid"))
            .when(pl.col("source_bvid").is_not_null()).then(pl.col("source_bvid"))
            .when(pl.col("bvid").is_in(referenced.implode())).then(pl.col("bvid"))
            .otherwise(pl.col("origin")).alias("origin"))
            .with_columns(pl.col("origin").replace(known)).drop("source_bvid"))

    occurrences = read_matches(files)
    counts = (pl.concat([pl.read_parquet(replay / f"{month}.exposure.parquet") for month in months])
              .pivot(on="channel", index="date", values="len").rename(
                  {channel: f"{channel}_exposure" for channel in ("video", "comment", "danmaku")}))
    day = (occurrences.group_by("cluster", "date").agg(
        (pl.col("channel") == "video").sum().alias("videos"),
        pl.col("origin").filter(pl.col("channel") == "video").n_unique().alias("independent_videos"),
        (pl.col("channel") == "comment").sum().alias("comments"),
        (pl.col("channel") == "danmaku").sum().alias("danmaku"),
    ).collect(engine="streaming"))
    seed = selected.select("cluster", "year").unique().join(
        counts.with_columns(pl.col("date").dt.year().alias("year")), on="year").drop("year")
    day = seed.join(day, on=["cluster", "date"], how="left").with_columns(
        pl.col("videos", "independent_videos", "comments", "danmaku").fill_null(0),
    )
    video_rate = 1e6 * pl.col("independent_videos") / pl.col("video_exposure")
    interaction_rate = 1e6 * (pl.col("comments") + pl.col("danmaku")) / (
        pl.col("comment_exposure").fill_null(0) + pl.col("danmaku_exposure").fill_null(0)).replace(0, None)
    day = day.with_columns(video_rate.alias("video_ppm"), interaction_rate.alias("interaction_ppm")).with_columns(
        (pl.col("video_ppm").log1p().fill_null(0) + 0.6 * pl.col("interaction_ppm").log1p().fill_null(0)).alias("intensity"))
    catalog = summaries(occurrences, day, selected, quote_group, names, store.end, set(novel))
    lookup = pl.DataFrame([(key, value[0]) for key, value in names.items()],
                          schema={"cluster": pl.Int32, "phenomenon_id": pl.String}, orient="row")
    month_tables = [
        ("culture_catalog", catalog, "start_date"),
        ("culture_daily", day.join(lookup, on="cluster").drop("cluster"), "date"),
    ]
    for name, frame, date_col in month_tables:
        schema = store.schema(name)
        target = store._table_dir(name)
        target.mkdir(parents=True, exist_ok=True)
        grouped = frame.select(pl.col(column).cast(dtype) for column, dtype in schema.items()).with_columns(
            pl.col(date_col).dt.strftime("%Y-%m").alias("_month"))
        written = set()
        for (month,), partition in grouped.partition_by("_month", as_dict=True, include_key=False).items():
            destination = target / f"{month}.parquet"
            temporary = target / f"{month}.tmp"
            partition.write_parquet(temporary, compression="zstd")
            temporary.replace(destination)
            written.add(destination)
        for obsolete in set(target.glob("????-??.parquet")).difference(written):
            obsolete.unlink()
    target = store._table_dir("culture_occurrences")
    target.mkdir(parents=True, exist_ok=True)
    schema = store.schema("culture_occurrences")
    written = set()
    for path in files:
        temporary = target / f"{path.stem}.tmp"
        destination = target / path.name
        links = (read_matches(path).join(lookup.lazy(), on="cluster")
                 .group_by("phenomenon_id", "bvid", "date", "channel").agg(
                     pl.len().alias("observed_count"), pl.col("variants").explode().unique().sort(),
                     pl.col("origin").first(), pl.col("category").first()))
        links.select(
            pl.col(column).cast(dtype) for column, dtype in schema.items()
        ).sink_parquet(temporary, compression="zstd")
        temporary.replace(destination)
        written.add(destination)
    for obsolete in set(target.glob("????-??.parquet")).difference(written):
        obsolete.unlink()
    metrics["published"] = catalog.height
    metrics["by_peak_year"] = dict(sorted(catalog.group_by(pl.col("peak_date").dt.year()).len().iter_rows()))
    metrics["published_outside_workbook"] = int(catalog["outside_workbook"].sum())
    (work / "final_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
