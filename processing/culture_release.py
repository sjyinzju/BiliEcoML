"""Measure propagation of the accepted clusters in raw monthly partitions."""

from datetime import timedelta
from hashlib import blake2s
from collections import Counter
import json
import unicodedata

from ahocorasick_rs import BytesAhoCorasick, MatchKind
from filelock import FileLock
import numpy as np
import polars as pl
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from processing.culture_corpus import compact
from processing.culture_observations import (
    USE_CUES, example_group, match_documents, prepare_documents, raw_blocks, scan_cluster_examples,
)


def displayed_phrase(text, phrase):
    letters, positions = [], []
    for i, character in enumerate(text):
        for normalized in unicodedata.normalize("NFKC", character).lower():
            if normalized.isalnum():
                letters.append(normalized)
                positions.append(i)
    start = "".join(letters).find(phrase)
    if start >= 0:
        return text[positions[start]:positions[start + len(phrase) - 1] + 1]
    return phrase


def choose_names(selected, representative):
    names = {}
    for (cluster,), nodes in selected.partition_by("cluster", as_dict=True).items():
        gathered = (nodes.group_by("term").agg(pl.col("support").max(), pl.col("n").sum(),
                                               pl.col("year").n_unique().alias("years"))
                    .sort(["support", "n", "years", "term"], descending=[True, True, True, False])
                    .head(16))
        phrases = gathered["term"].to_list()
        leaders = phrases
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
                    decoded[term] = displayed_phrase(title, term)
                    break
        strongest = max(
            intact, key=lambda phrase: (len(phrase) >= 3, recurrence[phrase] / (1 + 0.06 * len(phrase)),
                                        len(phrase), -phrases.index(phrase)))
        name = decoded.get(strongest, strongest)
        aliases = [name] + [decoded.get(p, p) for p in phrases
                            if p != strongest and not (p in strongest and len(p) < len(strongest))]
        scope = nodes.select("term", "start", "end").unique().sort("term", "start", "end").rows()
        identity = "BC" + blake2s(json.dumps(scope, ensure_ascii=False).encode(), digest_size=7).hexdigest()
        names[cluster] = (identity, name, aliases)
    return names


class UsageAttribution:
    """Assign a mention to its learned use of an expression."""

    def __init__(self, selected, membership, examples):
        self.links = (selected.group_by("term", "cluster").agg(pl.col("n").sum(), pl.col("start").min(),
                                                              pl.col("end").max())
                      .join(membership.group_by("term").agg(pl.col("n").sum().alias("all_uses")), on="term")
                      .with_columns((pl.col("n") / pl.col("all_uses")).alias("purity")))
        self.terms = self.links["term"].unique().sort()
        self.matcher = BytesAhoCorasick([t.encode("utf-8") for t in self.terms], matchkind=MatchKind.LeftmostLongest)
        self.keys = sorted(set(selected["cluster"]))
        self.slot = {c: i for i, c in enumerate(self.keys)}
        grouped = selected.group_by("cluster").agg("term")
        aliases = {c: sorted(set(t), key=len, reverse=True) for c, t in grouped.iter_rows()}
        clean = examples.select("cluster", "text").unique()
        contexts = []
        for cluster, title in clean.iter_rows():
            actual = compact(title)
            for term in aliases[cluster]:
                if term in actual:
                    actual = actual.replace(term, " ", 1)
                    break
            contexts.append(actual)
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=2, dtype=np.float32)
        matrix = self.vectorizer.fit_transform(contexts)
        slots = np.array([self.slot[c] for c in clean["cluster"]])
        ones = csr_matrix((np.ones(len(slots), dtype=np.float32), (slots, np.arange(len(slots)))),
                          shape=(len(self.keys), len(slots)))
        self.centres = normalize(ones @ matrix)
        within = np.asarray(matrix.multiply(self.centres[slots]).sum(axis=1)).ravel()
        self.background = np.asarray([np.quantile(within[slots == i], 0.25) for i in range(len(self.keys))])

    def attribute(self, docs, month):
        hits = match_documents(docs, self.terms, self.matcher).join(self.links, on="term")
        if hits.is_empty():
            return hits.select("cluster", pl.lit([], dtype=pl.List(pl.String)).alias("variants"),
                               "bvid", "date", "channel", "category", "source_bvid", "origin")
        context = [caption.replace(term, " ", 1) for caption, term in hits.select("caption", "term").iter_rows()]
        slots = np.array([self.slot[c] for c in hits["cluster"]])
        vectors = self.vectorizer.transform(context)
        similarity = np.asarray(vectors.multiply(self.centres[slots]).sum(axis=1)).ravel()
        in_period = hits.select((pl.col("start") <= month) & (pl.col("end") >= month)).to_series().to_numpy()
        lexical = hits["purity"].to_numpy()
        # Standalone, distinctive uses carry their own context. Shared words
        # get most of their attribution from the corpus context prototypes.
        affinity = similarity - self.background[slots] + (lexical - 0.5) * np.where(in_period, 0.18, 0.06)
        standalone = hits.select((pl.col("caption") == pl.col("term")).alias("standalone")).to_series().to_numpy()
        admissible = (affinity >= 0) | (standalone & (lexical > 0.5))
        return (hits.with_columns(pl.Series("observed", admissible), pl.Series("affinity", affinity)).filter("observed")
                .sort("affinity", descending=True).unique(["_doc", "term"], keep="first")
                .group_by("_doc", "cluster").agg(
                    pl.col("term").unique().sort().alias("variants"),
                    pl.col("bvid", "date", "channel", "category", "source_bvid", "origin").first()).drop("_doc"))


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


def summaries(frame, daily, selected, reps, names, end, known, categories):
    totals = (frame.group_by("cluster").agg(
        pl.col("bvid").n_unique().alias("video_count"),
        pl.col("origin").n_unique().alias("independent_video_count"),
        (pl.col("channel") == "comment").sum().alias("comments"),
        (pl.col("channel") == "danmaku").sum().alias("danmaku"),
    ).join(categories, on="cluster", how="left").sort("cluster").collect(engine="streaming"))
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
                                                   r["channel"] != "video", len(r["text"] or ""), r["order"]))
        quotes = {}
        for r in near:
            if r["text"] and r["bvid"] and r["bvid"] not in quotes:
                quotes[r["bvid"]] = (r["channel"], str(r["date"]), r["text"])
            if len(quotes) == 3:
                break
        titles = [r["text"] for r in near if r["channel"] == "video"
                  and any(compact(a) in compact(r["text"]) for a in aliases[:6])]
        usage = next((t for t in titles if len(compact(t)) > len(compact(name)) + 2), "")
        adoption = Counter()
        for _, _, text in quotes.values():
            adoption.update(word for cue in USE_CUES[:2] for word in cue if word in text)
        modes = [word for word, count in adoption.most_common(3) if count >= 2]
        description = f"围绕「{name}」的{'、'.join(modes)}" if modes else f"「{name}」"
        if usage:
            description += f"在稿件中用于「{usage[:75]}」等语境"
        rows.append({
            "phenomenon_id": identity, "name": name, "type": kind, "description": description,
            "keywords": aliases, "start_date": start, "peak_date": peak, "end_date": end_date,
            "lifecycle": status, "video_count": item["video_count"],
            "independent_video_count": item["independent_video_count"], "comments": item["comments"],
            "danmaku": item["danmaku"], "peak_intensity": next(
                (r["intensity"] for r in observed if r["date"] == peak), None),
            "regions": item["regions"] or [], "example_bvids": list(quotes),
            "examples": ["\n".join((channel, day, text)) for channel, day, text in quotes.values()],
            "model_score": score, "rediscovered": cluster in known,
        })
    return pl.DataFrame(rows).sort(["peak_date", "model_score"], descending=[False, True])


def replay_partitions(store, months, work, selected, samples):
    replay = work / "replay"
    replay.mkdir(exist_ok=True)
    selection = (work / "selected.parquet").stat()
    version = f"{selection.st_mtime_ns}:{selection.st_size}"
    epoch = replay / "selection.txt"
    if not epoch.is_file() or epoch.read_text(encoding="utf-8") != version:
        for previous in replay.glob("????-??.parquet"):
            previous.unlink()
        epoch.write_text(version, encoding="utf-8")
    uses = (pl.scan_parquet(work / "membership.parquet").filter(pl.col("term").is_in(
        selected["term"].unique().implode())).collect(engine="streaming"))
    attribution = UsageAttribution(selected, uses, samples)
    for month in months:
        path = replay / f"{month}.parquet"
        if path.is_file():
            continue
        results = [attribution.attribute(prepare_documents(batch), month) for batch in raw_blocks(store, month)]
        hits = pl.concat(results)
        temporary = path.with_suffix(".tmp")
        hits.write_parquet(temporary, compression="zstd")
        temporary.replace(path)
        print(f"{month}: {hits.height:,} attributed records", flush=True)
    return replay


def publish(store, months, work, metrics, rediscovered):
    selected = pl.read_parquet(work / "selected.parquet")
    samples = scan_cluster_examples(work, clusters=selected["cluster"].unique()).collect(engine="streaming")
    replay = replay_partitions(store, months, work, selected, samples)
    quote_group = example_group(samples, "cluster")
    names = choose_names(selected, quote_group)
    files = [path for month in months if (path := replay / f"{month}.parquet").is_file()]
    referenced = (pl.scan_parquet(files).select("source_bvid").drop_nulls().unique()
                  .collect(engine="streaming")["source_bvid"])
    known_sources = store.data_root / "processed" / "video_quality" / "source_repetitions.parquet"
    origin_map = (dict(pl.read_parquet(known_sources).select("bvid", "representative_bvid").iter_rows())
                  if known_sources.is_file() else {})

    def read_matches(paths):
        return (pl.scan_parquet(paths).with_columns(
            pl.when(pl.col("channel") != "video").then(pl.col("bvid"))
            .when(pl.col("source_bvid").is_not_null()).then(pl.col("source_bvid"))
            .when(pl.col("bvid").is_in(referenced.implode())).then(pl.col("bvid"))
            .otherwise(pl.col("origin")).alias("origin"))
            .with_columns(pl.col("origin").replace(origin_map)).drop("source_bvid"))

    observed = read_matches(files)
    origins = (observed.filter(pl.col("channel") == "video").group_by("bvid")
               .agg(pl.col("origin").first().alias("video_origin")).collect(engine="streaming").lazy())

    def attach_origins(frame):
        return (frame.join(origins, on="bvid", how="left")
                .with_columns(pl.coalesce("video_origin", "origin").alias("origin")).drop("video_origin"))

    occurrences = attach_origins(observed)
    hosts = observed.select("cluster", "bvid").unique().collect(engine="streaming").lazy()
    categorized = (store.scan("videos").select("bvid", "category")
                   .filter(pl.col("category").fill_null("").ne(""))
                   .join(hosts.select("bvid").unique(), on="bvid", how="semi").unique("bvid"))
    categories = (hosts.join(categorized, on="bvid").group_by("cluster", "category").len()
                  .sort(["cluster", "len", "category"], descending=[False, True, False])
                  .group_by("cluster", maintain_order=True).agg(pl.col("category").head(8).alias("regions")))
    counts = (pl.concat([pl.read_parquet(work / "observed" / f"{month}.exposure.parquet") for month in months])
              .group_by("date", "channel").agg(pl.col("len").sum())
              .pivot(on="channel", index="date", values="len").rename(
                  {channel: f"{channel}_exposure" for channel in ("video", "comment", "danmaku")}))
    day = (occurrences.group_by("cluster", "date").agg(
        pl.col("bvid").filter(pl.col("channel") == "video").n_unique().alias("videos"),
        pl.col("origin").filter(pl.col("channel") == "video").n_unique().alias("independent_videos"),
        (pl.col("channel") == "comment").sum().alias("comments"),
        (pl.col("channel") == "danmaku").sum().alias("danmaku"),
    ).collect(engine="streaming"))
    period = day.group_by("cluster").agg(
        (pl.col("date").min() - timedelta(days=7)).alias("first"),
        (pl.col("date").max() + timedelta(days=42)).alias("last"))
    seed = period.join_where(counts, pl.col("date") >= pl.col("first"), pl.col("date") <= pl.col("last")).drop("first", "last")
    day = seed.join(day, on=["cluster", "date"], how="left").with_columns(
        pl.col("videos", "independent_videos", "comments", "danmaku").fill_null(0),
    )
    video_rate = 1e6 * pl.col("independent_videos") / pl.col("video_exposure").replace(0, None)
    interaction_rate = 1e6 * (pl.col("comments") + pl.col("danmaku")) / (
        pl.col("comment_exposure").fill_null(0) + pl.col("danmaku_exposure").fill_null(0)).replace(0, None)
    day = day.with_columns(video_rate.alias("video_ppm"), interaction_rate.alias("interaction_ppm")).with_columns(
        (pl.col("video_ppm").log1p().fill_null(0) + 0.6 * pl.col("interaction_ppm").log1p().fill_null(0)).alias("intensity"))
    catalog = summaries(occurrences, day, selected, quote_group, names, store.end, rediscovered, categories)
    lookup = pl.DataFrame([(key, value[0]) for key, value in names.items()],
                          schema={"cluster": pl.Int32, "phenomenon_id": pl.String}, orient="row")
    month_tables = [
        ("culture_catalog", catalog, "start_date"),
        ("culture_daily", day.join(lookup, on="cluster").drop("cluster"), "date"),
    ]
    publication = work / "publication"
    staged = {}
    for name, frame, date_col in month_tables:
        schema = store.schema(name)
        target = publication / name
        target.mkdir(parents=True, exist_ok=True)
        grouped = frame.select(pl.col(column).cast(dtype) for column, dtype in schema.items()).with_columns(
            pl.col(date_col).dt.strftime("%Y-%m").alias("_month"))
        written = []
        for (month,), partition in grouped.partition_by("_month", as_dict=True, include_key=False).items():
            destination = target / f"{month}.parquet"
            temporary = target / f"{month}.tmp"
            partition.write_parquet(temporary, compression="zstd")
            temporary.replace(destination)
            written.append(destination)
        staged[name] = written
    target = publication / "culture_occurrences"
    target.mkdir(parents=True, exist_ok=True)
    schema = store.schema("culture_occurrences")
    written = []
    for path in files:
        temporary = target / f"{path.stem}.tmp"
        destination = target / path.name
        links = (attach_origins(read_matches(path)).join(lookup.lazy(), on="cluster")
                 .group_by("phenomenon_id", "bvid", "date", "channel").agg(
                     pl.len().alias("observed_count"), pl.col("variants").explode().unique().sort(),
                     pl.col("origin").first(), pl.col("category").first()))
        links.select(
            pl.col(column).cast(dtype) for column, dtype in schema.items()
        ).sink_parquet(temporary, compression="zstd")
        temporary.replace(destination)
        written.append(destination)
    staged["culture_occurrences"] = written
    state = store.checkpoint_file.parent
    with FileLock(state / "write.lock"):
        for table, files in staged.items():
            live = store._table_dir(table)
            live.mkdir(parents=True, exist_ok=True)
            current = set()
            for path in files:
                destination = live / path.name
                path.replace(destination)
                current.add(destination)
            for obsolete in set(live.glob("????-??.parquet")).difference(current):
                obsolete.unlink()
    metrics["published"] = catalog.height
    metrics["by_peak_year"] = dict(sorted(catalog.group_by(pl.col("peak_date").dt.year()).len().iter_rows()))
    metrics["published_rediscovered"] = int(catalog["rediscovered"].sum())
    (work / "final_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
