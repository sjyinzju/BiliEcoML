"""Measure propagation of the accepted clusters in raw monthly partitions."""

from datetime import timedelta
from hashlib import blake2s
from collections import Counter
import json
import unicodedata

from ahocorasick_rs import BytesAhoCorasick, MatchKind
from filelock import FileLock
from gensim.models import KeyedVectors
import numpy as np
import polars as pl
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from processing.culture_corpus import compact, matching_text, normalized, raw_texts, text_expr, words
from processing.culture_graph import embedding_center
from processing.culture_supervision import POSITIVE, align, mixed_clusters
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
        end = positions[start + len(phrase) - 1] + 1
        result = text[positions[start]:end]
        if end < len(text) and text[end] == "》" and result.count("《") > result.count("》"):
            result += "》"
        return result
    return phrase


def choose_names(selected, representative):
    names = {}
    # The quote reservoir is capped per term. Rank forms by their observed
    # frequency, then restore spelling from distinct literal titles.
    forms = (selected.group_by("cluster", "term").agg(pl.col("n").sum())
             .sort(["cluster", "n", "term"], descending=[False, True, False])
             .group_by("cluster", maintain_order=True).agg(pl.struct("term", "n").head(16)))
    scopes = (selected.select("cluster", "term", "start", "end").unique().sort("cluster", "term", "start", "end")
              .group_by("cluster").agg(pl.struct("term", "start", "end").alias("span")))
    for cluster, group, spans in forms.join(scopes, on="cluster").iter_rows():
        volume = {item["term"]: item["n"] for item in group}
        captions = {item["text"]: compact(item["text"]) for item in representative[cluster] if item["literal"]}
        variants, support = {}, {}
        clauses = Counter(part for text in captions for part in set(normalized(text).split()))
        for term in volume:
            spelling = Counter(displayed_phrase(text, term) for text, caption in captions.items() if term in caption)
            if spelling:
                variants[term] = min(spelling, key=lambda v: (-spelling[v], len(v), v))
                support[term] = volume[term] * np.sqrt((1 + clauses[term]) / (2 + spelling.total()))
        intact = [word for word in variants if not any(
            word != other and word in other and volume[other] >= 0.55 * volume[word]
            and len(other) < 2 * len(word) for other in variants)]
        intact.sort(key=support.get, reverse=True)
        strongest = intact[0] if intact else next(iter(volume))
        name = variants.get(strongest, strongest)
        aliases = [name] + [variants[p] for p in intact if p not in strongest and strongest * 2 not in p]
        scope = [(row["term"], row["start"], row["end"]) for row in spans]
        identity = "BC" + blake2s(json.dumps(scope, ensure_ascii=False).encode(), digest_size=7).hexdigest()
        names[cluster] = (identity, name, aliases)
    return names


def closest_context(char, semantic, reference_char, reference_semantic, *, calibrating=False):
    scores = np.empty(char.shape[0], dtype=np.float32)
    reference_size = reference_char.shape[0]
    step = max(1, 1_000_000 // reference_size)
    reference_lexical = reference_char.T
    reference_meaning = reference_semantic.T
    for start in range(0, char.shape[0], step):
        stop = min(start + step, char.shape[0])
        sim = (char[start:stop] @ reference_lexical).toarray()
        np.maximum(sim, semantic[start:stop] @ reference_meaning, out=sim)
        if calibrating:
            sim[np.arange(stop - start), np.arange(start, stop)] = -1
        scores[start:stop] = sim.max(axis=1)
    return scores


def short_anchors(selected, membership):
    """Distinguish productive two-character anchors from pieces of longer words."""
    uses = selected.group_by("cluster", "term").agg(pl.col("n").sum())
    anchors = uses.filter((pl.col("term").str.len_chars() == 2)
                          & (pl.col("n") == pl.col("n").max().over("cluster")))
    terms = anchors["term"].unique().to_list()
    if not terms:
        return []
    competition = (membership.filter(pl.col("term").str.contains_any(terms))
                   .group_by("cluster", "term").agg(pl.col("n").sum()))
    return [t for t, n in anchors.select("term", "n").iter_rows()
            if n >= competition.filter(pl.col("term").str.contains(t, literal=True))["n"].max()]


class UsageAttribution:
    """Assign observed mentions using lexical and learned context examples."""

    def __init__(self, selected, membership, examples, embeddings):
        self.terms = selected["term"].unique().sort()
        self.inline = short_anchors(selected, membership)
        keys = ["term", "cluster"]
        observed = membership.filter(pl.col("term").is_in(self.terms.implode()))
        self.periods = observed.select(*keys, "start", "end", "n")
        self.links = (observed.group_by(keys).agg(pl.col("n").sum())
                      .with_columns((pl.col("n") / pl.col("n").sum().over("term")).alias("purity"))
                      .join(examples.select(keys).unique(), on=keys, how="semi")
                      .join(selected.select(keys).unique().with_columns(pl.lit(True).alias("selected")),
                            on=keys, how="left"))
        rivals = self.links.filter(pl.len().over("term") > 1)
        competing = set(rivals["cluster"])
        self.matcher = BytesAhoCorasick([t.encode("utf-8") for t in self.terms], matchkind=MatchKind.LeftmostLongest)
        self.embeddings = embeddings
        self.mean_embedding = embedding_center(embeddings)
        grouped = self.links.group_by("cluster").agg("term")
        aliases = {c: sorted(set(t), key=len, reverse=True) for c, t in grouped.iter_rows()}
        clean = examples.select("cluster", "term", "text").unique().sort("cluster", "text", "term")
        contexts = []
        for cluster, term, title in clean.iter_rows():
            actual = compact(title)
            if term not in actual:
                term = next((word for word in aliases[cluster] if word in actual), term)
            contexts.append(actual.replace(term, " "))
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=2, dtype=np.float32)
        lexical = self.vectorizer.fit_transform(contexts)
        semantic = self.semantic_contexts(contexts)
        self.profiles = {}
        clusters, counts = np.unique(clean["cluster"].to_numpy(), return_counts=True)
        offset = 0
        for cluster, count in zip(clusters, counts):
            span = slice(offset, offset + count)
            char, meaning = lexical[span], semantic[span]
            reference = (float(np.quantile(closest_context(char, meaning, char, meaning, calibrating=True), 0.25))
                         if count > 1 else 0.0)
            # A single atypical quotation should not win the comparison
            # between two senses. Represent each by its masked context centre.
            centre = None
            if cluster in competing:
                centre = (normalize(csr_matrix(char.sum(axis=0))),
                          normalize(meaning.sum(axis=0, keepdims=True)).ravel())
            self.profiles[cluster] = char, meaning, reference, centre
            offset += count

    def semantic_contexts(self, texts):
        model = self.embeddings
        lookup = model.key_to_index
        projections = np.zeros((len(texts), model.vector_size), dtype=np.float32)
        for index, text in enumerate(texts):
            used = {lookup[token] for token in words(text) if token in lookup}
            if used:
                context = model.vectors[list(used)].mean(axis=0) - self.mean_embedding
                length = np.linalg.norm(context)
                if length:
                    projections[index] = context / length
        return projections

    def month_links(self, month):
        # Local support competes across accepted and rejected readings alike.
        active = (self.periods.filter((pl.col("start") <= month) & (pl.col("end") >= month))
                  .group_by("term", "cluster").agg(pl.sum("n").alias("local"))
                  .with_columns(pl.sum("local").over("term").alias("total")))
        return (self.links.join(active.select("term", "total").unique(), on="term", how="left")
                .join(active.drop("total"), on=["term", "cluster"], how="left")
                .with_columns(pl.col("local", "total").fill_null(0)))

    def attribute(self, docs, links):
        hits = match_documents(docs, self.terms, self.matcher).filter("literal").join(links, on="term")
        # When a longer expression dominates, require an explicit boundary.
        spaced = pl.concat_str(pl.lit(" "), text_expr(pl.col("text"), separated=True), pl.lit(" "))
        unit = pl.concat_str(pl.lit(" "), pl.col("term"), pl.lit(" "))
        hits = hits.filter((pl.col("term").str.len_chars() > 2) | pl.col("term").is_in(self.inline)
                           | spaced.str.contains(unit, literal=True))
        if hits.is_empty():
            return hits.select("cluster", pl.lit([], dtype=pl.List(pl.String)).alias("variants"),
                               "bvid", "date", "channel", "category", "source_bvid", "origin")
        context = [caption.replace(term, " ") for caption, term in hits.select("caption", "term").iter_rows()]
        char = self.vectorizer.transform(context)
        meaning = self.semantic_contexts(context)
        clusters = hits["cluster"].to_numpy()
        ordered = np.argsort(clusters, kind="stable")
        boundaries = np.flatnonzero(np.diff(clusters[ordered])) + 1
        similarity = np.zeros(len(context), dtype=np.float32)
        relative = np.zeros(len(context), dtype=np.float32)
        for order in np.split(ordered, boundaries):
            ref_char, ref_meaning, reference, centre = self.profiles[clusters[order[0]]]
            if centre is not None:
                lex, vector = centre
                similarity[order] = (char[order] @ lex.T).toarray().ravel() + meaning[order] @ vector
            relative[order] = closest_context(char[order], meaning[order], ref_char, ref_meaning) - reference
        total = hits["total"].to_numpy()
        lexical = (hits["local"].to_numpy() + hits["purity"].to_numpy()) / (total + 1)
        base = (lexical - 0.5) * np.where(total > 0, 0.18, 0.06)
        affinity = relative + np.maximum(base, 0)
        standalone = hits.select((pl.col("caption") == pl.col("term")).alias("standalone")).to_series().to_numpy()
        admissible = (affinity >= 0) | (standalone & (lexical > 0.5))
        return (hits.with_columns(pl.Series("observed", admissible), pl.Series("affinity", similarity + base))
                .sort("affinity", descending=True).unique(["_doc", "term"], keep="first").filter("selected", "observed")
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


def observed_examples(store, samples, observed):
    """Only quote forms attributed to this group on the original host, day and channel."""
    keys = ["bvid", "date", "channel"]
    forms = (observed.select(*keys, "cluster", pl.col("variants").alias("term")).explode("term")
             .collect(engine="streaming"))
    visible = text_expr(pl.col("text")).str.contains(pl.col("term"), literal=True)
    examples = (samples.filter(pl.col("literal") & visible)
                .join(forms, on=[*keys, "cluster", "term"], how="semi")
                .select(*keys, "cluster", "term", "text", "order"))
    # The bounded sample may only contain uses assigned to a stronger, longer form.
    missing = (forms.join(examples.select("cluster").unique(), on="cluster", how="anti")
               .with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"),
                             (pl.col("channel") == "video").alias("video")))
    for (month, video), subset in missing.partition_by("month", "video", as_dict=True).items():
        table = "videos" if video else "interactions"
        raw = store.scan(table, month=month).filter(pl.col("bvid").is_in(subset["bvid"].implode()))
        extra = (raw_texts(raw, table).select(*keys, "text").join(subset.lazy(), on=keys)
                 .filter(visible).with_columns(pl.struct("bvid", "text").hash(seed=827).alias("order"))
                 .select(examples.columns).collect(engine="streaming"))
        examples.vstack(extra, in_place=True)
    return example_group(examples, "cluster")


def summaries(frame, daily, selected, reps, names, end, known, categories):
    totals = (frame.group_by("cluster").agg(
        pl.col("bvid").n_unique().alias("video_count"),
        pl.col("origin").filter(pl.col("channel") == "video").n_unique().alias("independent_video_count"),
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
        near = sorted(reps[cluster],
                      key=lambda r: (-sum(compact(a) in compact(r["text"]) for a in aliases[:8]),
                                     r["channel"] != "video", abs(len(r["text"]) - 24), r["order"]))
        quotes = {}
        seen = set()
        for r in near:
            text = compact(r["text"])
            if not text or not r["bvid"] or r["bvid"] in quotes or text in seen:
                continue
            quotes[r["bvid"]] = (r["channel"], str(r["date"]), r["text"])
            seen.add(text)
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
    version = f"dated-context:{selection.st_mtime_ns}:{selection.st_size}"
    epoch = replay / "selection.txt"
    if not epoch.is_file() or epoch.read_text(encoding="utf-8") != version:
        for previous in replay.glob("????-??.parquet"):
            previous.unlink()
        epoch.write_text(version, encoding="utf-8")
    terms = selected["term"].unique()
    short = terms.filter(terms.str.len_chars() == 2).to_list()
    uses = (pl.scan_parquet(work / "membership.parquet").select("cluster", "term", "n", "start", "end")
            .filter(pl.col("term").is_in(terms.implode()) | pl.col("term").str.contains_any(short))
            .collect(engine="streaming"))
    embeddings = KeyedVectors.load(str(work / "word2vec.kv"), mmap="r")
    competing = (uses.filter(pl.col("term").is_in(terms.implode()))
                 .join(selected.select("cluster"), on="cluster", how="anti")
                 .select("term", "cluster").unique())
    if competing.height:
        other = (scan_cluster_examples(work, clusters=competing["cluster"].unique()).filter("literal")
                 .join(competing.lazy(), on=["term", "cluster"], how="semi")
                 .select(samples.columns).collect(engine="streaming"))
        samples = pl.concat([samples, other])
    attribution = UsageAttribution(selected, uses, samples, embeddings)
    patterns = attribution.terms.to_list()
    for month in months:
        path = replay / f"{month}.parquet"
        if path.is_file():
            continue
        results = []
        links = attribution.month_links(month)
        for batch in raw_blocks(store, month):
            # Match the actual caption or reply before doing full normalization.
            # Description and tag mentions alone do not constitute adoption.
            visible = batch.filter(matching_text(pl.col("text")).str.contains_any(patterns))
            if visible.height:
                results.append(attribution.attribute(prepare_documents(visible), links))
        hits = pl.concat(results) if results else attribution.attribute(prepare_documents(batch.head(0)), links)
        temporary = path.with_suffix(".tmp")
        hits.write_parquet(temporary, compression="zstd")
        temporary.replace(path)
        print(f"{month}: {hits.height:,} attributed records", flush=True)
    return replay


def observed_coverage(known, selected, samples, observations, rejected):
    """Report correspondence after scoring. Only returned clusters can count."""
    # An unrelated homonym can otherwise win the label match and hide a
    # genuinely distinct group already selected by the same frozen model.
    selected = selected.filter(~pl.col("cluster").is_in(sorted(rejected)))
    members = selected.drop("node").with_row_index("node")
    aligned = align(known, members, samples.lazy())
    missed = [r for r in aligned if r["label"] in POSITIVE and r["cluster"] is None]
    # A complete quotation can travel from a title to a comment on another
    # video. Require independent hosts and sources. A fragment alone still
    # needs two direct title uses in one group where it leads.
    references = {bv for row in missed for bv in row["bvids"]}
    forms = (selected.group_by("cluster", "term").agg(pl.sum("n"))
             .with_columns(pl.col("term").sort_by(["n", "term"], descending=[True, False])
                           .first().over("cluster").alias("main"))
             .rename({"term": "variants"}))
    uses = (observations.filter(pl.col("bvid").is_in(sorted(references)))
            .select("cluster", "bvid", "origin", "channel", "variants").explode("variants")
            .join(forms.lazy(), on=["cluster", "variants"]).collect(engine="streaming"))
    for row in missed:
        name = compact(row["name"])
        hits = uses.filter(pl.col("bvid").is_in(row["bvids"]))
        # Workbook names can describe a phenomenon instead of quoting it.
        # Require the same complete, independently witnessed phrase on two
        # original works, and a leading form that belongs to that phrase.
        witnessed = sorted(a for a in {name, *row["aliases"]} if sum(a in t for t in row["witnesses"]) >= 2)
        full = (hits.filter(pl.col("variants").is_in(witnessed),
                            pl.col("variants").str.contains(pl.col("main"), literal=True))
                .filter(pl.col("bvid").n_unique().over("variants") >= 2,
                        pl.col("origin").n_unique().over("variants") >= 2))
        if not full.is_empty():
            matches = set(full.filter(pl.col("n") == pl.col("n").max().over("variants"))["cluster"])
        else:
            # In the same group one work may use the complete title and
            # another the independently recurring short form.
            pairs = (hits.filter(pl.col("channel") == "video",
                                 pl.lit(name).str.contains(pl.col("main"), literal=True),
                                 (pl.col("variants") == pl.col("main")) | (pl.col("variants") == name))
                     .group_by("cluster", "main").agg(pl.col("bvid").n_unique(), pl.col("origin").n_unique()))
            matches = {cluster for cluster, term, hosts, sources in pairs.iter_rows()
                       if min(hosts, sources) >= 2 and sum(term in text for text in row["witnesses"]) >= 2}
        if len(matches) == 1:
            row["cluster"] = matches.pop()
    excluded = mixed_clusters(aligned)
    return {row["cluster"]: row["year"] for row in aligned
            if row["label"] in POSITIVE and row["cluster"] is not None
            and row["cluster"] not in excluded}


def publish(store, months, work, metrics, known, independent, rejected, experiment=None):
    selected = pl.read_parquet(work / "selected.parquet")
    samples = (scan_cluster_examples(work, clusters=selected["cluster"].unique())
               .join(selected.select("cluster", "term").lazy(), on=["cluster", "term"], how="semi")
               .collect(engine="streaming"))
    replay = replay_partitions(store, months, work, selected, samples)
    names = choose_names(selected, example_group(samples, "cluster"))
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
    rediscovered = observed_coverage(known, selected, samples, occurrences, rejected)
    metrics["observed_independent"] = len(observed_coverage(independent, selected, samples, occurrences, rejected))
    metrics["observed_by_label_year"] = dict(sorted(Counter(rediscovered.values()).items()))
    quote_group = observed_examples(store, samples, observed)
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
    state = store.checkpoint_file.parent if experiment is None else work
    with FileLock(state / "write.lock"):
        for table, files in staged.items():
            live = store._table_dir(table) if experiment is None else experiment / table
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
