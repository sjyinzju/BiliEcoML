"""Measure the contexts, origins and time series of mined expressions."""

from collections import defaultdict
from errno import EIO
import json
from time import sleep
from ahocorasick_rs import BytesAhoCorasick, MatchKind
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from processing.culture_corpus import (
    BLOCK_ROWS, ascii_word_interiors, exact_repeats, match_utf8_documents, raw_texts, reply_body,
    source_key, with_normalization,
)


USE_CUES = (
    ("模仿", "复刻", "改编", "二创", "接梗", "鬼畜", "仿拍", "空耳", "玩梗", "致敬", "配音", "同人"),
    ("挑战", "同款", "打卡", "变装", "自制", "跟跳", "挑战赛", "跟风", "开箱", "约拍", "亲测"),
    ("正片", "合集", "录播", "饭拍", "回放", "精彩片段", "字幕", "全场", "第集", "全集", "动态漫"),
    ("通报", "发布会", "获奖", "夺冠", "开播", "新闻", "媒体", "采访", "政策", "最新消息"),
    ("满减", "优惠券", "促销", "购物车", "限时", "到手价", "直播间", "全网最低", "福利"),
    ("什么梗", "原梗", "名场面", "出处", "为什么火", "怎么火", "网络用语", "爆火", "出圈"),
)


def archive_counts(store, table):
    return {p.stem: pq.read_metadata(p).num_rows for p in store._partition_paths(table)}


def phrase_support():
    titles = pl.col("titles").log(2)
    replies = pl.col("replies").log(2)
    return ((pl.col("title") / titles + pl.col("interaction") / replies + pl.col("metadata") / titles)
            * pl.col("term").str.len_chars().log1p()).alias("support")


def temporal_gain(rows, horizon_v, horizon_i):
    def excess(local, volume, horizon, total):
        actual = pl.col(local).cast(pl.Float64)
        background = (horizon - pl.col(volume) + 1).clip(lower_bound=1)
        expected = (pl.col(total) - actual + 1) * pl.col(volume) / background
        improvement = actual * ((actual + 1) / (expected + 1)).log() - actual + expected
        return pl.when(actual > expected).then(improvement.clip(0)).otherwise(0.0)

    return rows.with_columns(
        (excess("title", "titles", horizon_v, "all_titles")
         + excess("interaction", "replies", horizon_i, "all_replies")).alias("gain"))


def sufficient_usage():
    return ((pl.col("gain") >= (pl.col("titles") + pl.col("replies")).log())
            | (pl.col("support") >= 9.0) | (pl.col("search") > 0)
            | (pl.col("metadata") * pl.col("term").str.len_chars() >= pl.col("titles").log() * 2))


def repeated_clauses(store, month):
    """Recognize phrases used as a complete text span in separate works."""
    proposed = []
    for table, text in (("videos", pl.col("title")),
                        ("interactions", reply_body(pl.col("text"), pl.col("content_type")))):
        fields = (text.fill_null("").str.normalize("NFKC").str.to_lowercase()
                  .str.replace_all(r"[\p{P}\p{Zl}\p{Zp}\r\n]+", "\x02")
                  .str.replace_all(r"[^\p{L}\p{N}\x02]+", "").str.split("\x02"))
        proposed.append(exact_repeats(store.scan(table, month=month), fields).select("term"))
    return pl.concat(proposed).unique().with_columns(pl.lit(month).alias("month"))


def clause_episodes(store, months, work, phrases, videos, interactions):
    """Use adjacent-month support for complete expressions missing from the local inventory."""
    fields = ("title", "interaction", "metadata", "search")
    available = {path.stem: path for path in sorted((work / "grams").glob("????-??.parquet")) if path.stem in videos}
    existing = phrases.lazy().select("term", "month")
    missing = {}
    for month in months:
        present = (pl.scan_parquet(available[month]).select("term", *fields)
                   .with_columns(pl.lit(month).alias("month")).join(repeated_clauses(store, month),
                                                                  on=["term", "month"], how="semi"))
        added = (present.join(existing.filter(pl.col("month") == month), on=["term", "month"], how="anti")
                 .collect(engine="streaming"))
        if not added.is_empty():
            missing[month] = added
    if not missing:
        return phrases.head(0)

    terms = pl.concat([rows.select("term") for rows in missing.values()]).unique().lazy()
    history = pl.concat([pl.scan_parquet(file).select("term", "title", "interaction")
                         .join(terms, on="term", how="semi") for file in available.values()], parallel=False)
    totals = history.group_by("term").agg(pl.col("title").sum().alias("all_titles"),
                                          pl.col("interaction").sum().alias("all_replies")).collect(engine="streaming")
    horizon_v = sum(videos[month] for month in available)
    horizon_i = sum(interactions.get(month, 0) for month in available)
    slots = {m: int(m[:4]) * 12 + int(m[5:]) for m in available}
    bank, retained = {}, []
    for month, local in missing.items():
        neighbours = [m for m, slot in slots.items() if abs(slots[month] - slot) <= 1]
        bank = {m: bank[m] if m in bank else pl.read_parquet(available[m], columns=["term", *fields])
                for m in neighbours}
        active = local.select("term")
        pooled = (pl.concat([part.lazy().join(active.lazy(), on="term", how="semi") for part in bank.values()])
                  .group_by("term").agg(pl.col(fields).sum()).join(totals.lazy(), on="term")
                  .with_columns(pl.lit(sum(max(2, videos[m]) for m in neighbours)).alias("titles"),
                                pl.lit(sum(max(2, interactions.get(m, 0)) for m in neighbours)).alias("replies"))
                  .with_columns(phrase_support()))
        score = temporal_gain(pooled, horizon_v, horizon_i).filter(sufficient_usage()).select("term", "support", "gain")
        retained.append(local.lazy().join(score, on="term").select(phrases.columns).collect(engine="streaming"))
    return pl.concat(retained)

def phrase_inventory(store, months, work):
    """Compare monthly and repeated-clause episode use with the archive background."""
    videos, interactions = (archive_counts(store, table) for table in ("videos", "interactions"))
    windows = []
    for month in months:
        titles = max(2, videos.get(month, 0))
        replies = max(2, interactions.get(month, 0))
        inventory = (pl.scan_parquet(work / "grams" / f"{month}.parquet")
                     .with_columns(pl.lit(month).alias("month"), pl.lit(titles).alias("titles"),
                                   pl.lit(replies).alias("replies")).with_columns(phrase_support())
                     .filter((pl.col("support") >= 1.1) | (pl.col("search") > 0)))
        windows.append(inventory)
    observed = pl.concat(windows)
    total = observed.group_by("term").agg(
        pl.col("title").sum().alias("all_titles"), pl.col("interaction").sum().alias("all_replies"))
    horizon_v = sum(videos[m] for m in months)
    horizon_i = sum(interactions.get(m, 0) for m in months)
    retained = (temporal_gain(observed.join(total, on="term"), horizon_v, horizon_i)
                .filter(sufficient_usage()).select("term", "month", "title", "interaction", "metadata",
                                                    "search", "support", "gain"))
    monthly = retained.collect(engine="streaming")
    episodes = clause_episodes(store, months, work, monthly, videos, interactions)
    phrases = pl.concat([monthly, episodes])
    print(f"{phrases['term'].n_unique():,} lexical expressions, {phrases.height:,} active expression-months"
          f" ({len(episodes):,} recovered from complete source clauses)", flush=True)
    return phrases

def raw_blocks(store, month, *, skip=0):
    """Bound the scan by stored row groups and resume at a block boundary."""
    ordinal = 0
    for table, columns in (("videos", ["bvid", "publish_date", "category", "title", "description", "tags", "topic"]),
                           ("interactions", ["bvid", "date", "content_type", "text"])):
        path = store._table_dir(table) / f"{month}.parquet"
        if not path.is_file():
            continue
        file = pq.ParquetFile(path)
        metadata = file.metadata
        groups, count = [], 0
        try:
            for group in range(metadata.num_row_groups):
                groups.append(group)
                count += metadata.row_group(group).num_rows
                if count >= BLOCK_ROWS or group == metadata.num_row_groups - 1:
                    if ordinal >= skip:
                        for delay in (2, 6, 15, 30, None):
                            try:
                                if file is None:
                                    file = pq.ParquetFile(path)
                                batch = file.read_row_groups(groups, columns=columns)
                            except OSError as error:
                                if error.errno != EIO:
                                    raise
                                if delay is None:
                                    raise OSError(EIO, f"Failed to read row groups {groups[0]}–{groups[-1]}", path) from error
                                if file is not None:
                                    file.close()
                                    file = None
                                print(f"{month} {table} rows {groups[0]}–{groups[-1]}: retrying read in {delay}s",
                                      flush=True)
                                sleep(delay)
                            else:
                                break
                        yield raw_texts(pl.from_arrow(batch), table)
                    ordinal += 1
                    groups, count = [], 0
        finally:
            if file is not None:
                file.close()


def prepare_documents(frame):
    return with_normalization(frame.lazy()).with_columns(
        source_key().alias("origin"), pl.col("bvid").hash(seed=982).alias("host"),
        pl.struct("bvid", "caption", "channel").hash(seed=827).alias("order"),
        pl.col("text").str.contains(r"[“”「」『』《》]").alias("quoted"),
        (pl.col("source_bvid").is_not_null() & pl.col("source_bvid").ne(pl.col("bvid"))).alias("copy"),
        **{f"usage_{i}": pl.col("norm").str.contains_any(cues) for i, cues in enumerate(USE_CUES)},
    ).drop("body").collect()


def match_documents(docs, terms, matcher):
    offsets, loc, data = match_utf8_documents(docs["surface"], matcher, overlapping=False)
    if len(data):
        original = "\x01".join(docs["norm"]).encode()
        interior = ascii_word_interiors(np.frombuffer(original, dtype=np.uint8))
        valid = ~interior[data[:, 1]] & ~interior[data[:, 2]]
        loc, data = loc[valid], data[valid]
    caption_bytes = docs["title_surface"].str.len_bytes().to_numpy()
    starts = docs.select(pl.col("surface").str.starts_with(pl.col("title_surface"))).to_series().to_numpy()
    direct = starts[loc] & (data[:, 2] <= offsets[loc] + caption_bytes[loc])
    indexed = pl.DataFrame({"_doc": loc.astype(np.uint32), "term_id": data[:, 0].astype(np.uint32),
                            "literal": direct})
    hits = indexed.group_by("_doc", "term_id").agg(pl.col("literal").any())
    joined = (hits.with_columns(terms.gather(hits["term_id"]).alias("term")).drop("term_id")
              .join(docs.with_row_index("_doc"), on="_doc"))
    term = pl.col("term")
    visible = pl.col("title_surface").str.contains(term, literal=True)
    elsewhere = pl.col("literal") | ~visible
    title_uses = joined.filter(~elsewhere)
    latin_start = term.str.contains(r"^[a-z0-9]")
    latin_end = term.str.contains(r"[a-z0-9]$")
    latin_edge = latin_start | latin_end
    boundary = pl.lit(r"(?-u:\b)")
    spaced = term.str.replace_all(r"([\p{L}\p{N}])", " *$1").str.strip_prefix(" *")
    whole_word = pl.concat_str(pl.when(latin_start).then(boundary).otherwise(pl.lit("")),
                               spaced, pl.when(latin_end).then(boundary).otherwise(pl.lit("")))
    bounded = title_uses.filter(latin_edge).with_columns(
        pl.col("title_text").str.contains(whole_word).alias("literal"))
    chinese = title_uses.filter(~latin_edge).with_columns(pl.lit(True).alias("literal"))
    return pl.concat([joined.filter(elsewhere), chinese, bounded]).drop("norm", "title_surface", "title_text")


def aggregate_block(frame):
    video = pl.col("channel") == "video"
    repeat = pl.col("signature").filter(video)
    examples = pl.struct("bvid", "category", "channel", "date", pl.col("text").str.head(160), "literal", "order")
    reservoir = pl.len().cast(pl.Float32).log1p().ceil().cast(pl.UInt32)
    literal = pl.col("literal")
    exact = pl.col("term") == pl.col("caption")
    return frame.group_by("term", "channel").agg(
        pl.len().alias("records"),
        pl.col("host").n_unique().alias("hosts"),
        pl.col("origin").n_unique().alias("origins"),
        repeat.n_unique().alias("shapes"),
        literal.sum().alias("direct"),
        exact.sum().alias("standalone"),
        (literal & pl.col("quoted")).sum().alias("direct_quoted"),
        pl.col("copy").sum().alias("copies"),
        pl.col("quoted").sum().alias("quoted"),
        pl.col("date").n_unique().alias("days"),
        pl.col("caption").str.len_chars().sum().alias("length"),
        *((pl.col(f"usage_{i}") & pl.col("literal")).sum().alias(f"usage_{i}") for i in range(len(USE_CUES))),
        pl.col("origin").hash(seed=942).unique().bottom_k(12).alias("sources"),
        examples.sort_by(["literal", "order"], descending=[True, False]).head(reservoir).alias("examples"),
    )


def merge_month(parts):
    return pl.concat(parts).group_by("term", "channel").agg(
        pl.exclude("term", "channel", "examples", "sources").sum(),
        pl.col("sources").explode().unique().bottom_k(12),
        pl.col("examples").explode().sort_by(
            [pl.col("examples").explode().struct.field(key) for key in ("literal", "order")],
            descending=[True, False]).head(pl.col("records").sum().cast(pl.Float32).log1p().ceil().cast(pl.UInt32)),
    )


def observe_month(store, month, work, terms):
    path = work / "observed" / f"{month}.parquet"
    if path.is_file():
        return
    checkpoint = path.with_suffix("")
    checkpoint.mkdir(parents=True, exist_ok=True)
    measurements = sorted(checkpoint.glob("[0-9][0-9][0-9][0-9].parquet"))
    finished = int(measurements[-1].stem) if measurements else 0
    parts = []
    exposures = []
    phrases = pl.Series("term", terms, dtype=pl.String)
    matcher = BytesAhoCorasick([term.encode("utf-8") for term in terms], matchkind=MatchKind.LeftmostLongest)
    def checkpoint_batch(index):
        batch_path = checkpoint / f"{index:04}.parquet"
        pl.concat(exposures).group_by("date", "channel").agg(pl.col("len").sum()).write_parquet(
            batch_path.with_suffix(".exposure.parquet"), compression="zstd")
        merge_month(parts).write_parquet(batch_path.with_suffix(".tmp"), compression="zstd")
        batch_path.with_suffix(".tmp").replace(batch_path)
        measurements.append(batch_path)
        parts.clear()
        exposures.clear()

    index = finished
    for index, batch in enumerate(raw_blocks(store, month, skip=finished), start=finished + 1):
        docs = prepare_documents(batch)
        exposures.append(docs.group_by("date", "channel").len())
        hit = match_documents(docs, phrases, matcher)
        parts.append(aggregate_block(hit))
        if len(parts) == 6:
            checkpoint_batch(index)
    if parts:
        checkpoint_batch(index)
    exposure = (pl.scan_parquet([p.with_suffix(".exposure.parquet") for p in measurements])
                .group_by("date", "channel").agg(pl.col("len").sum()).collect(engine="streaming"))
    measured = merge_month([pl.scan_parquet(measurements)]).collect(engine="streaming")
    measured.write_parquet(path.with_suffix(".tmp"), compression="zstd")
    exposure.write_parquet(path.with_suffix(".exposure.parquet"), compression="zstd")
    path.with_suffix(".tmp").replace(path)
    for temporary in checkpoint.iterdir():
        temporary.unlink()
    checkpoint.rmdir()
    print(f"{month}  {measured.height:,} observed expression/carrier pairs", flush=True)


def observe(store, months, work, phrases, *, needed=None):
    for index, month in enumerate(months):
        if (needed is not None and month not in needed) or (work / "observed" / f"{month}.parquet").is_file():
            continue
        number = lambda m: int(m[:4]) * 12 + int(m[5:])
        adjacent = [m for m in months[max(0, index - 1):index + 2] if abs(number(m) - number(month)) <= 1]
        terms = phrases.filter(pl.col("month").is_in(adjacent))["term"].unique().sort().to_list()
        observe_month(store, month, work, terms)


def example_group(examples, key):
    groups = defaultdict(list)
    for item in examples.iter_rows(named=True):
        groups[item[key]].append(item)
    return groups


def scan_cluster_examples(work, *, clusters=None):
    reports = json.loads((work / "relations.json").read_text(encoding="utf-8"))
    paths = [work / "communities" / f"{report['first_month']}.quotes.parquet" for report in reports]
    selected = None if clusters is None else pl.col("cluster").is_in(clusters.implode())
    if len(paths) == 1:
        examples = pl.scan_parquet(paths[0])
        return examples if selected is None else examples.filter(selected)
    mapping = pl.scan_parquet(work / "community_map.parquet")
    if selected is not None:
        assigned = mapping.filter(selected).collect(engine="streaming")
        frames, offset = [], 0
        for path, report in zip(paths, reports):
            stop = offset + report["communities"]
            local = (assigned.filter(pl.col("local").is_between(offset, stop, closed="left"))
                     .with_columns(pl.col("local") - offset))
            offset = stop
            if local.is_empty():
                continue
            frames.append(pl.scan_parquet(path).filter(pl.col("cluster").is_in(local["local"].implode()))
                          .rename({"cluster": "local"}).join(local.lazy(), on="local").drop("local"))
        if frames:
            return pl.concat(frames)
        return pl.scan_parquet(paths[0]).limit(0).select(
            pl.exclude("cluster"), pl.col("cluster").cast(assigned.schema["cluster"]))
    frames, offset = [], 0
    for path, report in zip(paths, reports):
        frames.append(pl.scan_parquet(path).with_columns((pl.col("cluster") + offset).alias("local")).drop("cluster"))
        offset += report["communities"]
    return pl.concat(frames).join(mapping, on="local").drop("local")
