"""Measure sampled use in the same way before and after graph clustering."""

from collections import defaultdict
from itertools import groupby

import numpy as np
import polars as pl

from processing.culture_corpus import source_key


def identify(docs):
    return (
        docs.with_row_index("doc").with_columns(
            pl.col("bvid").hash(seed=982).alias("host"),
            source_key().hash(seed=982).alias("origin"),
            pl.struct("bvid", "signature").hash(seed=182).alias("selection"),
            (pl.col("source_bvid").is_not_null() & pl.col("source_bvid").ne(pl.col("bvid"))).alias("copy"),
        )
    )


def vocab_by_year(months, work):
    outcome = {}
    for year, parts in groupby(months, key=lambda month: int(month[:4])):
        bank = (pl.concat([pl.read_parquet(work / "vocabulary" / f"{month}.parquet") for month in parts])
                .group_by("term").agg(pl.col("salience").max()).sort("term"))
        outcome[year] = bank
    return outcome


def match_month(docs, terms):
    return (docs.select("doc", pl.col("surface").str.extract_many(terms, overlapping=True).list.unique()
                        .alias("term"), pl.col("caption").str.replace_all(" ", "").str.extract_many(
                            terms, overlapping=True).alias("caption_terms"))
            .explode("term").drop_nulls("term")
            .with_columns(pl.col("caption_terms").list.contains(pl.col("term")).alias("direct"))
            .drop("caption_terms"))


def aggregate(docs, matches, key):
    video = pl.col("channel") == "video"
    views = pl.col("views").filter(video).drop_nulls()
    categories = pl.col("category").filter(video & pl.col("category").ne(""))
    take = pl.col("doc").sort_by("selection").head(9)
    video_take = pl.col("doc").filter(video).sort_by(pl.col("selection").filter(video)).head(5)
    detail = docs.select("doc", "date", "channel", "category", "host", "origin", "selection", "copy", "views",
                         "signature", "weight")
    return (matches.join(detail, on="doc").group_by(key)
            .agg(
                pl.len().alias("n"),
                pl.col("host").n_unique().alias("hosts"),
                pl.col("origin").filter(video).n_unique().alias("sources"),
                pl.col("signature").filter(video).n_unique().alias("title_shapes"),
                pl.col("signature").filter(~video).n_unique().alias("utterances"),
                pl.col("origin").filter(~video).n_unique().alias("interaction_hosts"),
                pl.col("copy").sum().alias("copies"),
                (video & pl.col("direct")).sum().alias("direct_video"),
                categories.n_unique().alias("regions"),
                pl.col("date").n_unique().alias("days"),
                views.len().alias("view_n"),
                views.log1p().sum().alias("view_log"),
                views.log1p().max().alias("view_max"),
                (pl.col("channel") == "video").sum().alias("video"),
                (pl.col("channel") == "comment").sum().alias("comment"),
                (pl.col("channel") == "danmaku").sum().alias("danmaku"),
                pl.col("weight").filter(video).sum().alias("video_weight"),
                pl.col("weight").filter(~video).sum().alias("interaction_weight"),
                video_take.alias("video_examples"), take.alias("any_examples"),
            ).with_columns(pl.concat_list("video_examples", "any_examples").list.unique(
                maintain_order=True).alias("examples")).drop("video_examples", "any_examples"))


def keep_examples(docs, measurements, key):
    return (measurements.select(key, pl.col("examples").alias("doc")).explode("doc").drop_nulls()
            .join(docs.select("doc", "bvid", "date", "channel", "category", "text", "caption", "norm",
                              "selection", "host").with_columns(pl.col("norm").str.head(230)),
                  on="doc"))


def write_observations(months, work):
    vocabulary = vocab_by_year(months, work)
    for folder in ("hits", "measure", "examples"):
        (work / folder).mkdir(exist_ok=True)
    for month in months:
        hits = work / "hits" / f"{month}.parquet"
        measured = work / "measure" / f"{month}.parquet"
        examples = work / "examples" / f"{month}.parquet"
        if hits.is_file() and measured.is_file() and examples.is_file():
            continue
        terms = vocabulary[int(month[:4])]["term"].to_list()
        docs = identify(pl.read_parquet(work / "sample" / f"{month}.parquet"))
        pairs = match_month(docs, terms)
        summary = aggregate(docs, pairs, "term")
        keep_examples(docs, summary, "term").write_parquet(examples)
        summary.drop("examples").write_parquet(measured)
        pairs.write_parquet(hits)
        print(f"{month}: {pairs.height:,} uses of {summary.height:,} expressions", flush=True)
    return vocabulary


def combine_examples(tables, key, depth):
    return (pl.concat(tables).sort(["selection", "date", "bvid"])
            .unique([key, "channel", "caption"], maintain_order=True)
            .group_by(key, "channel", maintain_order=True).head(depth))


def period_exposures(months, work):
    return {
        month: dict(pl.scan_parquet(work / "sample" / f"{month}.parquet").group_by("channel")
                    .agg(pl.col("weight").sum()).collect().iter_rows())
        for month in months
    }


def profiles(measure, months, exposures, count):
    month_indices = {month: slot for slot, month in enumerate(months)}
    video = np.zeros((count, len(months)), dtype=np.float32)
    interactions = np.zeros_like(video)
    for node, month, video_weight, interaction_weight in measure.select(
            "node", "month", "video_weight", "interaction_weight").iter_rows():
        slot = month_indices[month]
        volume = exposures[month]
        video[node, slot] = video_weight / max(1, volume.get("video", 0)) * 1e6
        interactions[node, slot] = interaction_weight / max(
            1, volume.get("danmaku", 0) + volume.get("comment", 0)) * 1e6
    return video, interactions


def collect_nodes(months, work, vocabulary, exposures):
    counts = []
    examples = []
    for year, parts in groupby(months, key=lambda month: int(month[:4])):
        parts = list(parts)
        stat = pl.concat(
            [pl.read_parquet(work / "measure" / f"{month}.parquet")
             .with_columns(pl.lit(month).alias("month")) for month in parts]
        )
        by_term = stat.group_by("term").agg(
            pl.col("n").sum(), pl.col("hosts").max(), pl.col("sources").sum(),
            pl.col("title_shapes").sum(),
        ).join(vocabulary[year], on="term")
        # The graph needs recurring use in the sample to estimate its edges.
        nodes = by_term.filter((pl.col("n") >= 5) & (pl.col("hosts") >= 2)).with_columns(pl.lit(year).alias("year"))
        counts.append((nodes, stat))
        quotes = [pl.read_parquet(work / "examples" / f"{month}.parquet")
                  .join(nodes.select("term"), on="term", how="semi") for month in parts]
        examples.append(combine_examples(quotes, "term", 3).with_columns(pl.lit(year).alias("year")))
    nodes = pl.concat([table for table, _ in counts]).sort(["year", "term"]).with_row_index("node")
    measure = pl.concat([stat.with_columns(pl.lit(n["year"][0]).alias("year"))
                         for n, stat in counts if n.height]).join(nodes.select("node", "term", "year"), on=["term", "year"])
    examples = pl.concat(examples).join(nodes.select("node", "term", "year"), on=["term", "year"])
    v, i = profiles(measure, months, exposures, nodes.height)
    return nodes, examples, v, i


def mark_contextual(mapping):
    mapping = mapping.sort(["cluster", "year"], maintain_order=True)
    rows = []
    for group in mapping.partition_by("cluster", "year"):
        entries = list(group.select("term", "n").iter_rows())
        rows.extend(any(len(other) > len(term) and term in other and strength > 6 * frequency
                        for other, frequency in entries) for term, strength in entries)
    return mapping.with_columns(pl.Series("contextual", rows, dtype=pl.Boolean))


def measure_clusters(months, work, mapping):
    observations, examples = [], []
    for year, parts in groupby(months, key=lambda month: int(month[:4])):
        local = mapping.filter(pl.col("year") == year).select("term", "cluster", "contextual")
        annual_examples = []
        for month in parts:
            pairs = (pl.read_parquet(work / "hits" / f"{month}.parquet").join(local, on="term")
                     .group_by("doc", "cluster").agg(pl.col("direct").any(), (~pl.col("contextual")).any().alias("spec"))
                     .filter("spec").drop("spec"))
            if pairs.is_empty():
                continue
            docs = identify(pl.read_parquet(work / "sample" / f"{month}.parquet"))
            result = aggregate(docs, pairs, "cluster")
            observations.append(result.drop("examples").with_columns(pl.lit(month).alias("month")))
            annual_examples.append(keep_examples(docs, result, "cluster").drop("norm", "host"))
        if annual_examples:
            examples.append(combine_examples(annual_examples, "cluster", 9))
    return pl.concat(observations), combine_examples(examples, "cluster", 9)


def phrase_history(months, work, terms):
    """Count each expression across the background, including months it was not proposed."""
    lookup = pl.DataFrame({"term": sorted(set(terms))}).lazy()
    by_term = {}
    for slot, month in enumerate(months):
        frame = (pl.scan_parquet(work / "grams" / f"{month}.parquet")
                 .select("term", "n").join(lookup, on="term", how="semi").collect(engine="streaming"))
        for term, frequency in frame.iter_rows():
            if term not in by_term:
                by_term[term] = np.zeros(len(months), dtype=np.float32)
            by_term[term][slot] = frequency
    return by_term


def example_group(examples, key):
    groups = defaultdict(list)
    for item in examples.iter_rows(named=True):
        groups[item[key]].append(item)
    return groups
