"""Read the monthly archive and learn a time-balanced vocabulary from raw text."""

from collections import defaultdict
from pathlib import Path
import re
import unicodedata

from gensim.models import KeyedVectors, Word2Vec
import numpy as np
from numba import njit
import polars as pl
import pyarrow.parquet as pq


CHANNELS = ("video", "comment", "danmaku")
CHUNKS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")
LINK = r"[Bb][Vv][A-Za-z0-9]{10}"
COPY = r"转载|搬运|补档|录屏|原视频"


def normalized(value):
    return " ".join("".join(c if c.isalnum() else " " for c in
                            unicodedata.normalize("NFKC", value or "").lower()).split())


def compact(value):
    return normalized(value).replace(" ", "")


def text_expr(column):
    return column.fill_null("").str.normalize("NFKC").str.to_lowercase().str.replace_all(r"[^\p{L}\p{N}]+", " ")


def words(value):
    return [unit[i:i + 2] if unit[0] > "z" else unit
            for unit in CHUNKS.findall(value)
            for i in range(max(1, len(unit) - 1) if unit[0] > "z" else 1)]


def raw_texts(store, month):
    videos = store.scan("videos", month=month)
    tags = pl.col("tags").list.head(10).list.join(" ")
    fields = [
        pl.col("title").str.head(192),
        pl.col("description").str.head(192),
        tags.str.head(96),
        pl.col("topic").str.head(80),
    ]
    display = pl.coalesce([pl.col("title"), pl.col("topic"), tags, pl.col("description")]).str.head(300)
    contexts = pl.concat_str(fields, separator=" ／ ", ignore_nulls=True)
    video = (videos.select(
        "bvid", pl.col("publish_date").alias("date"), pl.lit("video").alias("channel"),
        pl.col("category").fill_null("").str.strip_chars(), display.alias("text"), contexts.alias("body"),
    ).with_columns(
        pl.when(pl.col("body").str.contains(COPY)).then(pl.col("body").str.extract(LINK, 0))
        .alias("source_bvid"),
    ))
    interaction = store.scan("interactions", month=month).select(
        "bvid", "date", pl.col("content_type").alias("channel"),
        pl.lit("").alias("category"), pl.col("text").str.head(300),
        pl.col("text").str.head(384).alias("body"), pl.lit(None, dtype=pl.String).alias("source_bvid"),
    )
    return video, interaction


def with_normalization(frame):
    norm = text_expr(pl.col("body")).str.strip_chars()
    display = text_expr(pl.col("text")).str.strip_chars()
    return (frame.with_columns(norm.alias("norm"), display.alias("caption"))
            .filter(pl.col("norm").str.len_chars() >= 2)
            .with_columns(pl.col("norm").str.replace_all(" ", "").alias("surface"),
                          pl.col("caption").str.replace_all(r"\p{N}+", "0").hash(seed=218).alias("signature")))


def source_key():
    return (pl.when(pl.col("source_bvid").is_not_null()).then(pl.col("source_bvid"))
            .when((pl.col("channel") == "video") & (pl.col("caption").str.len_chars() >= 14))
            .then(pl.concat_str(pl.lit("title-"), pl.col("caption").hash(seed=376).cast(pl.String)))
            .otherwise(pl.col("bvid")))


def archive_counts(store, table):
    return {p.stem: pq.read_metadata(p).num_rows for p in store._partition_paths(table)}


def sample_month(store, month, stats, video_rows, interaction_rows, scale):
    video, interaction = raw_texts(store, month)
    stats = stats.filter(pl.col("obs_year") == int(month[:4]))
    upper = 1_000_000
    video_limit = min(upper, int(upper * 310_000 * scale / max(1, video_rows)))
    interaction_limit = min(upper, int(upper * 145_000 * scale / max(1, interaction_rows)))
    video_pick = (pl.col("bvid").hash(seed=617) % upper) < video_limit
    interaction_pick = (pl.struct("bvid", "channel", "text", "date").hash(seed=421) % upper) < interaction_limit
    tracked = pl.col("bvid").is_in(stats["bvid"].implode())
    sampled = video.filter(video_pick | tracked).with_columns(
        pl.when(tracked).then(1.0).otherwise(upper / max(1, video_limit)).cast(pl.Float32).alias("weight")
    )
    interaction = interaction.filter(interaction_pick).with_columns(
        pl.lit(upper / max(1, interaction_limit), dtype=pl.Float32).alias("weight"))
    return (with_normalization(pl.concat([sampled, interaction]))
            .join(stats.lazy().select("bvid", "views"), on="bvid", how="left")
            .collect(engine="streaming"))


@njit
def gram_locations(codes, size):
    hashes = np.empty(codes.size, dtype=np.uint64)
    positions = np.empty(codes.size, dtype=np.int32)
    base = np.uint64(1000003)
    high = np.uint64(1)
    for _ in range(size):
        high *= base
    key = np.uint64(0)
    length = count = 0
    for i, char in enumerate(codes):
        if char <= 32:
            length = 0
            key = np.uint64(0)
            continue
        key = key * base + np.uint64(char)
        if length >= size:
            key -= high * np.uint64(codes[i - size])
        length += 1
        if length >= size:
            hashes[count] = key
            positions[count] = i + 1 - size
            count += 1
    return hashes[:count], positions[:count]


def ngram_vocabulary(texts):
    combined = " ".join(texts)
    codes = np.frombuffer(combined.encode("utf-32le"), dtype="<u4")
    levels = []
    for size in range(1, 13):
        hashes, positions = gram_locations(codes, size)
        _, indices, counts = np.unique(hashes, return_index=True, return_counts=True)
        keep = counts >= (4 if size <= 2 else 2)
        frequency = {combined[pos:pos + size]: int(count)
                     for pos, count in zip(positions[indices[keep]], counts[keep])}
        levels.append(frequency)
    bank = []
    for previous, current, following in zip(levels, levels[1:], levels[2:]):
        left, right = defaultdict(int), defaultdict(int)
        for term, n in following.items():
            left[term[1:]] = max(left[term[1:]], n)
            right[term[:-1]] = max(right[term[:-1]], n)
        for term, n in current.items():
            if term.isdigit() or (len(term) == 2 and term.isascii()):
                continue
            if max(left[term], right[term]) == n:
                continue
            parent = max(n, previous.get(term[:-1], n), previous.get(term[1:], n))
            boundary = (1 - left[term] / n) * (1 - right[term] / n)
            cohesion = n / parent
            bank.append((term, n, (0.25 + boundary ** 0.45) * (0.33 + cohesion ** 0.55), False))
    return bank


def month_vocabulary(store, month, sample):
    # Title and interaction windows contribute comparable amounts of distinctive wording.
    text = (sample.select("caption", "channel").filter(pl.col("caption").str.len_chars() >= 2)
            .unique(["channel", "caption"], maintain_order=True))
    rng = 1009 + int(month.replace("-", ""))
    chosen = []
    for channel, budget in zip(CHANNELS, (235_000, 55_000, 42_000)):
        fields = text.filter(pl.col("channel") == channel)["caption"]
        chosen.extend(fields.sample(n=min(len(fields), budget), seed=rng).to_list())
    bank = ngram_vocabulary(chosen)
    hot = (store.scan("hot_search", month=month).group_by("keyword")
           .agg(pl.len().alias("days"), pl.col("best_rank").min().alias("rank"))
           .sort(["days", "rank", "keyword"], descending=[True, False, False], nulls_last=True).head(680).collect())
    for title, days, _ in hot.iter_rows():
        phrase = compact(title)
        if 2 <= len(phrase) <= 36:
            bank.append((phrase, int(days), 1.0, True))
    return (pl.DataFrame(bank, schema={"term": pl.String, "n": pl.UInt32, "cohesion": pl.Float32,
                                     "search": pl.Boolean}, orient="row")
            .group_by("term").agg(pl.col("n").max(), pl.col("cohesion").max(), pl.col("search").any()))


def rank_vocabulary(months, work, quota):
    counts = pl.concat([
        pl.scan_parquet(work / "grams" / f"{month}.parquet").select("term", "n")
        for month in months
    ])
    background = counts.group_by("term").agg(pl.col("n").sum().alias("total")).collect(engine="streaming")
    current = pl.col("n").cast(pl.Float64)
    typical = (pl.col("total") - current) / max(1, len(months) - 1)
    innovation = ((current + 2) / (typical + 2)).log().clip(0, 5)
    score = (current.log1p() * pl.col("cohesion") * (1 + innovation * 0.7)).cast(pl.Float32)
    burst = (innovation.pow(2) * pl.col("cohesion").pow(2) * (current + 2).log()).cast(pl.Float32)
    columns = ["term", "n", "salience"]
    for month in months:
        frame = pl.read_parquet(work / "grams" / f"{month}.parquet")
        ranked = (frame.join(background, on="term").with_columns(
            score.alias("salience"), burst.alias("burst"),
            pl.col("term").str.len_chars().clip(2, 9).alias("length"),
        ).sort(["length", "salience", "term"], descending=[False, True, False]))
        pulses = (ranked.filter(pl.col("length").is_between(2, 6)).sort(
            ["length", "burst", "term"], descending=[False, True, False])
                  .group_by("length", maintain_order=True).head(int(quota * 1.4)))
        metadata = (pl.scan_parquet(work / "sample" / f"{month}.parquet").filter(pl.col("channel") == "video")
                    .select("bvid", pl.col("body").str.split(" ／ ").list.slice(1).list.tail(2).alias("field"))
                    .explode("field")
                    .with_columns(text_expr(pl.col("field")).str.strip_chars().str.split(" ").alias("term"))
                    .explode("term").filter(
                        pl.col("term").str.len_chars().is_between(3, 14) & pl.col("term").str.contains(r"[\p{Han}a-z]"))
                    .group_by("term").agg(pl.col("bvid").n_unique().alias("n"))
                    .filter(pl.col("n") >= 5).with_columns(pl.col("n").log1p().cast(pl.Float32).alias("salience"))
                    .sort(["n", "term"], descending=[True, False]).head(quota // 2)
                    .select(columns).collect(engine="streaming"))
        chosen = (pl.concat([ranked.group_by("length", maintain_order=True).head(quota).select(columns),
                             pulses.select(columns), ranked.filter("search").select(columns), metadata])
                  .group_by("term").agg(pl.col("n").max(), pl.col("salience").max()).sort("term"))
        chosen.write_parquet(work / "vocabulary" / f"{month}.parquet")


def extract_months(store, months, work, *, scale):
    work.mkdir(parents=True, exist_ok=True)
    for name in ("sample", "vocabulary", "grams"):
        (work / name).mkdir(exist_ok=True)
    video_counts = archive_counts(store, "videos")
    interaction_counts = archive_counts(store, "interactions")
    stats = (store.scan("stats").filter(pl.col("view_count").is_not_null())
             .with_columns(pl.col("date").dt.year().alias("obs_year"))
             .group_by("bvid", "obs_year").agg(pl.col("view_count").max().alias("views"))
             .collect(engine="streaming"))
    for month in months:
        out = work / "sample" / f"{month}.parquet"
        vocab = work / "grams" / f"{month}.parquet"
        if vocab.is_file():
            continue
        if out.is_file():
            sample = pl.read_parquet(out)
        else:
            sample = sample_month(store, month, stats, video_counts[month], interaction_counts[month], scale)
            sample.write_parquet(out, compression="zstd")
        terms = month_vocabulary(store, month, sample)
        temporary = vocab.with_suffix(".tmp")
        terms.write_parquet(temporary, compression="zstd")
        temporary.replace(vocab)
        print(f"{month}: {sample.height:,} contexts, {terms.height:,} terms", flush=True)


def prepare(store, months, work, *, scale, quota):
    if all((work / "vocabulary" / f"{month}.parquet").is_file() for month in months):
        return
    extract_months(store, months, work, scale=scale)
    rank_vocabulary(months, work, quota)


class Sentences:
    def __init__(self, months, work):
        self.paths = [work / "sample" / f"{month}.parquet" for month in months]

    def __iter__(self):
        for path in self.paths:
            text = pl.read_parquet(path, columns=["norm"])["norm"]
            for sentence in text.sample(n=min(15_000, len(text)), seed=737).to_list():
                yield words(sentence[:160])


def train_vectors(months, work):
    output = work / "word2vec.kv"
    if output.is_file():
        return KeyedVectors.load(str(output))
    model = Word2Vec(sentences=Sentences(months, work), vector_size=40, min_count=8, window=7,
                     sg=1, workers=7, epochs=3, seed=191)
    model.wv.save(str(output))
    return model.wv
