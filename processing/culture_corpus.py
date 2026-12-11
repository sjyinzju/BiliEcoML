"""Mine repeated expressions from every partition in bounded memory."""

from pathlib import Path
import re
import unicodedata

import numpy as np
from numba import njit
import polars as pl
import pyarrow.parquet as pq
from pydivsufsort import divsufsort, kasai


CHANNELS = ("video", "comment", "danmaku")
CHUNKS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")
LINK = r"[Bb][Vv][A-Za-z0-9]{10}"
COPY = r"转载|搬运|补档|录屏|原视频"
REPLY_HEADER = r"^(?:\s*回[复復覆]\s+@[^\r\n:：]+[:：]\s*)+"
BLOCK_ROWS = 625_000
SUFFIX_BYTES = 24 * 1024 * 1024
TERM_SCHEMA = {"term": pl.String, "title": pl.UInt32, "interaction": pl.UInt32, "metadata": pl.UInt32,
               "search": pl.UInt32}


def normalized(value):
    return " ".join("".join(c if c.isalnum() else " " for c in
                            unicodedata.normalize("NFKC", value or "").lower()).split())


def compact(value):
    return normalized(value).replace(" ", "")


def text_expr(column, *, separated=False):
    return (column.fill_null("").str.normalize("NFKC").str.to_lowercase()
            .str.replace_all(r"[^\p{L}\p{N}]+", " " if separated else ""))


def match_utf8_documents(texts, matcher, *, overlapping):
    encoded = [text.encode() for text in texts]
    starts = np.r_[0, np.cumsum([len(text) + 1 for text in encoded])]
    matches = np.asarray(matcher.find_matches_as_indexes(b"\x01".join(encoded), overlapping=overlapping),
                         dtype=np.int32).reshape(-1, 3)
    documents = np.searchsorted(starts, matches[:, 1], side="right") - 1
    return starts, documents, matches


@njit
def ascii_word_interiors(text):
    """Mark positions inside ASCII words after the text is compacted."""
    inside = np.empty(len(text) + 1, dtype=np.bool_)
    preceding = False
    position = 0
    for byte in text:
        if byte == 32:
            preceding = False
            continue
        alphanumeric = 97 <= byte <= 122 or 48 <= byte <= 57
        inside[position] = preceding and alphanumeric
        preceding = alphanumeric
        position += 1
    inside[position] = False
    return inside[:position + 1]


def reply_body(text, channel):
    return pl.when(channel == "comment").then(text.str.replace(REPLY_HEADER, "")).otherwise(text)


def words(value):
    return [unit[i:i + 2] if unit[0] > "z" else unit
            for unit in CHUNKS.findall(value)
            for i in range(max(1, len(unit) - 1) if unit[0] > "z" else 1)]


def raw_texts(frame, table):
    if table == "videos":
        tags = pl.col("tags").list.join(" ")
        fields = [pl.col("title"), pl.col("description"), tags, pl.col("topic")]
        display = pl.coalesce([pl.col("title"), pl.col("topic"), tags, pl.col("description")])
        return frame.select(
            "bvid", pl.col("publish_date").alias("date"), pl.lit("video").alias("channel"),
            pl.col("category").fill_null("").str.strip_chars(), display.alias("text"),
            pl.concat_str(fields, separator=" ／ ", ignore_nulls=True).alias("body"),
        ).with_columns(
            pl.when(pl.col("body").str.contains(COPY)).then(pl.col("body").str.extract(LINK, 0)).alias("source_bvid"),
        )
    content = reply_body(pl.col("text"), pl.col("content_type"))
    return frame.select(
        "bvid", "date", pl.col("content_type").alias("channel"), pl.lit("").alias("category"),
        content.alias("text"), content.alias("body"), pl.lit(None, dtype=pl.String).alias("source_bvid"),
    )


def matching_text(column, *, separated=False):
    return (column.fill_null("").str.normalize("NFKC").str.to_lowercase()
            .str.replace_all(r"[\n\r#|/。！？；;!?，,]+", "\x02")
            .str.replace_all(r"[^\p{L}\p{N}\x02]+", " " if separated else ""))


def with_normalization(frame):
    text, body = pl.col("text"), pl.col("body")
    return (frame.with_columns(text_expr(text).alias("caption"),
                               matching_text(body, separated=True).str.strip_chars().alias("norm"),
                               matching_text(text, separated=True).alias("title_text"),
                               matching_text(text).alias("title_surface"), matching_text(body).alias("surface"))
            .filter(pl.col("norm").str.len_chars() >= 2)
            .with_columns(pl.col("caption").str.replace_all(r"\p{N}+", "0").hash(seed=218).alias("signature")))


def source_key():
    return (pl.when(pl.col("source_bvid").is_not_null()).then(pl.col("source_bvid"))
            .when((pl.col("channel") == "video") & (pl.col("caption").str.len_chars() >= 12))
            .then(pl.concat_str(pl.lit("title-"), pl.col("signature").cast(pl.String)))
            .otherwise(pl.col("bvid")))


@njit
def preceding_char(raw, pos):
    if pos < 1:
        return 0
    cursor = pos - 1
    result = int(raw[cursor])
    while cursor > 0 and raw[cursor] & 192 == 128 and pos - cursor < 4:
        cursor -= 1
        result = (result << 8) | int(raw[cursor])
    return result


@njit
def repeat_intervals(raw, order, adjacent):
    """Ranges of maximal suffix repeats, with diversity at the left edge."""
    positions = []
    lengths = []
    counts = []
    starts = []
    depths = []
    previous, left_change = -1, -1
    for index in range(len(order)):
        left = preceding_char(raw, order[index])
        if left != previous:
            left_change = index
            previous = left
        common = adjacent[index]
        start = index
        while depths and depths[-1] > common:
            size = depths.pop()
            start = starts.pop()
            pos = order[start]
            if left_change <= start or raw[pos] < 32 or raw[pos] & 192 == 128:
                continue
            end = pos + size
            stop = pos
            while stop < end and raw[stop] != 1:
                stop += 1
            while stop > pos and stop < raw.size and raw[stop] & 192 == 128:
                stop -= 1
            if stop - pos >= 2:
                positions.append(pos)
                lengths.append(stop - pos)
                counts.append(index - start + 1)
        if common >= 2 and (not depths or common > depths[-1]):
            starts.append(start)
            depths.append(common)
    return positions, lengths, counts


def repeats_in_block(values):
    if len(values) < 2:
        return pl.DataFrame(schema={"term": pl.String, "frequency": pl.UInt32})
    raw = ("\x01".join(values) + "\x01").encode("utf-8")
    order = divsufsort(raw)
    lengths = kasai(raw, order)
    pos, width, count = repeat_intervals(np.frombuffer(raw, dtype=np.uint8), order, lengths)
    return (pl.DataFrame(
        {"term": [raw[i:i + n].decode("utf-8") for i, n in zip(pos, width)], "frequency": count},
        schema={"term": pl.String, "frequency": pl.UInt32},
    ).filter(pl.col("term").str.len_chars() >= 2).group_by("term").agg(pl.col("frequency").max()))


def repeated_phrases(values):
    if not len(values):
        return repeats_in_block(values)
    sizes = values.str.len_bytes().cast(pl.UInt64).to_numpy() + 1
    offsets = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(sizes, dtype=np.uint64)])
    parts = []
    start = 0
    while start < len(values):
        end = max(start + 1, int(np.searchsorted(offsets, offsets[start] + SUFFIX_BYTES, side="right")) - 1)
        parts.append(repeats_in_block(values.slice(start, end - start)))
        start = end
    return pl.concat(parts).group_by("term").agg(pl.col("frequency").sum())


def weighted_terms(frame, column):
    return frame.select("term", *(pl.col("frequency").alias(name) if name == column else
                                  pl.lit(0, dtype=pl.UInt32).alias(name) for name in TERM_SCHEMA if name != "term"))


def exact_repeats(frame, expression):
    return (frame.select("bvid", expression.alias("term")).explode("term")
            .filter(pl.col("term").str.len_chars() >= 2)
            .group_by("term").agg(pl.col("bvid").n_unique().alias("frequency"))
            .filter(pl.col("frequency") > 1))


def merge_terms(parts):
    return pl.concat(parts).group_by("term").agg(pl.exclude("term").sum())


def mine_month(store, month, output):
    if output.is_file():
        return
    pair = []
    for table, columns, text, field in (
        ("videos", ["bvid", "title", "description", "tags", "topic"], "title", "title"),
        ("interactions", ["bvid", "text", "content_type"], "text", "interaction"),
    ):
        path = store._table_dir(table) / f"{month}.parquet"
        if not path.is_file():
            continue
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BLOCK_ROWS, columns=columns):
            data = pl.from_arrow(batch)
            message = pl.col(text)
            if table == "interactions":
                message = reply_body(message, pl.col("content_type"))
            caption = text_expr(message)
            variants = data.select(caption.alias("term")).filter(pl.col("term").str.len_chars() >= 2)["term"].unique()
            phrases = pl.concat([repeated_phrases(variants), exact_repeats(data, caption.str.split("\x01"))])
            pair.append(weighted_terms(phrases.group_by("term").agg(pl.col("frequency").max()), field))
            if table == "videos":
                tags = pl.col("tags").list.eval(text_expr(pl.element()))
                topic = text_expr(pl.col("topic"))
                descriptions = (pl.col("description").fill_null("").str.split("\n")
                                .list.eval(text_expr(pl.element())))
                metadata = exact_repeats(data, pl.concat_list(tags.fill_null([]), descriptions, topic))
                pair.append(weighted_terms(metadata, "metadata"))
            if len(pair) >= 16:
                pair[:] = [merge_terms(pair)]
    search = (store.scan("hot_search", month=month).select(text_expr(pl.col("keyword")).alias("term"), "date")
              .filter(pl.col("term").str.len_chars() >= 2)
              .group_by("term").agg(pl.col("date").n_unique().alias("frequency")).collect())
    bank = merge_terms([*pair, weighted_terms(search, "search")])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    bank.write_parquet(temporary, compression="zstd")
    temporary.replace(output)
    print(f"{month}  {bank.height:,} expressions", flush=True)


def prepare(store, months, work):
    for month in months:
        mine_month(store, month, Path(work) / "grams" / f"{month}.parquet")
