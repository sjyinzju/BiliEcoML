"""Collect timestamped counters from public Bilibili research data."""

import io
import json
import re
from datetime import date, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

import polars as pl

from database import Checkpoint, ParquetStore


REPOSITORY = "luciidream/Universal-Scaling-behaviour-and-Hawkes-process-of-videos-views-on-Bilibili.com"
REVISION = "5d0759854b45e05cbc1ab52629f123a735b1954d"
STUDY_BYTES = 1_158_100_995
READ_SIZE = 1024 * 1024
BATCH_SIZE = 20_000
EPOCH = date(1970, 1, 1)
DAY_SECONDS = 86_400
CHINA_OFFSET = 28_800
BV_ID = re.compile(r"BV[0-9a-zA-Z]{10}")


def records(file: io.TextIOBase, offset: int):
    """Read objects in a JSON array and return their ending UTF-8 byte offsets."""
    decoder = json.JSONDecoder()
    buffer = ""
    start = 0
    ascii_buffer = True
    while True:
        while start < len(buffer) and buffer[start] in " \t\r\n[,":
            start += 1
        if start < len(buffer):
            if buffer[start] == "]":
                return
            try:
                item, end = decoder.raw_decode(buffer, start)
            except json.JSONDecodeError:
                pass  # Continue reading the current object.
            else:
                yield item, offset + (end if ascii_buffer else len(buffer[:end].encode("utf-8")))
                start = end
                continue
        offset += start if ascii_buffer else len(buffer[:start].encode("utf-8"))
        more = file.read(READ_SIZE)
        if not more:
            raise ValueError("The source response ended before the closing JSON array.")
        buffer = buffer[start:] + more
        ascii_buffer = buffer.isascii()
        start = 0


def read_batch_rows(item: dict, start_day: int, end_day: int):
    bvid = item.get("BilibiliID")
    times = item.get("Time") or []
    if not isinstance(bvid, str) or not BV_ID.fullmatch(bvid):
        return
    counters = [item.get(name) or [] for name in ("ViewCount", "DanmakuCount", "ReplyCount")]
    last = {}
    for index, stamp in enumerate(times):
        if not isinstance(stamp, (float, int)):
            continue
        day = int((stamp + CHINA_OFFSET) // DAY_SECONDS)
        if start_day <= day <= end_day and (day not in last or stamp >= last[day][0]):
            last[day] = (stamp, index)
    for day, (stamp, index) in last.items():
        values = [series[index] if index < len(series) else None for series in counters]
        values = [value if isinstance(value, int) and value >= 0 else None for value in values]
        if any(value is not None for value in values):
            yield bvid, EPOCH + timedelta(days=day), *values, stamp


def download_parts(parts: Path, start_day: int, end_day: int) -> list[Path]:
    parts.mkdir(parents=True, exist_ok=True)
    files = sorted(parts.glob("*.parquet"))
    offset = int(files[-1].stem) if files else 0
    complete = parts / "complete"
    if complete.is_file():
        return files
    url = f"https://media.githubusercontent.com/media/{REPOSITORY}/{REVISION}/BilibiliVideoData.json"
    headers = {"User-Agent": "BiliEcoML/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    schema = {
        "bvid": pl.String, "date": pl.Date, "view_count": pl.Int64, "danmaku_count": pl.Int64,
        "comment_count": pl.Int64, "_observed_at": pl.Float64,
    }
    batch = []

    def flush(position: int) -> None:
        path = parts / f"{position:012d}.parquet"
        scratch = path.with_suffix(".tmp")
        pl.DataFrame(batch, schema=schema, orient="row").write_parquet(scratch, compression="zstd")
        scratch.replace(path)
        files.append(path)
        batch.clear()
        print(f"Study stats streamed {position:,}/{STUDY_BYTES:,} bytes", flush=True)

    with urlopen(Request(url, headers=headers), timeout=60) as response:
        if offset and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError("The source did not return the requested resume position.")
        position = offset
        for index, (item, position) in enumerate(records(io.TextIOWrapper(response, encoding="utf-8"), offset), 1):
            batch.extend(read_batch_rows(item, start_day, end_day))
            if index % BATCH_SIZE == 0:
                flush(position)
        if batch:
            flush(position)
    complete.touch()
    return files


def collect(store: ParquetStore) -> None:
    stream = f"dong_2022/stats/{REVISION[:12]}"
    cursor = store.read_checkpoint(stream)
    if cursor == "complete":
        return
    parts = store.data_root / ".collect-work" / "history" / "study-parts"
    paths = download_parts(parts, (store.start - EPOCH).days, (store.end - EPOCH).days)
    if paths:
        data = pl.scan_parquet(paths)
        months = data.select(pl.col("date").dt.strftime("%Y-%m").unique().sort()).collect()["date"]
        for month in months:
            if cursor is not None and month <= cursor:
                continue
            observed = (
                data.filter(pl.col("date").dt.strftime("%Y-%m") == month)
                .group_by("bvid", "date")
                .agg(pl.col("view_count", "danmaku_count", "comment_count").sort_by("_observed_at").last())
            )
            columns = [
                pl.col(column) if column in ("bvid", "date", "view_count", "danmaku_count", "comment_count")
                else pl.lit(None, dtype=column_type).alias(column)
                for column, column_type in store.schema("stats").items()
            ]
            rows = observed.select(columns).collect(engine="streaming")
            store.write("stats", rows, checkpoint=Checkpoint(stream, cursor, month))
            cursor = month
            print(f"Study stats {month} {rows.height:,} video-days", flush=True)
    store.write("stats", pl.DataFrame(schema=store.schema("stats")), checkpoint=Checkpoint(stream, cursor, "complete"))
    for path in parts.iterdir():
        path.unlink()
    parts.rmdir()


def collect_rank_study(store: ParquetStore) -> None:
    stream = "littleping/stats/2022-02-01"
    observed = date(2022, 2, 1)
    if store.read_checkpoint(stream) or not store.start <= observed <= store.end:
        return
    url = (
        "https://raw.githubusercontent.com/littlePING-221/bilibili-data-visualization/"
        "7e2d2b523371884e5ed03f0c25dc63448100a14d/src/views/scatter/scatter_data.json"
    )
    request = Request(url, headers={"User-Agent": "BiliEcoML/1.0"})
    with urlopen(request, timeout=30) as response:
        sections = json.load(response)
    rows = [
        (bvid, observed, view, like, coin, favorite, share, reply, danmaku)
        for videos in sections.values()
        for _, view, danmaku, reply, favorite, coin, share, like, _, _, _, bvid, _ in videos
        if BV_ID.fullmatch(bvid)
    ]
    data = pl.DataFrame(rows, schema=store.schema("stats"), orient="row")
    store.write("stats", data, checkpoint=Checkpoint(stream, None, "complete"))
    print(f"LittlePING {observed} {data['bvid'].n_unique():,} video-days", flush=True)


if __name__ == "__main__":
    store = ParquetStore()
    collect_rank_study(store)
    collect(store)
