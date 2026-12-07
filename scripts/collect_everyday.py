"""Collect observed Bilibili video counters from EverydayNews's public archive."""

import argparse
import csv
import fnmatch
import io
import re
import tarfile
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import polars as pl
import yaml

from database import Checkpoint, ParquetStore


COUNTER_FIELDS = (
    "观看人数", "点赞数", "投币数", "收藏数", "分享数", "评论数", "弹幕数"
)
VIDEO_SEED_SCHEMA = {
    "aid": pl.Int64,
    "bvid": pl.String,
    "title": pl.String,
    "category": pl.String,
    "publish_date_utc": pl.Date,
}
CHINA_TIME = timezone(timedelta(hours=8))
BASE58 = "FcwAPNKTMug3GV5Lj7EJnHpWsx4tb8haYeviqBz6rkCy12mUSDQX9RdoZf"
AV_ID_MARKER = 1 << 51
AV_ID_XOR = 23442827791579
SNAPSHOT_PATH = re.compile(r"[^/]+/News/CN/(\d{4})/(\d{2})(\d{2})/([^/]+\.(\d+)\.csv)")


@lru_cache(maxsize=100_000)
def aid_to_bvid(aid: int) -> str:
    """Convert the archive's numeric video ID with the documented AV/BV mapping."""
    result = list("BV1000000000")
    encoded = (AV_ID_MARKER | aid) ^ AV_ID_XOR
    index = len(result) - 1
    while encoded:
        encoded, remainder = divmod(encoded, len(BASE58))
        result[index] = BASE58[remainder]
        index -= 1
    result[3], result[9] = result[9], result[3]
    result[4], result[7] = result[7], result[4]
    return "".join(result)


def bvid_to_aid(bvid: str) -> int | None:
    """Recover the numeric AV identifier and check the canonical BV spelling."""
    if len(bvid) != 12 or not bvid.startswith("BV"):
        return None
    value = list(bvid)
    value[3], value[9] = value[9], value[3]
    value[4], value[7] = value[7], value[4]
    encoded = 0
    try:
        for char in value[3:]:
            encoded = encoded * len(BASE58) + BASE58.index(char)
    except ValueError:
        return None
    aid = (encoded ^ AV_ID_XOR) & (AV_ID_MARKER - 1)
    return aid if aid_to_bvid(aid) == bvid else None


def number(value: str | None) -> int | None:
    value = (value or "").strip()
    return int(value) if value.isascii() and value.isdecimal() else None


def collect(store: ParquetStore, revision: str | None, video_seed: Path | None) -> None:
    project = yaml.safe_load((store.root / "configs" / "config.yaml").read_text(encoding="utf-8"))
    source = project["sources"]["everyday_news"]
    url = f"https://codeload.github.com/{source['repo']}/tar.gz/{quote(revision or source['revision'], safe='')}"
    stream = "everyday_news/stats"
    cursor = store.read_checkpoint(stream)
    seeds = {}
    if video_seed is not None and video_seed.is_file():
        seeds = {row[1]: row for row in pl.read_parquet(video_seed).iter_rows()}
    recover_seeds = video_seed is not None and bool(cursor) and not seeds
    latest = {}
    month = None
    snapshots = skipped_rows = 0

    def flush(month: str) -> None:
        nonlocal cursor
        if video_seed is not None and seeds:
            video_seed.parent.mkdir(parents=True, exist_ok=True)
            temporary = video_seed.with_suffix(".tmp")
            pl.DataFrame(list(seeds.values()), schema=VIDEO_SEED_SCHEMA, orient="row").write_parquet(
                temporary, compression=store.storage["compression"]
            )
            temporary.replace(video_seed)
        if cursor is not None and month <= cursor:
            return
        rows = pl.DataFrame([row for _, row in latest.values()], schema=store.schema("stats"), orient="row")
        if rows.is_empty():
            return
        store.write("stats", rows, checkpoint=Checkpoint(stream, cursor, month))
        cursor = month
        print(f"EverydayNews {month} {rows.height:,} video-days", flush=True)

    request = Request(url, headers={"User-Agent": "BiliEcoML/1.0"})
    with urlopen(request, timeout=60) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
        for member in archive:
            match = SNAPSHOT_PATH.fullmatch(member.name)
            if not match or not member.isfile() or not fnmatch.fnmatchcase(match[4], source["file_glob"]):
                continue
            observed_day = date(int(match[1]), int(match[2]), int(match[3]))
            if observed_day > store.end:
                break
            observed_month = observed_day.isoformat()[:7]
            if observed_day < store.start or (cursor and observed_month <= cursor and not recover_seeds):
                continue
            if month and observed_month != month:
                flush(month)
                latest.clear()
            month = observed_month
            minute = int(match[5])
            observed_at = datetime.combine(observed_day, time(), tzinfo=CHINA_TIME) + timedelta(minutes=minute)
            utc_day = observed_at.astimezone(timezone.utc).date().isoformat()
            with archive.extractfile(member) as raw_file:
                csv_text = raw_file.read().decode("utf-8-sig")
            with io.StringIO(csv_text, newline="") as file:
                for row in csv.DictReader(file):
                    aid = number(row.get("视频 ID"))
                    if not aid or aid >= (1 << 51) or row.get(source["observed_at_column"]) not in (
                        utc_day, observed_day.isoformat()
                    ):
                        skipped_rows += 1
                        continue
                    bvid = aid_to_bvid(aid)
                    if video_seed is not None:
                        published = row.get("发布时间")
                        if published:
                            publish_date_utc = date.fromisoformat(published)
                            if store.start - timedelta(days=1) <= publish_date_utc <= store.end:
                                seeds[bvid] = (
                                    aid, bvid, row.get("标题") or None, row.get("归属类别") or None,
                                    publish_date_utc,
                                )
                    if cursor and month <= cursor:
                        continue
                    key = (bvid, observed_day)
                    previous = latest.get(key)
                    if previous is None or minute >= previous[0]:
                        latest[key] = (minute, (bvid, observed_day, *(number(row.get(c)) for c in COUNTER_FIELDS)))
            snapshots += 1
        if month:
            flush(month)
    print(f"EverydayNews {snapshots:,} snapshots, {skipped_rows:,} rows without a usable ID/observation date")
    if video_seed is not None:
        print(f"EverydayNews {len(seeds):,} video seeds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="EverydayNews source branch or commit")
    parser.add_argument("--video-seed", type=Path, help="Temporary projection for video detail lookup")
    args = parser.parse_args()
    collect(ParquetStore(), args.revision, args.video_seed)


if __name__ == "__main__":
    main()
