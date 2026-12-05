"""Read the Kun Bilibili comment archive by HTTP ranges and publish its sample."""

import argparse
import csv
import io
import json
import zipfile
from datetime import date
from pathlib import Path

import fsspec
import httpx
import polars as pl
import yaml
from filelock import FileLock

from collect_everyday import aid_to_bvid
from collect_interactions import STREAM, Record, merge_samples, sample_records
from database import Checkpoint, ParquetStore


URL = "https://www.kaggle.com/api/v1/datasets/download/hongbinmiao/kun-bilibili-b"
DIRECTORY = "datasets/kun_comments/"
SOURCE = "kaggle_kun"
BATCH = 64


def comment_records(archive, member, aid, start, end):
    with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as text:
        for row in csv.DictReader(text):
            oid = row["oid"]
            rpid = row["rpid"]
            posted = row["pubdate"]
            if not oid or not rpid or not posted or int(oid) != aid:
                continue
            when = date.fromisoformat(posted)
            if start <= when <= end:
                yield Record(aid, int(rpid), row["comment"] or None, when)


def prepare(store, directory, sampling):
    directory.mkdir(parents=True, exist_ok=True)
    progress = directory / "progress.json"
    counts = json.loads(progress.read_text(encoding="utf-8")) if progress.is_file() else {}
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        with client.stream("GET", URL) as response:
            response.raise_for_status()
            link = str(response.url)
    with fsspec.open(
        link, "rb", block_size=4 * 1024 * 1024, cache_type="readahead",
        client_kwargs={"trust_env": True},
    ) as raw, zipfile.ZipFile(raw) as archive:
        members = [
            item for item in archive.infolist()
            if item.filename.startswith(DIRECTORY) and item.filename.endswith(".csv")
        ]
        for start in range(0, len(members), BATCH):
            batch_name = f"{start:05d}"
            if batch_name in counts:
                continue
            result = []
            batch_counts = {}
            for member in members[start:start + BATCH]:
                aid = int(Path(member.filename).stem)
                bvid = aid_to_bvid(aid)
                rows = comment_records(archive, member, aid, store.start, store.end)
                selected, count = sample_records(rows, sampling["tiers"], f"{sampling['seed']}:{bvid}:comment")
                result.extend((bvid, "comment", row.text, row.date) for row in selected)
                if count:
                    batch_counts[bvid] = count
            frame = pl.DataFrame(result, schema=store.schema("interactions"), orient="row")
            scratch = directory / f"{batch_name}.tmp"
            frame.write_parquet(scratch, compression=store.storage["compression"])
            scratch.replace(directory / f"{batch_name}.parquet")
            counts[batch_name] = batch_counts
            scratch.write_text(json.dumps(counts, separators=(",", ":")), encoding="utf-8")
            scratch.replace(progress)
            print(f"Kun 分片 {min(start + BATCH, len(members))}/{len(members)}，本批选中 {len(result):,} 条评论", flush=True)
    (directory / "ready").touch()
    print(f"Kun 统计到 {sum(sum(batch.values()) for batch in counts.values()):,} 个区间内唯一评论 ID", flush=True)


def publish(store, directory):
    progress = directory / "progress.json"
    batches = sorted(directory.glob("*.parquet"))
    if not progress.is_file() or not batches:
        raise FileNotFoundError("先读取 Kun 档案")
    counts = json.loads(progress.read_text(encoding="utf-8"))
    if {file.stem for file in batches} != set(counts) or not (directory / "ready").is_file():
        raise RuntimeError("Kun 分片尚未读取完毕")
    archive_counts = {bvid: total for batch in counts.values() for bvid, total in batch.items()}
    incoming = pl.scan_parquet(batches, hive_partitioning=False)
    empty = pl.DataFrame(schema=store.schema("interactions"))
    with FileLock(store.checkpoint_file.parent / "sample-publish.lock"):
        done_before = store.read_checkpoint(STREAM)
        done = json.loads(done_before) if done_before else {}
        overlaps = 0
        accepted = []
        for bvid, total in archive_counts.items():
            existing = done.get(bvid, {}).get("comment", 0)
            if total > existing:
                overlaps += bool(existing)
                accepted.append((bvid, "comment"))
                done.setdefault(bvid, {})["comment"] = total
        keys = pl.DataFrame(accepted, schema=empty.select("bvid", "content_type").schema, orient="row").lazy()
        selected = incoming.join(keys, on=["bvid", "content_type"], how="semi")
        merge_samples(store, selected, accepted)
        store.write(
            "interactions", empty,
            checkpoint=Checkpoint(STREAM, done_before, json.dumps(done, separators=(",", ":"))),
        )
        store.write(
            "interactions", empty,
            checkpoint=Checkpoint(SOURCE, None, str(sum(archive_counts.values()))),
        )
    print(f"Kun 采入 {len(accepted):,} 个视频的评论，替换重叠视频 {overlaps:,} 个", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-only", action="store_true", help="API 采集同时运行时只生成候选样本")
    parser.add_argument("--publish", action="store_true", help="将已有候选样本写入正式分区")
    args = parser.parse_args()
    store = ParquetStore()
    store.checkpoint_file = store.data_root / ".state" / "interactions" / "checkpoints.json"
    directory = store.checkpoint_file.parent / "kun-stage"
    if store.read_checkpoint(SOURCE):
        print("Kun 档案已并入，跳过")
        return
    if not args.publish:
        config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
        prepare(store, directory, config["collection"]["interactions"])
    if not args.stage_only:
        publish(store, directory)
        for chunk in directory.iterdir():
            chunk.unlink()
        directory.rmdir()


if __name__ == "__main__":
    main()
