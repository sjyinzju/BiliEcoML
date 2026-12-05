"""Collect selected Hugging Face comment and danmaku Parquet shards with column projection."""

import argparse
import json
import os
from bisect import bisect_left
from datetime import datetime, time, timedelta, timezone
from itertools import groupby
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
import yaml
from filelock import FileLock
from huggingface_hub import HfApi, get_token

from collect_everyday import aid_to_bvid
from collect_interactions import STREAM, Record, merge_samples, sample_records
from database import Checkpoint, ParquetStore


KINDS = {
    "comment": ("comments", "oid", "rpid", "message"),
    "danmaku": ("danmaku", "cid", "dmid", "content"),
}
HF_STREAM = "tiagozip_interaction_shards"


def select_sources(source, token, budgets, completed):
    api = HfApi(token=token)
    for kind, (folder, _, _, _) in KINDS.items():
        limit = budgets[kind] * 1024 * 1024
        if limit <= 0:
            continue
        files = sorted(
            (
                entry for entry in api.list_repo_tree(
                    source["repo_id"], path_in_repo=f"data/{folder}", recursive=True,
                    repo_type="dataset", revision=source["revision"],
                )
                if entry.path.endswith(".parquet") and entry.path not in completed
            ),
            key=lambda entry: entry.size,
        )
        used = 0
        for item in files:
            if used + item.size > limit:
                break
            used += item.size
            yield kind, item.path


def stage(source, token, store, local_zone, entries, directory):
    directory.mkdir(parents=True, exist_ok=True)
    first = datetime.combine(store.start, time.min, local_zone).astimezone(timezone.utc)
    last = datetime.combine(store.end + timedelta(days=1), time.min, local_zone).astimezone(timezone.utc)
    for kind, path in entries:
        _, scope, identity, text = KINDS[kind]
        partition, name = Path(path).parts[-2:]
        out = directory / f"{kind}-{partition}-{name}"
        if out.is_file():
            continue
        scan = pl.scan_parquet(
            f"{source['parquet_root']}@{source['revision']}/{path}",
            storage_options={"token": token}, cache=False,
        ).filter(
            (pl.col("ctime") >= first) & (pl.col("ctime") < last)
            & (pl.col(scope) > 0) & (pl.col(identity) > 0)
        )
        if kind == "comment":
            scan = scan.filter(pl.col("type") == 1)
        projected = scan.select(
            pl.col(scope).alias("scope"), pl.col(identity).alias("identity"),
            pl.col(text).replace("", None).alias("text"),
            pl.col("ctime").dt.convert_time_zone(local_zone.key).dt.date().alias("date"),
            pl.col("fetched_at"),
        )
        scratch = out.with_suffix(".tmp")
        try:
            projected.sink_parquet(
                scratch, compression=store.storage["compression"], engine="streaming"
            )
            scratch.replace(out)
        except Exception as error:
            raise SystemExit(f"Hugging Face 分片 {path} 读取中止，错误类型 {type(error).__name__}") from None
        finally:
            scratch.unlink(missing_ok=True)
        print(f"HF {path} 已投影 {out.stat().st_size:,} 字节", flush=True)


def lookup_cids(source, token, store, months, destination, stage_dir, mapping_dirs):
    from huggingface_hub import HfFileSystem
    from pyarrow import parquet as pq

    staged = list(stage_dir.glob("danmaku-*.parquet"))
    deferred = stage_dir / "unlinked.parquet"
    if deferred.is_file():
        staged.append(deferred)
    if not staged:
        raise FileNotFoundError("先投影需要关联的视频弹幕分片。")
    cids = pl.scan_parquet(staged).select(pl.col("scope").drop_nulls().unique()).collect().to_series().sort()
    if cids.is_empty():
        return
    bounds = cids.to_list()
    lookup = cids.implode()
    hub = HfFileSystem(token=token)
    destination.mkdir(parents=True, exist_ok=True)
    for month in months:
        first = datetime.strptime(month, "%Y-%m").date()
        if not store.start.replace(day=1) <= first <= store.end.replace(day=1):
            raise ValueError("CID 联接月份需要在研究区间内。")
        path = destination / f"{month}.parquet"
        if path.is_file() or any((directory / path.name).is_file() for directory in mapping_dirs):
            continue
        roots = f"{source['parquet_root'].removeprefix('hf://')}@{source['revision']}"
        part = source["parquet_paths"]["videos"].format(month=month)
        scratch = path.with_suffix(".parquet.tmp")
        chunks = []
        try:
            with hub.open(f"{roots}/{part}", "rb", cache_type="none") as file:
                parquet = pq.ParquetFile(file)
                cid_column = next(i for i in range(len(parquet.schema)) if parquet.schema.column(i).path.startswith("cids."))
                print(f"HF CID 联接 {month} 开始，视频源 {parquet.num_row_groups} 个行组。", flush=True)
                fetched = 0
                for number in range(parquet.num_row_groups):
                    stats = parquet.metadata.row_group(number).column(cid_column).statistics
                    if stats and stats.has_min_max:
                        first_index = bisect_left(bounds, stats.min)
                        if first_index == len(bounds) or bounds[first_index] > stats.max:
                            continue
                    rows = pl.from_arrow(parquet.read_row_group(number, columns=["cids"], use_threads=False))
                    fetched += 1
                    matches = rows.with_row_index("row").explode("cids").filter(pl.col("cids").is_in(lookup))
                    if matches.height:
                        videos = pl.from_arrow(parquet.read_row_group(number, columns=["bvid"], use_threads=False)).with_row_index("row")
                        linked = matches.join(videos, on="row").filter(pl.col("bvid").str.contains(r"^BV[A-Za-z0-9]{10}$"))
                        chunks.append(linked.select("bvid", "cids"))
            if chunks:
                result = pl.concat(chunks).group_by("bvid").agg(pl.col("cids").unique())
            else:
                result = pl.DataFrame(schema={"bvid": pl.String, "cids": pl.List(pl.UInt64)})
            result.write_parquet(scratch, compression=store.storage["compression"])
            scratch.replace(path)
        except Exception as error:
            raise SystemExit(f"Hugging Face CID 联接 {month} 中止，错误类型 {type(error).__name__}") from None
        finally:
            scratch.unlink(missing_ok=True)
        print(f"HF CID 联接 {month} 读取 {fetched}/{parquet.num_row_groups} 个 CID 行组，匹配 {result.height:,} 个视频。", flush=True)


def setup_cid_map(connection, mapping_dirs, viewer_dir):
    relations = []
    native_files = [str(file) for directory in mapping_dirs for file in directory.glob("????-??.parquet")]
    if native_files:
        native = connection.from_parquet(native_files, union_by_name=True)
        native.project("UNNEST(cids)::UBIGINT AS scope, bvid").create_view("native_cids")
        relations.append("SELECT scope, bvid FROM native_cids")
    if viewer_dir and (files := list(viewer_dir.glob("*.ndjson"))):
        viewer = connection.read_json(
            [str(file) for file in files], columns={"bvid": "VARCHAR", "cids": "UBIGINT[]"},
            format="newline_delimited",
        )
        viewer.project("UNNEST(cids) AS scope, bvid").create_view("viewer_cids")
        relations.append("SELECT scope, bvid FROM viewer_cids")
    if not relations:
        return False
    connection.execute("CREATE VIEW cid_map AS " + " UNION ALL ".join(relations))
    return True


def read_source_records(connection, mapped):
    key = "scope AS video" if not mapped else "m.bvid AS video"
    join = "" if not mapped else "JOIN linked_cids m USING (scope)"
    result = connection.execute(f"""
        SELECT {key}, scope, identity, text, date
        FROM projected {join}
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY scope, identity ORDER BY fetched_at DESC NULLS LAST
        ) = 1
        ORDER BY video
    """)
    while batch := result.fetchmany(40_000):
        yield from batch


def exact_samples(store, directory, sampling, done, mapping_dir, viewer_dir, kinds, only_new, retain_unlinked):
    sample_dir = directory / "sample"
    sample_dir.mkdir(exist_ok=True)
    for old in sample_dir.glob("*.parquet"):
        old.unlink()
    batch_rows = []
    sample_paths = []
    counts = {}
    metrics = {}
    pending = directory / "unlinked.next.tmp"
    deferred = directory / "unlinked.parquet"

    def flush():
        if batch_rows:
            path = sample_dir / f"{len(sample_paths):05d}.parquet"
            frame = pl.DataFrame(batch_rows, schema=store.schema("interactions"), orient="row")
            frame.sort("date").write_parquet(path, compression=store.storage["compression"], row_group_size=4096)
            sample_paths.append(path)
            batch_rows.clear()

    for kind in kinds:
        paths = sorted(directory.glob(f"{kind}-*.parquet"))
        shard_count = len(paths)
        reused_deferred = kind == "danmaku" and deferred.is_file()
        if reused_deferred:
            paths.append(deferred)
        if not paths:
            continue
        with duckdb.connect(config={
            "memory_limit": "1500MB", "temp_directory": str(directory / "spill"),
            "max_temp_directory_size": "5GB", "threads": "2",
        }) as connection:
            mapped = kind == "danmaku"
            if mapped and not setup_cid_map(connection, mapping_dir, viewer_dir):
                print("弹幕仍等待 CID 映射。", flush=True)
                continue
            relation = connection.from_parquet([str(file) for file in paths], hive_partitioning=False)
            relation.create_view("projected")
            raw_count = relation.count("*").fetchall()[0][0]
            print(f"HF {kind} 开始清理 {raw_count:,} 条候选互动。", flush=True)
            unlinked = 0
            if mapped:
                connection.execute("""
                    CREATE TEMP TABLE linked_cids AS
                    SELECT scope, MIN(bvid) AS bvid
                    FROM cid_map
                    SEMI JOIN (SELECT DISTINCT scope FROM projected) USING (scope)
                    GROUP BY scope HAVING COUNT(DISTINCT bvid) = 1
                """)
                unlinked = connection.execute("""
                    SELECT COUNT(*) FROM projected ANTI JOIN linked_cids USING (scope)
                """).fetchall()[0][0]
                pending.unlink(missing_ok=True)
                if retain_unlinked and unlinked:
                    connection.sql("""
                        SELECT scope, identity, text, date, fetched_at
                        FROM projected ANTI JOIN linked_cids USING (scope)
                        QUALIFY ROW_NUMBER() OVER (
                            PARTITION BY scope, identity ORDER BY fetched_at DESC NULLS LAST
                        ) = 1
                    """).write_parquet(str(pending), compression=store.storage["compression"])
            unique_count = 0
            older_group_count = 0
            added = 0
            admitted = 0
            rows = read_source_records(connection, mapped)
            for key, packed in groupby(rows, key=lambda row: row[0]):
                bvid = key if mapped else aid_to_bvid(key)
                prior_count = done.get(bvid, {}).get(kind, 0)
                if only_new and prior_count:
                    unique_count += sum(1 for _ in packed)
                    older_group_count += 1
                    continue
                records = (Record(scope, identity, text, when) for _, scope, identity, text, when in packed)
                selected, distinct = sample_records(records, sampling["tiers"], f"{sampling['seed']}:{bvid}:{kind}")
                unique_count += distinct
                if distinct <= prior_count:
                    older_group_count += 1
                    continue
                admitted += 1
                added += len(selected)
                counts.setdefault(bvid, {})[kind] = distinct
                batch_rows.extend((bvid, kind, row.text, row.date) for row in selected)
                if len(batch_rows) >= 50_000:
                    flush()
            metrics[kind] = {
                "shards": shard_count, "reused_deferred": reused_deferred,
                "projection_bytes": sum(path.stat().st_size for path in paths),
                "read_rows": raw_count, "unlinked_rows": unlinked, "distinct_linked": unique_count,
                "videos_selected": admitted, "rows_selected": added,
                "new_videos_only": only_new, "held_prior_groups": older_group_count,
            }
    flush()
    print("HF 样本汇总 " + json.dumps(metrics, ensure_ascii=False), flush=True)
    return sample_paths, counts, metrics


def publish(store, directory, sampling, mapping_dir, viewer_dir, kinds, only_new, retain_unlinked):
    if not directory.is_dir():
        raise FileNotFoundError("先读取 Hugging Face 分片")
    before = store.read_checkpoint(STREAM)
    done = json.loads(before) if before else {}
    sample_paths, counts, metrics = exact_samples(
        store, directory, sampling, done, mapping_dir, viewer_dir, kinds, only_new, retain_unlinked,
    )
    replaced = [
        (bvid, kind) for bvid, kinds in counts.items() for kind in kinds
        if done.get(bvid, {}).get(kind, 0)
    ]
    groups = [(bvid, kind) for bvid, kinds in counts.items() for kind in kinds]
    committed = []
    for file in directory.glob("*.parquet"):
        if not file.name.startswith(("comment-", "danmaku-")):
            continue
        kind, rest = file.name.split("-", 1)
        fetched, shard = rest[:18], rest[19:]
        if kind in metrics:
            folder = KINDS[kind][0]
            committed.append((file, f"data/{folder}/{fetched}/{shard}"))
    empty = pl.DataFrame(schema=store.schema("interactions"))
    with FileLock(store.checkpoint_file.parent / "sample-publish.lock"):
        if store.read_checkpoint(STREAM) != before:
            raise RuntimeError("互动断点已变动，请重启发布以读取最新样本组。")
        if sample_paths:
            incoming = pl.scan_parquet(sample_paths, hive_partitioning=False)
            merge_samples(store, incoming, groups)
        for bvid, kinds in counts.items():
            done.setdefault(bvid, {}).update(kinds)
        store.write(
            "interactions", empty,
            checkpoint=Checkpoint(STREAM, before, json.dumps(done, separators=(",", ":"))),
        )
        if "danmaku" in metrics:
            pending = directory / "unlinked.next.tmp"
            deferred = directory / "unlinked.parquet"
            if pending.is_file():
                pending.replace(deferred)
            else:
                deferred.unlink(missing_ok=True)
        before_shards = store.read_checkpoint(HF_STREAM)
        state = json.loads(before_shards) if before_shards else {"files": [], "runs": []}
        state["files"].extend(path for _, path in committed)
        state["runs"].append(metrics)
        store.write(
            "interactions", empty,
            checkpoint=Checkpoint(HF_STREAM, before_shards, json.dumps(state, separators=(",", ":"))),
        )
    for file, _ in committed:
        file.unlink()
    for file in sample_paths:
        file.unlink()
    (directory / "sample").rmdir()
    if (directory / "spill").is_dir():
        (directory / "spill").rmdir()
    lookup_dir = directory / "matched-cids"
    if "danmaku" in metrics and lookup_dir.is_dir() and not (directory / "unlinked.parquet").is_file():
        for file in lookup_dir.glob("????-??.parquet"):
            file.unlink()
        lookup_dir.rmdir()
    if not list(directory.iterdir()):
        directory.rmdir()
    print(f"HF 已按样本量择优替换 {len(replaced):,} 个重合的视频/互动类型组合。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comment-mib", type=int, default=700)
    parser.add_argument("--danmaku-mib", type=int, default=220)
    parser.add_argument("--cid-map", type=Path, action="append", default=[])
    parser.add_argument("--lookup-video-month", action="append", help="只查找已投影弹幕的 CID，另存为局部映射")
    parser.add_argument("--viewer", type=Path)
    parser.add_argument("--kind", choices=tuple(KINDS), action="append", help="只发布指定互动类型")
    parser.add_argument("--new-videos-only", action="store_true", help="保留先前已采样的视频与互动类型，只扩充新组")
    parser.add_argument("--retain-unlinked", action="store_true", help="保留尚无唯一 CID 联接的弹幕断点")
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--publish", action="store_true", help="发布已投影的分片")
    args = parser.parse_args()

    store = ParquetStore()
    store.checkpoint_file = store.data_root / ".state" / "interactions" / "checkpoints.json"
    directory = store.checkpoint_file.parent / "hf-stage"
    config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
    source = config["sources"]["tiagozip_bilibili"]
    if not args.publish or args.lookup_video_month:
        token = os.environ.get(source["token_env"]) or get_token()
        if not token:
            raise SystemExit("需要已获数据集访问权的本机 Hugging Face 令牌。")
        local_zone = ZoneInfo(config["collection"]["timezone"])
        if args.lookup_video_month:
            lookup_cids(source, token, store, args.lookup_video_month, directory / "matched-cids", directory, args.cid_map)
            return
        previous = store.read_checkpoint(HF_STREAM)
        completed = set(json.loads(previous)["files"]) if previous else set()
        budgets = {"comment": args.comment_mib, "danmaku": args.danmaku_mib}
        entries = select_sources(source, token, budgets, completed)
        stage(source, token, store, local_zone, entries, directory)
    if not args.stage_only:
        kinds = args.kind or tuple(KINDS)
        maps = [*args.cid_map, directory / "matched-cids"]
        publish(store, directory, config["collection"]["interactions"], maps, args.viewer, kinds, args.new_videos_only, args.retain_unlinked)


if __name__ == "__main__":
    main()
