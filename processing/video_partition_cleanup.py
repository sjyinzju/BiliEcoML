"""Remove only the configured video categories and their live references."""

import argparse
from collections import Counter, defaultdict
import json
from os import link
from pathlib import Path
from shutil import copy2, disk_usage, rmtree
from tempfile import mkdtemp

import polars as pl
import pyarrow.parquet as pq
from filelock import FileLock

from scripts.database import ParquetStore


CATEGORY_LABELS = {
    "科工机械": "科工机械",
    "工业·工程·机械": "科工机械",
    "计算机技术": "计算机技术",
    "软件应用": "软件应用",
    "汽车知识科普": "汽车知识科普",
    "教程演示": "教程演示",
    "科学科普": "科学科普",
    "人文历史": "人文历史",
    "人文·历史": "人文·历史",
    "社科·法律·心理": "社科·法律·心理",
    "社科人文": "社科·法律·心理",
    # This retired partition split into 科学科普 and 社科人文.
    "趣味科普人文": "趣味科普人文",
    "家居房产": "家居房产",
    "职业职场": "职业职场",
}
REFERENCE_TABLES = ("interactions", "stats", "video_semantics")
COUNT_FIELDS = ("rows_before", "rows_after", "rows_removed", "bytes_before", "bytes_after")


def category_label():
    return pl.col("category").str.strip_chars()


def targeted_category():
    return category_label().is_in(list(CATEGORY_LABELS)).fill_null(False)


def versions(paths):
    return {path: (path.stat().st_mtime_ns, path.stat().st_size) for path in paths}


class PartitionUpdate:
    def __init__(self, store, work):
        self.store = store
        self.work = work
        self.files = {}
        self.archive_before = 0
        self.archive_after = 0
        self.keep_work = False

    def output(self, path):
        return self.files.setdefault(path, self.work / f"{len(self.files):04d}.next")

    def write(self, frame, output, expected):
        frame.sink_parquet(output, compression=self.store.storage["compression"],
                           compression_level=9, row_group_size=262_144, engine="streaming")
        if (pq.read_metadata(output).num_rows != expected
                or pl.scan_parquet(output).collect_schema() != frame.collect_schema()):
            raise ValueError(f"月分区写入后的行数或字段不符：{output}")

    def archive(self, path, frame, count):
        output = self.output(path)
        if path.is_file():
            previous_size = path.stat().st_size
            self.archive_before += previous_size
            count += pq.read_metadata(path).num_rows
            frame = pl.concat([pl.scan_parquet(path), frame])
        self.write(frame, output, count)
        self.archive_after += output.stat().st_size
        return output

    def commit(self):
        backups = {}
        installed = []
        try:
            for path in self.files:
                if not path.exists():
                    continue
                backup = self.work / f"{len(backups):04d}.original"
                try:
                    link(path, backup)
                except PermissionError:
                    copy2(path, backup)
                backups[path] = backup
            for path, output in self.files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                output.replace(path)
                installed.append(path)
        except BaseException:
            try:
                for path in reversed(installed):
                    if path in backups:
                        backups[path].replace(path)
                    else:
                        path.unlink()
            except OSError as error:
                self.keep_work = True
                raise RuntimeError(f"恢复文件保留在 {self.work}") from error
            raise

    def split(self, path, archive, removed, count):
        before = pq.read_metadata(path).num_rows
        size = path.stat().st_size
        source = pl.scan_parquet(path)
        archived = None
        if count:
            archived = self.archive(archive, source.filter(removed), count)
            self.write(source.filter(~removed), self.output(path), before - count)
        result = dict(rows_before=before, rows_after=before - count, rows_removed=count,
                      bytes_before=size, bytes_after=self.files.get(path, path).stat().st_size)
        return result, archived


def select_references(path, table):
    rows = pl.scan_parquet(path)
    if table == "trend_links":
        return rows.filter(pl.col("entity_type") == "video").select(pl.col("entity_id").alias("bvid"))
    if table in ("source_repetitions", "ad_repetitions"):
        return pl.concat([rows.select("bvid"), rows.select(pl.col("representative_bvid").alias("bvid"))])
    return rows.select("bvid")


def stage_videos(update, paths, archive_root):
    totals = defaultdict(Counter)
    changed = []
    months = []
    for path in paths:
        counts = (pl.scan_parquet(path).filter(targeted_category()).group_by(category_label()).len()
                  .collect(engine="streaming").rows())
        count = sum(n for _, n in counts)
        stats, archive = update.split(path, archive_root / "videos" / path.name, targeted_category(), count)
        year = path.stem[:4]
        totals[year].update(dict(counts))
        months.append(dict(month=path.stem, **stats, categories=dict(counts)))
        if archive is not None:
            changed.append(path)
            if pl.scan_parquet(update.files[path]).select(targeted_category().any()).collect().item():
                raise ValueError(f"{path.name} 仍有待清理分区")
        print(json.dumps({"partition_cleanup": months[-1]}, ensure_ascii=False), flush=True)
    return months, dict(totals), changed


def stage_references(update, sources, changed, archive_root):
    results = defaultdict(list)
    references = [select_references(path, table) for table, path in sources if pq.read_metadata(path).num_rows]
    removed_ids = pl.Series("bvid", [], dtype=pl.String)
    if changed and references:
        incoming = pl.concat(references).unique()
        removed_ids = (pl.scan_parquet(changed).filter(targeted_category()).select("bvid")
                       .join(incoming, on="bvid", how="semi").unique().collect(engine="streaming")["bvid"])
    ids = removed_ids.implode()
    for table, path in sources:
        source = pl.scan_parquet(path)
        row_matches = pl.col("bvid").is_in(ids).fill_null(False)
        if table == "trend_links":
            row_matches = ((pl.col("entity_type") == "video") & pl.col("entity_id").is_in(ids)).fill_null(False)
        elif table == "ad_repetitions":
            row_matches |= targeted_category() | pl.col("representative_bvid").is_in(ids).fill_null(False)

        group_by = "content_type" if table == "interactions" else None
        matched = source.filter(row_matches)
        if group_by:
            counts = dict(matched.group_by(group_by).len().collect(engine="streaming").rows())
            count = sum(counts.values())
        else:
            count = matched.select(pl.len()).collect(engine="streaming").item()
            counts = None
        archive = archive_root / table / path.name
        if table == "source_repetitions" and count:
            # Retain the source relation for surviving members and select a new
            # representative when the original came from a removed category.
            reps = matched.select("representative_bvid").unique().collect(engine="streaming").to_series()
            affected = pl.col("representative_bvid").is_in(reps.implode())
            original_group = source.filter(affected)
            update.archive(archive, original_group, original_group.select(pl.len()).collect().item())
            remaining = (source.filter(~row_matches).with_columns(
                pl.col("bvid").sort_by("publish_date", "bvid").first().over("representative_bvid")
                .alias("_active_representative"),
                pl.len().over("representative_bvid").alias("occurrences"),
            ).with_columns(pl.col("_active_representative").alias("representative_bvid")).drop("_active_representative"))
            before = pq.read_metadata(path).num_rows
            update.write(remaining, update.output(path), before - count)
            result = dict(rows_before=before, rows_after=before - count, rows_removed=count,
                          bytes_before=path.stat().st_size, bytes_after=update.files[path].stat().st_size)
        else:
            result, _ = update.split(path, archive, row_matches, count)
        if count and pl.scan_parquet(update.files[path]).select(row_matches.any()).collect().item():
            raise ValueError(f"{table}/{path.name} 仍有待清理视频的关联记录")
        if counts:
            result["content_type"] = counts
        results[table].append(dict(partition=path.name, **result))
    return results


def total(rows):
    return {field: sum(row[field] for row in rows) for field in COUNT_FIELDS}


def execute(store):
    first, last = (day.strftime("%Y-%m") for day in (store.start, store.end))
    videos = [path for path in store._partition_paths("videos") if first <= path.stem <= last]
    quality = store.data_root / "processed" / "video_quality"
    archive_root = quality / "partition_removals"
    report = quality / "partition_cleanup.json"
    sources = [(table, path) for table in REFERENCE_TABLES for path in store._partition_paths(table)]
    names = {"trend_links": store.root / "TrendData" / "trend_links.parquet",
             "source_repetitions": quality / "source_repetitions.parquet",
             "ad_repetitions": quality / "ad_repetitions.parquet"}
    sources.extend((table, path) for table, path in names.items() if path.is_file())
    snapshot = versions([*videos, *(path for _, path in sources)])
    # A single staged replacement plus the rollback originals is sufficient.
    if disk_usage(store.data_root).free < 2 * sum(size for _, size in snapshot.values()):
        raise RuntimeError("D 盘可用空间不足以完成分区清理和回滚")
    work = Path(mkdtemp(prefix=".partition-cleanup-", dir=store.data_root))
    update = PartitionUpdate(store, work)
    try:
        months, labels_by_year, changed = stage_videos(update, videos, archive_root)
        refs = stage_references(update, sources, changed, archive_root)
        years = {year: dict(total([row for row in months if row["month"].startswith(year)]),
                            categories=counts) for year, counts in labels_by_year.items()}
        result = dict(category_labels=CATEGORY_LABELS, video_months=months, video_years=years,
                      videos=total(months), reference_partitions=refs,
                      references={table: total(rows) for table, rows in refs.items()},
                      removed_rows_archive_bytes_added=update.archive_after - update.archive_before,
                      references_to_removed_videos_after=0)
        result["removed_interactions_by_type"] = {
            kind: sum(row.get("content_type", {}).get(kind, 0) for row in refs.get("interactions", []))
            for kind in ("comment", "danmaku")
        }
        if changed or any(row["rows_removed"] for rows in refs.values() for row in rows) or not report.is_file():
            update.output(report).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
            if versions(snapshot) != snapshot:
                raise RuntimeError("清理期间有月分区或关联文件发生变化")
            update.commit()
        return result
    finally:
        if not update.keep_work:
            if work.resolve().parent != store.data_root.resolve():
                raise ValueError(f"临时目录超出数据目录：{work}")
            rmtree(work)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    store = ParquetStore()
    with (FileLock(store.data_root / ".state" / "videos.lock"),
          FileLock(store.checkpoint_file.parent / "write.lock")):
        result = execute(store)
    print(json.dumps({field: result[field] for field in (
        "videos", "references", "removed_interactions_by_type", "removed_rows_archive_bytes_added"
    )}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
