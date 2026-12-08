"""Clean and check the four raw tables, keeping the original Parquet schema."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

if __package__:
    from .database import EMPTY_TEXT, VIDEO_EMPTY_TEXT, ParquetStore
else:
    from database import EMPTY_TEXT, VIDEO_EMPTY_TEXT, ParquetStore


BV = "coalesce(regexp_full_match(bvid, 'BV[0-9A-Za-z]{10}'), false)"
EMPTY = r"'^[\s\p{Z}\p{Cc}\p{Cf}]*$'"


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def in_period(column, store):
    return f"coalesce({column} BETWEEN DATE '{store.start}' AND DATE '{store.end}', false)"


def replace_partition(db, path, query, scratch):
    db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(scratch)])
    scratch.replace(path)


def bucket_video_ids(db, paths, parts):
    source = f"read_parquet([{','.join(literal(path) for path in paths)}], filename=true)"
    db.execute(f"""
        COPY (SELECT bvid, publish_date, left(right(filename, 15), 7) AS month,
                     hash(bvid) % 64 AS bucket FROM {source})
        TO ? (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (bucket))
    """, [str(parts)])
    return source


def reconcile_videos(db, store, work):
    parts = work / "ids"
    source = bucket_video_ids(db, store._partition_paths("videos"), parts)
    date_is_valid = in_period("publish_date", store)
    valid = f"({BV} AND {date_is_valid})"
    db.execute("CREATE TEMP TABLE repair (bvid VARCHAR, extras BIGINT, month VARCHAR)")
    db.execute("CREATE TEMP TABLE published (bvid VARCHAR, publish_date DATE)")
    bad_months = set()
    invalid = 0
    for bucket in sorted(parts.glob("bucket=*")):
        projection = f"read_parquet({literal(bucket / '*.parquet')}, hive_partitioning=false)"
        malformed = db.sql(f"SELECT month, count(*) FROM {projection} WHERE NOT {valid} GROUP BY month").fetchall()
        invalid += sum(count for _, count in malformed)
        bad_months.update(month for month, _ in malformed)
        db.execute(f"""
            INSERT INTO repair
            WITH keys AS (
                SELECT bvid, count(*) - 1 AS extras
                FROM {projection} WHERE {valid}
                GROUP BY bvid
                HAVING extras > 0 OR bool_or(month <> strftime(publish_date, '%Y-%m'))
            )
            SELECT DISTINCT k.bvid, k.extras, p.month
            FROM keys k JOIN {projection} p USING (bvid)
            WHERE {valid}
        """)
        number = int(bucket.name.split("=")[1])
        db.execute(f"""
            INSERT INTO published
            SELECT p.bvid, min(p.publish_date)
            FROM {projection} p SEMI JOIN
                 (SELECT bvid FROM referenced WHERE bucket = {number}) r USING (bvid)
            WHERE {valid} GROUP BY p.bvid
        """)
    duplicate_rows, = db.sql("SELECT coalesce(sum(extras), 0) FROM (SELECT DISTINCT bvid, extras FROM repair)").fetchall()[0]
    repair_months = {month for month, in db.sql("SELECT DISTINCT month FROM repair").fetchall()}
    if repair_months:
        fields = list(store.schema("videos"))
        metadata = ", ".join(
            f'arg_min(v."{name}", v.publish_date) AS "{name}"' for name in fields[1:-1]
        )
        db.execute(f"""
            CREATE TEMP TABLE repaired AS
            SELECT v.bvid, {metadata}, min(v.publish_date) AS publish_date
            FROM {source} v SEMI JOIN repair r USING (bvid)
            WHERE {valid} GROUP BY v.bvid
        """)
        repair_months.update(month for month, in db.sql(
            "SELECT DISTINCT strftime(publish_date, '%Y-%m') FROM repaired"
        ).fetchall())
    # The projected IDs are used once, before any files are replaced.
    import shutil
    shutil.rmtree(parts)
    for month in sorted(repair_months | bad_months):
        path = store._table_dir("videos") / f"{month}.parquet"
        query = f"SELECT * FROM read_parquet({literal(path)}) WHERE {valid}"
        if repair_months:
            query += (
                " AND bvid NOT IN (SELECT bvid FROM repair) UNION ALL "
                f"SELECT * FROM repaired WHERE strftime(publish_date, '%Y-%m') = '{month}'"
            )
        replace_partition(db, path, query, work / "rewrite.parquet")
    return {"duplicate_rows_removed": duplicate_rows, "invalid_rows_removed": invalid,
            "rewritten_months": len(repair_months | bad_months)}


def clean_months(db, store, work, table):
    fields = list(store.schema(table))
    valid_date = in_period("date", store)
    counters = fields[2:] if table == "stats" else []
    valid = valid_date
    if table in ("interactions", "stats"):
        valid += f" AND {BV}"
    if table == "interactions":
        valid += f" AND coalesce(content_type IN ('comment', 'danmaku') AND NOT regexp_full_match(text, {EMPTY}), false)"
    if table == "hot_search":
        valid += f" AND coalesce(NOT regexp_full_match(keyword, {EMPTY}), false)"
    bad_values = [f"{name} < 0" for name in counters]
    if table == "hot_search":
        bad_values = ["best_rank <= 0", "peak_heat < 0 OR NOT isfinite(peak_heat)"]
    invalid_cells = " + ".join(f"count(*) FILTER (WHERE {item})" for item in bad_values) or "0"
    key = "(bvid, date)" if table == "stats" else "(date, keyword)"
    duplicate_count = f"count(*) FILTER (WHERE {valid}) - count(DISTINCT {key}) FILTER (WHERE {valid})"
    if table == "interactions":
        duplicate_count = "0"
    result = dict(invalid_rows_removed=0, duplicate_rows_removed=0, invalid_values=0, rewritten_months=0)
    for path in store._partition_paths(table):
        source = f"read_parquet({literal(path)})"
        removed, dup, bad, wrong_month = db.sql(f"""
            SELECT count(*) FILTER (WHERE NOT ({valid})), {duplicate_count}, {invalid_cells},
                   count(*) FILTER (WHERE {valid_date} AND strftime(date, '%Y-%m') <> '{path.stem}')
            FROM {source}
        """).fetchall()[0]
        if wrong_month:
            raise ValueError(f"{table}/{path.name}: {wrong_month} dates belong to other months")
        if not (removed or dup or bad):
            continue
        if table == "stats":
            counts = ", ".join(f"CASE WHEN {name} >= 0 THEN {name} END AS {name}" for name in counters)
            complete = " + ".join(f"cast(coalesce({name} >= 0, false) AS INTEGER)" for name in counters)
            query = f"""
                SELECT bvid, date, {counts} FROM {source} WHERE {valid}
                QUALIFY row_number() OVER (PARTITION BY bvid, date ORDER BY ({complete}) DESC) = 1
            """
        elif table == "hot_search":
            query = f"""
                SELECT date, keyword, min(best_rank) FILTER (WHERE best_rank > 0) AS best_rank,
                       max(peak_heat) FILTER (WHERE peak_heat >= 0 AND isfinite(peak_heat)) AS peak_heat
                FROM {source} WHERE {valid} GROUP BY date, keyword
            """
        else:
            # Only source IDs distinguish redelivery from identical independent messages.
            query = f"SELECT * FROM {source} WHERE {valid}"
        replace_partition(db, path, query, work / "rewrite.parquet")
        result["invalid_rows_removed"] += removed
        result["duplicate_rows_removed"] += dup
        result["invalid_values"] += bad
        result["rewritten_months"] += 1
    return result


def clean(store):
    with TemporaryDirectory(prefix=".raw-clean-", dir=store.data_root) as temporary:
        work = Path(temporary)
        config = {"threads": "2", "memory_limit": "1500MB", "max_temp_directory_size": "4GB",
                  "temp_directory": str(work / "spill")}
        with duckdb.connect(config=config) as db:
            db.execute("""
                CREATE TEMP TABLE referenced AS
                WITH ids AS (
                    SELECT bvid FROM read_parquet(?) UNION SELECT bvid FROM read_parquet(?)
                )
                SELECT bvid, hash(bvid) % 64 AS bucket FROM ids
            """, [[str(path) for path in store._partition_paths("interactions")],
                  [str(path) for path in store._partition_paths("stats")]])
            summary = {"videos": reconcile_videos(db, store, work)}
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            for table in ("interactions", "stats", "hot_search"):
                summary[table] = clean_months(db, store, work, table)
            for table in ("interactions", "stats"):
                paths = [str(path) for path in store._partition_paths(table)]
                orphan_rows, orphan_videos, before_publish = db.execute("""
                    SELECT count(*) FILTER (WHERE p.bvid IS NULL),
                           count(DISTINCT r.bvid) FILTER (WHERE p.bvid IS NULL),
                           count(*) FILTER (WHERE r.date < p.publish_date)
                    FROM read_parquet(?) r LEFT JOIN published p USING (bvid)
                """, [paths]).fetchall()[0]
                summary[table].update(orphan_rows=orphan_rows, orphan_videos=orphan_videos,
                                      before_publish=before_publish)
    return summary


def referenced_videos(store):
    from mmap import ACCESS_READ, mmap
    import re

    import polars as pl
    import yaml

    trend_dir = store.root / "TrendData"
    cfg = yaml.safe_load((trend_dir / "trend_discovery.yaml").read_text(encoding="utf-8"))["runtime"]
    study_work = store.root / cfg["work_dir"]
    witnesses = (
        store.root / cfg["permanent_evidence"],
        store.root / "processing" / "trend_audit_cases.json",
        *study_work.glob("*/release_witnesses.json"),
    )
    ids = set()
    pattern = re.compile(rb"(?<![A-Za-z0-9])BV[A-Za-z0-9]{10}(?![A-Za-z0-9])")
    for artifact in witnesses:
        if artifact.is_file() and artifact.stat().st_size:
            with artifact.open("rb") as stream, mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
                ids.update(match.group().decode("ascii") for match in pattern.finditer(data))

    relations = [store.scan(table).select("bvid") for table in ("interactions", "stats", "video_semantics")]
    links = trend_dir / "trend_links.parquet"
    if links.is_file():
        relations.append(pl.scan_parquet(links).select(pl.col("entity_id").alias("bvid")))
    relations.append(pl.LazyFrame({"bvid": list(ids)}, schema={"bvid": pl.String}))
    return pl.concat(relations).unique().collect(engine="streaming").lazy()


def empty_video_metadata(frame):
    import polars as pl

    return frame.filter(
        pl.all_horizontal(pl.col("title", "description").fill_null("").str.contains(VIDEO_EMPTY_TEXT))
        & (pl.col("tags").list.len().fill_null(0) == 0)
        & pl.col("topic").fill_null("").str.contains(EMPTY_TEXT)
    )


def compact_videos(store, years, *, prune_empty=False):
    from shutil import disk_usage

    import polars as pl
    import pyarrow.parquet as pq
    from filelock import FileLock

    results = []
    with FileLock(store.data_root / ".state" / "videos.lock"):
        references = referenced_videos(store) if prune_empty else None
        for path in store._partition_paths("videos"):
            if int(path.stem[:4]) not in years:
                continue
            original = pq.read_metadata(path)
            if not original.num_rows:
                continue
            old_size = path.stat().st_size
            frame = pl.scan_parquet(path)
            removed = 0
            protected = 0
            if references is not None:
                candidates = empty_video_metadata(frame).select("bvid").collect(engine="streaming")
                removable = candidates.lazy().join(references, on="bvid", how="anti").collect()
                removed = removable.height
                protected = candidates.height - removed
                if not removed:
                    results.append({"month": path.stem, "rows": original.num_rows, "removed_rows": 0,
                                    "protected_rows": protected, "old_bytes": old_size, "new_bytes": old_size})
                    continue
                frame = frame.join(removable.lazy(), on="bvid", how="anti", maintain_order="left")
            if disk_usage(path.parent).free < old_size:
                raise RuntimeError(f"{path.stem} 的逐月重写需要至少 {old_size:,} 字节可用空间")
            scratch = path.with_suffix(".parquet.tmp")
            try:
                frame.sink_parquet(
                    scratch, compression=store.storage["compression"], compression_level=9,
                    row_group_size=original.row_group(0).num_rows, maintain_order=True, engine="streaming",
                )
                expected_rows = original.num_rows - removed
                if (pq.read_metadata(scratch).num_rows != expected_rows or
                        pl.scan_parquet(scratch).collect_schema() != frame.collect_schema()):
                    raise ValueError(f"{path.stem} 重写后的行数或字段与预期不符")
                if removed or scratch.stat().st_size < old_size:
                    scratch.replace(path)
            finally:
                scratch.unlink(missing_ok=True)
            result = {"month": path.stem, "rows": expected_rows,
                      "old_bytes": old_size, "new_bytes": path.stat().st_size}
            if prune_empty:
                result.update(removed_rows=removed, protected_rows=protected)
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    return {"video_cleanup" if prune_empty else "video_compaction": results}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compact-video-years", type=int, nargs="+", metavar="YEAR",
                      help="只无损重压指定年份的视频月分区")
    mode.add_argument("--prune-empty-video-years", type=int, nargs="+", metavar="YEAR",
                      help="移除指定年份无文本且无下游关联的视频记录")
    args = parser.parse_args()
    store = ParquetStore()
    years = args.compact_video_years or args.prune_empty_video_years
    result = compact_videos(store, set(years), prune_empty=bool(args.prune_empty_video_years)) if years else clean(store)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
