"""Clean and check the four raw tables, keeping the original Parquet schema."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from database import ParquetStore


BV = "coalesce(regexp_full_match(bvid, 'BV[0-9A-Za-z]{10}'), false)"
EMPTY = r"'^[\s\p{Z}\p{Cc}\p{Cf}]*$'"


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def in_period(column, store):
    return f"coalesce({column} BETWEEN DATE '{store.start}' AND DATE '{store.end}', false)"


def replace_partition(db, path, query, scratch):
    db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(scratch)])
    scratch.replace(path)


def reconcile_videos(db, store, work):
    paths = store._partition_paths("videos")
    source = f"read_parquet([{','.join(literal(path) for path in paths)}], filename=true)"
    parts = work / "ids"
    date_is_valid = in_period("publish_date", store)
    valid = f"({BV} AND {date_is_valid})"
    db.execute(f"""
        COPY (SELECT bvid, publish_date, left(right(filename, 15), 7) AS month,
                     hash(bvid) % 64 AS bucket FROM {source})
        TO ? (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (bucket))
    """, [str(parts)])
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = clean(ParquetStore())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
