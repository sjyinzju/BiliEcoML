"""Report coverage and field completeness for the four raw Parquet tables."""

import argparse
from datetime import date
from pathlib import Path

from database import COLUMN_TYPES, ParquetStore


def report(store: ParquetStore) -> str:
    months = [
        f"{year:04d}-{month:02d}"
        for year in range(store.start.year, store.end.year + 1)
        for month in range(1, 13)
        if store.start.replace(day=1) <= date(year, month, 1) <= store.end
    ]
    tables = [name for name, table in store.tables.items() if table["stage"] == "raw"]
    summary, missing, by_table = [], [], {}
    total_size = 0
    with store.connect() as connection:
        for table in tables:
            fields = list(store.schema(table))
            expected = [(field, COLUMN_TYPES[info["type"]][1])
                        for field, info in store.tables[table]["fields"].items()]
            actual = [row[:2] for row in connection.sql(f"DESCRIBE {table}").fetchall()]
            if actual != expected:
                raise ValueError(f"{table} 的字段顺序或类型与配置不一致")
            day = store.storage["tables"][table]["partition_date"]
            rows = connection.sql(f"""
                SELECT strftime("{day}", '%Y-%m') AS month,
                       count(*), min("{day}"), max("{day}"), count(DISTINCT "{day}")
                FROM {table}
                GROUP BY 1
                ORDER BY 1
            """).fetchall()
            paths = store._partition_paths(table)
            populated_files = {path.stem for path in paths}
            total = sum(row[1] for row in rows)
            size = sum(path.stat().st_size for path in paths)
            total_size += size
            by_table[table] = {row[0]: row[1] for row in rows}
            if populated_files != by_table[table].keys():
                raise ValueError(f"{table} 的文件月份与记录日期不一致：{populated_files ^ by_table[table].keys()}")
            if rows and (rows[0][2] < store.start or rows[-1][3] > store.end):
                raise ValueError(f"{table} 存在研究期间之外的日期")
            null_counts = {}
            if paths:
                metadata = connection.execute("""
                    SELECT path_in_schema, sum(stats_null_count),
                           count(stats_null_count) = count(*), list(DISTINCT compression)
                    FROM parquet_metadata(?) GROUP BY 1
                """, [[str(path) for path in paths]]).fetchall()
                for field, count, complete, codecs in metadata:
                    if codecs != [store.storage["compression"].upper()]:
                        raise ValueError(f"{table} 的 Parquet 压缩与配置不一致：{codecs}")
                    if complete and field in fields:
                        null_counts[field] = count
                uncounted = [field for field in fields if field not in null_counts]
                if uncounted:
                    counts = ", ".join(f'count("{field}")' for field in uncounted)
                    values = connection.sql(f"SELECT {counts} FROM {table}").fetchall()[0]
                    null_counts.update((field, total - count) for field, count in zip(uncounted, values))
            bounds = f"{rows[0][2]} 至 {rows[-1][3]}" if rows else "—"
            days = sum(row[4] for row in rows)
            summary.append(f"| {table} | {total:,} | {size / 2**20:,.2f} MiB | {len(rows)}/{len(months)} | {days:,} | {bounds} |")
            for field in fields:
                nulls = null_counts.get(field, 0)
                share = f"{nulls / total:.2%}" if total else "—"
                if nulls and share == "0.00%":
                    share = "不足 0.01%"
                if nulls < total and share == "100.00%":
                    share = "超过 99.99%"
                missing.append(f"| {table} | {field} | {nulls:,} | {share} |")

        categories = connection.sql("""
            SELECT category, count(*) FROM videos
            WHERE category IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1
        """).fetchall()
        kinds = connection.sql("""
            SELECT content_type, count(*), count(DISTINCT strftime(date, '%Y-%m')),
                   min(date), max(date)
            FROM interactions GROUP BY 1 ORDER BY 1
        """).fetchall()

    lines = [
        "## 本地落盘统计", "",
        "| 表 | 记录 | 磁盘占用 | 有记录月份 | 有记录日期 | 日期范围 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        *summary, "", f"四张表的 Parquet 文件合计 {total_size / 2**30:,.3f} GiB。", "", "## 分区与互动覆盖", "",
    ]
    if categories:
        category_counts = "、".join(f"{name}（{count:,}）" for name, count in categories)
        lines += [f"视频表有 {len(categories)} 个非空分区取值。", "", "<details>",
                  "<summary>各视频分区记录数</summary>", "", f"{category_counts}。", "", "</details>", ""]
    if kinds:
        lines += [
            "| 互动类型 | 记录 | 有记录月份 | 日期范围 |",
            "| --- | ---: | ---: | --- |",
            *(f"| {kind} | {count:,} | {month_count}/{len(months)} | {first} 至 {last} |"
              for kind, count, month_count, first, last in kinds), "",
        ]
    lines += [
        "<details>", "<summary>各月记录数</summary>", "",
        "| 月份 | " + " | ".join(tables) + " |",
        "| --- |" + " ---: |" * len(tables),
    ]
    for month in months:
        counts = " | ".join(f"{by_table[table].get(month, 0):,}" for table in tables)
        lines.append(f"| {month} | {counts} |")
    lines += [
        "", "</details>", "", "## 字段缺失", "",
        "| 表 | 字段 | 空值数 | 占比 |",
        "| --- | --- | ---: | ---: |", *missing,
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="输出 Markdown 到指定文件")
    args = parser.parse_args()
    output = report(ParquetStore())
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
