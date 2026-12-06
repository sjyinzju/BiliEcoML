"""Collect the economic demand tables and query their local Parquet partitions."""

import argparse
import json
import re
import sqlite3
from collections import Counter
from datetime import date, datetime
from functools import cached_property
from importlib import import_module
from pathlib import Path

import duckdb
import polars as pl
import yaml
from filelock import FileLock

from scripts.database import COLUMN_TYPES, ROOT


TYPES = {**COLUMN_TYPES, "boolean": (pl.Boolean, "BOOLEAN")}
COLLECTORS = ("games", "tourism", "events", "services")
DEMAND_FIELDS = {
    "products": ("sales_volume", "sales_amount", "price"),
    "games": ("sales_volume", "revenue", "active_players", "new_reviews", "downloads", "price"),
    "movies": ("box_office", "audience_count", "screening_count", "occupancy_rate"),
    "tourism": ("visitor_count", "migration_in", "travel_activity", "revenue"),
    "events": ("tickets_sold", "attendance", "revenue"),
    "services": ("order_count", "revenue", "visitor_count", "price", "occupancy_rate", "review_count"),
}


class EconomicStore:
    def __init__(self, root: Path = ROOT):
        root = Path(root)
        research = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))
        economic = research["economic_data"]
        config = yaml.safe_load((root / economic["schema"]).read_text(encoding="utf-8"))
        self.data_root = root / config["storage"]["root"]
        self.state_dir = root / ".state" / "economic"
        self.tables = config["tables"]
        self.storage = config["storage"]
        self.start = date.fromisoformat(config["period"]["start"])
        self.end = date.fromisoformat(config["period"]["end"])
        self.frequencies = set(config["collection"]["frequencies"])
        self.excluded = set(config["collection"]["excluded_sources"])
        self.object_key = re.compile(economic["object_id"]["object_key_pattern"])

    @cached_property
    def checkpoints(self) -> sqlite3.Connection:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.state_dir / "checkpoints.sqlite", timeout=30)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS completed (
                category TEXT, source TEXT, item TEXT,
                PRIMARY KEY (category, source, item)
            ) WITHOUT ROWID
        """)
        return connection

    def is_done(self, category, source, key) -> bool:
        return self.checkpoints.execute(
            "SELECT 1 FROM completed WHERE category = ? AND source = ? AND item = ?",
            (category, source, key),
        ).fetchone() is not None

    def mark_done(self, category, source, keys) -> None:
        with self.checkpoints:
            self.checkpoints.executemany(
                "INSERT OR IGNORE INTO completed VALUES (?, ?, ?)",
                ((category, source, key) for key in keys),
            )

    def schema(self, category) -> pl.Schema:
        return pl.Schema({name: TYPES[kind][0] for name, kind in self.tables[category]["fields"].items()})

    def write(self, category, source, frequency, rows) -> int:
        """Upsert one batch by object and date. Publish each month with an atomic replace."""
        if not self.object_key.fullmatch(source) or source.split("_", 1)[0] in self.excluded:
            raise ValueError(f"无效或停用的经济来源 {source}")
        if frequency not in self.frequencies:
            raise ValueError(f"无效的统计频率 {frequency}")

        schema = self.schema(category)
        date_columns = [name for name, kind in schema.items() if kind == pl.Date]
        result = []
        for row in rows:
            row = {name: row.get(name) for name in schema}
            for name in date_columns:
                value = row[name]
                if isinstance(value, str):
                    row[name] = date.fromisoformat(value)
                elif isinstance(value, datetime):
                    row[name] = value.date()
            observed = row["date"]
            if observed is None:
                raise ValueError(f"{source} 缺少统计期起始日期")
            if not self.start <= observed <= self.end:
                continue
            prefix, _, key = (row["entity_id"] or "").partition(":")
            if prefix != category or not self.object_key.fullmatch(key):
                raise ValueError(f"无效的对象 ID {row['entity_id']}，类别为 {category}")
            if frequency in {"monthly", "quarterly", "yearly"} and (
                observed.day != 1
                or (frequency == "quarterly" and (observed.month - 1) % 3)
                or (frequency == "yearly" and observed.month != 1)
            ):
                raise ValueError(f"{source} 的 {observed} 须为 {frequency} 统计期的首日")
            result.append(row)
        if not result:
            return 0

        data = pl.from_dicts(result, schema=schema)
        dated = data.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("_month"))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(self.state_dir / f"{category}.{source}.{frequency}.lock"):
            for (month,), batch in dated.partition_by("_month", as_dict=True, include_key=False).items():
                path = self.data_root / self.storage["partition_path"].format(
                    category=category, source=source, frequency=frequency,
                    year=month[:4], year_month=month,
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                pending = path.with_suffix(".tmp")
                merged = batch.lazy()
                if path.is_file():
                    merged = pl.concat([pl.scan_parquet(path, hive_partitioning=False), merged])
                try:
                    merged.unique(subset=self.storage["dedup_key"], keep="last").sink_parquet(
                        pending, compression=self.storage["compression"], engine="streaming",
                    )
                    pending.replace(path)
                finally:
                    pending.unlink(missing_ok=True)
        return data.height

    def paths(self, category) -> list[Path]:
        return sorted((self.data_root / category).glob("*/*/????/????-??.parquet"))

    def connect(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(config={"threads": "2", "memory_limit": "512MB"})
        for category, table in self.tables.items():
            paths = self.paths(category)
            if paths:
                parts = "string_split(replace(filename, chr(92), '/'), '/')"
                relation = connection.read_parquet([str(path) for path in paths], filename=True).project(
                    f"* EXCLUDE (filename), list_extract({parts}, -4) AS source, "
                    f"list_extract({parts}, -3) AS frequency"
                )
            else:
                columns = [f'NULL::{TYPES[kind][1]} AS "{name}"' for name, kind in table["fields"].items()]
                columns.extend(("NULL::VARCHAR AS source", "NULL::VARCHAR AS frequency"))
                relation = connection.sql(f"SELECT {', '.join(columns)} WHERE FALSE")
            relation.create_view(category)
        return connection

    def audit(self) -> dict:
        summary = {}
        with self.connect() as connection:
            for category, table in self.tables.items():
                paths = self.paths(category)
                size = Counter()
                for path in paths:
                    size[path.parts[-4], path.parts[-3]] += path.stat().st_size
                fields = table["fields"]
                coverage = ", ".join(f'count("{name}") AS "{name}"' for name in fields)
                demand = " OR ".join(f'"{name}" IS NOT NULL' for name in DEMAND_FIELDS[category])
                result = connection.sql(f"""
                    SELECT source, frequency, count(*) AS records, count(DISTINCT entity_id) AS objects,
                           min(date) AS first_date, max(date) AS last_date, count(DISTINCT date) AS period_starts,
                           count(*) FILTER (WHERE {demand}) AS demand_rows,
                           count(DISTINCT entity_id) FILTER (WHERE {demand}) AS demand_objects,
                           min(date) FILTER (WHERE {demand}) AS demand_first_date,
                           max(date) FILTER (WHERE {demand}) AS demand_last_date,
                           count(*) - count(DISTINCT (source, frequency, entity_id, date)) AS duplicate_rows,
                           {coverage}
                    FROM {category}
                    GROUP BY GROUPING SETS ((source, frequency), ())
                    ORDER BY source NULLS FIRST, frequency
                """)
                totals, *partitions = (dict(zip(result.columns, row)) for row in result.fetchall())
                for row in (totals, *partitions):
                    source = row.pop("source")
                    frequency = row.pop("frequency")
                    row["bytes"] = size[source, frequency] if source else sum(size.values())
                    row["non_null"] = {name: row.pop(name) for name in fields}
                    if source:
                        row.update(source=source, frequency=frequency)
                summary[category] = {**totals, "files": len(paths), "partitions": partitions}
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="采集或查询本地经济需求数据")
    commands = parser.add_subparsers(dest="command", required=True)
    for category in COLLECTORS:
        commands.add_parser(category).add_argument("--source", action="append")
    commands.add_parser("audit")
    commands.add_parser("query").add_argument("sql")
    args = parser.parse_args()
    store = EconomicStore()
    if args.command == "audit":
        print(json.dumps(store.audit(), default=str, ensure_ascii=False, indent=2))
    elif args.command == "query":
        with store.connect() as connection:
            print(connection.sql(args.sql))
    else:
        collector = import_module(f"scripts.economic_{args.command}")
        collector.collect(store, set(args.source) if args.source else None)


if __name__ == "__main__":
    main()
