"""Collect the economic demand tables and query their local Parquet partitions."""

import argparse
import json
import re
import sqlite3
from datetime import date, datetime
from functools import cached_property
from importlib import import_module
from math import isfinite
from pathlib import Path

import duckdb
import polars as pl
import yaml
from filelock import FileLock

from scripts.database import COLUMN_TYPES, ROOT
from scripts.economic_audit import as_sql_strings, run_audit
from scripts.economic_demand import audit_demand, register_demand

TYPES = {**COLUMN_TYPES, "boolean": (pl.Boolean, "BOOLEAN")}
COLLECTORS = ("products", "games", "movies", "tourism", "events", "services")
AGENCY_SOURCES = ("mct_agency_organized", "mct_agency_received")
OUTSIDE_MAINLAND = re.compile(
    r"^(?:中国)?(?:香港|澳门|澳門|台湾|台灣|臺灣|台北|臺北|高雄|新北|台中|臺中|桃園|"
    r"新加坡|東京|东京|大阪|曼谷|首尔|首爾|伦敦|巴黎|洛杉矶|海外|Hong Kong|Macao|Macau|Taipei|Taiwan)"
)
OUTSIDE_REGION_CODE = re.compile(r"-(?:71|81|82)[0-9]{4}(?:-|$)")


class EconomicStore:
    def __init__(self, root: Path = ROOT, years=None, objects=None, *, kleardata_plan=False,
                 kleardata_budget=26946, kleardata_rebuild_candidates=False,
                 kleardata_reuse_catalogue=False):
        root = Path(root)
        research = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))
        economic = research["economic_data"]
        config = yaml.safe_load((root / economic["schema"]).read_text(encoding="utf-8"))
        self.data_root = root / config["storage"]["root"]
        self.catalog_path = root / config["catalog"]["path"]
        self.links_path = root / research["culture_economic_links"]
        self.culture_dir = root / research["bilibili_data"]["directory"] / "processed"
        self.state_dir = root / ".state" / "economic"
        self.tables = config["tables"]
        self.storage = config["storage"]
        self.study_start = date.fromisoformat(config["period"]["start"])
        self.study_end = date.fromisoformat(config["period"]["end"])
        self.start, self.end = self.study_start, self.study_end
        self.years = set(years or ())
        self.objects = set(objects or ())
        self.kleardata_plan = kleardata_plan
        self.kleardata_budget = kleardata_budget
        self.kleardata_rebuild_candidates = kleardata_rebuild_candidates
        self.kleardata_reuse_catalogue = kleardata_reuse_catalogue
        if self.years:
            self.start = max(self.start, date(min(self.years), 1, 1))
            self.end = min(self.end, date(max(self.years), 12, 31))
        scope = {"years": sorted(self.years), "objects": sorted(self.objects)}
        self.checkpoint_scope = "#" + json.dumps(scope, separators=(",", ":")) if any(scope.values()) else ""
        self.retired = config["collection"]["retired_sources"]
        self.auxiliary = config["collection"]["auxiliary_sources"]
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
            "SELECT 1 FROM completed WHERE category = ? AND source = ? AND item IN (?, ?)",
            (category, source, key, key + self.checkpoint_scope),
        ).fetchone() is not None

    def mark_done(self, category, source, keys) -> None:
        with self.checkpoints:
            self.checkpoints.executemany(
                "INSERT OR IGNORE INTO completed VALUES (?, ?, ?)",
                ((category, source, key + self.checkpoint_scope) for key in keys),
            )

    def write_sources(self, category, source, origins):
        """Attach provenance to the entity and observation date without changing the formal schema."""
        if origins.is_empty():
            return
        path = self.data_root / category / source / "_sources.parquet"
        pending = path.with_suffix(".tmp")
        with FileLock(self.state_dir / f"{category}.{source}.origins.lock"):
            merged = origins.lazy()
            if path.is_file():
                merged = pl.concat([pl.scan_parquet(path), merged], how="diagonal_relaxed")
            try:
                merged.unique(subset=["entity_id", "date"], keep="last").sink_parquet(
                    pending, compression=self.storage["compression"],
                )
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)

    def schema(self, category) -> pl.Schema:
        return pl.Schema({name: TYPES[kind][0] for name, kind in self.tables[category]["fields"].items()})

    def excluded_row(self, category, row):
        if category not in {"tourism", "events", "services"}:
            return False
        return bool(
            OUTSIDE_MAINLAND.match((row.get("city") or "").strip())
            or (category != "events" and OUTSIDE_REGION_CODE.search(row.get("entity_id") or ""))
        )

    def write(self, category, source, frequency, rows) -> int:
        """Upsert one batch by object and date. Publish each month with an atomic replace."""
        if (not self.object_key.fullmatch(source) or source.split("_", 1)[0] in self.excluded
                or source in self.retired.get(category, ())):
            raise ValueError(f"无效或停用的经济来源 {source}")
        if frequency not in self.frequencies:
            raise ValueError(f"无效的统计频率 {frequency}")

        schema = self.schema(category)
        date_columns = [name for name, kind in schema.items() if kind == pl.Date]
        numeric = [name for name, kind in schema.items() if kind in {pl.Float64, pl.Int64}]
        result = []
        for row in rows:
            if self.excluded_row(category, row):
                continue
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
            if not self.start <= observed <= self.end or (self.years and observed.year not in self.years):
                continue
            if self.objects and row["entity_id"] not in self.objects:
                continue
            if any(row[name] is not None and (not isfinite(row[name]) or row[name] < 0) for name in numeric):
                raise ValueError(f"{source} {row['entity_id']} {observed} 有无效数值")
            if row.get("occupancy_rate") is not None and row["occupancy_rate"] > 1:
                raise ValueError(f"{source} {row['entity_id']} {observed} 比率须介于 0 和 1")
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

    def clean_regions(self) -> dict:
        """Prune retired sources and mixed-source rows in place, one partition at a time."""
        removed = {}
        checkpoint_rows = 0
        for category in self.tables:
            retired = set(self.retired.get(category, ()))
            affected = {}
            removed_ids = set()
            for path in self.paths(category):
                source, frequency = path.parts[-4:-2]
                if not (source in retired or category in {"tourism", "events", "services"}):
                    continue
                with FileLock(self.state_dir / f"{category}.{source}.{frequency}.lock"):
                    if source in retired:
                        size = pl.scan_parquet(path).select(pl.len()).collect().item()
                        path.unlink()
                    else:
                        frame = pl.read_parquet(path)
                        cols = ["entity_id", "city"]
                        mask = [self.excluded_row(category, row) for row in frame.select(cols).iter_rows(named=True)]
                        size = sum(mask)
                        if not size:
                            continue
                        excluded = pl.Series(mask, dtype=pl.Boolean)
                        if category == "events" and source == "bilibili_show":
                            removed_ids.update(value.removeprefix("events:bilibili-")
                                               for value in frame.filter(excluded)["entity_id"])
                        kept = frame.filter(~excluded)
                        if kept.height:
                            pending = path.with_suffix(".tmp")
                            try:
                                kept.write_parquet(pending, compression=self.storage["compression"])
                                pending.replace(path)
                            finally:
                                pending.unlink(missing_ok=True)
                        else:
                            path.unlink()
                    affected[source] = affected.get(source, 0) + size
                    parent = path.parent
                    while parent != self.data_root / category and not any(parent.iterdir()):
                        parent.rmdir()
                        parent = parent.parent
            if affected:
                removed[category] = affected
            with self.checkpoints:
                for source in retired:
                    checkpoint_rows += self.checkpoints.execute(
                        "DELETE FROM completed WHERE category = ? AND source = ?", (category, source),
                    ).rowcount
                for item in removed_ids:
                    checkpoint_rows += self.checkpoints.execute(
                        "DELETE FROM completed WHERE category = ? AND source = 'bilibili_show' AND "
                        "(item = ? OR item LIKE ?)",
                        (category, item, item + "#%"),
                    ).rowcount
        return {"removed": removed, "checkpoint_rows": checkpoint_rows}

    def connect(self, include_auxiliary=False) -> duckdb.DuckDBPyConnection:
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
            auxiliary = self.auxiliary.get(category)
            if auxiliary:
                predicate = f"source IN ({as_sql_strings(auxiliary)})"
                relation.filter(predicate).create_view(f"{category}_auxiliary")
                if not include_auxiliary:
                    relation = relation.filter(f"NOT ({predicate})")
            relation.create_view(category)
        metadata_views = set()
        paths = sorted((self.data_root / "products" / "_metadata").glob("*/*/????/????-??.parquet"))
        if paths:
            parts = "string_split(replace(filename, chr(92), '/'), '/')"
            connection.read_parquet([str(path) for path in paths], filename=True).project(
                f"* EXCLUDE (filename), list_extract({parts}, -4) AS source, "
                f"list_extract({parts}, -3) AS frequency"
            ).create_view("products_kleardata_metadata")
            metadata_views.add("products_kleardata_metadata")
        for category, pattern, view in (
            ("events", "culture_*/_sources.parquet", "events_culture_metadata"),
            ("services", "*/_sources.parquet", "services_observation_metadata"),
        ):
            paths = sorted((self.data_root / category).glob(pattern))
            if paths:
                parts = "string_split(replace(filename, chr(92), '/'), '/')"
                connection.read_parquet([str(path) for path in paths], filename=True, union_by_name=True).project(
                    f"* EXCLUDE (filename), list_extract({parts}, -2) AS source"
                ).create_view(view)
                metadata_views.add(view)
        register_demand(connection, self, metadata_views)
        if self.catalog_path.is_file():
            self.register_catalog(connection, self.catalog_path)
            if self.links_path.is_file():
                connection.read_parquet(str(self.links_path)).create_view("culture_economic_links")
                for name in ("culture_catalog", "culture_daily"):
                    connection.read_parquet(str(self.culture_dir / name / "*.parquet")).create_view(name)
                connection.execute("""
                    CREATE VIEW culture_economic_network AS
                    SELECT c.name AS phenomenon,
                           CASE WHEN l.source_id LIKE 'C:%' THEN c.name ELSE substr(l.source_id, 3) END AS origin,
                           coalesce(e.name, substr(l.target_id, 3)) AS destination,
                           CASE WHEN l.source_id = 'D:游戏图案取材' AND l.relation=4 THEN '图案取材'
                                ELSE ['文化关联','需求激发','需求传递','需求满足'][l.relation] END AS relationship,
                           ['条件依赖','功能依赖','必要依赖'][l.dependency] AS dependence,
                           e.domain, e.level, e.category,
                           CASE WHEN e.level='general' THEN '广义集合'
                                WHEN e.domain='products' AND e.source_entity_ids[1] LIKE '%-category%' THEN '平台类目'
                                WHEN e.domain='products' AND e.source_entity_ids[1] LIKE '%-brand-%' THEN '品牌'
                                WHEN e.domain='products' AND e.source_entity_ids[1] LIKE '%-product-%' THEN '平台单品'
                                WHEN e.domain IS NOT NULL THEN '具体对象' END AS entity_type,
                           e.source_entity_ids[1] AS source_key, l.*
                    FROM culture_economic_links l JOIN culture_catalog c USING (phenomenon_id)
                    LEFT JOIN economic_catalog e ON l.target_id = 'E:' || e.economic_id
                """)
        return connection

    def register_catalog(self, connection, path):
        connection.execute("SET memory_limit = '1GB'")
        connection.read_parquet(str(path)).create_view("economic_catalog", replace=True)
        # Travel-agency documents contain province names alongside codes that
        # sometimes denote row positions. Resolve names against the region IDs
        # of the independently collected Baidu series, keeping native locators.
        sources = as_sql_strings(AGENCY_SOURCES)
        suffix = "(特别行政区|维吾尔自治区|壮族自治区|回族自治区|自治区|省|市)$"
        connection.execute(f"""
            CREATE OR REPLACE VIEW economic_catalog_demand AS
            WITH object_ids AS (
                SELECT domain, economic_id, unnest(source_entity_ids) AS entity_id
                FROM economic_catalog WHERE level = 'specific'
            ), region_ids AS (
                SELECT regexp_replace(name, '{suffix}', '') AS region, min(entity_id) AS entity_id
                FROM tourism WHERE source = 'baiduqianxi'
                    AND regexp_full_match(entity_id, 'tourism:(province|city)-[0-9]{{2}}0000')
                GROUP BY region HAVING count(DISTINCT entity_id) = 1
            )
            SELECT d.*, e.economic_id FROM economic_demand d
            LEFT JOIN object_ids e ON (e.domain, e.entity_id) = (d.domain, d.entity_id)
            WHERE d.source NOT IN ({sources})
            UNION ALL
            SELECT d.*, e.economic_id
            FROM economic_demand d
            LEFT JOIN region_ids r ON regexp_replace(d.name, '{suffix}', '') = r.region
            LEFT JOIN object_ids e ON (e.domain, e.entity_id) = (d.domain, coalesce(r.entity_id, d.entity_id))
            WHERE d.domain = 'tourism' AND d.source IN ({sources})
        """)

    def audit(self) -> dict:
        return run_audit(self)


def main() -> None:
    parser = argparse.ArgumentParser(description="采集或查询本地经济需求数据")
    commands = parser.add_subparsers(dest="command", required=True)
    for category in COLLECTORS:
        collect = commands.add_parser(category)
        collect.add_argument("--source", action="append")
        collect.add_argument("--year", action="append", type=int)
        collect.add_argument("--object", action="append", help="正式 entity_id，可重复指定")
        if category == "products":
            collect.add_argument("--kleardata-plan", action="store_true", help="仅用本地数据库和已付回执构建事件面板")
            collect.add_argument("--kleardata-budget", type=int, default=26946, help="本轮累计 Credits 上限")
            collect.add_argument("--kleardata-reuse-catalogue", action="store_true", help="使用库内和已付商品名单续采指标")
            collect.add_argument("--kleardata-rebuild-candidates", action="store_true", help="更新 B 站原文与采购候选")
    commands.add_parser("audit")
    commands.add_parser("audit-demand", help="全量验收 economic_demand 视图")
    commands.add_parser("audit-kleardata")
    commands.add_parser("clean-regions")
    commands.add_parser("query").add_argument("sql")
    args = parser.parse_args()
    budget = getattr(args, "kleardata_budget", 26946)
    if budget <= 0:
        parser.error("KlearData 采购额度须为正数")
    plan = getattr(args, "kleardata_plan", False)
    if plan and args.object:
        parser.error("定向面板计划按 B 站事件生成")
    if plan and not args.source:
        args.source = ["kleardata_jd", "kleardata_tmall", "kleardata_douyin"]
    if plan and any(not source.startswith("kleardata_") for source in args.source):
        parser.error("离线事件面板只读取 KlearData 商品来源")
    store = EconomicStore(years=getattr(args, "year", None), objects=getattr(args, "object", None),
                          kleardata_plan=plan, kleardata_budget=budget,
                          kleardata_rebuild_candidates=getattr(args, "kleardata_rebuild_candidates", False),
                          kleardata_reuse_catalogue=getattr(args, "kleardata_reuse_catalogue", False))
    if any(year < store.study_start.year or year > store.study_end.year for year in store.years):
        parser.error("年份须在研究期内")
    if store.objects and any(not entity_id.startswith(f"{args.command}:") for entity_id in store.objects):
        parser.error("--object 须指定当前类别的 entity_id")
    if args.command == "audit":
        print(json.dumps(store.audit(), default=str, ensure_ascii=False, indent=2))
    elif args.command == "audit-demand":
        print(json.dumps(audit_demand(store), default=str, ensure_ascii=False, indent=2))
    elif args.command == "audit-kleardata":
        from scripts.economic_kleardata_audit import run_kleardata_audit

        print(json.dumps(run_kleardata_audit(store), default=str, ensure_ascii=False, indent=2))
    elif args.command == "clean-regions":
        print(json.dumps(store.clean_regions(), ensure_ascii=False, indent=2))
    elif args.command == "query":
        with store.connect() as connection:
            print(connection.sql(args.sql))
    else:
        collector = import_module(f"scripts.economic_{args.command}")
        collector.collect(store, set(args.source) if args.source else None)


if __name__ == "__main__":
    main()
