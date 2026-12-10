"""Monthly Parquet storage and local DuckDB queries."""

import argparse
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import polars as pl
import yaml
from filelock import FileLock


ROOT = Path(__file__).resolve().parents[1]
STAGE_DIRS = {"raw": "raw", "derived": "processed"}
_SPACE_OR_CONTROL = r"\p{Z}\p{Cc}\p{Cf}"
EMPTY_TEXT = rf"^[{_SPACE_OR_CONTROL}]*$"
VIDEO_EMPTY_TEXT = rf"^[{_SPACE_OR_CONTROL}._\-…—–·。]*$"
COLUMN_TYPES = {
    "string": (pl.String, "VARCHAR"),
    "list[string]": (pl.List(pl.String), "VARCHAR[]"),
    "date": (pl.Date, "DATE"),
    "bool": (pl.Boolean, "BOOLEAN"),
    "int32": (pl.Int32, "INTEGER"),
    "int64": (pl.Int64, "BIGINT"),
    "float64": (pl.Float64, "DOUBLE"),
}


@dataclass(frozen=True)
class Checkpoint:
    stream: str
    previous_cursor: str | None
    next_cursor: str


class ParquetStore:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root).resolve()
        self.data_root = self.root / "BilibiliData"
        configs = self.root / "configs"
        self.tables = yaml.safe_load((configs / "schema.yaml").read_text(encoding="utf-8"))["tables"]
        config = yaml.safe_load((configs / "config.yaml").read_text(encoding="utf-8"))
        self.storage = config["storage"]
        period = config["collection"]["period"]
        self.start = date.fromisoformat(period["start"])
        self.end = date.fromisoformat(period["end"])
        self.checkpoint_file = self.root / self.storage["checkpoint_file"]

    def schema(self, table: str) -> pl.Schema:
        return pl.Schema({
            column: COLUMN_TYPES[field["type"]][0]
            for column, field in self.tables[table]["fields"].items()
        })

    def _table_dir(self, table: str) -> Path:
        return self.data_root / STAGE_DIRS[self.tables[table]["stage"]] / table

    def _partition_paths(self, table: str) -> list[Path]:
        return sorted(self._table_dir(table).glob("????-??.parquet"))

    def scan(self, table: str, *, month: str | None = None) -> pl.LazyFrame:
        if month is None:
            paths = self._partition_paths(table)
        else:
            month_start = date.fromisoformat(f"{month}-01")
            path = self._table_dir(table) / month_start.strftime(self.storage["partition_filename"])
            paths = [path] if path.is_file() else []
        if paths:
            return pl.scan_parquet(paths, hive_partitioning=False)
        return pl.DataFrame(schema=self.schema(table)).lazy()

    def connect(self) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect()
        for table, definition in self.tables.items():
            paths = self._partition_paths(table)
            if paths:
                relation = connection.from_parquet([str(path) for path in paths], hive_partitioning=False)
            else:
                columns = ", ".join(
                    f'NULL::{COLUMN_TYPES[field["type"]][1]} AS "{column}"'
                    for column, field in definition["fields"].items()
                )
                relation = connection.sql(f"SELECT {columns} WHERE FALSE")
            relation.create_view(table)
        return connection

    def _checkpoints(self) -> dict[str, str]:
        if self.checkpoint_file.is_file():
            return json.loads(self.checkpoint_file.read_text(encoding="utf-8"))
        return {}

    def read_checkpoint(self, stream: str) -> str | None:
        return self._checkpoints().get(stream)

    def write(self, table: str, data: pl.DataFrame, *, checkpoint: Checkpoint | None = None) -> None:
        schema = self.schema(table)
        if data.schema != schema:
            raise ValueError(f"{table} 的字段顺序和类型须匹配 configs/schema.yaml，可用 store.schema(table) 构造数据。")

        state_dir = self.checkpoint_file.parent
        state_dir.mkdir(parents=True, exist_ok=True)
        scratch = state_dir / "write.tmp"
        with FileLock(state_dir / "write.lock"):
            try:
                if checkpoint is not None:
                    cursors = self._checkpoints()
                    if cursors.get(checkpoint.stream) != checkpoint.previous_cursor:
                        raise ValueError(f"{checkpoint.stream} 的游标已变化，请重新读取断点。")
                if not data.is_empty():
                    self._write_partitions(table, data, scratch)
                if checkpoint is not None:
                    cursors[checkpoint.stream] = checkpoint.next_cursor
                    scratch.write_text(json.dumps(cursors, ensure_ascii=False), encoding="utf-8")
                    scratch.replace(self.checkpoint_file)
            finally:
                scratch.unlink(missing_ok=True)

    def _write_partitions(self, table: str, data: pl.DataFrame, scratch: Path) -> None:
        rule = self.storage["tables"][table]
        date_column = rule["partition_date"]
        columns = data.columns
        key = rule["dedup_key"]
        if "." in date_column:
            date_table, date_column = date_column.split(".")
            publish_dates = (
                self.scan(date_table)
                .select("bvid", date_column)
                .join(data.lazy().select("bvid").unique(), on="bvid", how="semi")
                .collect(engine="streaming")
            )
            data = data.join(publish_dates, on="bvid", how="left", validate="m:1", maintain_order="left")

        partition_date = pl.col(date_column)
        required = set(key) | {date_column}
        required.discard("text")
        missing_identity = pl.any_horizontal(pl.col(sorted(required)).is_null())
        outside_period = ~partition_date.is_between(self.start, self.end)
        invalid = missing_identity | outside_period
        if data.select(invalid.any()).item():
            raise ValueError(f"{table} 需要有效的标识与研究区间内的 {rule['partition_date']}。")

        directory = self._table_dir(table)
        directory.mkdir(parents=True, exist_ok=True)
        by_month = data.with_columns(partition_date.dt.strftime(self.storage["partition_filename"]).alias("_file"))
        for (filename,), partition in by_month.partition_by("_file", as_dict=True, include_key=False).items():
            path = directory / filename
            rows = partition.select(columns).lazy()
            if path.is_file():
                rows = pl.concat([pl.scan_parquet(path, hive_partitioning=False), rows])
            if table == "hot_search":
                rows = rows.group_by(key).agg(pl.col("best_rank").min(), pl.col("peak_heat").max()).select(columns)
            else:
                rows = rows.unique(subset=key, keep="last")
            rows.sink_parquet(scratch, compression=self.storage["compression"])
            scratch.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="查询本地 B 站研究数据库")
    parser.add_argument("sql", help="在 DuckDB 中执行的 SQL")
    args = parser.parse_args()
    with ParquetStore().connect() as connection:
        print(connection.sql(args.sql))


if __name__ == "__main__":
    main()
