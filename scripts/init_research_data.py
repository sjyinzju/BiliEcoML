"""Initialize the economic data folders and public trend tables."""

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import yaml

from scripts.database import COLUMN_TYPES, ROOT


def initialize(root: Path = ROOT) -> None:
    config = yaml.safe_load((root / "configs" / "research.yaml").read_text(encoding="utf-8"))
    economic = config["economic_data"]
    for category in economic["categories"]:
        (root / economic["directory"] / category).mkdir(parents=True, exist_ok=True)

    trends = config["trend_data"]
    directory = root / trends["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    for table, fields in trends["tables"].items():
        destination = directory / f"{table}.parquet"
        if destination.exists():
            continue
        schema = {column: COLUMN_TYPES[dtype][0] for column, dtype in fields.items()}
        with TemporaryDirectory(dir=directory) as temporary:
            candidate = Path(temporary) / destination.name
            pl.DataFrame(schema=schema).write_parquet(candidate, compression=config["storage"]["compression"])
            try:
                destination.hardlink_to(candidate)
            except FileExistsError:
                # Another initializer already published the table.
                pass


if __name__ == "__main__":
    initialize()
