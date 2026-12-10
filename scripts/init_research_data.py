"""Initialize the economic data folders."""

from pathlib import Path
import yaml

from scripts.database import ROOT


def initialize(root: Path = ROOT) -> None:
    config = yaml.safe_load((root / "configs" / "research.yaml").read_text(encoding="utf-8"))
    economic = config["economic_data"]
    for category in economic["categories"]:
        (root / economic["directory"] / category).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    initialize()
