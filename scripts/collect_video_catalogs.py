"""Import publication metadata from three public Kaggle video catalogs."""

import argparse
import csv
import io
import json
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import openpyxl
import polars as pl
import yaml
from filelock import FileLock

from collect_videos import BVID, read_additional
from database import ParquetStore


CATALOGS = {
    "zhang": ("calefctinpan/bilibili-zhang-xuefeng-video-records", "bilibili_zhangxuefeng_videos.csv"),
    "computer": ("jessysisca/bilibili-computer-operation-video-metadata", "bilibili_computer_video_info.jsonl"),
    "taylor": ("taylorhtl/biliblili-info-with-video-info-and-ai-summary", "AISummary_URL_1_7000_with_video_info_and_emotion_info.xlsx"),
}


def download(name: str, cache: Path) -> Path:
    path = cache / f"{name}.download"
    if path.is_file():
        return path
    repo, filename = CATALOGS[name]
    url = f"https://www.kaggle.com/api/v1/datasets/download/{repo}/{quote(filename)}"
    request = Request(url, headers={"User-Agent": "BiliEcoML research data collection"})
    temporary = path.with_suffix(".tmp")
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=2**20)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def records(name: str, source: Path, timezone: ZoneInfo):
    if name == "zhang":
        with source.open(encoding="utf-8-sig", newline="") as file:
            for entry in csv.DictReader(file):
                published = datetime.fromisoformat(entry["pub_time"]).date() if entry["pub_time"] else None
                yield entry["bvid"], entry["title"], entry["desc"], entry["tname"], published
    elif name == "computer":
        with source.open(encoding="utf-8-sig") as file:
            for line in file:
                entry = json.loads(line)
                details = entry.get("parsed_info") or {}
                timestamp = details.get("pubdate_timestamp")
                if timestamp:
                    published = datetime.fromtimestamp(int(timestamp), timezone).date()
                    yield entry.get("vid"), details.get("title") or entry.get("title"), details.get("description"), None, published
    else:
        filename = CATALOGS[name][1]
        with ZipFile(source) as archive:
            if filename in archive.namelist():
                workbook_data = io.BytesIO(archive.read(filename))
            else:
                workbook_data = io.BytesIO(source.read_bytes())
        with workbook_data:
            workbook = openpyxl.load_workbook(workbook_data, read_only=True, data_only=True)
            try:
                values = workbook.active.values
                headers = next(values)
                for row in values:
                    entry = dict(zip(headers, row))
                    timestamp = entry.get("pudDate")
                    if timestamp:
                        published = datetime.fromtimestamp(int(timestamp), timezone).date()
                        yield entry["bvid"], entry["title"], entry["desc"], entry["category"], published
            finally:
                workbook.close()


def clean(value):
    return str(value).strip() or None if value is not None else None


def collect(store: ParquetStore, cache: Path, output: Path) -> None:
    config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
    timezone = ZoneInfo(config["collection"]["timezone"])
    rows = []
    for name in CATALOGS:
        initial_rows = len(rows)
        for bvid, title, description, category, published in records(name, download(name, cache), timezone):
            if isinstance(bvid, str) and BVID.fullmatch(bvid) and published and store.start <= published <= store.end:
                rows.append((bvid, clean(title), clean(description), None, clean(category), None, published))
        print(f"{CATALOGS[name][0]} {len(rows) - initial_rows:,}", flush=True)
    pl.DataFrame(rows, schema=store.schema("videos"), orient="row").write_parquet(
        output, compression=store.storage["compression"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, help="复用已下载的单文件目录")
    parser.add_argument("--output", type=Path, help="先写暂存 Parquet，由视频采集进程合并")
    args = parser.parse_args()
    store = ParquetStore()
    with TemporaryDirectory(prefix=".video-catalogs-", dir=store.data_root) as temporary:
        scratch = Path(temporary)
        output = args.output or scratch / "videos.parquet"
        collect(store, args.downloads or scratch, output)
        if not args.output:
            state = store.data_root / ".state"
            state.mkdir(parents=True, exist_ok=True)
            with FileLock(state / "videos.lock"):
                read_additional(store, output)


if __name__ == "__main__":
    main()
