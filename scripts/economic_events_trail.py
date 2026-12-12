"""Collect aggregate finishers from public mainland trail-race results."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import islice
import re
from threading import Event
from time import sleep
from urllib.parse import urlsplit

import httpx
import polars as pl
from bs4 import BeautifulSoup
from filelock import FileLock
from pypinyin import lazy_pinyin

from scripts.economic_services import CITY_CODES

from scripts.economic_events import CATEGORY, event_row


BASE = "https://deeptrail.run"
SOURCE = "deeptrail_finishers"
CITY_BY_PINYIN = {"".join(lazy_pinyin(city)).lower(): city for city in CITY_CODES}


def directory(client):
    offset = 0
    while offset is not None:
        response = client.get(f"{BASE}/api/v2/races/directory", params={
            "limit": 100, "offset": offset, "order": "records_desc",
        }).raise_for_status().json()
        for race in response["items"]:
            if not race.get("result_count"):
                return
            if race.get("country") == "中国":
                yield race
        offset = response["next_offset"]


def normalize_city(value):
    city = re.split(r"市(?=.)", (value or "").strip(), maxsplit=1)[0]
    return CITY_BY_PINYIN.get(re.sub(r"[^a-z]", "", city.lower()), city)


def race_observations(store, client, race):
    source_page = f"{BASE}/races/{race['slug']}"
    response = client.get(source_page).raise_for_status()
    scripts = BeautifulSoup(response.content, "html.parser").find_all("script")
    prefix = "self.__next_f.push("
    content = "".join(
        json.loads(node.string.removeprefix(prefix).removesuffix(")"))[1]
        for node in scripts
        if node.string and node.string.startswith(prefix + "[1,")
    )
    locator = re.search(r'"archive":(?=\{")', content)
    if not locator:
        raise ValueError("公开赛事页没有赛事档案")
    archive, _ = json.JSONDecoder().raw_decode(content, locator.end())
    city = normalize_city(race.get("city"))
    rows, origins = [], []
    for edition in archive["editions"]:
        for group in edition.get("disciplines", []):
            summary = group.get("resultStatusSummary") or {}
            official = group.get("sourceUrl") or ""
            race_id = group.get("itraRaceId")
            raw_date = group.get("raceDate") or group.get("date")
            if (group.get("format") != "physical" or group.get("status") != "completed"
                    or not (group.get("location") or "").rstrip().endswith(", CHN")
                    or group.get("participation") not in {None, "", "个人"}
                    or summary.get("coverage") != "includes-non-finishers"
                    or not race_id or urlsplit(official).hostname != "itra.run"
                    or not raw_date or not summary.get("starters")
                    or not 0 < group.get("finisherCount", 0) == summary.get("finishers") <= summary["starters"]):
                continue
            observed = date.fromisoformat(raw_date)
            if not store.start <= observed <= store.end or (store.years and observed.year not in store.years):
                continue
            key = f"itra-{race_id}"
            if store.objects and f"events:{key}" not in store.objects:
                continue
            row = event_row(key, f"{archive['displayName']} {group['name']}", "越野跑组别完赛人数",
                            city, observed, observed, attendance=summary["finishers"])
            rows.append(row)
            origins.append({
                "entity_id": row["entity_id"], "date": observed,
                "archive_url": f"{source_page}/{edition['year']}",
                "original_url": official, "archive_version": archive.get("generatedAt"),
            })
    return rows, origins


def write_origins(store, origins):
    if not origins:
        return
    path = store.data_root / CATEGORY / SOURCE / "_sources.parquet"
    pending = path.with_suffix(".tmp")
    with FileLock(store.state_dir / f"{CATEGORY}.{SOURCE}.origins.lock"):
        found = pl.from_dicts(origins).with_columns(pl.col("archive_version").cast(pl.String)).lazy()
        if path.is_file():
            found = pl.concat([pl.scan_parquet(path), found])
        try:
            found.unique(subset=["entity_id", "date"], keep="last").sink_parquet(
                pending, compression=store.storage["compression"],
            )
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def collect_trail_finishers(store, client):
    stopped = Event()

    def fetch(race):
        if stopped.is_set():
            return None
        try:
            rows, origins = race_observations(store, client, race)
            return race["slug"], rows, origins
        except (httpx.HTTPError, KeyError, ValueError) as error:
            if isinstance(error, httpx.HTTPStatusError) and error.response.status_code in {403, 429}:
                stopped.set()
            return error

    candidates = (race for race in directory(client) if not store.is_done(CATEGORY, SOURCE, race["slug"]))
    with ThreadPoolExecutor(max_workers=4) as workers:
        while batch := list(islice(candidates, 100)):
            completed, rows, origins, errors = [], [], [], []
            for result in workers.map(fetch, batch):
                if isinstance(result, Exception):
                    errors.append(str(result))
                elif result is not None:
                    slug, observations, references = result
                    completed.append(slug)
                    rows.extend(observations)
                    origins.extend(references)
            count = store.write(CATEGORY, SOURCE, "daily", rows)
            write_origins(store, origins)
            store.mark_done(CATEGORY, SOURCE, completed)
            print(f"{SOURCE} 目录核对 {len(completed)}/{len(batch)}，写入 {count} 条组别完赛记录", flush=True)
            if errors:
                print(f"{SOURCE} 待续采 {len(errors)} 项，示例：{errors[0]}", flush=True)
                sleep(2)
            if stopped.is_set():
                break
