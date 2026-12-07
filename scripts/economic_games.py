"""Collect dated Steam observations and release metadata from free sources."""

import csv
import json
import os
import re
import tarfile
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone
from html import unescape
from io import StringIO
from itertools import zip_longest
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import httpx
import polars as pl
from filelock import FileLock


CATEGORY = "games"
GAMALYTIC = "https://api.gamalytic.com"
CENSUS = "https://thegamecensus.com/data"
RAGEQUIT = "https://ragequit.gg/steam-charts/data/"
STEAMCHARTS = "https://steamcharts.com"
STEAM_REVIEW_API = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
STEAM_STORE_ITEMS = "https://api.steampowered.com/IStoreBrowseService/GetItems/v1/"
OPEN_STEAMDB_REVISION = "1ee14621abc0b9f54ada6db952fc98f1567a98c7"
SHANGHAI = ZoneInfo("Asia/Shanghai")


class RequestLimit(Exception):
    pass


def request(client, url, params=None):
    response = client.get(url, params=params)
    if response.status_code == 429:
        retry = response.headers.get("Retry-After")
        message = f"{response.request.url.host}{response.request.url.path} HTTP 429"
        raise RequestLimit(f"{message}（Retry-After {retry}）" if retry else message)
    response.raise_for_status()
    return response


def date_utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).date()


def object_row(app_id, meta, observed, **observation):
    name, genre, released = meta
    return {
        "entity_id": f"games:steam-{app_id}", "name": name, "category": genre,
        "release_date": released, "date": observed, **observation,
    }


def flush(store, source, frequency, rows, keys=()):
    count = store.write(CATEGORY, source, frequency, rows) if rows else 0
    if keys:
        store.mark_done(CATEGORY, source, keys)
    rows.clear()
    return count


def gamalytic_catalog(store, client):
    source = "gamalytic_catalog"
    url = f"{GAMALYTIC}/steam-games/list"
    first_page = request(client, url, {"limit": 1000, "page": 0}).json()
    pending, pages = [], []
    rows_written = 0
    try:
        for page in range(first_page["pages"]):
            key = str(page)
            if store.is_done(CATEGORY, source, key):
                continue
            payload = first_page if page == 0 else request(client, url, {"limit": 1000, "page": page}).json()
            for game in payload["result"]:
                if game.get("unreleased") or not game.get("releaseDate"):
                    continue
                released = date_utc(game["releaseDate"] / 1000)
                if store.start <= released <= store.end:
                    genre = " / ".join(game.get("genres") or []) or None
                    pending.append(object_row(game["steamId"], (game["name"], genre, released), released))
            pages.append(key)
            if len(pages) >= 12:
                rows_written += flush(store, source, "irregular", pending, pages)
                print(f"{source} 页 {page + 1}/{first_page['pages']}，本次 {rows_written} 条", flush=True)
                pages.clear()
            sleep(0.2)
    finally:
        rows_written += flush(store, source, "irregular", pending, pages)
    print(f"{source} 写入 {rows_written} 条", flush=True)


def read_census_index(client):
    rows = {}
    with client.stream("GET", f"{CENSUS}/games-index.csv") as response:
        response.raise_for_status()
        for row in csv.DictReader(response.iter_lines()):
            app_id = int(row["app_id"])
            released = date.fromisoformat(row["release_date"]) if row["release_date"] else None
            rows[app_id] = (row["name"] or None, None, released)
    return rows


def read_catalog(store):
    files = list((store.data_root / CATEGORY / "gamalytic_catalog" / "irregular").glob("*/*.parquet"))
    if not files:
        return {}
    table = pl.read_parquet(files, columns=["entity_id", "name", "category", "release_date"])
    return {int(entity_id[12:]): (name, genre, released) for entity_id, name, genre, released in table.iter_rows()}


def census_peak(store, client, metadata):
    source = "game_census_peak"
    key = f"{store.start}/{store.end}"
    if store.is_done(CATEGORY, source, key):
        return
    rows = []
    count = 0
    with client.stream("GET", f"{CENSUS}/ccu-daily-top2000.csv") as response:
        response.raise_for_status()
        for row in csv.DictReader(response.iter_lines()):
            observed = date.fromisoformat(row["date"])
            if store.start <= observed <= store.end and row["max_players"] != "":
                app_id = int(row["app_id"])
                rows.append(object_row(app_id, metadata.get(app_id, (None, None, None)), observed,
                                       active_players=float(row["max_players"])))
                if len(rows) == 15000:
                    count += flush(store, source, "daily", rows)
    count += flush(store, source, "daily", rows, [key])
    print(f"{source} 写入 {count} 条", flush=True)


def ragequit_valve(store, client, metadata):
    source = "ragequit_valve_peak"
    index = request(client, RAGEQUIT).text
    months = sorted(set(re.findall(r"steam-(\d{4}-\d{2})\.csv", index)))
    count = 0
    for month in months:
        observed = date.fromisoformat(f"{month}-01")
        if not store.start <= observed <= store.end or store.is_done(CATEGORY, source, month):
            continue
        url = f"{RAGEQUIT}steam-{month}.csv"
        try:
            response = request(client, url)
        except httpx.HTTPError as error:
            print(f"{source} {month}：{error}", flush=True)
            continue
        rows = []
        for row in csv.DictReader(response.iter_lines()):
            if row["source"] == "valve" and row["peak_players"] != "" and row["appid"].isdigit():
                app_id = int(row["appid"])
                if row["month"] == month:
                    rows.append(object_row(app_id, metadata.get(app_id, (row["name"] or None, None, None)),
                                           observed, active_players=float(row["peak_players"])))
        count += flush(store, source, "monthly", rows, [month])
        sleep(0.25)
    print(f"{source} 写入 {count} 条", flush=True)


def historical_steam_prices(store, client, metadata):
    import brotli

    project = "LOVAHE/Open-SteamDB"
    revision = OPEN_STEAMDB_REVISION
    sources = {"CNY": "open_steamdb_itad_cn_cny"}
    if all(store.is_done(CATEGORY, source, revision) for source in sources.values()):
        return
    index_url = f"https://raw.githubusercontent.com/{project}/{revision}/apps.csv"
    index = csv.DictReader(StringIO(request(client, index_url).text))
    games = {int(row["appid"]): row["name"] for row in index if row["stage"] in {"released", "early_access"}}

    archive_url = f"https://codeload.github.com/{project}/tar.gz/{revision}"
    price_path = re.compile(r"[^/]+/data/[a-f0-9]{2}/(\d+)/prices/(CNY)\.json\.br")
    pending, completed, counts = defaultdict(list), defaultdict(list), Counter()
    checked = 0

    def publish_prices():
        for source in sources.values():
            counts[source] += flush(store, source, "irregular", pending[source], completed[source])
            completed[source].clear()

    try:
        archive_request = Request(archive_url, headers={"User-Agent": "BiliEcoML/1.0 (academic research)"})
        with urlopen(archive_request, timeout=40) as response, tarfile.open(
            fileobj=response, mode="r|gz", bufsize=1024 * 1024,
        ) as archive:
            while member := archive.next():
                archive.members.clear()
                match = price_path.fullmatch(member.name)
                if not match or not member.isfile():
                    continue
                app_id, currency = int(match[1]), match[2]
                key, source = f"{revision}/{app_id}", sources[currency]
                if app_id not in games or store.is_done(CATEGORY, source, key):
                    continue
                with archive.extractfile(member) as body:
                    data = json.loads(brotli.decompress(body.read()))
                if data["currency"] != currency or data["unit"] != "scale100":
                    raise ValueError(f"{source} {app_id} 的货币或金额单位与档案标注不一致")
                quote = data.get("quote") or {}
                genre = " / ".join(item["name_en"] for item in quote.get("steam_genres") or []
                                    if item.get("name_en")) or None
                name, category, released = metadata.get(app_id, (games[app_id], None, None))
                object_metadata = (name or games[app_id], category or genre, released)
                dates = {}
                for record in (data.get("itad") or {}).get("records") or []:
                    if record.get("shop") != 61 or record.get("currency") != currency or record.get("price") is None:
                        continue
                    timestamp = datetime.fromisoformat(record["at"]).astimezone(SHANGHAI)
                    observed = timestamp.date()
                    if store.start <= observed <= store.end and (observed not in dates or timestamp > dates[observed][0]):
                        dates[observed] = (timestamp, record["price"] / 100)
                pending[source].extend(object_row(app_id, object_metadata, day, price=point[1])
                                       for day, point in dates.items())
                completed[source].append(key)
                checked += 1
                if checked % 512 == 0:
                    publish_prices()
                    print(f"Open-SteamDB 已处理 {checked} 个币种价格文件，写入 {sum(counts.values())} 条", flush=True)
    finally:
        publish_prices()
    for source in sources.values():
        store.mark_done(CATEGORY, source, [revision])
        print(f"{source} 写入 {counts[source]} 条", flush=True)


def observed_apps(store, source):
    files = list((store.data_root / CATEGORY / source).glob("*/*/*.parquet"))
    if not files:
        return []
    ids = pl.scan_parquet(files).select(pl.col("entity_id").str.slice(12).cast(pl.Int64).unique()).collect()
    return sorted(ids["entity_id"].to_list())


def app_ids_by_release_cohort(store, metadata, app_ids):
    cohorts = defaultdict(list)
    for app_id in sorted(app_ids):
        release = metadata.get(app_id, (None, None, None))[2]
        cohort = max(store.start.year - 1, release.year) if release else 0
        cohorts[cohort].append(app_id)
    for batch in zip_longest(*(cohorts[year] for year in sorted(cohorts))):
        yield from (app_id for app_id in batch if app_id is not None)


def reconcile_steam_app_types(store, client):
    sources = sorted(path.name for path in (store.data_root / CATEGORY).glob("*")
                     if path.is_dir() and path.name != "gamalytic_catalog")
    app_ids = sorted({app_id for source in sources for app_id in observed_apps(store, source)})
    if not app_ids:
        return
    todo = [app_id for app_id in app_ids if not store.is_done(CATEGORY, "steam_item_checked", str(app_id))]
    queried = len(app_ids) - len(todo)
    # Valve reserves AppID 480 for the Steamworks SDK sample Spacewar.
    store.mark_done(CATEGORY, "steam_non_game", ["480"])
    for offset in range(0, len(todo), 75):
        batch = todo[offset:offset + 75]
        params = {
            "ids": [{"appid": app_id} for app_id in batch],
            "context": {"language": "english", "country_code": "US"},
            "data_request": {"include_best_purchase_option": False},
        }
        try:
            payload = request(client, STEAM_STORE_ITEMS, {"input_json": json.dumps(params, separators=(",", ":"))}).json()
        except (httpx.HTTPError, RequestLimit) as error:
            print(f"Steam 应用类型校验在 {offset}/{len(todo)} 处暂停：{error}", flush=True)
            break
        items = payload["response"]["store_items"]
        non_games = [str(item["appid"]) for item in items
                     if item.get("success") == 1 and item.get("type", 0) != 0 and item.get("appid")]
        store.mark_done(CATEGORY, "steam_non_game", non_games)
        store.mark_done(CATEGORY, "steam_item_checked", (str(app_id) for app_id in batch))
        queried += len(batch)
        sleep(0.35)

    excluded = [f"games:steam-{row[0]}" for row in store.checkpoints.execute(
        "SELECT item FROM completed WHERE category = ? AND source = ?", (CATEGORY, "steam_non_game"),
    )]
    removed = 0
    for source in sources:
        for folder in (store.data_root / CATEGORY / source).iterdir():
            if not folder.is_dir():
                continue
            lock = store.state_dir / f"{CATEGORY}.{source}.{folder.name}.lock"
            with FileLock(lock):
                for path in folder.glob("*/*.parquet"):
                    data = pl.read_parquet(path)
                    filtered = data.filter(~pl.col("entity_id").is_in(excluded))
                    if data.height == filtered.height:
                        continue
                    removed += data.height - filtered.height
                    if filtered.is_empty():
                        path.unlink()
                        continue
                    pending = path.with_suffix(".tmp")
                    try:
                        filtered.write_parquet(pending, compression=store.storage["compression"])
                        pending.replace(path)
                    finally:
                        pending.unlink(missing_ok=True)
    print(f"Steam 应用类型已查询 {queried}/{len(app_ids)} 个已观测 AppID，移除 {removed} 条已确认非游戏记录", flush=True)


def text_cells(html):
    return [unescape(re.sub(r"<[^>]+>", "", value)).strip()
            for value in re.findall(r"<td\b[^>]*>(.*?)</td>", html, re.S)]


def steamcharts_months(store, client, metadata, app_ids):
    limit = int(os.environ.get("BILIECOML_STEAMCHARTS_BATCH", "1000"))
    avg_source, peak_source = "steamcharts_avg", "steamcharts_peak"
    average, peak, done = [], [], []
    attempted = 0
    consecutive_errors = 0
    for app_id in app_ids:
        key = str(app_id)
        if store.is_done(CATEGORY, "steamcharts", key):
            continue
        if attempted >= limit:
            print(f"SteamCharts 本批请求达到 {limit}，可执行同一命令续采", flush=True)
            break
        attempted += 1
        try:
            response = client.get(f"{STEAMCHARTS}/app/{app_id}")
        except httpx.TransportError as error:
            consecutive_errors += 1
            print(f"SteamCharts {app_id}：{error}", flush=True)
            if consecutive_errors >= 3:
                break
            continue
        consecutive_errors = 0
        if response.status_code == 429:
            print("SteamCharts HTTP 429，保留可续采位置", flush=True)
            break
        if response.status_code == 404:
            done.append(key)
        elif response.is_success:
            match = re.search(r'<h1 id="app-title">(.*?)</h1>', response.text, re.S)
            name = unescape(re.sub(r"<[^>]+>", "", match.group(1))).strip() if match else None
            meta = metadata.get(app_id, (name, None, None))
            for fragment in re.findall(r"<tr\b[^>]*>(.*?)</tr>", response.text, re.S):
                cells = text_cells(fragment)
                if len(cells) != 5 or not re.fullmatch(r"[A-Za-z]+ \d{4}", cells[0]):
                    continue
                observed = datetime.strptime(cells[0], "%B %Y").date()
                if not store.start <= observed <= store.end:
                    continue
                for field, rows in ((cells[1], average), (cells[4], peak)):
                    if field not in ("", "-", "—"):
                        rows.append(object_row(app_id, meta, observed, active_players=float(field.replace(",", ""))))
            if match:
                done.append(key)
        else:
            print(f"SteamCharts {app_id} HTTP {response.status_code}，保留待重试", flush=True)
        if attempted % 32 == 0:
            flush(store, avg_source, "monthly", average)
            flush(store, peak_source, "monthly", peak)
            store.mark_done(CATEGORY, "steamcharts", done)
            done.clear()
            print(f"SteamCharts 已请求 {attempted} 个 AppID", flush=True)
        sleep(0.5)
    flush(store, avg_source, "monthly", average)
    flush(store, peak_source, "monthly", peak)
    store.mark_done(CATEGORY, "steamcharts", done)


def steam_reviews(store, client, metadata, app_ids):
    source = "steam_schinese_buyers"
    remaining = int(os.environ.get("BILIECOML_STEAM_REVIEW_REQUESTS", "1200"))
    pending, done = [], []
    requested = 0
    last_request = 0.0

    def page(app_id, first, last, cursor=None):
        nonlocal remaining, requested, last_request
        if remaining <= 0:
            raise RequestLimit("Steam 评价已达到本批请求预算")
        sleep(max(0, 0.4 - (monotonic() - last_request)))
        remaining -= 1
        requested += 1
        last_request = monotonic()
        params = {
            "appid": app_id, "filter": 1, "languages": ["schinese"], "purchase_type": 0,
            "num_per_page": 100, "filter_offtopic_activity": False,
            "date_range_start": int(datetime.combine(first, time.min, SHANGHAI).timestamp()),
            "date_range_end": int(datetime.combine(last + timedelta(days=1), time.min, SHANGHAI).timestamp()) - 1,
        }
        if cursor:
            params["cursor"] = cursor
        return request(client, STEAM_REVIEW_API, {"input_json": json.dumps(params, separators=(",", ":"))}).json()["response"]

    def window(app_id, first, last):
        key = f"complete-v2/{app_id}/{first}/{last}"
        if store.is_done(CATEGORY, source, key):
            return
        result = page(app_id, first, last)
        total = result.get("total_matching")
        if not isinstance(total, int) or total < 0:
            raise ValueError(f"Steam {app_id} 缺少可核对的窗口匹配总数")
        if (total or 0) > 2500 and (last - first).days >= 28:
            midpoint = first + (last - first) // 2
            window(app_id, midpoint + timedelta(days=1), last)
            window(app_id, first, midpoint)
        else:
            counts, ids = Counter(), set()
            cursors = set()
            while result.get("reviews"):
                for review in result["reviews"]:
                    review_id = review["recommendationid"]
                    if review_id not in ids:
                        ids.add(review_id)
                        observed = datetime.fromtimestamp(review["timestamp_created"], SHANGHAI).date()
                        if first <= observed <= last and review.get("language") == "schinese" and review.get("steam_purchase"):
                            counts[observed] += 1
                if total == len(ids):
                    break
                cursor = result.get("cursor")
                if not cursor or cursor in cursors:
                    raise ValueError(f"Steam {app_id} 分页游标未推进")
                cursors.add(cursor)
                result = page(app_id, first, last, cursor)
            meta = metadata.get(app_id, (None, None, None))
            if total != len(ids):
                raise ValueError(f"Steam {app_id} 只读到 {len(ids)} / {total} 条匹配评价")
            opening = min([day for day in (meta[2], min(counts, default=None)) if day is not None], default=None)
            if opening is None:
                return
            observed = max(first, opening)
            while observed <= last:
                pending.append(object_row(app_id, meta, observed, new_reviews=counts[observed]))
                observed += timedelta(days=1)
        done.append(key)
        if len(done) >= 24:
            flush(store, source, "daily", pending, done)
            done.clear()

    try:
        next_progress = 100
        consecutive_errors = 0
        for app_id in app_ids:
            try:
                window(app_id, store.start, store.end)
            except (httpx.TransportError, httpx.HTTPStatusError, ValueError) as error:
                print(f"Steam 评价 {app_id}：{error}", flush=True)
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    break
            else:
                consecutive_errors = 0
            if requested >= next_progress:
                print(f"Steam 评价请求数 {requested}", flush=True)
                next_progress = requested + 100
    except RequestLimit as error:
        print(error, flush=True)
    finally:
        flush(store, source, "daily", pending, done)
    print(f"Steam 简体中文 Steam 内购用户评价调用 {requested} 次", flush=True)


def collect(store, sources):
    from scripts.economic_games_cn import collect as collect_mainland

    def selected(*names):
        return sources is None or bool(sources.intersection(names))

    with httpx.Client(timeout=20, follow_redirects=True, headers={"User-Agent": "BiliEcoML/1.0 (academic research)"}) as client:
        collect_mainland(store, client, sources)
        if sources == {"steam_app_types"}:
            reconcile_steam_app_types(store, client)
            return
        if sources and selected("gamalytic", "gamalytic_catalog"):
            try:
                gamalytic_catalog(store, client)
            except (httpx.HTTPError, RequestLimit) as error:
                print(f"Gamalytic 目录续采保留：{error}", flush=True)
        price_sources = ("open_steamdb", "open_steamdb_itad_cn_cny")
        if not selected("game_census_peak", "ragequit_valve_peak", "steamcharts", "steamcharts_avg", "steamcharts_peak",
                        "steam", "steam_schinese_buyers", "steam_app_types", *price_sources):
            return
        try:
            metadata = read_census_index(client)
        except httpx.HTTPError as error:
            print(f"The Game Census 游戏索引：{error}", flush=True)
            metadata = {}
        metadata.update(read_catalog(store))
        for source, collect_data in (("game_census_peak", census_peak), ("ragequit_valve_peak", ragequit_valve)):
            if sources and selected(source):
                try:
                    collect_data(store, client, metadata)
                except (httpx.HTTPError, RequestLimit) as error:
                    print(f"{source}：{error}", flush=True)
        if selected(*price_sources):
            try:
                historical_steam_prices(store, client, metadata)
            except (httpx.HTTPError, URLError, OSError, tarfile.TarError) as error:
                print(f"Open-SteamDB 价格续采保留：{error}", flush=True)
        candidates = set(metadata).union(observed_apps(store, "ragequit_valve_peak"),
                                         observed_apps(store, "game_census_peak"))
        if store.objects:
            candidates.intersection_update(int(key.removeprefix("games:steam-")) for key in store.objects
                                           if key.startswith("games:steam-") and key[12:].isdecimal())
        if sources and selected("steamcharts", "steamcharts_avg", "steamcharts_peak"):
            try:
                steamcharts_months(store, client, metadata, app_ids_by_release_cohort(store, metadata, candidates))
            except httpx.HTTPError as error:
                print(f"SteamCharts：{error}", flush=True)
        if sources and selected("steam", "steam_schinese_buyers"):
            steam_reviews(store, client, metadata, app_ids_by_release_cohort(store, metadata, candidates))
        if sources and selected("steam_app_types"):
            reconcile_steam_app_types(store, client)
