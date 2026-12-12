"""Import vetted cultural outcomes and collect the public, dated ACG event calendar."""

import csv
import json
import re
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import blake2s
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
import polars as pl
from bs4 import BeautifulSoup

from scripts.economic_events import CATEGORY, event_row, get
from scripts.economic_events_permits import SOURCE as PERMITS_SOURCE, listings as permit_listings


CONFIG = Path(__file__).resolve().parents[1] / "configs/economic_events_culture.csv"
CALENDAR = "https://yunmanzhan.com/date.php"
CALENDAR_SOURCE = "culture_acgn_calendar"
EARLY_CALENDAR = "https://koyomi.today/events.htm"
EARLY_SOURCE = "culture_koyomi_archive"
EARLY_CUTOFF = date(2025, 10, 16)
EARLY_TYPES = {
    "general": "动漫展", "doujin": "同人展", "only": "同人展",
    "game": "游戏嘉年华", "anime": "动漫展", "toys": "潮玩展", "official": "ACG线下活动",
}
DIVISIONS = "https://raw.githubusercontent.com/modood/Administrative-divisions-of-China/6fb5380/dist/pca-code.json"
MUNICIPALITIES = {"北京", "天津", "上海", "重庆"}
OUTCOME_SOURCES = {"culture_awards", "culture_postshows", "culture_market_reports"}
CATALOG_SOURCES = {CALENDAR_SOURCE, PERMITS_SOURCE, EARLY_SOURCE}
OUTCOMES = ("tickets_sold", "attendance", "revenue")
METADATA = (
    "url", "reference_url", "provider", "source_item", "series", "edition", "venue",
    "ip", "artists", "ticket_url", "status", "metric_scope", "precision", "province", "locality",
)
METADATA_DATES = ("ticket_open", "catalogued_date", "event_start", "event_end")
METADATA_SCHEMA = {
    "entity_id": pl.String, "date": pl.Date,
    **dict.fromkeys(METADATA, pl.String),
    **dict.fromkeys(METADATA_DATES, pl.Date), "cross_city_share": pl.Float64,
}
BILI_TICKET = re.compile(
    r"https://(?:show[.]bilibili[.]com/[^?#]*|mall[.]bilibili[.]com/neul-next/ticket-renovation/detail[.]html)"
    r"[?](?:[^#]*&)?id=(\d+)(?:[&#]|$)"
)
EDITION = re.compile(r"第([零一二三四五六七八九十百\d]+)届|(?<!\d)(\d{1,2})(?:st|nd|rd|th)\b", re.I)
SERIES = {
    "萤火虫动漫游戏嘉年华": r"萤火虫|firefly",
    "中国国际漫画节动漫游戏展": r"cicf|中国国际漫画节",
    "中国国际动漫节": r"cicaf|中国国际动漫节",
    "BilibiliWorld": r"bilibili\s*world|(?<![a-z])bw(?![a-z])",
    "COMICUP": r"comic\s*up|创作交流展|(?<![a-z])cp(?:20)?\d",
    "CCG EXPO": r"ccg\s*expo|中国国际动漫游戏博览会",
    "ChinaJoy": r"china\s*joy|中国国际数码互动娱乐展览会",
    "KKWORLD": r"kk\s*world",
}


def text_key(name, city):
    name = unicodedata.normalize("NFKC", name).casefold().strip()
    name = re.sub(rf"^{re.escape(city)}(?:站|市)?[\s·|\-:：•丨]+", "", name)
    name = re.sub(rf"[\s·|\-:：•丨]*{re.escape(city)}站$", "", name)
    return re.sub(r"[\W_]+", "", name)


def show_title(name, city):
    return re.sub(rf"^{re.escape(city)}(?:站|市)?[\s·|\-:：•丨]+", "", name).strip()


def entity_key(item, start):
    identity = "|".join((item.get("city") or "", text_key(item["name"], item.get("city") or ""), str(start)))
    return item.get("key") or "culture-" + blake2s(identity.encode(), digest_size=9).hexdigest()


def index_events(store):
    by_title, by_series, by_id = {}, {}, {}
    paths = store.paths(CATEGORY)
    if not paths:
        return by_title, by_series, by_id
    known = pl.scan_parquet(paths, hive_partitioning=False).select(
        "entity_id", "name", "city", "start_date", "tickets_sold", "attendance", "revenue"
    ).unique().collect()
    known = known.with_columns(pl.any_horizontal(pl.col(*OUTCOMES).is_not_null()).alias("actual")).sort(["actual", "entity_id", "start_date"])
    for row in known.iter_rows(named=True):
        city, start = row["city"], row["start_date"]
        if not (city and start):
            continue
        key = row["entity_id"].removeprefix("events:")
        series, _ = series_metadata(row["name"])
        by_id[key] = (city, start)
        by_title[(city, start, text_key(row["name"], city))] = key
        if series:
            by_series[(city, start, series)] = key
    return by_title, by_series, by_id


def series_metadata(name):
    series = next((label for label, pattern in SERIES.items() if re.search(pattern, name, re.I)), None)
    edition = EDITION.search(name)
    return series, (edition[1] or edition[2]) if edition else None


def locality_key(name):
    return re.sub(r"(?:特别行政区|维吾尔自治区|壮族自治区|回族自治区|自治区|新区|自治县|林区|省|市|区|县)$", "", name)


def city_index(divisions):
    result, regions = {}, set()
    for province in divisions:
        region = locality_key(province["name"])
        regions.add(region)
        for city in province["children"]:
            name = city["name"]
            administrative_city = region if region in MUNICIPALITIES else name.removesuffix("市")
            if "直辖县级" not in name:
                result[(region, locality_key(name))] = administrative_city
            for county in city.get("children", []):
                locality = locality_key(county["name"])
                if locality and county["name"] != "市辖区":
                    result[(region, locality)] = (
                        county["name"].removesuffix("市") if "直辖县级" in name else administrative_city
                    )
    by_locality = defaultdict(set)
    for (region, locality), city in result.items():
        by_locality[locality].add((region, city))
    unique = {locality: choices.pop() for locality, choices in by_locality.items() if len(choices) == 1}
    return result, regions, unique


def early_calendar_entries(client, end, places, index):
    _, _, unique = places
    cities = sorted({city for _, city in unique.values()} | MUNICIPALITIES, key=lambda name: (-len(name), name))
    city_pattern = re.compile("|".join(re.escape(city) for city in cities))
    dates_pattern = re.compile(r"20\d{2}-\d\d-\d\d")
    titles, series_ids, _ = index

    def read_page(kind, page):
        reply = get(client, EARLY_CALENDAR, params={"type": kind, "sort": "earliest", "status": "ended", "page": page})
        soup = BeautifulSoup(reply.text, "html.parser")
        links = soup.select('a[href^="/event-"]')
        pages = [
            int(value) for a in soup.select("a.page-link[href]")
            for value in parse_qs(urlsplit(a["href"]).query).get("page", ["1"])
        ]
        return links, max(pages, default=1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for kind, category in EARLY_TYPES.items():
            first_page, last = read_page(kind, 1)
            pages = {1: first_page}
            # Pages are sorted by start date. Locate the last page in the earlier archive window.
            low, high = 1, last
            while low < high:
                mid = (low + high + 1) // 2
                cards, _ = read_page(kind, mid)
                pages[mid] = cards
                days = dates_pattern.findall(cards[0].get_text(" ", strip=True)) if cards else []
                if days and days[0] <= end.isoformat():
                    low = mid
                else:
                    high = mid - 1

            missing = [page for page in range(1, low + 1) if page not in pages]
            for page, (cards, _) in zip(missing, pool.map(lambda page: read_page(kind, page), missing)):
                pages[page] = cards
            for page in range(1, low + 1):
                for card in pages[page]:
                    day_label = card.select_one(".card-text span.text-muted")
                    status = card.select_one(".event-list-status")
                    heading = card.select_one("h5")
                    place = card.select_one(".card-text .text-truncate")
                    if not (day_label and status and heading and place):
                        continue
                    days = dates_pattern.findall(day_label.get_text(" ", strip=True))
                    if not days or days[-1] > end.isoformat() or status.get_text(strip=True) != "已结束":
                        continue
                    name, venue = heading.get_text(" ", strip=True), place.get_text(" ", strip=True)
                    if re.search(r"香港|澳[门門]|台[湾灣北中南]|新加坡|东京|大阪|首尔", name + venue):
                        continue
                    match = city_pattern.search(venue) or city_pattern.match(name)
                    if not match:
                        continue
                    city = match[0].removesuffix("市")
                    start, stop = date.fromisoformat(days[0]), date.fromisoformat(days[-1])
                    series, edition = series_metadata(name)
                    item_id = card["href"].removeprefix("/event-").removesuffix(".htm")
                    identity = (city, start, text_key(name, city))
                    key = titles.get(identity) or (series_ids.get((city, start, series)) if series else None)
                    yield {
                        "key": key or f"koyomi-{item_id}", "source_item": item_id, "name": name, "category": category,
                        "city": city, "venue": venue, "start": start, "end": stop,
                        "url": urljoin(EARLY_CALENDAR, card["href"]), "provider": "Koyomi漫展日历",
                        "series": series, "edition": edition, "status": "已结束", "metric_scope": "历史排期",
                    }


def calendar_entries(document, index, places):
    # The calendar embeds one complete historical data object; each entry also appears on every day it spans.
    marker = "const eventsByDate = "
    offset = document.index(marker) + len(marker)
    days, _ = json.JSONDecoder().raw_decode(document, offset)
    by_title, by_series, by_id = index
    qualified, regions, unique = places
    listings = {}
    seen = set()
    for day in days.values():
        for entry in day:
            item_id = str(entry["id"])
            if item_id in seen or entry.get("status") != "已结束":
                continue
            seen.add(item_id)
            locality = entry["city"].strip()
            province = locality_key((entry.get("province") or "").strip())
            locality_name = locality_key(locality)
            city = province if province in MUNICIPALITIES else qualified.get((province, locality_name))
            if not city and locality_name in unique and province not in regions:
                province, city = unique[locality_name]
            if not city and locality_name not in regions:
                city = locality.removesuffix("市")
            city = city or ""
            name = show_title(entry["title"], locality.removesuffix("市"))
            start, end = date.fromisoformat(entry["start_date"]), date.fromisoformat(entry["end_date"])
            category, ip = "动漫展", None
            if only := re.search(r"(?:同人|主题)?\s*only", name, re.I):
                category = "同人展"
                ip_title = re.sub(r"[\s：:·丨\-]*(?:同人|主题|展|嘉年华)$", "", name[:only.start()].strip())
                if len(ip_title) in range(2, 25):
                    ip = ip_title.strip("《》【】 ") or None
            elif re.search(r"演唱会|音乐会|DJ\s*Party|Livehouse|LIVE\s*专场", name, re.I):
                category = "ACG音乐演出"
            elif re.search(r"潮玩|手办展|模型展", name):
                category = "潮玩展"
            elif re.search(r"电竞|电竞赛事", name):
                category = "电竞赛事"
            elif re.search(r"游戏嘉年华", name) and not re.search(r"动漫|漫展", name):
                category = "游戏嘉年华"
            if not name or not locality or province in {"香港", "澳门", "台湾", "台灣"} or re.search(r"取消[）)]?$", name):
                continue
            series, edition = series_metadata(name)
            ticket_url = entry.get("url") or ""
            ticket = BILI_TICKET.match(ticket_url)
            ticket_key = f"bilibili-{ticket[1]}" if ticket else None
            title_id = (city, start, text_key(name, city))
            key = by_title.get(title_id) or (by_series.get((city, start, series)) if series else None)
            if not key and ticket_key and by_id.get(ticket_key, (city, start)) == (city, start):
                key = ticket_key
            listing = (*title_id, (entry.get("venue") or "").strip())
            key = key or listings.setdefault(listing, f"acgn-{item_id}")
            price = re.fullmatch(r"(?:￥|¥)?\s*(\d+(?:\.\d+)?)\s*元?\s*(?:起)?", entry.get("price") or "")
            yield {
                "key": key, "source_item": item_id, "name": name, "category": category,
                "city": city, "venue": entry.get("venue"), "start": start, "end": end,
                "province": province, "locality": locality,
                "price": float(price[1]) if price else None, "url": CALENDAR,
                "provider": "次元黄页", "status": entry["status"], "ticket_url": ticket_url or None,
                "series": series, "edition": edition, "ip": ip,
                "catalogued_date": (entry.get("created_at") or "")[:10], "metric_scope": "历史排期",
            }


def in_scope(store, row, start, end):
    return (
        store.start <= start <= end <= store.end
        and (not store.years or start.year in store.years)
        and (not store.objects or row["entity_id"] in store.objects)
        and not store.excluded_row(CATEGORY, row)
    )


def write_events(store, source, items):
    rows, metadata, completed = defaultdict(list), {}, []
    identities = set()
    for item in items:
        frequency = item.get("frequency") or "irregular"
        start = date.fromisoformat(str(item["start"]))
        end = date.fromisoformat(str(item.get("end") or start))
        row = event_row(entity_key(item, start), item["name"], item["category"], item["city"], start, end)
        if not in_scope(store, row, start, end):
            continue
        identity = (row["entity_id"], start)
        if identity in identities:
            if source in CATALOG_SOURCES:
                continue
            raise ValueError(f"{source} 有重复的活动记录 {identity}")
        identities.add(identity)
        if source not in CATALOG_SOURCES:
            # Reviewed extracts can be corrected without clearing SQLite or rewriting unchanged partitions.
            revision = blake2s(json.dumps(item, ensure_ascii=False, sort_keys=True).encode(), digest_size=8).hexdigest()
            checkpoint = f"{row['entity_id']}:{start}:{revision}"
            if store.is_done(CATEGORY, source, checkpoint):
                continue
            if not any(item.get(field) not in ("", None) for field in OUTCOMES) or not item.get("url"):
                raise ValueError(f"{source} {identity} 缺少实际指标或来源")
            completed.append(checkpoint)
        for field in (*OUTCOMES, "price"):
            value = item.get(field)
            if value not in ("", None):
                row[field] = int(value) if field in ("tickets_sold", "attendance") else float(value)
        rows[frequency].append(row)
        origin = {field: item.get(field) or None for field in METADATA}
        for field in METADATA_DATES:
            origin[field] = date.fromisoformat(item[field]) if item.get(field) else None
        share = item.get("cross_city_share")
        origin["cross_city_share"] = float(share) if share not in ("", None) else None
        metadata[identity] = {"entity_id": row["entity_id"], "date": start, **origin}

    written = sum(store.write(CATEGORY, source, frequency, batch) for frequency, batch in rows.items())
    store.write_sources(CATEGORY, source, pl.from_dicts(list(metadata.values()), schema=METADATA_SCHEMA))
    store.mark_done(CATEGORY, source, completed)
    print(f"{source} 写入 {written} 条", flush=True)
    return written


def collect(store, client, sources):
    reviewed = OUTCOME_SOURCES if sources is None else OUTCOME_SOURCES.intersection(sources)
    if reviewed:
        with CONFIG.open(encoding="utf-8-sig", newline="") as stream:
            entries = list(csv.DictReader(stream))
        for source in sorted(reviewed):
            write_events(store, source, (item for item in entries if item["source"] == source))
    for source in sorted(CATALOG_SOURCES.intersection(sources or ())):
        checkpoint = f"history-city:{store.study_end}" if source == CALENDAR_SOURCE else f"history:{store.study_end}"
        if store.is_done(CATEGORY, source, checkpoint):
            continue
        index = index_events(store)
        try:
            if source == CALENDAR_SOURCE:
                # A normal calendar page includes data for all available dates.
                document = get(client, CALENDAR, timeout=35).text
                places = city_index(get(client, DIVISIONS).json())
                items = list(calendar_entries(document, index, places))
            elif source == EARLY_SOURCE:
                places = city_index(get(client, DIVISIONS).json())
                items = list(early_calendar_entries(client, min(store.end, EARLY_CUTOFF), places, index))
            else:
                titles, _, _ = index
                items = list(permit_listings(client, store.start, store.end))
                for item in items:
                    identity = (item["city"], item["start"], text_key(item["name"], item["city"]))
                    item["key"] = titles.get(identity) or entity_key(item, item["start"])
                    titles[identity] = item["key"]
        except (httpx.HTTPError, ValueError, KeyError) as error:
            print(f"{source} 目录读取失败 {error}", flush=True)
            continue
        if not items:
            print(f"{source} 没有可写入的目录项", flush=True)
            continue
        write_events(store, source, items)
        store.mark_done(CATEGORY, source, [checkpoint])
