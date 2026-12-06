"""Collect activity listings and organizer-reported observations for events."""

import json
import re
from datetime import date, datetime
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
from time import sleep
from zoneinfo import ZoneInfo

import duckdb
import httpx
import yaml


CATEGORY = "events"
CONFIG = Path(__file__).resolve().parents[1] / "configs/economic_events.yaml"
JLEAGUE = "https://data.j-league.or.jp/SFMS01/search"
BILIBILI = "https://show.bilibili.com/api/ticket/project/get"
DAMAI = "https://detail.damai.cn/item.htm"
CFL = "https://api.cfl-china.cn/frontweb/api/"
CHINA = ZoneInfo("Asia/Shanghai")
BILI_PROJECT_LINK = (
    r"(?i)show[.]bilibili[.]com/(?:platform/)?(?:detail[.]html|ticket[.]html)"
    r"[?](?:[a-zA-Z0-9_=%-]+&)*id=(\d+)"
)


def event_row(key, name, category, city, start, end, **values):
    return {
        "entity_id": f"events:{key}", "name": name, "category": category,
        "city": city.removesuffix("市") if city else None,
        "date": start, "start_date": start, "end_date": end, **values,
    }


def get(client, url, **kwargs):
    for attempt in range(2):
        try:
            return client.get(url, **kwargs).raise_for_status()
        except (httpx.TimeoutException, httpx.ConnectError):
            if attempt:
                raise
            sleep(0.6)


class MatchTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.cells = None
        self.cell = None
        self.match_id = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells = []
            self.match_id = None
        elif tag == "td" and self.cells is not None:
            self.cell = []
        elif tag == "a" and self.cell is not None:
            href = dict(attrs).get("href") or ""
            match = re.search(r"[?&]match_card_id=(\d+)\b", href)
            if match:
                self.match_id = match[1]

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.cells.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.cells is not None:
            if self.match_id and len(self.cells) == 11:
                self.rows.append((self.match_id, self.cells))
            self.cells = None


def jleague_matches(store, client):
    source = "jleague_official"
    seasons = [(str(year), None) for year in range(store.start.year, min(store.end.year, 2025) + 1)]
    if store.end.year >= 2026:
        seasons.extend([("20261", None), ("1026", "50")])
        seasons.extend(("2026", competition) for competition in ("1", "11", "2", "3", "40", "27", "91"))
    for season, competition in seasons:
        checkpoint = f"{season}:{competition or 'all'}"
        if store.is_done(CATEGORY, source, checkpoint):
            continue
        params = {"competition_years": season}
        if competition:
            params["competition_frame_ids"] = competition
        table = MatchTable()
        try:
            with client.stream("GET", JLEAGUE, params=params) as response:
                response.raise_for_status()
                for chunk in response.iter_text(65536):
                    table.feed(chunk)
            table.close()
        except httpx.HTTPError as error:
            print(f"{source} {checkpoint} {error}", flush=True)
            continue
        if not table.rows:
            # The displayed search can legitimately have no fixtures in some competitions.
            print(f"{source} {checkpoint} 无已结赛记录", flush=True)
            continue
        rows = []
        for match_id, (_, league, _, day, _, home, _, away, _, attendance, _) in table.rows:
            observed = re.match(r"(\d{2})/(\d{2})/(\d{2})", day)
            count = attendance.replace(",", "")
            if not observed or not count.isdecimal():
                continue
            year, month, day = map(int, observed.groups())
            match_date = date(2000 + year, month, day)
            rows.append(event_row(
                f"jleague-{match_id}", f"{league} {home}－{away}", "足球赛事", None,
                match_date, match_date, attendance=int(count),
            ))
        written = store.write(CATEGORY, source, "irregular", rows)
        store.mark_done(CATEGORY, source, [checkpoint])
        print(f"{source} {checkpoint} 写入 {written}", flush=True)
        sleep(0.35)


def archived_bilibili_projects(store):
    path = store.data_root.parent / "BilibiliData/raw/videos"
    if not any(path.glob("*.parquet")):
        return []
    with duckdb.connect(config={"threads": "2", "memory_limit": "512MB"}) as connection:
        result = connection.execute("""
            SELECT DISTINCT unnest(regexp_extract_all(description, ?, 1)) AS id
            FROM read_parquet(?)
            WHERE contains(description, 'show.bilibili.com/')
            ORDER BY id
        """, [BILI_PROJECT_LINK, (path / "*.parquet").as_posix()])
        return [row[0] for row in result.fetchall()]


def bilibili_listings(store, client, projects):
    source = "bilibili_show"
    configured = {str(project["id"]): project for project in projects}
    archived = archived_bilibili_projects(store)
    print(f"{source} 从已冻结的公开视频简介读到 {len(archived)} 个项目链接", flush=True)
    rows, completed = [], []
    written = 0
    for project_id in dict.fromkeys([*configured, *archived]):
        if store.is_done(CATEGORY, source, project_id):
            continue
        project = configured.get(project_id, {})
        try:
            reply = get(client, BILIBILI, params={"id": project_id}).json()
            data = reply.get("data") or {}
        except httpx.HTTPStatusError as error:
            if error.response.status_code in {403, 412, 429}:
                print(f"{source} {project_id} HTTP {error.response.status_code}，等待下次续采", flush=True)
                break
            print(f"{source} {project_id} HTTP {error.response.status_code}", flush=True)
            continue
        except (httpx.HTTPError, ValueError) as error:
            print(f"{source} {project_id} {error}", flush=True)
            continue
        sleep(0.3)
        if not (data.get("name") and data.get("start_time") and data.get("end_time")):
            continue
        start = datetime.fromtimestamp(data["start_time"], CHINA).date()
        end = datetime.fromtimestamp(data["end_time"], CHINA).date()
        price = data.get("price_low") if data.get("is_price") else None
        city = (data.get("venue_info") or {}).get("city_name")
        label = re.match(r"bilibili会员购票务(漫展|演出|电竞赛事|演唱会|音乐节|展览|体育赛事)[:：]", data.get("description") or "")
        rows.append(event_row(
            project.get("key", f"bilibili-{project_id}"), data["name"],
            project.get("category") or (label[1] if label else None),
            city or project.get("city"), start, end,
            price=price / 100 if price is not None else None,
        ))
        completed.append(project_id)
        if len(rows) >= 40:
            written += store.write(CATEGORY, source, "irregular", rows)
            store.mark_done(CATEGORY, source, completed)
            rows, completed = [], []
    written += store.write(CATEGORY, source, "irregular", rows)
    store.mark_done(CATEGORY, source, completed)
    print(f"{source} 写入 {written} 条票务项目资料", flush=True)


def damai_listings(store, client, projects):
    source = "damai"
    rows, completed = [], []
    for project in projects:
        project_id = str(project["id"])
        if store.is_done(CATEGORY, source, project_id):
            continue
        try:
            text = get(client, DAMAI, params={"id": project_id}).text
            values = {}
            for field in ("itemName", "cityName", "guideCat", "priceRange"):
                match = re.search(rf'"{field}"\s*:\s*("(?:[^"\\]|\\.)*")', text)
                values[field] = json.loads(match[1]) if match else None
        except (httpx.HTTPError, ValueError) as error:
            print(f"{source} {project_id} {error}", flush=True)
            continue
        if not values["itemName"]:
            continue
        # Archived listings commonly replace show time with 时间待定. The configured
        # dates come from the artist, organizer, or local authority's dated announcement.
        face_value = re.fullmatch(r"[¥￥]?(\d+(?:\.\d+)?)(?:\s*[-~至]\s*\d+(?:\.\d+)?)?元?", values["priceRange"] or "")
        start = project["start"]
        rows.append(event_row(
            project.get("key", f"damai-{project_id}"), values["itemName"], values["guideCat"],
            values["cityName"], start, project.get("end", start),
            price=float(face_value[1]) if face_value else None,
        ))
        completed.append(project_id)
        sleep(0.3)
    count = store.write(CATEGORY, source, "irregular", rows)
    store.mark_done(CATEGORY, source, completed)
    print(f"{source} 写入 {count} 条票务项目资料", flush=True)


def cfl_schedule(store, client):
    source = "cfl_schedule"
    for competition in ("CSL", "CL1", "CL2", "C21"):
        try:
            seasons = get(client, CFL + "tournaments", params={"competition_code": competition}).json()["data"]["dataList"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            print(f"{source} {competition} {error}", flush=True)
            continue
        for season in seasons:
            year = season["name"]
            if not year.isdecimal() or not store.start.year <= int(year) <= store.end.year:
                continue
            checkpoint = f"{competition}:{year}"
            if store.is_done(CATEGORY, source, checkpoint):
                continue
            params = {
                "tournament_calendar_id": season["id"], "competition_code": competition,
                "contestant_id": "", "week": "", "stage_id": "", "curPage": 1, "pageSize": 999,
            }
            try:
                fixtures = get(client, CFL + "matches/page", params=params).json()["data"]["dataList"]
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                print(f"{source} {checkpoint} {error}", flush=True)
                continue
            rows = []
            for match in fixtures:
                if match.get("match_status") != "Played" or not match.get("local_date"):
                    continue
                observed = date.fromisoformat(match["local_date"])
                home = match["home_contestant_name"]
                away = match["away_contestant_name"]
                league = season["competition_name"]
                rows.append(event_row(f"cfl-{match['id']}", f"{league} {home}－{away}", "足球赛事", None, observed, observed))
            count = store.write(CATEGORY, source, "irregular", rows)
            store.mark_done(CATEGORY, source, [checkpoint])
            print(f"{source} {checkpoint} 写入 {count}", flush=True)
            sleep(0.3)


class NoticeText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = None

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden = tag

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None

    def handle_data(self, data):
        if self.hidden is None:
            self.parts.append(data)

    def body(self):
        return "".join("".join(self.parts).split())


def numeric_value(pattern, text):
    matched = re.search(pattern, text)
    if matched is None:
        return None
    value = Decimal(matched["amount"].replace(",", ""))
    groups = matched.groupdict()
    scale = {None: 1, "万": 10000, "亿": 100000000}[groups.get("unit")]
    return value * scale + Decimal(groups.get("tail") or 0)


def organizer_notices(store, client, notices):
    rows_by_frequency = {}
    completed = []
    source = "organizer_official"
    for notice in notices:
        key = notice["key"]
        if store.is_done(CATEGORY, source, key):
            continue
        parser = NoticeText()
        try:
            parser.feed(get(client, notice["url"]).text)
            parser.close()
        except httpx.HTTPError as error:
            print(f"{source} {key} {error}", flush=True)
            continue
        body = parser.body()
        values = {}
        for field, pattern in notice["metrics"].items():
            value = numeric_value(pattern, body)
            if value is not None:
                values[field] = float(value) if field == "revenue" else int(value)
            else:
                print(f"{source} {key} 公告未匹配 {field}", flush=True)
        if not values:
            continue
        start = notice["start"]
        end = notice.get("end", start)
        frequency = notice.get("frequency", "irregular")
        rows_by_frequency.setdefault(frequency, []).append(event_row(
            key, notice["name"], notice["category"], notice.get("city"), start, end,
            date=notice.get("date", start), **values,
        ))
        if len(values) == len(notice["metrics"]):
            completed.append(key)
        sleep(0.25)
    for frequency, rows in rows_by_frequency.items():
        count = store.write(CATEGORY, source, frequency, rows)
        print(f"{source} {frequency} 写入 {count}", flush=True)
    store.mark_done(CATEGORY, source, completed)


def collect(store, sources):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    with httpx.Client(timeout=16, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}) as client:
        if sources is None or "organizer_official" in sources:
            organizer_notices(store, client, config["organizer_official"])
        if sources is None or "bilibili_show" in sources:
            bilibili_listings(store, client, config["bilibili_show"])
        if sources is None or "damai" in sources:
            damai_listings(store, client, config.get("damai", []))
        if sources is None or "cfl_schedule" in sources:
            cfl_schedule(store, client)
        if sources is None or "jleague_official" in sources:
            jleague_matches(store, client)
