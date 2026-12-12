"""Collect activity listings and organizer-reported observations for events."""

import json
import re
from calendar import monthrange
from datetime import date, datetime
from decimal import Decimal
from functools import cache
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from time import sleep
from zoneinfo import ZoneInfo

import duckdb
import httpx
import yaml
from pypdf import PdfReader
from pypdf.errors import PdfReadError


CATEGORY = "events"
CONFIG = Path(__file__).resolve().parents[1] / "configs/economic_events.yaml"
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

    @cache
    def notice_text(url, page, encoding):
        response = get(client, url)
        if page:
            text = PdfReader(BytesIO(response.content)).pages[page - 1].extract_text()
            return "".join(text.split())
        if encoding:
            response.encoding = encoding
        parser = NoticeText()
        parser.feed(response.text)
        parser.close()
        return parser.body()

    for notice in notices:
        key = notice["key"]
        start = notice["start"]
        end = notice.get("end", start)
        observed = notice.get("date", start)
        checkpoint = f"{key}:{start}"
        if (not store.start <= observed <= store.end or end > store.end
                or (store.years and observed.year not in store.years)
                or (store.objects and f"events:{key}" not in store.objects)):
            continue
        if store.is_done(CATEGORY, source, key) or store.is_done(CATEGORY, source, checkpoint):
            continue
        try:
            body = notice_text(notice["url"], notice.get("page"), notice.get("encoding"))
        except (httpx.HTTPError, PdfReadError) as error:
            print(f"{source} {key} {error}", flush=True)
            continue
        values = {}
        for field, pattern in notice["metrics"].items():
            value = numeric_value(pattern, body)
            if value is not None:
                values[field] = float(value) if field == "revenue" else int(value)
            else:
                print(f"{source} {key} 公告未匹配 {field}", flush=True)
        if not values:
            continue
        frequency = notice.get("frequency", "irregular")
        rows_by_frequency.setdefault(frequency, []).append(event_row(
            key, notice["name"], notice["category"], notice.get("city"), start, end,
            date=observed, **values,
        ))
        if len(values) == len(notice["metrics"]):
            completed.append(checkpoint)
        sleep(0.25)
    for frequency, rows in rows_by_frequency.items():
        count = store.write(CATEGORY, source, frequency, rows)
        print(f"{source} {frequency} 写入 {count}", flush=True)
    store.mark_done(CATEGORY, source, completed)


def performance_market_reports(store, reports):
    source = "performance_market_reports"
    for report in reports:
        checkpoint = report["url"]
        if store.is_done(CATEGORY, source, checkpoint):
            continue
        periods = [date.fromisoformat(f"{month}-01") for month in report["months"]]
        rows = [
            event_row(
                key, series["name"], series["category"], None,
                month, month.replace(day=monthrange(month.year, month.month)[1]),
                revenue=float(Decimal(str(amount)) * 100_000_000),
            )
            for key, series in report["series"].items()
            for month, amount in zip(periods, series["revenue_yi"], strict=True)
            if amount is not None
        ]
        count = store.write(CATEGORY, source, "monthly", rows)
        if count == len(rows):
            store.mark_done(CATEGORY, source, [checkpoint])
        print(f"{source} {report['provider']} 写入 {count} 条月度观测", flush=True)


def collect(store, sources):
    from scripts.economic_events_cn import collect_attendance_charts, enrich
    from scripts.economic_events_culture import collect as collect_culture

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if sources is None or "performance_market_reports" in sources:
        performance_market_reports(store, config.get("performance_market_reports", []))
    with httpx.Client(timeout=16, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}) as client:
        if sources is None or "organizer_official" in sources:
            organizer_notices(store, client, config["organizer_official"])
        if sources and "bilibili_show" in sources:
            bilibili_listings(store, client, config["bilibili_show"])
        if sources and "damai" in sources:
            damai_listings(store, client, config.get("damai", []))
        if sources is None or "cfl_attendance_archives" in sources:
            collect_attendance_charts(store, client)
        if sources is None or "deeptrail_finishers" in sources:
            from scripts.economic_events_trail import collect_trail_finishers

            collect_trail_finishers(store, client)
        collect_culture(store, client, sources)
        enrich(store, client, sources)
