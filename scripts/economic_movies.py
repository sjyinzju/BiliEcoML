"""China mainland film admissions and receipts at the published time resolution."""

import calendar
import re
from subprocess import SubprocessError
from datetime import date
from decimal import Decimal
from time import sleep

import httpx


CATEGORY = "movies"
ENDATA = "https://ys.endata.cn"
MONTH_API = ENDATA + "/enlib-api/api/movie/getMovie_BoxOffice_Month_List.do"


def endata_rows(client, observed):
    year, month = observed.year, observed.month
    last = observed.replace(day=calendar.monthrange(year, month)[1])
    month_id = month + (year - 2026) * 12 + 240
    params = {
        "r": 0.5, "datetype": "Month", "date": f"{observed},{last}", "sdate": str(observed), "edate": str(last),
        "dateid": month_id, "sdateid": month_id, "edateid": month_id, "bserviceprice": 1,
        "columnslist": "100,101,102,105,109,110,130,131", "pageindex": 1, "pagesize": 500,
        "order": 102, "ordertype": "desc",
    }
    results = []
    while True:
        reply = client.post(MONTH_API, data=params)
        reply.raise_for_status()
        payload = reply.json()
        if payload.get("status") != 1:
            raise ValueError(f"艺恩返回 {payload.get('des')}")
        data = payload["data"]
        pagination = data["table2"][0]
        results.extend(data["table1"])
        if params["pageindex"] >= pagination["TotalPage"]:
            break
        params["pageindex"] += 1
        sleep(0.35)
    if len(results) != pagination["TotalCounts"]:
        raise ValueError(f"目录声明 {pagination['TotalCounts']} 部，实际读到 {len(results)} 部")
    rows = {}
    for item in results:
        movie_id = item.get("MovieID")
        if not movie_id or not item.get("MovieName"):
            continue
        released = item.get("ReleaseDate") or ""
        obs = {
            "box_office": item.get("BoxOffice"), "audience_count": item.get("AudienceCount"),
            "screening_count": item.get("ShowCount"),
        }
        for field, value in obs.items():
            if value not in (None, "", "-"):
                obs[field] = float(Decimal(str(value))) if field == "box_office" else int(value)
            else:
                obs[field] = None
        if not any(obs[field] is not None for field in ("box_office", "audience_count")):
            continue
        entry = {
            "entity_id": f"movies:endata-{movie_id}", "name": item["MovieName"].strip(), "date": observed,
            "release_date": date.fromisoformat(released[:10]) if re.match(r"^\d{4}-\d{2}-\d{2}", released) else None,
            **obs,
        }
        if movie_id in rows and rows[movie_id] != entry:
            raise ValueError(f"同一影片 {movie_id} 的当月票房有冲突")
        rows[movie_id] = entry
    return list(rows.values())


def endata_monthly(store):
    source = "endata_cn_monthly"
    count = 0
    with httpx.Client(headers={"Origin": ENDATA, "Referer": ENDATA + "/BoxOffice/Movie"},
                      timeout=20, follow_redirects=True) as client:
        for year in range(store.start.year, store.end.year + 1):
            if store.years and year not in store.years:
                continue
            months = (date(year, month, 1) for month in range(1, 13))
            for observed in months:
                key = observed.strftime("%Y-%m")
                period_end = observed.replace(day=calendar.monthrange(year, observed.month)[1])
                if not store.start <= observed <= period_end <= store.end or store.is_done(CATEGORY, source, key):
                    continue
                try:
                    rows = endata_rows(client, observed)
                    inserted = store.write(CATEGORY, source, "monthly", rows)
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                    print(f"{source} {key}：{exc}", flush=True)
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {401, 403, 429}:
                        return
                else:
                    if rows:
                        store.mark_done(CATEGORY, source, [key])
                    count += inserted
                    print(f"{source} {key}：{inserted} 条", flush=True)
                sleep(0.45)
    print(f"{source} 合计写入 {count} 条", flush=True)

DAILY_ARCHIVE = "https://www.aixbbs.com/boxoffice/daily/"


def film_title_key(value):
    from unicodedata import normalize

    return re.sub(r"\s+", "", normalize("NFKC", value))


def advanced_day_title(title):
    tail = re.search(r"\s*（(?:点映|重映|复映)）$", title)
    return title[:tail.start()] if tail else title


def printed_yuan(value):
    match = re.fullmatch(r"([\d,.]+)\s*(万|亿|元)", value)
    if not match:
        return None
    amount = Decimal(match[1].replace(",", ""))
    return float(amount * {"万": 10000, "亿": 100000000, "元": 1}[match[2]]) if amount else None


def daily_archive(store):
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha1
    from urllib.parse import urljoin

    from bs4 import BeautifulSoup

    source = "film_fund_daily_archive"
    with store.connect() as connection:
        index_rows = connection.sql("""
            SELECT date, name, entity_id, release_date
            FROM movies WHERE source = 'endata_cn_monthly'
        """).fetchall()
    titles, monthly = {}, {}
    for month, name, entity_id, released in index_rows:
        key = film_title_key(name)
        titles.setdefault(key, {})[entity_id] = released
        monthly.setdefault((month, key), {})[entity_id] = released
    with httpx.Client(timeout=16, follow_redirects=True) as client:
        response = client.get(DAILY_ARCHIVE)
        response.raise_for_status()
        index = BeautifulSoup(response.content, "html.parser")
        title = index.get_text(" ", strip=True)
        if "国家电影专资办" not in title or "含服务费" not in title:
            raise ValueError("历史日报目录未列明统计来源")
        overview = {}
        for table in index.select("table"):
            heading = table.find_previous(["h2", "h3"])
            match = re.fullmatch(r"(\d{4})\s*年\s*(\d{1,2})\s*月", heading.get_text(" ", strip=True)) if heading else None
            columns = [cell.get_text(strip=True) for cell in table.select("th")]
            if not match or columns != ["日期", "大盘", "影片", "日冠", "日冠票房"]:
                continue
            year, month = map(int, match.groups())
            for tr in table.select("tr"):
                cells = tr.select("td")
                if len(cells) != len(columns) or "未完" in cells[1].get_text():
                    continue
                date_cell = cells[0].find(["a", "span"])
                if not date_cell:
                    continue
                day = date.fromisoformat(f"{year}-{date_cell.get_text(strip=True)}")
                if day.month != month or not store.start <= day <= store.end:
                    continue
                total = printed_yuan(cells[1].get_text(" ", strip=True))
                name = advanced_day_title(cells[3].get_text(" ", strip=True))
                gross = printed_yuan(cells[4].get_text(" ", strip=True))
                if not total or (gross and gross > total):
                    continue
                overview[day] = total, name, gross
        todo = [(day, urljoin(DAILY_ARCHIVE, f"{day}/")) for day in sorted(overview)
                if not store.is_done(CATEGORY, source, str(day))]

        def film_identity(name, day):
            key = film_title_key(name)
            candidates = monthly.get((day.replace(day=1), key)) or titles.get(key, {})
            if len(candidates) == 1:
                return next(iter(candidates.items()))
            if not candidates:
                return f"movies:film-fund-{sha1(key.encode()).hexdigest()[:16]}", None
            return None, None

        def market_row(day, value):
            return {"entity_id": "movies:cn-market", "name": "大陆电影市场", "date": day,
                    "category": "全国大陆票房", "box_office": value}

        def overview_rows(day):
            total, name, gross = overview[day]
            rows = [market_row(day, total)]
            if name and gross:
                entity_id, released = film_identity(name, day)
                if entity_id:
                    rows.append({"entity_id": entity_id, "name": name, "release_date": released,
                                 "date": day, "category": "单片日冠军", "box_office": gross})
            return rows

        def parse(item):
            day, url = item
            try:
                result = client.get(url)
                result.raise_for_status()
                page = BeautifulSoup(result.content, "html.parser")
                content = page.get_text(" ", strip=True)
                if "数据未完" in page.title.text or "该日数据尚未跑完" in content:
                    return day, [], False
                if "页面不存在" in page.title.text:
                    return day, overview_rows(day), False
                if "国家电影专资办" not in content or "含服务费" not in content or str(day) not in page.title.text:
                    raise ValueError("统计日期或出处未能核对")
                market = re.search(r"([\d,.]+\s*[万亿元])\s+当日大盘", content)
                rows = {}
                value = printed_yuan(market[1]) if market else None
                if value:
                    rows["movies:cn-market"] = market_row(day, value)
                table = page.find("table")
                headers = [cell.get_text(strip=True) for cell in table.select("th")] if table else []
                if [header for header in headers if header != "环比"] != [
                    "#", "影片", "当日", "累计", "上座率", "天",
                ]:
                    raise ValueError("影片日报表头不符")
                total = 0
                for tr in table.select("tr")[1:]:
                    cells = [cell.get_text(" ", strip=True) for cell in tr.select("td")]
                    if len(cells) != len(headers) or not cells[0].isdigit():
                        continue
                    record = dict(zip(headers, cells))
                    name = advanced_day_title(record["影片"])
                    entity_id, released = film_identity(name, day)
                    if not entity_id:
                        continue
                    box_office = printed_yuan(record["当日"])
                    occupancy = re.fullmatch(r"([\d.]+)%", record["上座率"])
                    occupancy_rate = float(occupancy[1]) / 100 if occupancy else None
                    if not box_office and occupancy_rate is None:
                        continue
                    if entity_id in rows:
                        raise ValueError(f"同日影片名称存在歧义 {name}")
                    rows[entity_id] = {
                        "entity_id": entity_id, "name": name, "release_date": released, "date": day,
                        "category": "单片点映" if re.fullmatch(r"-\d+", record["天"]) else "单片院线",
                        "box_office": box_office, "occupancy_rate": occupancy_rate,
                    }
                    total += box_office or 0
                if not value or total > value * 1.07 or not total:
                    raise ValueError("单片金额与同日大盘的量级不符")
                return day, rows.values(), False
            except (httpx.HTTPError, ValueError, AttributeError) as exc:
                print(f"{source} {day}：{exc}", flush=True)
                blocked = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {401, 403, 429}
                return day, overview_rows(day), blocked

        written = 0
        with ThreadPoolExecutor(max_workers=3) as workers:
            for offset in range(0, len(todo), 14):
                batch, keys, stop = [], [], False
                for day, rows, blocked in workers.map(parse, todo[offset:offset + 14]):
                    if rows:
                        batch.extend(rows)
                        keys.append(str(day))
                    stop |= blocked
                written += store.write(CATEGORY, source, "daily", batch)
                store.mark_done(CATEGORY, source, keys)
                if stop:
                    break
        print(f"{source} 写入 {written:,} 条", flush=True)


def collect(store, sources):
    from scripts.economic_movie_history import film_news_history, film_weekly, maoyan_rank

    handlers = {
        "endata_cn_monthly": endata_monthly, "film_fund_daily_archive": daily_archive,
        "maoyan_day_rank": maoyan_rank, "film_fund_weekly": film_weekly,
        "china_film_news_history": film_news_history,
    }
    if sources and sources - handlers.keys():
        raise ValueError(f"未知电影数据源：{', '.join(sorted(sources - handlers.keys()))}")
    for source, handler in handlers.items():
        if sources is None or source in sources:
            try:
                handler(store)
            except (httpx.HTTPError, ValueError, OSError, SubprocessError) as exc:
                print(f"{source}：{exc}", flush=True)
