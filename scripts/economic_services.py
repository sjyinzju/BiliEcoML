"""Public transit, hotel, and catering observations in their reported periods."""

import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from calendar import monthrange
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import blake2s
from io import BytesIO
from itertools import chain
from time import sleep
from urllib.parse import quote, urljoin, urlsplit

import httpx
import polars as pl
import xlrd
from bs4 import BeautifulSoup
from openpyxl import load_workbook

from scripts import economic_services_extra
from scripts.database import ROOT


CATEGORY = "services"
RAIL_ARCHIVE = (
    "https://raw.githubusercontent.com/Caoxq21/Rail_Traffic_database/"
    "3a115ff3296f1c870634e808f06ff02bd1236f91/Program/totalData.csv"
)
MCT_CATALOG = "https://zwgk.mct.gov.cn/zfxxgkml/447/465/index_3081{}.html"
METRODB = "https://metrodb.org/"
METROWATCH = "https://metrowatch.net/"
WAYBACK = "https://web.archive.org/"
BEIJING_METRO_DATA = "https://luowenpeng.com/bj-metro-passenger-data.js"
NBS_ARCHIVE = "https://www.stats.gov.cn/sj/zxfb/"
MOT_ARCHIVE = "https://www.mot.gov.cn/shuju/fenxigongbao/yunlifenxi/"
SZ_RAIL = "https://www.szmc.net/shentieyunying/yunyingfuwu/meiyuekeliu/"
CITY_CODES = dict(item.split(":") for item in """
北京:110000 天津:120000 上海:310000 重庆:500000 石家庄:130100 唐山:130200 秦皇岛:130300
张家口:130700 承德:130800 廊坊:131000 太原:140100 大同:140200 晋中:140700 呼和浩特:150100 包头:150200
沈阳:210100 大连:210200 本溪:210500 丹东:210600 长春:220100 吉林:220200 哈尔滨:230100 牡丹江:231000
南京:320100 无锡:320200 徐州:320300 常州:320400 苏州:320500 昆山:320583 南通:320600 连云港:320700
淮安:320800 盐城:320900 扬州:321000 镇江:321100 句容:321183 泰州:321200 杭州:330100 宁波:330200
温州:330300 嘉兴:330400 海宁:330481 湖州:330500 绍兴:330600 金华:330700 义乌:330782
衢州:330800 舟山:330900 台州:331000 丽水:331100 合肥:340100 芜湖:340200 黄山:341000 福州:350100
厦门:350200 泉州:350500 武夷山:350782 南平:350700 南昌:360100 九江:360400 景德镇:360200
上饶:361100 井冈山:360881 济南:370100 青岛:370200 淄博:370300 烟台:370600 潍坊:370700 济宁:370800
曲阜:370881 泰安:370900 威海:371000 日照:371100 临沂:371300 郑州:410100 开封:410200 洛阳:410300
武汉:420100 黄石:420200 宜昌:420500 襄阳:420600 十堰:420300 长沙:430100 株洲:430200 岳阳:430600
张家界:430800 湘潭:430300 广州:440100 深圳:440300 珠海:440400 汕头:440500 佛山:440600 江门:440700
湛江:440800 惠州:441300 肇庆:441200 东莞:441900 中山:442000 南宁:450100 柳州:450200 桂林:450300
北海:450500 海口:460100 三亚:460200 成都:510100 自贡:510300 德阳:510600 绵阳:510700 乐山:511100
宜宾:511500 阿坝:513200 贵阳:520100 遵义:520300 安顺:520400 昆明:530100 玉溪:530400 丽江:530700
大理:532900 西双版纳:532800 红河:532500 文山:532600 拉萨:540100 西安:610100 咸阳:610400 延安:610600
兰州:620100 天水:620500 敦煌:620982 西宁:630100 银川:640100 乌鲁木齐:650100 喀什:653100
""".split())
PROVINCE_CODES = dict(item.split(":") for item in """
北京:110000 天津:120000 河北:130000 山西:140000 内蒙古:150000 辽宁:210000 吉林:220000 黑龙江:230000
上海:310000 江苏:320000 浙江:330000 安徽:340000 福建:350000 江西:360000 山东:370000 河南:410000
湖北:420000 湖南:430000 广东:440000 广西:450000 海南:460000 重庆:500000 四川:510000 贵州:520000
云南:530000 西藏:540000 陕西:610000 甘肃:620000 青海:630000 宁夏:640000 新疆:650000 新疆兵团:660000
""".split())


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value).strip().replace(",", ""))
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def normalize_region(value):
    return re.sub(r"\s+|[市省]$", "", str(value or ""))


def rail_row(city, observed, riders):
    return dict(entity_id=f"services:metro-{CITY_CODES[city]}", name=f"{city}城市轨道交通",
                category="城市轨道交通", city=city, date=observed, visitor_count=riders)


def collect_transport_archive(store, client):
    source = "metro_official"
    if store.is_done(CATEGORY, source, RAIL_ARCHIVE):
        return
    aliases = {"准安": "淮安", "嘉兴(海宁)": "海宁", "嘉兴(海宁": "海宁", "镇江(句容)": "句容", "苏州(昆山)": "昆山"}
    with client.stream("GET", RAIL_ARCHIVE) as response:
        response.raise_for_status()
        rows = []
        for raw in csv.DictReader(response.iter_lines()):
            month = raw["时间"]
            # The mirror identifies December 2022 as an estimate from totals.
            if month == "202212":
                continue
            city = raw["城市"].strip().replace("（", "(").replace("）", ")")
            city = aliases.get(city, city)
            value = number(raw["客运量（万人次）"])
            if city in CITY_CODES and value is not None:
                rows.append(rail_row(city, date(int(month[:4]), int(month[4:]), 1), int(value * 10_000)))
    print(f"{source} 月度 {store.write(CATEGORY, source, 'monthly', rows):,} 行", flush=True)
    if rows:
        store.mark_done(CATEGORY, source, [RAIL_ARCHIVE])


def links(response):
    return ((a.get_text(" ", strip=True), urljoin(str(response.url), a["href"]))
            for a in BeautifulSoup(response.text, "html.parser").select("a[href]"))


def metrodb_daily_rows(page, city):
    chart = re.search(r"cityflowChartOpt\s*=\s*\{(.+?)cityflowChart\.setOption", page, re.S)
    if not chart:
        return
    data = re.search(r"dimensions:\s*\[([^\]]+)\]\s*,\s*source:\s*\[(.*?)\]\s*\}", chart[1], re.S)
    if not data:
        return
    columns = re.findall(r"['\"]([^'\"]+)['\"]", data[1])
    axes = re.findall(r"encode:\s*\{\s*x:\s*['\"]([^'\"]+)['\"]\s*,\s*y:\s*['\"]([^'\"]+)['\"]", chart[1])
    matching_axes = [(columns.index(x), columns.index(y)) for x, y in axes if x in columns and y in columns]
    if len(matching_axes) != 1:
        return
    day_column, count_column = matching_axes[0]
    for line in re.findall(r"\[([^\[\]]+)\]", data[2]):
        values = line.split(",")
        if len(values) <= max(day_column, count_column):
            continue
        day = values[day_column].strip().strip("'\"")
        count = number(values[count_column])
        if re.fullmatch(r"20\d{2}-\d{2}-\d{2}", day) and count is not None and count > 0:
            yield rail_row(city, date.fromisoformat(day), int(count * 10_000))


def metrowatch_daily_rows(page, city):
    match = re.search(r"var figures\s*=\s*(\[)", page)
    if match is None:
        return
    figures, _ = json.JSONDecoder(parse_float=Decimal).raw_decode(page[match.start(1):])
    for figure in figures:
        charts = figure["json"]
        for chart in charts if isinstance(charts, list) else [charts]:
            for line in chart["data"]:
                if line.get("name") == "每日数据":
                    for day, count in zip(line["x"], line["y"]):
                        if count is not None:
                            row = rail_row(city, date.fromisoformat(day[:10]), round(count * 10_000))
                            if city == "北京":
                                row.update(entity_id="services:metro-110000-bjsubway-mtr",
                                           name="北京地铁与京港地铁运营线路", category="城市轨道交通运营商")
                            yield row


def collect_rail_snapshots(store, client, source, prefix, cities, reader, existing=()):
    catalog = urljoin(WAYBACK, "cdx/search/cdx")
    params = (f"url={quote(prefix, safe='')}&matchType=prefix&from={store.start.year}&to={store.end.year}"
              "&output=json&filter=statuscode:200&fl=timestamp,original,digest&limit=4000")
    response = client.get(f"{catalog}?{params}", timeout=45)
    response.raise_for_status()
    city_urls = {urlsplit(url).path: city for url, city in cities.items()}
    snapshots = {}
    for stamp, url, digest in response.json()[1:]:
        path = urlsplit(url).path
        if path in city_urls and stamp[:8] <= (store.end + timedelta(days=30)).strftime("%Y%m%d"):
            snapshots.setdefault((path, digest), (stamp, url, city_urls[path]))
    items = []
    for stamp, url, city in sorted(snapshots.values()):
        replay = f"{WAYBACK}web/{stamp}id_/{url}"
        if not store.is_done(CATEGORY, source, replay):
            items.append((replay, city))
    print(f"{source} 档案索引 {len(snapshots)} 个快照，待查 {len(items)}", flush=True)

    def read(item):
        replay, city = item
        try:
            reply = client.get(replay, timeout=15)
            reply.raise_for_status()
            return replay, list(reader(reply.text, city)), None
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            return replay, [], exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        consecutive_throttled_batches = 0
        for offset in range(0, len(items), 12):
            rows, completed, errors = {}, [], []
            for replay, daily, error in pool.map(read, items[offset:offset + 12]):
                if error is not None:
                    errors.append(error)
                    continue
                for row in daily:
                    key = (row["entity_id"], row["date"])
                    if store.start <= row["date"] <= store.end and key not in existing:
                        rows[key] = row
                if daily:
                    completed.append(replay)
            count = store.write(CATEGORY, source, "daily", rows.values())
            store.mark_done(CATEGORY, source, completed)
            print(f"{source} 档案 {min(offset + 12, len(items))}/{len(items)}，{len(completed)} 个有效快照，"
                  f"{count} 条日度观测，{len(errors)} 个请求或解析失败", flush=True)
            throttled = [error.response for error in errors
                         if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 429]
            if throttled:
                consecutive_throttled_batches = consecutive_throttled_batches + 1 if not completed else 0
                if consecutive_throttled_batches >= 3:
                    print(f"{source} 档案站持续返回 HTTP 429，已保存续采断点", flush=True)
                    break
                wait = max((int(reply.headers["Retry-After"]) for reply in throttled
                            if reply.headers.get("Retry-After", "").isdigit()), default=40)
                print(f"{source} 档案站返回 HTTP 429，等待 {wait} 秒后读取下一批", flush=True)
                sleep(wait)
            else:
                consecutive_throttled_batches = 0


def collect_metrodb(store, client):
    source = "metrodb"
    response = client.get(METRODB)
    response.raise_for_status()
    cities = {url: city for city, url in links(response) if city in CITY_CODES and "/index/" in url}
    rows, daily, completed = [], [], []
    for url, city in cities.items():
        if store.is_done(CATEGORY, source, url) and store.end < date.today() - timedelta(days=15):
            continue
        try:
            response = client.get(url)
            response.raise_for_status()
            daily.extend(metrodb_daily_rows(response.text, city))
            chart = re.search(r"yearflowChartOpt\s*=\s*\{(.+?)yearflowChart\.setOption", response.text, re.S)
            if chart is None or store.is_done(CATEGORY, source, url):
                continue
            years = re.search(r"yAxis:.*?data:\s*\[([^\]]+)\]", chart[1], re.S)
            mean = re.search(r"年日均客流量.*?data:\s*\[([^\]]+)\]", chart[1], re.S)
            if years is None or mean is None:
                continue
            complete = []
            for year, value in zip(years[1].split(","), mean[1].split(",")):
                year = year.strip().strip("\"'")
                average = number(value)
                if not re.fullmatch(r"20\d{2}", year) or average is None or average <= 0:
                    continue
                year = int(year)
                if store.start <= date(year, 1, 1) and date(year, 12, 31) <= store.end:
                    row = rail_row(city, date(year, 1, 1), int(average * 10_000))
                    row["category"] = "城市轨道交通年日均客流"
                    complete.append(row)
            if complete:
                rows.extend(complete)
                completed.append(url)
        except httpx.HTTPError as exc:
            print(f"{source} {city} {exc}", flush=True)
    print(f"{source} 年日均 {store.write(CATEGORY, source, 'yearly', rows):,} 行", flush=True)
    store.mark_done(CATEGORY, source, completed)
    store.write(CATEGORY, source, 'daily', daily)
    with store.connect() as connection:
        existing = set(connection.sql("""
            SELECT entity_id, date FROM services WHERE source = 'metrowatch' AND frequency = 'daily'
        """).fetchall())
    collect_rail_snapshots(store, client, source, "metrodb.org/index/", cities, metrodb_daily_rows, existing)


def collect_metrowatch(store, client):
    source = "metrowatch"
    response = client.get(METROWATCH)
    response.raise_for_status()
    cities = {url: title for title, url in links(response) if title in CITY_CODES and "/city/" in url}
    with store.connect() as connection:
        existing = set(connection.sql("""
            SELECT entity_id, date FROM services WHERE source IN ('metrodb', 'beijing_metro_daily') AND frequency = 'daily'
        """).fetchall())
    rows = []
    for url, city in cities.items():
        try:
            response = client.get(url)
            response.raise_for_status()
            rows.extend(row for row in metrowatch_daily_rows(response.text, city)
                        if (row["entity_id"], row["date"]) not in existing)
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            print(f"{source} {city} {exc}", flush=True)
    print(f"{source} 研究期内 {store.write(CATEGORY, source, 'daily', rows):,} 行，共查阅 {len(cities)} 个城市", flush=True)
    collect_rail_snapshots(store, client, source, "metrowatch.net/city/", cities, metrowatch_daily_rows, existing)


def collect_beijing_metro_daily(store, client):
    source = "beijing_metro_daily"
    if store.is_done(CATEGORY, source, BEIJING_METRO_DATA):
        return
    response = client.get(BEIJING_METRO_DATA)
    response.raise_for_status()
    array = re.search(r"var bjMetroPassengerData\s*=\s*(\[)", response.text)
    if not array:
        raise ValueError("北京两家地铁公司日客流数据未载入")
    records, _ = json.JSONDecoder(parse_float=Decimal).raw_decode(response.text[array.start(1):])
    operators = {
        "sub": ("bjsubway", "北京地铁运营公司运营线路"),
        "mtr": ("mtr", "北京京港地铁运营线路"),
    }
    rows = []
    for record in records:
        day = date.fromisoformat(record["date"])
        for field, (slug, name) in operators.items():
            count = record.get(field)
            if count is not None:
                rows.append(dict(entity_id=f"services:metro-110000-{slug}", name=name, city="北京", date=day,
                                 category="城市轨道交通运营商", visitor_count=int(count * 10_000)))
    count = store.write(CATEGORY, source, "daily", rows)
    if count and records[-1]["date"] >= store.end.isoformat():
        store.mark_done(CATEGORY, source, [BEIJING_METRO_DATA])
    print(f"{source} 两家运营商日客流 {count:,} 条", flush=True)


def sheets(client, url):
    response = client.get(url)
    response.raise_for_status()
    if urlsplit(url).path.lower().endswith(".xlsx"):
        book = load_workbook(BytesIO(response.content), read_only=True, data_only=True)
        try:
            for sheet in book.worksheets:
                yield sheet.values
        finally:
            book.close()
    else:
        book = xlrd.open_workbook(file_contents=response.content, on_demand=True)
        try:
            for index in range(book.nsheets):
                yield book.sheet_by_index(index).get_rows()
        finally:
            book.release_resources()


def hotel_sheet(sheet, observed, cities):
    indices = {}
    scale = None
    regions = CITY_CODES if cities else PROVINCE_CODES
    for raw in sheet:
        cells = [getattr(cell, "value", cell) for cell in raw]
        if not cells:
            continue
        region = normalize_region(cells[0])
        if re.search("经济指标汇总表|经营情况统计表", region):
            if ("旅游城市" in region) != cities or "按星级" in region:
                return
        national = region in {"全国", "合计", "总计"}
        if region not in regions and not national:
            for i, value in enumerate(cells):
                label = re.sub(r"\s+", "", str(value or ""))
                if label.startswith("营业收入") and not re.search("同比|占比|比重", label):
                    indices["revenue"] = i
                if indices.get("revenue") == i and not re.search("同比|占比|比重", label):
                    for unit, factor in (("亿元", 100_000_000), ("万元", 10_000), ("千元", 1_000), ("元", 1)):
                        if unit in label:
                            scale = factor
                            break
                if label.startswith("平均房价") and not re.search("同比|比较|增减", label):
                    indices["price"] = i
                elif label.startswith("平均出租率") and not re.search("同比|比较|增减", label):
                    indices["occupancy_rate"] = i
            continue
        if national:
            if cities:
                continue
            key, region = "china", "全国"
        else:
            key = regions[region]
        fields = {}
        for field, index in indices.items():
            value = number(cells[index]) if index < len(cells) else None
            if value is not None and (field != "revenue" or scale is not None):
                fields[field] = float(value * scale if field == "revenue" else value / 100 if field == "occupancy_rate" else value)
        if fields:
            yield dict(entity_id=f"services:star-hotel-{key}", name=f"{region}星级旅游饭店",
                       category="星级旅游饭店", city=region if cities or region in {"北京", "天津", "上海", "重庆"} else None,
                       date=observed, **fields)


def hotel_rows(client, url, observed, cities):
    for sheet in sheets(client, url):
        rows = list(hotel_sheet(sheet, observed, cities))
        if rows:
            return rows
    return []


def collect_hotels(store, client):
    source = "mct_hotels"
    reports = {}
    for page in range(5):
        response = client.get(MCT_CATALOG.format(f"_{page}" if page else ""))
        response.raise_for_status()
        for title, url in links(response):
            if "星级" not in title or "饭店" not in title or "报告" not in title:
                continue
            period = re.search(r"(20\d{2})年(度|第([一二三四])季度)", title)
            if period:
                year = int(period[1])
                quarter = period[3]
                month = 1 if quarter is None else "一二三四".index(quarter) * 3 + 1
                observed = date(year, month, 1)
                if store.start <= observed <= store.end:
                    reports[observed, "yearly" if quarter is None else "quarterly"] = url
    for (observed, frequency), url in sorted(reports.items()):
        checkpoint = f"{url}#table"
        if store.is_done(CATEGORY, source, checkpoint):
            continue
        try:
            response = client.get(url)
            response.raise_for_status()
            attachments = {}
            for title, asset in links(response):
                if (urlsplit(asset).path.lower().endswith((".xls", ".xlsx"))
                        and re.search(r"经营情况统计表|经济指标汇总表", title)
                        and not re.search(r"按星级|各星级|平均指标", title)):
                    attachments["旅游城市" in title] = asset
                if asset.rsplit("/", 1)[-1] in economic_services_extra.HOTEL_CHARTS:
                    attachments["旅游城市" in title] = asset
                if frequency == "yearly" and re.fullmatch(r"附表\.xlsx?", title):
                    attachments = {False: asset, True: asset}
            rows = {}
            for cities, asset in sorted(attachments.items(), reverse=True):
                if asset.rsplit("/", 1)[-1] in economic_services_extra.HOTEL_CHARTS:
                    values = economic_services_extra.hotel_chart_rows(store, client, asset, observed, cities)
                else:
                    values = hotel_rows(client, asset, observed, cities)
                for row in values:
                    rows[row["entity_id"]] = row
            if rows:
                print(f"{source} {frequency} {observed} {store.write(CATEGORY, source, frequency, rows.values())} 行", flush=True)
                store.mark_done(CATEGORY, source, [checkpoint])
            else:
                print(f"{source} {observed} 无可解析的表格 {url}", flush=True)
        except (httpx.HTTPError, xlrd.XLRDError, ValueError) as exc:
            print(f"{source} {observed} {exc}", flush=True)


def archive_links(client, directory, pages):
    def read(page):
        url = urljoin(directory, f"index_{page}.html") if page else directory
        try:
            response = client.get(url)
            response.raise_for_status()
            return list(links(response))
        except httpx.HTTPError as exc:
            print(f"{url} {exc}", flush=True)
            return []

    with ThreadPoolExecutor(max_workers=4) as pool:
        for page in pool.map(read, range(pages)):
            yield from page


def collect_national_rail(store, client):
    source = "metro_mot"
    reports = {}
    for title, url in archive_links(client, MOT_ARCHIVE, 5):
        period = re.match(r"(20\d{2})年(\d{1,2})月(?:份)?城市轨道交通运营数据速报", title)
        if period:
            observed = date(int(period[1]), int(period[2]), 1)
            if store.start <= observed <= store.end:
                reports[observed] = url
    for observed, url in sorted(reports.items()):
        if store.is_done(CATEGORY, source, url):
            continue
        try:
            response = client.get(url)
            response.raise_for_status()
            text = BeautifulSoup(response.text, "html.parser").get_text("", strip=True)
            match = re.search(r"完成客运量([\d.]+)(亿|万)人次", text)
            if match:
                count = int(Decimal(match[1]) * (100_000_000 if match[2] == "亿" else 10_000))
                store.write(CATEGORY, source, "monthly", [dict(entity_id="services:metro-china",
                            name="全国城市轨道交通", category="城市轨道交通", date=observed, visitor_count=count)])
                store.mark_done(CATEGORY, source, [url])
        except httpx.HTTPError as exc:
            print(f"{source} {observed} {exc}", flush=True)


def collect_shenzhen_rail(store, client):
    source = "metro_shenzhen_operator"
    if store.is_done(CATEGORY, source, SZ_RAIL):
        return
    rows = {}
    for page in range(1, 8):
        url = urljoin(SZ_RAIL, f"index_{page}.html" if page > 1 else "index.html")
        response = client.get(url)
        response.raise_for_status()
        for title, _ in links(response):
            match = re.search(r"(20\d{2})年(\d{1,2})月深圳市地铁集团有限公司.*?月客运量为\s*([\d,.]+)\s*万人次", title)
            amount = number(match[3]) if match else None
            if amount is not None:
                observed = date(int(match[1]), int(match[2]), 1)
                rows[observed] = dict(entity_id="services:metro-440300-szmc", name="深圳地铁集团运营线路",
                                      category="城市轨道交通", city="深圳", date=observed,
                                      visitor_count=int(amount * 10_000))
    if store.write(CATEGORY, source, "monthly", rows.values()):
        store.mark_done(CATEGORY, source, [SZ_RAIL])


def catering_record(observed, amount, limited=False):
    label = "限额以上单位餐饮" if limited else "餐饮"
    key = "catering-above-threshold-china" if limited else "catering-china"
    return dict(entity_id=f"services:{key}", name=f"全国{label}", category=label,
                date=observed, revenue=float(amount * 100_000_000))


def published_retail(page, year, month):
    page = BeautifulSoup(page, "html.parser")
    columns = {}
    for table in page.find_all("table"):
        cells = [[re.sub(r"\s+", "", cell.get_text()) for cell in tr.find_all(["th", "td"], recursive=False)]
                 for tr in table.find_all("tr") if tr.find_parent("table") is table]
        for header in cells[:5]:
            labels = [re.sub(r"[—－–−]", "-", label) for label in header]
            if not labels or not any(label in {"指标", "指 标"} for label in labels):
                continue
            for i, label in enumerate(labels[1:]):
                if month == 2 and re.fullmatch(r"(?:累计)?1-2月(?:份)?", label):
                    columns[i * 2 + 1] = "irregular", date(year, 1, 1)
                elif re.fullmatch(rf"{month}月(?:份)?|当月", label):
                    columns[i * 2 + 1] = "monthly", date(year, month, 1)
                elif month == 12 and re.fullmatch(r"(?:累计)?(?:1-12月(?:份)?|全年)", label):
                    columns[i * 2 + 1] = "yearly", date(year, 1, 1)
            if columns:
                break
        for row in cells:
            if not row:
                continue
            for index, (frequency, observed) in columns.items():
                amount = number(row[index]) if index < len(row) else None
                if amount is not None:
                    yield row[0], frequency, observed, amount
        columns.clear()


def retail_table_rows(page, year, month):
    for label, frequency, observed, amount in published_retail(page, year, month):
        if label == "餐饮收入" or ("限额以上" in label and label.endswith("餐饮收入")):
            yield frequency, catering_record(observed, amount, "限额以上" in label)


def retail_reports(store, client):
    reports = {
        date(2020, 3, 1): "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202004/t20200417_1767690.html",
        date(2020, 6, 1): "https://www.stats.gov.cn/sj/zxfb/202302/t20230203_1900784.html",
        date(2020, 7, 1): "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202008/t20200814_1783286.html",
        date(2020, 12, 1): "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202101/t20210118_1812462.html",
        date(2021, 4, 1): "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202105/t20210517_1817544.html",
        date(2021, 5, 1): "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202106/t20210616_1818456.html",
        date(2021, 7, 1): "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202108/t20210816_1820577.html",
        date(2021, 10, 1): "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202111/t20211115_1824508.html",
    }
    for title, url in archive_links(client, NBS_ARCHIVE, 67):
        period = re.match(r"(20\d{2})年(?:(?:1[—－–-])?(\d{1,2})月份?)?社会消费品零售总额", title)
        if period:
            observed = date(int(period[1]), int(period[2] or "12"), 1)
            if store.start <= observed <= store.end:
                reports[observed] = url
    supplements = store.tables["products"]["sources"]["nbs_goods_retail"].get("supplements", {})
    reports.update({date.fromisoformat(period): url for period, url in supplements.items()})
    return {period: url for period, url in reports.items() if store.start <= period <= store.end}


def collect_catering(store, client):
    source = "city_statistics"
    reports = retail_reports(store, client)
    for observed, url in sorted(reports.items()):
        if store.is_done(CATEGORY, source, url):
            continue
        try:
            response = client.get(url)
            response.raise_for_status()
            rows = list(retail_table_rows(response.text, observed.year, observed.month))
            for frequency in {freq for freq, _ in rows}:
                store.write(CATEGORY, source, frequency, [row for freq, row in rows if freq == frequency])
            if rows:
                store.mark_done(CATEGORY, source, [url])
        except httpx.HTTPError as exc:
            print(f"{source} {observed} {exc}", flush=True)
    summary = "https://www.stats.gov.cn/sj/zxfb/202302/t20230203_1901004.html"
    if not store.is_done(CATEGORY, source, summary):
        response = client.get(summary)
        response.raise_for_status()
        text = BeautifulSoup(response.text, "html.parser").get_text(" ", strip=True)
        match = re.search(r"餐饮收入额\s*([\d.]+)\s*亿元", text)
        if match:
            store.write(CATEGORY, source, "yearly", [catering_record(date(2020, 1, 1), Decimal(match[1]))])
            store.mark_done(CATEGORY, source, [summary])


def hotel_bulletins(store, client):
    source = "mct_hotel_bulletin"
    reports = {
        2024: "https://zwgk.mct.gov.cn/zfxxgkml/tjxx/202505/t20250530_960335.html",
        2025: "https://zwgk.mct.gov.cn/zfxxgkml/tjxx/202606/t20260602_966073.html",
    }
    for year, url in reports.items():
        if store.is_done(CATEGORY, source, url):
            continue
        response = client.get(url)
        response.raise_for_status()
        text = re.sub(r"\s+", "", BeautifulSoup(response.text, "html.parser").get_text())
        report = re.search(r"星级(?:旅游)?饭店(?:的)?营业收入([\d.]+)亿元，平均房价([\d.]+)元.{0,15}?平均出租率([\d.]+)%", text)
        if report:
            store.write(CATEGORY, source, "yearly", [dict(entity_id="services:star-hotel-china",
                        name="全国星级旅游饭店", category="星级旅游饭店", date=date(year, 1, 1),
                        revenue=float(Decimal(report[1]) * 100_000_000), price=float(report[2]),
                        occupancy_rate=float(Decimal(report[3]) / 100))])
            store.mark_done(CATEGORY, source, [url])


def sanya_hotel_month(response, observed):
    soup = BeautifulSoup(response.content, "html.parser")
    monthly = re.compile(rf"^(?:{observed.year}年)?0?{observed.month}月份?[，,]")
    for paragraph in soup.select("p"):
        body = re.sub(r"\s+", "", paragraph.get_text())
        if not monthly.match(body):
            continue
        match = re.search(r"旅游饭店(?:平均)?开房率(?:为)?([0-9.]+)[%％]", body)
        if match:
            return number(match[1]) / 100
    # Later reports put the monthly table first, with a month-on-month column.
    for table in soup.select("table"):
        if "环比" not in re.sub(r"\s+", "", table.get_text()):
            continue
        for row in table.select("tr"):
            cells = [re.sub(r"\s+", "", td.get_text()) for td in row.find_all("td", recursive=False)]
            if len(cells) >= 4 and cells[0] == "旅游饭店":
                if (rate := number(cells[1])) is not None:
                    return rate / 100
    return None


def collect_sanya_hotels(store, client):
    source = "sanya_tourism_hotel_monthly"
    settings = store.tables[CATEGORY]["sources"][source]
    end = min(store.end, settings["through"])
    if store.objects and "services:sanya-tourism-hotels" not in store.objects:
        return
    directory = settings["url"]

    def listing(page):
        url = directory if page == 0 else directory.replace(".shtml", f"_{page}.shtml")
        response = client.get(url)
        response.raise_for_status()
        for title, item in links(response):
            match = re.match(r"(20\d{2})年(\d{1,2})月三亚市(?:过夜)?旅游接待情况", title)
            if match:
                observed = date(int(match[1]), int(match[2]), 1)
                if store.start <= observed <= end and (not store.years or observed.year in store.years):
                    yield observed, item

    def observation(item):
        observed, url = item
        try:
            response = client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as error:
            print(f"{source} {observed} {error}", flush=True)
            return None
        rate = sanya_hotel_month(response, observed)
        if rate is None:
            return None
        entity_id = "services:sanya-tourism-hotels"
        row = dict(entity_id=entity_id, name="三亚市旅游饭店", category="旅游饭店",
                   city="三亚", date=observed, occupancy_rate=float(rate))
        origin = dict(entity_id=entity_id, date=observed, url=url, provider="三亚市旅游和文化广电体育局",
                      metric_scope="当月旅游饭店开房率", period_end=observed.replace(day=monthrange(observed.year, observed.month)[1]))
        return row, origin, url

    with ThreadPoolExecutor(max_workers=5) as pool:
        reports = dict(item for page in pool.map(lambda p: list(listing(p)), [3, 4, 5, 6]) for item in page)
        pending = [(observed, url) for observed, url in sorted(reports.items())
                   if not store.is_done(CATEGORY, source, url)]
        entries = [r for r in pool.map(observation, pending) if r]
    if entries:
        rows, origins, checkpoints = zip(*entries)
        count = store.write(CATEGORY, source, "monthly", rows)
        if count:
            store.write_sources(CATEGORY, source, pl.from_dicts(origins))
            store.mark_done(CATEGORY, source, checkpoints)
        print(f"{source} 写入 {count} 条", flush=True)


def collect_culture_services(store, client):
    source = "culture_linked_services"
    config = ROOT / "configs/economic_services_culture.csv"
    rows, origins, completed = [], [], []
    with config.open(encoding="utf-8-sig", newline="") as stream:
        for entry in csv.DictReader(stream):
            observed, end = (date.fromisoformat(entry[field]) for field in ("date", "period_end"))
            entity_id = f"services:{entry['key']}"
            if (not store.start <= observed <= end <= store.end
                    or (store.years and observed.year not in store.years)
                    or (store.objects and entity_id not in store.objects)):
                continue
            revision = blake2s(json.dumps(entry, sort_keys=True).encode(), digest_size=8).hexdigest()
            checkpoint = f"{entity_id}:{observed}:{revision}"
            if store.is_done(CATEGORY, source, checkpoint):
                continue
            row = dict(entity_id=entity_id, name=entry["name"], category=entry["category"],
                       city=entry["city"], date=observed)
            for field, convert in (("order_count", int), ("visitor_count", int), ("occupancy_rate", float), ("price", float), ("revenue", float)):
                if entry[field]:
                    row[field] = convert(entry[field])
            rows.append(row)
            origins.append(dict(entity_id=entity_id, date=observed, period_end=end, **{
                name: entry[name] for name in ("url", "provider", "metric_scope", "related_event", "precision")
            }))
            completed.append(checkpoint)
    count = store.write(CATEGORY, source, "irregular", rows)
    if count:
        store.write_sources(CATEGORY, source, pl.from_dicts(origins))
        store.mark_done(CATEGORY, source, completed)
    print(f"{source} 写入 {count} 条", flush=True)


def collect(store, sources):
    from scripts.economic_tourism_cn import mct_bulletins

    handlers = {
        "mct_cultural_visits": lambda store, client: mct_bulletins(store, client, "services"),
        "metro_official": collect_transport_archive,
        "beijing_metro_daily": collect_beijing_metro_daily,
        "metrodb": collect_metrodb,
        "metrowatch": collect_metrowatch,
        "mct_hotels": collect_hotels,
        "sanya_tourism_hotel_monthly": collect_sanya_hotels,
        "culture_linked_services": collect_culture_services,
        "mct_hotel_bulletin": hotel_bulletins,
        "metro_mot": collect_national_rail,
        "metro_shenzhen_operator": collect_shenzhen_rail,
        "city_statistics": collect_catering,
    }
    with httpx.Client(follow_redirects=True, timeout=15, headers={"User-Agent": "Mozilla/5.0"}) as client:
        for source, handler in handlers.items():
            if sources is None or source in sources:
                try:
                    handler(store, client)
                except httpx.HTTPError as exc:
                    print(f"{source} {exc}", flush=True)
        economic_services_extra.collect(store, client, sources)
