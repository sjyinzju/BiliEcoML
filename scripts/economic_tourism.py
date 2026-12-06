"""Collect observed tourism demand and mobility indices from public sources."""

import csv
import io
import re
from xml.etree import ElementTree
from zipfile import ZipFile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from decimal import Decimal
from hashlib import blake2s
from html import unescape
from urllib.parse import urljoin

import httpx


CATEGORY = "tourism"
BAIDU_MAP = "https://qianxi.baidu.com/app/index.js"
BAIDU_MIGRATION = "https://huiyan.baidu.com/migration/historycurve.json"
DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/"
HK_IMMD_CSV = (
    "https://www.immd.gov.hk/opendata/eng/transport/immigration_clearance/"
    "statistics_on_daily_passenger_traffic.csv"
)
HK_CENSTATD_API = "https://www.censtatd.gov.hk/api/get.php"
MACAO_VISITORS = "https://dataplus.macaotourism.gov.mo/Indicator/VisitorsSummary/SummaryBar"
MCT_STATISTICS = "https://zwgk.mct.gov.cn/zfxxgkml/447/465/index_3081"
MCT_NEWS = "https://www.mct.gov.cn/wlbphone/wlbydd/xxfb/jiaodianxinwen/"
LONGYAN_YEARBOOK = "https://lytjj.longyan.gov.cn/tjnj/2025/cn/html/1203.htm?type=html"
HUNAN_STATISTICS = "https://tjj.hunan.gov.cn/hntj/"
TAIWAN_SCENIC_CSV = "https://media.taiwan.net.tw/od/01_PRD/歷年國內主要觀光遊憩據點遊客人數月別統計.csv"
TAIWAN_EAST_COAST = "https://admin.taiwan.net.tw/fapi/AttFile?type=AttFile&id=37569"
HUNAN_REPORTS = {
    2020: "tjfx/tjgb/jjfzgb/202103/t20210316_14837950.html",
    2021: "tjfx/tjgb/jjfzgb/202204/t20220406_22730019.html",
    2022: "tjfx/tjgb/jjfzgb/202303/t20230323_29289710.html",
    2023: "tjfx/tjgb/jjfzgb/202403/t20240322_33260459.html",
    2024: "tjgz/tjyw/sjyw/202503/t20250321_33619135.html",
    2025: "tpxw/202603/t20260325_33940711.html",
}
# First day and duration in the State Council holiday notices. A merged holiday uses 国庆.
HOLIDAY_NAMES = ("元旦", "春节", "清明", "五一", "端午", "中秋", "国庆")
HOLIDAY_DATES = {
    2020: ("01-01/1", None, "04-04/3", "05-01/5", "06-25/3", None, "10-01/8"),
    2021: ("01-01/3", "02-11/7", "04-03/3", "05-01/5", "06-12/3", "09-19/3", "10-01/7"),
    2022: ("01-01/3", "01-31/7", "04-03/3", "04-30/5", "06-03/3", "09-10/3", "10-01/7"),
    2023: ("2022-12-31/3", "01-21/7", "04-05/1", "04-29/5", "06-22/3", None, "09-29/8"),
    2024: ("2023-12-30/3", "02-10/8", "04-04/3", "05-01/5", "06-08/3", "09-15/3", "10-01/7"),
    2025: ("01-01/1", "01-28/8", "04-04/3", "05-01/5", "05-31/3", None, "10-01/8"),
    2026: ("01-01/3", "02-15/9", "04-04/3", "05-01/5", "06-19/3", "09-25/3", "10-01/7"),
}
HOLIDAY_ARCHIVE = (
    ("清明", "202004/t20200408_852373.html", "whzx/zsdw/zglyyjy/"),
    ("五一", "202005/t20200505_852977.htm", "whzx/whyw/"),
    ("清明", "202104/t20210405_923536.htm", "whzx/whyw/"),
    ("五一", "202105/t20210505_924179.htm", "whzx/whyw/"),
    ("端午", "202106/t20210614_925202.htm", "whzx/whyw/"),
    ("春节", "202202/t20220206_930856.html", "wlbphone/wlbydd/xxfb/jiaodianxinwen/"),
    ("清明", "202204/t20220405_932287.htm", "whzx/whyw/"),
    ("五一", "202205/t20220504_932779.htm", "whzx/whyw/"),
    ("端午", "202206/t20220605_933339.htm", "whzx/whyw/"),
    ("中秋", "202209/t20220912_935902.htm", "whzx/whyw/"),
    ("国庆", "202210/t20221007_936291.html", "wlbphone/wlbydd/xxfb/jiaodianxinwen/"),
    ("春节", "202402/t20240218_951325.html", "wlbphone/wlbydd/xxfb/jiaodianxinwen/"),
    ("春节", "202502/t20250205_958229.htm", "whzx/whyw/"),
    ("元旦", "202601/t20260104_963990.htm", "whzx/whyw/"),
)
HUNAN_CITY_CODES = {
    "长沙市": "430100", "株洲市": "430200", "湘潭市": "430300", "衡阳市": "430400",
    "邵阳市": "430500", "岳阳市": "430600", "常德市": "430700", "张家界市": "430800",
    "益阳市": "430900", "郴州市": "431000", "永州市": "431100", "怀化市": "431200",
    "娄底市": "431300", "湘西自治州": "433100", "湘西州": "433100", "湘西土家族苗族自治州": "433100",
}
VISITOR_VALUE = r"([\d,.]+)(亿|万)?(?:人次)?"
MONEY_VALUE = r"([\d,.]+)(万亿|亿|万)?元"
DOMESTIC_VISITORS = r"国内(?:居民|游客)?(?:旅游|出游)(?:总?(?:人数|人次)|者|游客)?(?:为|达|共|接待|出游)*" + VISITOR_VALUE
DOMESTIC_EXPENSES = (
    r"国内(?:居民|游客)?(?:旅游|出游)(?:收入(?:[（(]旅游总(?:消费|花费)[）)])?|(?:总)?(?:消费|花费))(?:为|达|共)?" + MONEY_VALUE
)
NUMBER_UNITS = {None: 1, "万": 10000, "亿": 100000000, "万亿": 1000000000000}
MUNICIPALITIES = {"110000", "120000", "310000", "500000"}


def economic_region(level, code, name):
    labels = {"city": "城市", "province": "省级地区", "country": "全国"}
    return {
        "entity_id": f"tourism:{level}-{code}" if level != "country" else "tourism:china",
        "name": name,
        "category": labels[level],
        "city": name if level == "city" else None,
    }


def region_level(code):
    if code == "0":
        return "country"
    return "province" if code.endswith("0000") and code not in MUNICIPALITIES else "city"


def baidu_names(client):
    client_response = client.get(BAIDU_MAP)
    client_response.raise_for_status()
    catalog = re.search(r'全国\|0,北京\|110000[^"]*', client_response.text)
    if not catalog:
        raise ValueError("百度迁徙页面未提供预期的区划名录")
    names = {}
    for entry in catalog[0].split(","):
        name, code = entry.rsplit("|", 1)
        if code == "0" or (code.isdigit() and len(code) == 6):
            names.setdefault(code, name)
    return names


def baidu_history(store, client):
    source = "baiduqianxi"
    names = baidu_names(client)
    start = store.start.strftime("%Y%m%d")
    end = store.end.strftime("%Y%m%d")
    # The Baidu map exposes these historical date windows in addition to its live curve.
    windows = (None, ("20200922", "20210118"))
    pending = [
        (code, name, window, f"{code}:{window or 'live'}:{start}:{end}")
        for code, name in names.items()
        if code not in {"810000", "820000"}
        for window in windows
    ]
    pending = [item for item in pending if not store.is_done(CATEGORY, source, item[3])]

    def fetch(item):
        code, name, window, key = item
        level = region_level(code)
        params = {"dt": level, "id": code, "type": "move_in"}
        if window:
            params.update(startDate=window[0], endDate=window[1])
        try:
            response = client.get(BAIDU_MIGRATION, params=params)
            response.raise_for_status()
            payload = response.json()
            if payload["errno"] != 0:
                print(f"{source} {code} {window}: 接口错误 {payload['errno']}", flush=True)
                return None, (), False
            series = payload["data"]["list"]
            region = economic_region(level, code, name)
            observations = [
                {**region, "date": date.fromisoformat(day), "migration_in": value}
                for day, value in series.items()
                if start <= day <= end and isinstance(value, (float, int)) and not isinstance(value, bool)
            ] if isinstance(series, dict) else []
            return key, observations, False
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            print(f"{source} {code} {window}: {status or type(exc).__name__}", flush=True)
            return None, (), status in {403, 429}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(pending), 40):
            rows, keys, paused = [], [], False
            for key, observations, blocked in pool.map(fetch, pending[offset: offset + 40]):
                if key:
                    keys.append(key)
                    rows.extend(observations)
                paused |= blocked
            count = store.write(CATEGORY, source, "daily", rows)
            store.mark_done(CATEGORY, source, keys)
            print(f"{source}: {count:,} 行，完成 {offset + len(keys):,}/{len(pending):,} 批", flush=True)
            if paused:
                print(f"{source}: 上游限流或拒绝，保留待续批次", flush=True)
                break


def archive_indices(store, client):
    source = "baiduqianxi_harvard"
    archive_files = {"3828843": "migration_in", "3828847": "travel_activity"}
    pending = [
        (file_id, field) for file_id, field in archive_files.items()
        if not store.is_done(CATEGORY, source, file_id)
    ]
    if not pending:
        return
    names = baidu_names(client)
    with client.stream("GET", DATAVERSE + "3780951") as response:
        response.raise_for_status()
        response.encoding = "utf-8-sig"
        for record in csv.DictReader(response.iter_lines(), delimiter="\t"):
            names[record["GbCity"] + "00"] = record["City_CH"]
            names.setdefault(record["GbProv"] + "0000", record["Prov_CH"])

    for file_id, field in pending:
        # The two archives describe different measurements. Preserve both on overlapping city-days.
        source_name = source if field == "migration_in" else "baiduqianxi_harvard_intra"
        with client.stream("GET", DATAVERSE + file_id) as response:
            response.raise_for_status()
            response.encoding = "utf-8-sig"
            batch = []
            count = 0
            for record in csv.DictReader(response.iter_lines(), delimiter="\t"):
                native_name, code = record.pop("GbCity_EN").rsplit("_", 1)
                region = economic_region(region_level(code), code, names.get(code) or native_name)
                for day, value in record.items():
                    if value and value.strip().lower() not in {"na", "nan", "-", "null"}:
                        batch.append({**region, "date": date.fromisoformat(day), field: float(value)})
                if len(batch) >= 24000:
                    count += store.write(CATEGORY, source_name, "daily", batch)
                    batch.clear()
            count += store.write(CATEGORY, source_name, "daily", batch)
        store.mark_done(CATEGORY, source, [file_id])
        print(f"{source_name}: {count:,} 行", flush=True)


def hong_kong_daily(store, client):
    source = "hk_immd"
    key = store.end.isoformat()
    if store.is_done(CATEGORY, source, key):
        return
    region = economic_region("city", "810000", "香港特别行政区")
    totals = {}
    with client.stream("GET", HK_IMMD_CSV) as response:
        response.raise_for_status()
        response.encoding = "utf-8-sig"
        for item in csv.DictReader(response.iter_lines()):
            if item["Arrival / Departure"] != "Arrival":
                continue
            observed = datetime.strptime(item["Date"], "%d-%m-%Y").date()
            if store.start <= observed <= store.end:
                visitors = int(item["Mainland Visitors"]) + int(item["Other Visitors"])
                totals[observed] = totals.get(observed, 0) + visitors
    count = store.write(CATEGORY, source, "daily", (
        {**region, "date": observed, "visitor_count": value} for observed, value in totals.items()
    ))
    if count:
        store.mark_done(CATEGORY, source, [key])
    print(f"{source}: {count:,} 行", flush=True)


def complete_period(store, observed, months):
    end = date(observed.year + (observed.month - 1 + months) // 12,
               (observed.month - 1 + months) % 12 + 1, 1) - timedelta(days=1)
    return store.start <= observed and end <= store.end


def hong_kong_statistics(store, client):
    source = "hk_censtatd"
    region = economic_region("city", "810000", "香港特别行政区")
    arrival_records, spending = {}, defaultdict(dict)
    key = f"{store.start}:{store.end}"
    if store.is_done(CATEGORY, source, key):
        return
    for table in ("650-80001", "650-80003"):
        response = client.get(HK_CENSTATD_API, params={"id": table, "lang": "en", "full_series": 1})
        response.raise_for_status()
        for entry in response.json()["dataSet"]:
            value = entry["figure"]
            if entry["REGION"] or not isinstance(value, (int, float)):
                continue
            period = entry["period"]
            observed = date(int(period[:4]), 1 if entry["freq"] == "Y" else int(period[4:6]), 1)
            if entry["sv"] == "VIS_ARR":
                arrival_records[observed, entry["freq"]] = int(value)
            elif entry["sv"] == "DEST_EXP":
                spending[observed][entry["VISTYPE"]] = value

    for period, frequency, months in (("Y", "yearly", 12), ("M", "monthly", 1)):
        rows = []
        for (observed, freq), visitors in arrival_records.items():
            if period != freq or not complete_period(store, observed, months):
                continue
            expenses = spending.get(observed, {})
            revenue = sum(expenses.values()) * 1_000_000 if freq == "Y" and set(expenses) == {1, 2} else None
            rows.append({**region, "date": observed, "visitor_count": visitors, "revenue": revenue})
        print(f"{source}/{frequency}: {store.write(CATEGORY, source, frequency, rows):,} 行", flush=True)
    if arrival_records:
        store.mark_done(CATEGORY, source, [key])


def macao_statistics(store, client):
    source = "macao_tourism"
    region = economic_region("city", "820000", "澳门特别行政区")
    for period, frequency, months in (("M", "monthly", 1), ("Q", "quarterly", 3), ("Y", "yearly", 12)):
        key = f"{frequency}:{store.start}:{store.end}"
        if store.is_done(CATEGORY, source, key):
            continue
        start = ((store.start.year - 1999) * 12 + store.start.month - 1) // months + 1
        end = ((store.end.year - 1999) * 12 + store.end.month - 1) // months + 1
        url = f"{MACAO_VISITORS}?periodtype={period}&start={start}&end={end}&csv&lang=E"
        with client.stream("GET", url) as response:
            response.raise_for_status()
            response.encoding = "utf-8-sig"
            rows = []
            for entry in csv.DictReader(response.iter_lines()):
                if entry["Source Markets"] != "Total" or not entry["Total"].isdigit():
                    continue
                month = int(entry["Month"]) if period == "M" else 1
                if period == "Q":
                    month = 3 * (int(entry["Quarter"]) - 1) + 1
                observed = date(int(entry["Year"]), month, 1)
                if complete_period(store, observed, months):
                    rows.append({**region, "date": observed, "visitor_count": int(entry["Total"])})
        count = store.write(CATEGORY, source, frequency, rows)
        if count:
            store.mark_done(CATEGORY, source, [key])
        print(f"{source}/{frequency}: {count:,} 行", flush=True)


def page_text(markup):
    markup = re.sub(r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>", "", markup, flags=re.S | re.I)
    return re.sub(r"\s+", "", unescape(re.sub(r"<[^>]+>", "", markup)))


def links(markup, url):
    for href, label in re.findall(r"""<a\b[^>]*?\bhref=['"]([^'"]+)['"][^>]*>(.*?)</a>""", markup, re.S | re.I):
        yield urljoin(url, unescape(href)), page_text(label)


def scalar(match):
    if match:
        value, unit = match.groups()[-2:]
        return Decimal(value.replace(",", "")) * NUMBER_UNITS[unit]
    return None


def observed_value(text, pattern, numeric_type):
    value = scalar(re.search(pattern, text))
    return numeric_type(value) if value is not None else None


def mct_catalog(client, pages):
    for page in range(pages):
        url = MCT_STATISTICS + (f"_{page}" if page else "") + ".html"
        response = client.get(url)
        response.raise_for_status()
        yield from links(response.text, url)


def mct_national(store, client):
    source = "mct_domestic_survey"
    run_key = f"release-observations:{store.start}:{store.end}"
    if store.is_done(CATEGORY, source, run_key):
        return
    reports, scenic_reports = {}, {}
    for article, title in mct_catalog(client, 5):
        if re.fullmatch(r"20\d{2}年(?:度|一季度|上半年|前三季度)?国内(?:居民出游|旅游市场|旅游|出游)数据情况", title):
            reports[article] = title
        if re.search(r"20\d{2}年文化和旅游发展统计公报", title):
            scenic_reports[article] = title

    region = economic_region("country", "0", "全国")
    annual, quarterly, half_year, first_three, scenic = {}, {}, {}, {}, {}
    quarter_labels = {"一": 1, "二": 4, "三": 7, "四": 10}
    # Read older releases first so the published quarterly breakdown can fill their gaps.
    for article, title in reversed(reports.items()):
        year = int(title[:4])
        months = 3 if "一季度" in title else 6 if "上半年" in title else 9 if "前三季度" in title else 12
        observed = date(year, 1, 1)
        if not complete_period(store, observed, months):
            continue
        response = client.get(article)
        response.raise_for_status()
        text = page_text(response.text)
        # Published headline values exclude urban/rural components and growth rates.
        visitor_count = observed_value(text, DOMESTIC_VISITORS, int)
        revenue = observed_value(text, DOMESTIC_EXPENSES, float)
        if visitor_count is None and revenue is None:
            print(f"{source}: 未提取到全国合计 {title}", flush=True)
        else:
            row = {**region, "date": observed, "visitor_count": visitor_count, "revenue": revenue}
            by_months = {3: quarterly, 6: half_year, 9: first_three, 12: annual}
            if months != 3 or observed not in quarterly:
                by_months[months][observed] = row
            elif revenue is not None:
                quarterly[observed]["revenue"] = revenue

        for match in re.finditer(r"(?<!前)([一二三四])季度" + DOMESTIC_VISITORS, text):
            month = quarter_labels[match[1]]
            quarter_start = date(year, month, 1)
            if complete_period(store, quarter_start, 3):
                row = quarterly.setdefault(quarter_start, {**region, "date": quarter_start})
                row["visitor_count"] = int(scalar(match))

    for article, title in scenic_reports.items():
        year = int(re.search(r"(20\d{2})年", title)[1])
        observed = date(year, 1, 1)
        if not complete_period(store, observed, 12):
            continue
        response = client.get(article)
        response.raise_for_status()
        text = page_text(response.text)
        coverage = re.search(r"全国(?:共有|拥有|共)?A级旅游景区\d[\d,.]*个[^。]{0,125}(?:全年)?接待游客" + VISITOR_VALUE, text)
        if coverage:
            tail = text[coverage.end(): coverage.end() + 45]
            revenue = observed_value(tail, r"(?:旅游)?总收入" + MONEY_VALUE, float)
            scenic[observed] = {
                "entity_id": "tourism:china-a-scenic",
                "name": "全国A级旅游景区",
                "category": "A级景区总体",
                "date": observed,
                "visitor_count": int(scalar(coverage)),
                "revenue": revenue,
            }

    for dataset, frequency, rows in (
        (source, "yearly", annual),
        (source, "quarterly", quarterly),
        ("mct_domestic_h1", "irregular", half_year),
        ("mct_domestic_q1_q3", "irregular", first_three),
        ("mct_a_scenic", "yearly", scenic),
    ):
        print(f"{dataset}/{frequency}: {store.write(CATEGORY, dataset, frequency, rows.values()):,} 行", flush=True)
    if annual and quarterly:
        store.mark_done(CATEGORY, source, [run_key])


def agency_table(data, observed):
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(io.BytesIO(data)) as doc:
        root = ElementTree.fromstring(doc.read("word/document.xml"))
    organized, received = [], []
    for row in root.findall(".//w:tr", namespace):
        cells = ["".join(cell.itertext()).strip() for cell in row.findall("w:tc", namespace)]
        if len(cells) != 6:
            continue
        name, code, organized_value, received_value, _, _ = cells
        if not re.fullmatch(r"\d{2}", code):
            continue
        if code == "10" and name == "全国合计":
            region = economic_region("country", "0", "全国")
        elif "兵团" in name:
            region = {"entity_id": "tourism:xpcc", "name": "新疆生产建设兵团", "category": "兵团辖区"}
        elif 11 <= int(code) <= 65:
            region_code = code + "0000"
            region = economic_region(region_level(region_code), region_code, name)
        else:
            continue
        for value, output in ((organized_value, organized), (received_value, received)):
            value = value.replace(",", "")
            if value.isdigit():
                output.append({**region, "date": observed, "visitor_count": int(value)})
    return organized, received


def mct_agencies(store, client):
    source = "mct_travel_agency"
    quarter_months = {"一": 1, "二": 4, "三": 7, "四": 10}
    reports = {}
    for article, title in mct_catalog(client, 6):
        period = re.search(r"(20\d{2})年(?:第?([一二三四])季度|度)?全国旅行社统计调查报告", title)
        if period:
            observed = date(int(period[1]), quarter_months[period[2]] if period[2] else 1, 1)
            months = 3 if period[2] else 12
            if complete_period(store, observed, months):
                reports.setdefault((observed, months), article)

    for (observed, months), article in sorted(reports.items()):
        if store.is_done(CATEGORY, source, article):
            continue
        try:
            response = client.get(article)
            response.raise_for_status()
            attachments = [
                href for href, label in links(response.text, article)
                if re.search(r"全国旅行社组织接待国内旅游", label) and href.endswith(".docx")
            ]
            organized, received = [], []
            if attachments:
                document = client.get(attachments[0])
                document.raise_for_status()
                organized, received = agency_table(document.content, observed)
            if not organized and not received:
                published_total = re.search(
                    r"全国旅行社国内旅游组织" + VISITOR_VALUE + r"[^。]{0,120}?接待" + VISITOR_VALUE,
                    page_text(response.text),
                )
                if published_total:
                    region = economic_region("country", "0", "全国")
                    n_organized, u_organized, n_received, u_received = published_total.groups()
                    organized = [{**region, "date": observed,
                                  "visitor_count": int(Decimal(n_organized.replace(",", "")) * NUMBER_UNITS[u_organized])}]
                    received = [{**region, "date": observed,
                                 "visitor_count": int(Decimal(n_received.replace(",", "")) * NUMBER_UNITS[u_received])}]
            frequency = "quarterly" if months == 3 else "yearly"
            if organized or received:
                count_org = store.write(CATEGORY, "mct_agency_organized", frequency, organized)
                count_rec = store.write(CATEGORY, "mct_agency_received", frequency, received)
                store.mark_done(CATEGORY, source, [article])
                print(f"{source}/{frequency} {observed}: 组织 {count_org} 行，接待 {count_rec} 行", flush=True)
            else:
                print(f"{source}/{frequency} {observed}: 未找到可核实的人次数", flush=True)
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            print(f"{source} {observed}: {status}，保留断点", flush=True)


def mct_holidays(store, client):
    source = "mct_holidays"
    archive = [(f"https://www.mct.gov.cn/{directory}{path}", name) for name, path, directory in HOLIDAY_ARCHIVE]
    response = client.get(MCT_NEWS)
    response.raise_for_status()
    for article, title in links(response.text, MCT_NEWS):
        if "假期" not in title or "提示" in title or "部署" in title:
            continue
        # The holiday results begin with the holiday's name and a dated MCT release.
        name = re.search(r"^(?:20\d{2}年)?[“‘]?(国庆|中秋|元旦|春节|清明|五一|劳动|端午)", title)
        if name:
            normalized = "国庆" if "中秋" in title[:16] and "国庆" in title[:16] else name[1]
            archive.append((article, "五一" if normalized == "劳动" else normalized))

    region = economic_region("country", "0", "全国")
    seen = set()
    for article, name in archive:
        day = re.search(r"/t(20\d{6})_", article)
        if not day:
            continue
        announced = date.fromisoformat(day[1])
        window = (HOLIDAY_DATES.get(announced.year) or (None,) * 7)[HOLIDAY_NAMES.index(name)]
        if window is None:
            continue
        observed, duration = window.split("/")
        start = date.fromisoformat(observed if len(observed) == 10 else f"{announced.year}-{observed}")
        end = start + timedelta(days=int(duration) - 1)
        key = f"{announced.year}:{name}"
        if not (store.start <= start <= end <= store.end and end <= announced <= end + timedelta(days=4)):
            continue
        if key in seen or store.is_done(CATEGORY, source, key):
            continue
        try:
            report = client.get(article)
            report.raise_for_status()
            # The bulletin places the nationwide totals together in one results paragraph.
            paragraphs = (
                page_text(paragraph)
                for paragraph in re.split(r"</(?:p|div|font)>", report.text, flags=re.I)
            )
            for text in paragraphs:
                if "同比" not in text and "假期" not in text and "假日" not in text:
                    continue
                visitors = observed_value(text, DOMESTIC_VISITORS, int)
                if visitors is None:
                    visitors = observed_value(text, r"国内旅游接待总人数" + VISITOR_VALUE, int)
                revenue = observed_value(text, DOMESTIC_EXPENSES, float)
                if revenue is None:
                    revenue = observed_value(text, r"实现旅游收入" + MONEY_VALUE, float)
                if visitors is not None and revenue is not None:
                    store.write(CATEGORY, source, "irregular", [
                        {**region, "date": start, "visitor_count": visitors, "revenue": revenue},
                    ])
                    store.mark_done(CATEGORY, source, [key])
                    seen.add(key)
                    print(f"{source} {start} {name}: 1 行", flush=True)
                    break
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            print(f"{source} {start}: {status}，保留断点", flush=True)


def local_tourism(store, client):
    source = "local_tourism_official"
    if not store.is_done(CATEGORY, source, LONGYAN_YEARBOOK):
        try:
            response = client.get(LONGYAN_YEARBOOK)
            response.raise_for_status()
            response.encoding = "gb18030"
            rows = []
            for raw in re.findall(r"<tr\b[^>]*>(.*?)</tr>", response.text, re.I | re.S):
                cells = [page_text(cell) for cell in re.findall(r"<td\b[^>]*>(.*?)</td>", raw, re.I | re.S)]
                if len(cells) >= 6 and re.fullmatch(r"20\d{2}", cells[0]):
                    observed = date(int(cells[0]), 1, 1)
                    if complete_period(store, observed, 12):
                        rows.append({
                            **economic_region("city", "350800", "龙岩市"),
                            "date": observed,
                            "visitor_count": int(Decimal(cells[2]) * 10000),
                            "revenue": float(Decimal(cells[5]) * 100000000),
                        })
            count = store.write(CATEGORY, source, "yearly", rows)
            if count:
                store.mark_done(CATEGORY, source, [LONGYAN_YEARBOOK])
            print(f"{source}/龙岩: {count} 行", flush=True)
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            print(f"{source}/龙岩: {status}，保留断点", flush=True)

    region = economic_region("province", "430000", "湖南省")
    for year, page in HUNAN_REPORTS.items():
        observed = date(year, 1, 1)
        if not complete_period(store, observed, 12) or store.is_done(CATEGORY, source, page):
            continue
        try:
            response = client.get(HUNAN_STATISTICS + page)
            response.raise_for_status()
            text = page_text(response.text)
            visitors = observed_value(text, r"全年(?:接待)?国内(?:游客|旅游)(?:人数|人次)?" + VISITOR_VALUE, int)
            revenue = observed_value(text, r"国内(?:旅游收入|游客总花费)" + MONEY_VALUE, float)
            if visitors is not None or revenue is not None:
                store.write(CATEGORY, source, "yearly", [
                    {**region, "date": observed, "visitor_count": visitors, "revenue": revenue},
                ])
                store.mark_done(CATEGORY, source, [page])
                print(f"{source}/湖南 {year}: 1 行", flush=True)
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            print(f"{source}/湖南 {year}: {status}，保留断点", flush=True)


def hunan_city_tourism(store, client):
    source = "hunan_city_bulletins"
    reports = {}
    for page in range(7):
        suffix = f"_{page}" if page else ""
        catalog_url = f"https://tjj.hunan.gov.cn/tjfx/tjgb/szgb/index{suffix}.html"
        try:
            catalog = client.get(catalog_url)
            catalog.raise_for_status()
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            print(f"{source} 目录第 {page + 1} 页: {status}", flush=True)
            continue
        for url, title in links(catalog.text, catalog_url):
            match = re.fullmatch(r"(.+?)(20\d{2})年国民经济和社会发展统计公报", title)
            if not match or match[1] not in HUNAN_CITY_CODES:
                continue
            observed = date(int(match[2]), 1, 1)
            code = HUNAN_CITY_CODES[match[1]]
            if complete_period(store, observed, 12):
                name = "湘西土家族苗族自治州" if code == "433100" else match[1]
                reports.setdefault((code, observed), (url, name))
    for (code, observed), (url, name) in sorted(reports.items()):
        if store.is_done(CATEGORY, source, url):
            continue
        try:
            article = client.get(url)
            article.raise_for_status()
            text = page_text(article.text)
            region = economic_region("city", code, name)
            local_count = r"(?:全年|全市|全州)?(?:共|累计)?接待"
            observations = (
                ("hunan_city_domestic",
                 local_count + r"国内(?:旅游人次|旅游人数|游客人数|游客)" + VISITOR_VALUE,
                 r"国内(?:旅游收入|游客(?:出游)?(?:总)?花费)" + MONEY_VALUE),
                ("hunan_city_total",
                 local_count + r"(?:国内外游客|旅游者总人数|游客总人次|游客总量)" + VISITOR_VALUE,
                 r"(?:旅游总收入|国内外游客(?:出游)?总花费|旅游总花费)" + MONEY_VALUE),
            )
            found = False
            for partition, count_pattern, revenue_pattern in observations:
                visitor_count = observed_value(text, count_pattern, int)
                revenue = observed_value(text, revenue_pattern, float)
                if visitor_count is not None or revenue is not None:
                    store.write(CATEGORY, partition, "yearly", [
                        {**region, "date": observed, "visitor_count": visitor_count, "revenue": revenue},
                    ])
                    print(f"{partition} {name} {observed.year}: 1 行", flush=True)
                    found = True
            if found:
                store.mark_done(CATEGORY, source, [url])
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            print(f"{source} {name} {observed.year}: {status}，保留断点", flush=True)


def taiwan_scenic(store, client):
    source = "taiwan_tourism_scenic"
    key = f"{store.start}:{store.end}"
    if store.is_done(CATEGORY, source, key):
        return
    batch, count = [], 0
    with client.stream("GET", TAIWAN_SCENIC_CSV) as response:
        response.raise_for_status()
        response.encoding = "utf-8-sig"
        for entry in csv.DictReader(response.iter_lines()):
            year = int(entry["年別"])
            if not store.start.year <= year <= store.end.year:
                continue
            area, site, detail = (entry[field].strip() for field in ("縣市別", "觀光遊憩區", "細分"))
            if not site:
                continue
            local_key = blake2s(f"{area}\0{site}\0{detail}".encode(), digest_size=8).hexdigest()
            place = {
                "entity_id": f"tourism:tw-scenic-{local_key}",
                "name": f"{site}／{detail}" if detail else site,
                "category": entry["類型"],
                "city": entry["縣市"] or None,
            }
            for month in range(1, 13):
                observed = date(year, month, 1)
                raw = (entry[f"{month}月"] or "").strip().replace(",", "")
                if raw.isdigit() and complete_period(store, observed, 1):
                    batch.append({**place, "date": observed, "visitor_count": int(raw)})
            if len(batch) >= 12000:
                count += store.write(CATEGORY, source, "monthly", batch)
                batch.clear()
    count += store.write(CATEGORY, source, "monthly", batch)
    if count:
        store.mark_done(CATEGORY, source, [key])
    print(f"{source}: {count:,} 行", flush=True)


def taiwan_east_coast(store, client):
    source = "taiwan_east_coast"
    if store.is_done(CATEGORY, source, TAIWAN_EAST_COAST):
        return
    response = client.get(TAIWAN_EAST_COAST)
    response.raise_for_status()
    with ZipFile(io.BytesIO(response.content)) as workbook:
        root = ElementTree.fromstring(workbook.read("content.xml"))
    table_ns = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
    with store.connect() as connection:
        reference = connection.execute("""
            SELECT DISTINCT entity_id, name, city
            FROM tourism
            WHERE source = 'taiwan_tourism_scenic' AND city IN ('臺東縣', '花蓮縣')
        """).fetchall()
    matches = defaultdict(set)
    for entity_id, name, city in reference:
        matches[name.split("／")[-1]].add((entity_id, city))
    rows = []
    for sheet in root.iter(table_ns + "table"):
        name = sheet.get(table_ns + "name", "")
        years = {}
        identity = matches[name]
        if len(identity) == 1:
            entity_id, city = next(iter(identity))
        else:
            code = blake2s(name.encode(), digest_size=8).hexdigest()
            entity_id, city = f"tourism:tw-east-coast-{code}", None
        for table_row in sheet.findall(table_ns + "table-row"):
            cells = []
            for cell in table_row:
                value = "".join(cell.itertext()).strip().replace(",", "")
                repeat = int(cell.get(table_ns + "number-columns-repeated", 1))
                cells.extend([value] * min(repeat, 65 - len(cells)))
                if len(cells) >= 65:
                    break
            if not cells:
                continue
            if cells[0] == "年":
                years = {
                    column: int(year) + 1911 for column, year in enumerate(cells)
                    if year.isdigit() and store.start.year <= int(year) + 1911 <= store.end.year
                }
            elif cells[0].isdigit() and 1 <= int(cells[0]) <= 12:
                for column, year in years.items():
                    observed = date(year, int(cells[0]), 1)
                    if column < len(cells) and cells[column].isdigit() and complete_period(store, observed, 1):
                        rows.append({
                            "entity_id": entity_id,
                            "name": "东部海岸国家风景区合计" if name == "各年月總遊客量" else name,
                            "category": "景区合计" if name == "各年月總遊客量" else "景区",
                            "city": city,
                            "date": observed,
                            "visitor_count": int(cells[column]),
                        })
    count = store.write(CATEGORY, source, "monthly", rows)
    if count:
        store.mark_done(CATEGORY, source, [TAIWAN_EAST_COAST])
    print(f"{source}: {count:,} 行", flush=True)


def collect(store, sources):
    tasks = {
        "baiduqianxi": baidu_history,
        "baiduqianxi_harvard": archive_indices,
        "hk_immd": hong_kong_daily,
        "hk_censtatd": hong_kong_statistics,
        "macao_tourism": macao_statistics,
        "mct_domestic_survey": mct_national,
        "mct_travel_agency": mct_agencies,
        "mct_holidays": mct_holidays,
        "local_tourism_official": local_tourism,
        "hunan_city_bulletins": hunan_city_tourism,
        "taiwan_tourism_scenic": taiwan_scenic,
        "taiwan_east_coast": taiwan_east_coast,
    }
    if sources and sources - tasks.keys():
        raise ValueError(f"未知旅游数据源：{', '.join(sorted(sources - tasks.keys()))}")
    with httpx.Client(timeout=20, follow_redirects=True) as client:
        for source, task in tasks.items():
            if sources is None or source in sources:
                try:
                    task(store, client)
                except httpx.HTTPStatusError as exc:
                    print(f"{source}: HTTP {exc.response.status_code}，保留断点", flush=True)
                except (httpx.RequestError, ValueError, KeyError) as exc:
                    print(f"{source}: {type(exc).__name__} {exc}", flush=True)
