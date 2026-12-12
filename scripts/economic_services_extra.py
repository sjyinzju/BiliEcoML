"""Transport Ministry city and province passenger counts, in reported units."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from io import BytesIO
import os
import re
import shutil
import subprocess
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import httpx
from openpyxl import load_workbook
from pypdf import PdfReader


CATEGORY = "services"
MOT_URBAN = "https://www.mot.gov.cn/shuju/tongjishuju/chengshikeyun/"
CAMET_URBAN_INDEX = "https://infosharingp2-oss.camet.org.cn/u/cms/www/202307/19155102nazo.pdf"
MUNICIPALITIES = {"北京", "天津", "上海", "重庆"}
MODE_NAMES = {
    "urban-bus": "公共汽电车客运", "metro": "城市轨道交通", "urban-taxi": "出租汽车客运",
}


def report_dates(store, client):
    from scripts.economic_services import archive_links

    center, provinces = {}, {}
    for title, url in archive_links(client, MOT_URBAN, 3):
        pattern = r"(20\d{2})年(?:(?:1[—－–~-])?(\d{1,2})月份?)?(中心城市|全国城市)客运量"
        if match := re.match(pattern, title):
            observed = date(int(match[1]), int(match[2] or "12"), 1)
            if store.start.year <= observed.year <= store.end.year:
                target = center if match[3] == "中心城市" else provinces
                target[observed] = url
    if store.start.year <= 2023 and store.end.year >= 2020:
        reply = client.get(CAMET_URBAN_INDEX)
        reply.raise_for_status()
        pdf = PdfReader(BytesIO(reply.content))
        for page in pdf.pages:
            text = page.extract_text()
            years = re.findall(r"(?m)^(20\d{2})\s*年\s*$", text)
            if len(years) != 1:
                continue
            year = int(years[0])
            if not store.start.year <= year <= min(store.end.year, 2022):
                continue
            for month, url in re.findall(r"(?m)^(\d{1,2})\s*月\s*(https?://[^\s]+\.html)", text):
                center.setdefault(date(year, int(month), 1), url.replace("http://", "https://", 1))
    source = store.tables[CATEGORY]["sources"]["mot_province_urban"]
    provinces.update({date.fromisoformat(day): url for day, url in source.get("attachments", {}).items()
                      if store.start.year <= date.fromisoformat(day).year <= store.end.year})
    return center, provinces


def public_bytes(client, url):
    try:
        response = client.get(url)
        response.raise_for_status()
        return response.content
    except httpx.TransportError:
        curl = shutil.which("curl.exe") or shutil.which("curl")
        if curl is None:
            raise
        result = subprocess.run([curl, "-4", "-fLsS", "--connect-timeout", "8", "--max-time", "15", "-A", "Mozilla/5.0", url],
                                capture_output=True, timeout=20)
        if result.returncode:
            raise
        return result.stdout


def asset(client, url, extensions):
    from scripts.economic_services import links

    if url.lower().endswith(extensions):
        return public_bytes(client, url)

    try:
        response = client.get(url)
    except httpx.TransportError:
        response = client.get(url)
    response.raise_for_status()
    options = {href: title for title, href in links(response) if href.lower().endswith(extensions)}
    primary = {href: title for href, title in options.items() if re.search(r"[（(]一[）)]|一\.pdf", title)}
    if primary:
        options = primary
    if len(options) != 1:
        raise ValueError(f"预期一个统计附件，发现 {len(options)} 个 {url}")
    target = next(iter(options))
    return public_bytes(client, target)


def regional_row(region, code, mode, observed, value, province=False):
    suffix = f"province-{code}" if province and region not in MUNICIPALITIES else code
    label = MODE_NAMES[mode]
    return {
        "entity_id": f"services:{mode}-{suffix}", "name": f"{region}{label}",
        "category": ("省级" if province and region not in MUNICIPALITIES else "") + label,
        "city": region if (not province or region in MUNICIPALITIES) else None,
        "date": observed, "visitor_count": int(round(value * 10000)),
    }


def read_province_report(client, url):
    from scripts.economic_services import PROVINCE_CODES, normalize_region, number

    content = asset(client, url, (".xlsx", ".pdf"))
    if content.startswith(b"%PDF"):
        return province_pdf(content)
    book = load_workbook(BytesIO(content), data_only=True, read_only=True)
    try:
        sheet = book.active
        if sheet.title != "全国城市客运量":
            raise ValueError("附件表名与全国城市客运量不一致")
        values = list(sheet.values)
        header_index, header = next((i, row) for i, row in enumerate(values[:12])
                                    if normalize_region(row[0]) in {"地区", "地域"})
        scope = values[header_index + 1]
        positions = {}
        for i, label in enumerate(header):
            label = str(label or "")
            if "自年初" not in str(scope[i] or ""):
                continue
            if "轨道交通" in label:
                positions["metro"] = i
            elif "汽电车" in label:
                positions["urban-bus"] = i
            elif "出租汽车" in label:
                positions["urban-taxi"] = i
        if set(positions) != MODE_NAMES.keys() or not any("万人" in str(c) for row in values[:header_index] for c in row):
            raise ValueError("累计列或万人次单位缺失")
        results, total = {}, None
        for row in values[header_index + 2:]:
            region = normalize_region(row[0])
            region = re.sub(r"(?:壮族|回族|维吾尔)?自治区$", "", region)
            if region == "新疆生产建设兵团":
                region = "新疆兵团"
            amounts = {mode: number(row[index]) for mode, index in positions.items()}
            if region in {"总计", "合计", "全国"}:
                total = amounts
            elif region in PROVINCE_CODES:
                results[region] = amounts
        if len(results) < 31 or total is None:
            raise ValueError(f"全国附表只识别 {len(results)} 个地区")
        for mode, amount in total.items():
            calculated = sum((row[mode] or 0) for row in results.values())
            if amount is None or abs(calculated - amount) > max(Decimal("0.5"), amount * Decimal("0.00001")):
                raise ValueError(f"{mode} 地区汇总与附表合计不符")
        return results
    finally:
        book.close()


def collect_provinces(store, client, reports):
    from scripts.economic_services import PROVINCE_CODES

    source = "mot_province_urban"
    relevant = [(day, url) for day, url in sorted(reports.items())
                if 2024 <= day.year and day <= store.end and day.month >= 2]
    def download(item):
        day, url = item
        try:
            return day, read_province_report(client, url)
        except (httpx.HTTPError, ValueError, StopIteration) as exc:
            print(f"{source} {day}：{exc}", flush=True)
            return day, {}

    for year in sorted({day.year for day, _ in relevant}):
        if store.years and year not in store.years:
            continue
        targets = [(day, url) for day, url in relevant if day.year == year]
        missing = [(day, url) for day, url in targets
                   if not store.is_done(CATEGORY, source, str(day))]
        prerequisites = {date(day.year, day.month - 1, 1) for day, _ in missing if day.month > 2}
        select = [item for item in targets if item in missing or item[0] in prerequisites]
        with ThreadPoolExecutor(max_workers=2) as pool:
            totals = dict(pool.map(download, select))
        for day, _ in missing:
            now = totals[day]
            if not now:
                continue
            if day.month == 2:
                rows = [regional_row(region, PROVINCE_CODES[region], mode, date(year, 1, 1), amount, True)
                        for region, modes in now.items() for mode, amount in modes.items() if amount is not None]
                written = store.write(CATEGORY, "mot_province_urban_jan_feb", "irregular", rows)
            else:
                prior = totals.get(date(year, day.month - 1, 1), {})
                if not prior:
                    continue
                rows = []
                revised = 0
                for region, modes in now.items():
                    for mode, amount in modes.items():
                        last = prior.get(region, {}).get(mode)
                        if amount is None or last is None:
                            continue
                        if amount < last:
                            revised += 1
                            continue
                        rows.append(regional_row(region, PROVINCE_CODES[region], mode, day, amount - last, True))
                if revised:
                    print(f"{source} {day} 累计量下修的 {revised} 项留空", flush=True)
                written = store.write(CATEGORY, source, "monthly", rows)
            if rows:
                store.mark_done(CATEGORY, source, [str(day)])
            print(f"{source} {day} 写入 {written} 条", flush=True)


def center_pdf_rows(content, observed):
    from scripts.economic_services import CITY_CODES

    reader = PdfReader(BytesIO(content))
    text = reader.pages[0].extract_text(extraction_mode="layout")
    if not all(label in text for label in ("中心城市", "本月", "轨道交通", "万")):
        raise ValueError("中心城市客运附件的表名、单位或本月列无法确认")
    rows = {}
    token = r"-?\d[\d,]*(?:\.\d+)?|[—–-]"
    for line in text.splitlines():
        match = re.fullmatch(r"\s*([\u3400-\u9fff][\u3400-\u9fff ]{1,20})\s+([0-9.,\s—–%\-]+)\s*", line)
        if not match:
            continue
        city = match[1].replace(" ", "")
        if city not in CITY_CODES:
            continue
        tokens = re.findall(token, match[2])
        if len(tokens) not in (6, 9):
            continue
        for i, mode in ((4, "urban-bus"), (7, "metro")):
            if i < len(tokens) and re.fullmatch(r"\d[\d,]*(?:\.\d+)?", tokens[i]):
                rows[city, mode] = regional_row(city, CITY_CODES[city], mode, observed,
                                                Decimal(tokens[i].replace(",", "")))
    if len({city for city, mode in rows if mode == "urban-bus"}) < 32:
        raise ValueError(f"中心城市全表只识别 {len(rows)} 项")
    return list(rows.values())


def collect_centers(store, client, reports):
    source = "mot_center_urban"
    for day, url in sorted(reports.items()):
        if not store.start <= day <= store.end or store.is_done(CATEGORY, source, str(day)):
            continue
        try:
            rows = center_pdf_rows(asset(client, url, (".pdf",)), day)
            written = store.write(CATEGORY, source, "monthly", rows)
        except (httpx.HTTPError, ValueError) as exc:
            print(f"{source} {day}：{exc}", flush=True)
            continue
        store.mark_done(CATEGORY, source, [str(day)])
        print(f"{source} {day} 写入 {written} 条", flush=True)


def collect(store, client, sources):
    additions = {
        "camet_holiday_rail": collect_holiday_rail,
        "nbs_provincial_services": collect_nbs_provincial_services,
        "metro_mot_city_monthly": collect_mot_city_charts,
        "shanghai_catering_monthly": shanghai_catering,
        "beijing_key_hotels": beijing_hotels,
    }
    for source, handler in additions.items():
        if sources is None or source in sources:
            try:
                handler(store, client)
            except (httpx.HTTPError, ValueError, OSError, subprocess.SubprocessError) as exc:
                print(f"{source}：{exc}", flush=True)
    if not sources or "shenzhen_catering_annual" in sources:
        shenzhen_catering(store, client)
    if not sources or "camet_city_rail" in sources:
        collect_camet(store, client)
    if sources and not {"mot_center_urban", "mot_province_urban"} & sources:
        return
    center, provinces = report_dates(store, client)
    if sources is None or "mot_province_urban" in sources:
        collect_provinces(store, client, provinces)
    if sources is None or "mot_center_urban" in sources:
        collect_centers(store, client, center)

CAMET_ANNUAL = {
    2021: "https://www.camet.org.cn/xytj/tjxx/9944.shtml",
    2022: "https://www.camet.org.cn/xytj/tjxx/11944.shtml",
    2023: "https://www.camet.org.cn/xytj/tjxx/14894.shtml",
    2024: "https://www.camet.org.cn/xytj/tjxx/660844283682885.shtml",
    2025: "https://www.camet.org.cn/xytj/tjxx/789653532090437.shtml",
}


def collect_camet(store, client):
    from scripts.economic_services import CITY_CODES, links

    source = "camet_city_rail"
    for year, url in CAMET_ANNUAL.items():
        day = date(year, 1, 1)
        if day < store.start or date(year, 12, 31) > store.end or store.is_done(CATEGORY, source, str(year)):
            continue
        try:
            response = client.get(url)
            response.raise_for_status()
            options = [(label, a) for label, a in links(response) if a.lower().endswith(".pdf")]
            if not options:
                raise ValueError("年报目录缺少 PDF 附件")
            labeled = [a for label, a in options if "统计" in label and "报告" in label]
            response = client.get(labeled[-1] if labeled else options[0][1])
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                raise ValueError("未读到协会年报 PDF")
            doc = PdfReader(BytesIO(response.content))
            values = {}
            started = False
            for page in doc.pages:
                if "/Contents" not in page:
                    continue
                raw = page.extract_text(extraction_mode="layout")
                text = re.sub(r"\s+", "", raw)
                if re.search(rf"{year}年各城市(?:全制式)?城轨交通客运情况统计汇总表", text):
                    started = True
                if not started:
                    continue
                if not all(term in text for term in ("城市", "客运量", "日均客运量", "万人次")):
                    if values:
                        break
                    continue
                for line in raw.splitlines():
                    cols = re.split(r"\s{2,}", line.strip())
                    if len(cols) < 4 or not cols[0].isdigit() or not re.fullmatch(r"[\d,]+(?:\.\d+)?", cols[2]):
                        continue
                    city = re.sub(r"\s+", "", cols[1]).removesuffix("市")
                    amount = Decimal(cols[2].replace(",", ""))
                    if city in CITY_CODES and amount > 0:
                        if city in values and values[city] != amount:
                            raise ValueError(f"{city} 年报出现两种客运总量")
                        values[city] = amount
            if len(values) < 30:
                raise ValueError(f"协会 {year} 年报只匹配 {len(values)} 个城市")
            rows = [regional_row(city, CITY_CODES[city], "metro", day, value) for city, value in values.items()]
            count = store.write(CATEGORY, source, "yearly", rows)
            store.mark_done(CATEGORY, source, [str(year)])
            print(f"{source} {year} 写入 {count} 条", flush=True)
        except (httpx.HTTPError, ValueError) as exc:
            print(f"{source} {year}：{exc}", flush=True)

NBS_PUBLIC = "https://data.stats.gov.cn/dg/website/publicrelease/web/external/"
NBS_SERVICE_CATALOGS = {
    "756ed168467c4dadb78783ad70c16a42": {
        "ef75b2cc5523499780e6b9aa74bdccf1": ("lodging-limited-turnover", "限额以上住宿业企业营业额", "revenue"),
        "a7c9a154c09d48fcb4b999fda5995640": ("lodging-limited-room", "限额以上住宿业企业客房收入", "revenue"),
    },
    "0193425395624dfebea58ea4eec8530f": {
        "e7a004757f98490daccaafdb139e183f": ("catering-limited-meals", "限额以上餐饮业企业餐费收入", "revenue"),
    },
    "49ac8683b36d4d31b0bbafa6e370da9f": {
        "f66678428db34adc97920492c667dbe2": ("museum-visitor", "博物馆参观人次", "visitor_count"),
    },
    "0b397cc7a52748ffbb30bbf2450a5964": {
        "b79cc2c7444f424b936693b098522411": ("library-expo-visitor", "公共图书馆展览参观人次", "visitor_count"),
    },
}


def collect_nbs_provincial_services(store, client):
    from scripts.economic_services import PROVINCE_CODES, number

    source = "nbs_provincial_services"
    last_year = store.end.year if store.end.month == 12 and store.end.day == 31 else store.end.year - 1
    if store.start.year > last_year:
        return
    scales = {"人次": 1, "万人次": 10_000, "元": 1, "千元": 1_000,
              "万元": 10_000, "亿元": 100_000_000}
    endpoint = urljoin(NBS_PUBLIC, "stream/esData")
    with store.connect() as connection:
        published = set(connection.sql("""
            SELECT entity_id, year(date) FROM services WHERE source = 'nbs_provincial_services'
        """).fetchall())
    years = set(range(store.start.year, last_year + 1))
    if store.years:
        years &= store.years
    years = sorted(years)
    tasks = {}
    for province, code in PROVINCE_CODES.items():
        if province == "新疆兵团":
            continue
        for catalog, indicators in NBS_SERVICE_CATALOGS.items():
            missing = [year for year in years
                       if any((f"services:{metric[0]}-{code}", year) not in published for metric in indicators.values())]
            if missing:
                interval = f"{missing[0]}YY-{missing[-1]}YY"
                key = f"{endpoint}#{catalog}/{code}/{interval}"
                tasks[key] = province, code, catalog, indicators, interval

    if not tasks:
        print(f"{source} 请求区间已收录", flush=True)
        return
    regions = urljoin(NBS_PUBLIC, "getDasByDaCatalogId")
    response = client.get(regions, params={"daCid": "a10dceae75d245008bf4b9a0e6fe1d55"})
    response.raise_for_status()
    names = {item["name_value"][:6]: item["show_name"] for item in response.json()["data"]}

    def read(item):
        province, code, catalog, indicators, interval = item
        frames = client.post(endpoint, json={
            "cid": catalog, "indicatorIds": list(indicators), "daCatalogId": "",
            "das": [{"text": names[code], "value": f"{code}000000"}], "showType": "1", "dts": [interval],
            "rootId": "c4d82af16c3d4f0cb4f09d4af7d5888e",
        })
        frames.raise_for_status()
        rows = []
        for period in frames.json()["data"]:
            observed = date(int(period["code"][:4]), 1, 1)
            for value in period["values"]:
                if value.get("da") != f"{code}000000" or value.get("_id") not in indicators:
                    continue
                slug, label, field = indicators[value["_id"]]
                entity = f"services:{slug}-{code}"
                if (entity, observed.year) in published:
                    continue
                amount = number(value.get("value"))
                if amount is None or amount < 0 or (scale := scales.get(value.get("du_name"))) is None:
                    continue
                rows.append({"entity_id": entity, "name": f"{province}{label}",
                             "category": f"省级{label}", "city": province if province in MUNICIPALITIES else None,
                             "date": observed, field: int(amount * scale) if field == "visitor_count" else float(amount * scale)})
        return rows

    rows, completed = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {key: pool.submit(read, values) for key, values in tasks.items()}
        for key, future in futures.items():
            try:
                batch = future.result()
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                print(f"{source} {key}：{exc}", flush=True)
                continue
            rows.extend(batch)
            if batch:
                completed.append(key)
    written = store.write(CATEGORY, source, "yearly", rows)
    store.mark_done(CATEGORY, source, completed)
    print(f"{source} 分省年度住宿、餐饮和文化客流写入 {written:,} 条", flush=True)


CAMET_HOLIDAYS = (
    "https://infosharingp2-oss.camet.org.cn/u/cms/www/202307/05160238hqwh.pdf",
    "https://infosharingp2-oss.camet.org.cn/u/cms/www/202403/04143025b8gd.pdf",
    "https://infosharingp2-oss.camet.org.cn/resources/manual/2025/05/15/676423013933125.pdf",
    "https://infosharingp2-oss.camet.org.cn/resources/manual/2025/10/16/731002083254341.pdf",
    "https://infosharingp2-oss.camet.org.cn/resources/manual/2026/03/06/780900648554565.pdf",
)


def holiday_rail_rows(content, start, end):
    from scripts.economic_services import CITY_CODES, number, rail_row

    systems = {"大": "high-capacity", "中": "medium-capacity", "低": "low-capacity"}
    system = None
    for page in PdfReader(BytesIO(content)).pages:
        raw = page.extract_text(extraction_mode="layout")
        compact = re.sub(r"\s+", "", raw)
        heading = re.search(r"表[123][^。；]{0,55}?([大中低])运能系统客运量完成情况", compact)
        if heading:
            system = heading[1]
        header = re.split(r"(?m)^\s*\d{1,2}\s+[\u4e00-\u9fff]{2,8}\s+", raw, maxsplit=1)[0]
        header = re.sub(r"\s+", "", header)
        windows = re.findall(r"[（(](\d{1,2})月(\d{1,2})日[-—－至](\d{1,2})月(\d{1,2})日[）)]", header)
        listed_years = re.search(r"(?:20\d{2}年){2,}", header)
        if system is None or not windows or not listed_years or "客运总量" not in header:
            continue
        years = re.findall(r"20\d{2}", listed_years[0])
        if len(years) != len(windows):
            continue
        for line in raw.splitlines():
            match = re.match(r"\s*\d{1,2}\s+([\u4e00-\u9fff]{2,8})\s+(.*)", line)
            if not match or (city := match[1]) not in CITY_CODES:
                continue
            values = re.findall(r"(?<![\d.])[\d,]+\.\d+(?![\d.%])|/", match[2])
            if len(values) < len(windows) * 2:
                continue
            for i, (year, (month, day, last_month, last_day)) in enumerate(zip(years, windows)):
                first = date(int(year), int(month), int(day))
                last = date(int(year) + (int(last_month) < int(month)), int(last_month), int(last_day))
                count, mean = map(number, values[2 * i:2 * i + 2])
                if not start <= first <= last <= end or count is None or mean is None:
                    continue
                if abs(count / ((last - first).days + 1) - mean) > Decimal("0.015"):
                    continue
                row = rail_row(city, first, int(count * 10_000))
                row["entity_id"] += f"-{systems[system]}"
                row["name"] = f"{city}城市轨道交通{system}运能系统"
                row["category"] = f"城市轨道交通{system}运能客运（止于{last}）"
                yield row


def collect_holiday_rail(store, client):
    source = "camet_holiday_rail"
    for url in CAMET_HOLIDAYS:
        if store.is_done(CATEGORY, source, url):
            continue
        try:
            rows = list(holiday_rail_rows(public_bytes(client, url), store.start, store.end))
        except (httpx.HTTPError, ValueError) as exc:
            print(f"{source} {url}：{exc}", flush=True)
            continue
        count = store.write(CATEGORY, source, "irregular", rows)
        if count:
            store.mark_done(CATEGORY, source, [url])
        print(f"{source} {url} 写入 {count} 条", flush=True)


def province_pdf(content):
    from scripts.economic_services import PROVINCE_CODES, number

    document = PdfReader(BytesIO(content))
    text = document.pages[0].extract_text(extraction_mode="layout")
    header = re.sub(r"\s+", "", text[:900])
    if not all(term in header for term in ("全国城市客运量", "万人", "公共汽电车", "城市轨道交通", "自年初")):
        raise ValueError("省级 PDF 的统计范围、累计列或单位不符")
    info, total = {}, None
    for line in text.splitlines():
        match = re.match(r"^\s*([\u3400-\u9fff][\u3400-\u9fff ]{1,20})\s+(?=[\d—-])(.+)", line)
        if not match:
            continue
        region = re.sub(r"\s+", "", match[1]).removesuffix("市").removesuffix("省")
        region = re.sub(r"(?:壮族|回族|维吾尔)?自治区$", "", region)
        if region == "新疆生产建设兵团":
            region = "新疆兵团"
        cells = re.split(r"\s{2,}", match[2].strip())
        if len(cells) < 5:
            continue
        amounts = {
            key: number(cells[i].replace(" ", "")) if len(cells) > i else None
            for key, i in (("urban-bus", 2), ("urban-taxi", 4), ("metro", 6))
        }
        if region in {"总计", "全国", "合计"}:
            total = amounts
        elif region in PROVINCE_CODES:
            info[region] = amounts
    if len(info) < 31 or total is None:
        raise ValueError(f"省级 PDF 只匹配 {len(info)} 个地区")
    for mode, value in total.items():
        calculated = sum((region[mode] or 0) for region in info.values())
        if value is None or abs(calculated - value) > max(Decimal(20), value * Decimal("0.00001")):
            raise ValueError(f"省级 PDF 的 {mode} 分省汇总超出舍入误差")
    return info


def shenzhen_catering(store, client):
    source = "shenzhen_catering_annual"
    index = store.tables[CATEGORY]["sources"][source]["url"]
    reports = {
        2023: "https://www.sz.gov.cn/zfgb/2024/gb1333/content/post_11317653.html",
        2024: "https://www.sz.gov.cn/cn/xxgk/zfxxgj/tjsj/tjgb/content/post_12190855.html",
        2025: "https://www.sz.gov.cn/cn/xxgk/zfxxgj/tjsj/tjgb/content/post_12805133.html",
    }
    for page in ("index.html", "index_1.html", "index_2.html", "index_3.html", "index_4.html"):
        try:
            soup = BeautifulSoup(public_bytes(client, urljoin(index, page)), "html.parser")
        except (httpx.HTTPError, subprocess.SubprocessError):
            continue
        for link in soup.select("a[href]"):
            if match := re.fullmatch(r"深圳市\s*(20\d{2})\s*年国民经济和社会发展统计公报",
                                      link.get_text(" ", strip=True)):
                reports.setdefault(int(match[1]), urljoin(index, link["href"]))
    for year, url in sorted(reports.items()):
        day = date(year, 1, 1)
        if not store.start <= day or date(year, 12, 31) > store.end or store.is_done(CATEGORY, source, str(year)):
            continue
        try:
            text = re.sub(r"\s+", "", BeautifulSoup(public_bytes(client, url), "html.parser").get_text())
        except (httpx.HTTPError, subprocess.SubprocessError) as exc:
            print(f"{source} {year}：{exc}", flush=True)
            continue
        if match := re.search(r"餐饮收入(?:为|达)?([\d,.]+)亿元", text):
            row = dict(entity_id="services:catering-440300", name="深圳餐饮收入", category="餐饮收入",
                       city="深圳", date=day, revenue=float(Decimal(match[1].replace(",", "")) * 100_000_000))
            written = store.write(CATEGORY, source, "yearly", [row])
            store.mark_done(CATEGORY, source, [str(year)])
            print(f"{source} {year} 写入 {written} 条", flush=True)


SHANGHAI_RETAIL = "https://tjj.sh.gov.cn/ydsj51/index.html"


def shanghai_catering(store, client):
    from scripts.economic_services import archive_links, number
    from scripts.economic_tourism_cn import table_cells

    source = "shanghai_catering_monthly"
    dates = {}
    for title, url in archive_links(client, SHANGHAI_RETAIL, 5):
        if match := re.fullmatch(r"(20\d{2})年(\d{1,2})月社会消费品零售总额", title):
            day = date(int(match[1]), int(match[2]), 1)
            if store.start <= day <= store.end and not store.is_done(CATEGORY, source, str(day)):
                dates[day] = url

    def fetch(item):
        day, url = item
        response = client.get(url)
        response.raise_for_status()
        parsed = {}
        for table in BeautifulSoup(response.content, "html.parser").select("table"):
            grid = table_cells(table)
            if not any(row and "社会消费品零售总额" in row[0] for row in grid):
                continue
            header = next((row for row in grid[:6] if row and row[0] == "指标"), [])
            slots = []
            for i, label in enumerate(header[1:], 1):
                label = re.sub(r"[（(]亿元[）)]", "", label).replace("—", "-")
                if day.month == 2 and label in {"1-2月", "1-本月"}:
                    slots.append((i, "irregular", date(day.year, 1, 1)))
                elif label in {f"{day.month}月", "本月"} and day.month != 2:
                    slots.append((i, "monthly", day))
                elif day.month == 12 and label in {"1-12月", "1-本月", "全年"} and date(day.year, 12, 31) <= store.end:
                    slots.append((i, "yearly", date(day.year, 1, 1)))
            for row in grid:
                if not row:
                    continue
                label = row[0].lstrip("#＃")
                if label in {"住宿餐饮业", "住宿和餐饮业"}:
                    key, caption = "retail-hospitality", "上海住宿餐饮业零售额"
                elif label == "餐费收入":
                    key, caption = "meal-receipts", "上海餐费收入"
                else:
                    continue
                for i, freq, observed in slots:
                    value = number(row[i]) if i < len(row) else None
                    if value is not None and value >= 0:
                        record = {
                            "entity_id": f"services:{key}-310000", "name": caption, "city": "上海", "date": observed,
                            "category": caption + ("（产业活动单位）" if day.year >= 2026 else ""),
                            "revenue": float(value * 100_000_000),
                        }
                        parsed[freq, key] = record
        return day, parsed

    count = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch, item) for item in sorted(dates.items())]
        for item, future in zip(sorted(dates.items()), futures):
            try:
                day, records = future.result()
            except httpx.HTTPError as exc:
                print(f"{source} {item[0]}：{exc}", flush=True)
                continue
            if not records:
                continue
            for frequency in {freq for freq, _ in records}:
                count += store.write(CATEGORY, source, frequency, (row for (freq, _), row in records.items() if freq == frequency))
            store.mark_done(CATEGORY, source, [str(day)])
    print(f"{source} 写入 {count} 条", flush=True)


def beijing_hotels(store, client):
    from scripts.economic_services import number
    from scripts.economic_tourism_cn import city_stat_pages, table_cells

    source = "beijing_key_hotels"
    records = city_stat_pages(store, client, "zdzsyfj")
    for url, year in sorted(records.items(), key=lambda item: item[1]):
        if store.is_done(CATEGORY, source, url):
            continue
        try:
            response = client.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, "html.parser")
            rows = {}
            grades = {
                "五星级": ("5star", "五星级"), "四星级": ("4star", "四星级"),
                "三星级": ("3star", "三星级"), "二星及一星级": ("1-2star", "一至二星级"),
                "非星级": ("unrated", "非星级"),
            }
            for table in soup.select("table"):
                grid = table_cells(table)
                if not any(row and f"{year}年" in row[0] and "住宿业" in row[0] for row in grid[:3]):
                    continue
                slots, field = [], None
                for raw in grid:
                    if not raw:
                        continue
                    if not raw[0] and len(raw) >= 3:
                        slots = []
                        for i, label in enumerate(raw[1:], 1):
                            if m := re.fullmatch(r"(\d{1,2})月份?", label):
                                slots.append((i, "monthly", date(year, int(m[1]), 1)))
                            elif re.fullmatch(r"1[-—–]2月(?:累计)?", label):
                                slots.append((i, "irregular", date(year, 1, 1)))
                            elif label in {"1-12月", "全年"} and date(year, 12, 31) <= store.end:
                                slots.append((i, "yearly", date(year, 1, 1)))
                        field = None
                    label = raw[0]
                    if "平均房价" in label and "元" in label:
                        field, scale = "price", 1
                    elif "平均出租率" in label and "%" in label.replace("％", "%"):
                        field, scale = "occupancy_rate", 100
                    elif label not in grades:
                        continue
                    if not field:
                        continue
                    key, label = grades.get(label, ("all", ""))
                    for i, frequency, observed in slots:
                        value = number(raw[i]) if i < len(raw) else None
                        if value is None or value < 0 or (field == "occupancy_rate" and value > 100):
                            continue
                        suffix = "-" + key if key != "all" else ""
                        row = rows.setdefault((frequency, observed, key), {
                            "entity_id": "services:beijing-key-hotels" + suffix, "name": "北京重点住宿业" + label,
                            "category": "北京市重点住宿业统计样本", "city": "北京", "date": observed,
                        })
                        row[field] = float(value / scale)
            written = 0
            for frequency in {freq for freq, _, _ in rows}:
                written += store.write(CATEGORY, source, frequency,
                                       (row for (freq, _, _), row in rows.items() if freq == frequency and "occupancy_rate" in row))
            if written:
                store.mark_done(CATEGORY, source, [url])
                print(f"{source} {year} 写入 {written} 条", flush=True)
        except (httpx.HTTPError, ValueError) as exc:
            print(f"{source} {url}：{exc}", flush=True)

def chart_grid(image):
    from itertools import groupby
    from PIL import Image, ImageChops

    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    background.alpha_composite(rgba)
    red, green, blue = background.convert("RGB").split()
    color = ImageChops.lighter(ImageChops.difference(red, green), ImageChops.difference(red, blue))
    grid = ImageChops.lighter(red, color.point(lambda value: 255 if value > 18 else 0))
    width, height = grid.size

    def line_centres(points):
        for _, group in groupby(enumerate(points), lambda item: item[1] - item[0]):
            positions = [value for _, value in group]
            yield positions[len(positions) // 2]

    cities_y = list(line_centres([
        y for y in range(height) if sum(grid.crop((0, y, width, y + 1)).histogram()[:170]) > width * 0.72
    ]))
    grid_x = list(line_centres([
        x for x in range(width) if sum(grid.crop((x, 0, x + 1, height)).histogram()[:170]) > height * 0.58
    ]))
    return red, grid_x, cities_y


def metro_grid_cells(image):
    red, grid_x, cities_y = chart_grid(image)
    width = red.width
    # Published sequence is rank, city, lines, track length, passenger trips, entries, intensity.
    if len(grid_x) != 8:
        return []
    return [
        (red.crop((grid_x[1] + 2, top + 1, grid_x[2] - 1, bottom - 1)),
         red.crop((grid_x[4] + 2, top + 1, grid_x[5] - 1, bottom - 1)))
        for top, bottom in zip(cities_y, cities_y[1:])
        if width * 0.015 < bottom - top < width * 0.05
    ]


HOTEL_CHARTS = {"P020240430652579581911.png", "P020240430652579983787.png"}


def hotel_chart_rows(store, client, asset, observed, cities):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from PIL import Image
    from scripts.economic_ocr import read_ocr
    from scripts.economic_services import CITY_CODES, PROVINCE_CODES, hotel_sheet, normalize_region, number

    if os.name != "nt" or asset.rsplit("/", 1)[-1] not in HOTEL_CHARTS:
        return []
    with Image.open(BytesIO(public_bytes(client, asset))) as image:
        gray, xs, ys = chart_grid(image)
    if len(xs) != 14:
        raise ValueError("饭店原表列数与已发布表头不一致")
    cells = []
    for y1, y2 in zip(ys, ys[1:]):
        if not 11 <= y2 - y1 <= 30:
            continue
        cells.append([gray.crop((xs[i] + 2, y1 + 1, xs[i + 1] - 1, y2 - 1)) for i in (0, 2, 5, 6)])
    if not cells:
        return []
    store.state_dir.mkdir(parents=True, exist_ok=True)
    positions = (15, 240, 420, 600)
    heights = (39, 46)
    with TemporaryDirectory(prefix="hotel-ocr-", dir=store.state_dir) as folder:
        directory = Path(folder)
        paths = []
        for height in heights:
            canvas = Image.new("L", (800, height * len(cells)), "white")
            for i, row in enumerate(cells):
                for left, cell in zip(positions, row):
                    width = round(cell.width * height * 0.68 / cell.height)
                    canvas.paste(cell.resize((width, round(height * 0.68)), Image.Resampling.LANCZOS),
                                 (left, i * height + 4))
            path = directory / f"hotel-{height}.png"
            canvas.save(path)
            paths.append(path)
        raw = read_ocr(paths, directory)
    votes = []
    for height, words in zip(heights, raw):
        slots = [[[] for _ in positions] for _ in cells]
        for line in words:
            for token, x, y, width, word_height in line:
                i = int((y + word_height / 2) // height)
                j = max(j for j, boundary in enumerate((0, 231, 411, 591)) if x >= boundary)
                if i < len(cells):
                    slots[i][j].append((x, token))
        votes.append([["".join(word for _, word in sorted(col)).replace("．", ".").replace("，", ".")
                       for col in row] for row in slots])
    records = [["地区", "营业收入（亿元）", "平均房价（元/间夜）", "平均出租率（%）"]]
    regions = set(CITY_CODES if cities else PROVINCE_CODES) | {"全国"}
    for a, b in zip(*votes):
        names = {normalize_region(value) for value in (a[0], b[0])} & regions
        if len(names) == 1:
            name, = names
            records.append([name] + [x if x == y and number(x) is not None else None for x, y in zip(a[1:], b[1:])])
    return list(hotel_sheet(records, observed, cities))


def metro_chart_values(lines, row_size):
    slots = {}
    for line in lines:
        for token, x, y, width, height in line:
            i = round((y + height / 2 - 9 - row_size * 0.31) / row_size)
            column = 0 if x + width / 2 < 300 else 1
            slots.setdefault(i, [[], []])[column].append((x, token))
    parsed = {}
    for i, columns in slots.items():
        name, amount = ("".join(token for _, token in sorted(values)) for values in columns)
        amount = amount.replace("．", ".").replace("，", ".").replace(",", ".")
        if re.fullmatch(r"\d+\.\d{1,2}", amount):
            parsed[i] = name, Decimal(amount)
    return parsed


def collect_mot_city_charts(store, client):
    if os.name != "nt":
        print("metro_mot_city_monthly 读取图表需要 Windows OCR", flush=True)
        return
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from PIL import Image
    from scripts.economic_ocr import read_ocr
    from scripts.economic_services import CITY_CODES, MOT_ARCHIVE, rail_row

    source = "metro_mot_city_monthly"
    with store.connect() as con:
        eligible = con.sql("""
            SELECT date FROM services
            WHERE source IN ('metro_official', 'metro_mot_city_monthly') AND frequency = 'monthly'
            GROUP BY date HAVING count(DISTINCT entity_id) >= 30
        """).fetchall()
        national = {day for day, in con.sql("""
            SELECT date FROM services WHERE source = 'metro_mot' AND entity_id = 'services:metro-china'
        """).fetchall()}
    existing = {day for day, in eligible}
    reports = {}

    def catalog(i):
        url = urljoin(MOT_ARCHIVE, f"index_{i}.html" if i else "index.html")
        try:
            return [(link.get_text("", strip=True), urljoin(url, link["href"]))
                    for link in BeautifulSoup(public_bytes(client, url), "html.parser").select("a[href]")]
        except (httpx.HTTPError, subprocess.SubprocessError) as exc:
            print(f"{source} 目录 {i}：{exc}", flush=True)
            return []

    with ThreadPoolExecutor(max_workers=3) as workers:
        for links in workers.map(catalog, range(5)):
            for title, url in links:
                if match := re.fullmatch(r"(20\d{2})年(\d{1,2})月(?:份)?城市轨道交通运营数据速报", title):
                    observed = date(int(match[1]), int(match[2]), 1)
                    if (store.start <= observed <= store.end and observed not in existing
                            and not store.is_done(CATEGORY, source, f"{observed}#grid")):
                        reports[observed] = url

    def prepare(item, directory):
        day, url = item
        page = BeautifulSoup(public_bytes(client, url), "html.parser")
        headline = re.sub(r"\s+", "", page.title.get_text()) if page.title else ""
        if not headline.startswith(f"{day.year}年{day.month}月"):
            raise ValueError("月报统计期与目录不一致")
        text = page.get_text("", strip=True)
        amount = re.search(r"完成客运量([\d.]+)(亿|万)人次", text)
        index = [urljoin(url, image["src"]) for image in page.select("img[src]") if re.search("/W0", image["src"])]
        if not index or not amount:
            return day, None, []
        market = Decimal(amount[1]) * (10000 if amount[2] == "亿" else 1)
        with Image.open(BytesIO(public_bytes(client, index[0]))) as image:
            cells = metro_grid_cells(image)
            result = []
            for version, height in enumerate((45, 55)):
                if not cells or len(cells) > 68:
                    break
                path = directory / f"{day}-{version}.png"
                chart = Image.new("L", (650, height * len(cells) + 20), "white")
                for i, columns in enumerate(cells):
                    for left, cell in zip((15, 320), columns):
                        size = (round(cell.width * height * 0.62 / cell.height), round(height * 0.62))
                        chart.paste(cell.resize(size, Image.Resampling.LANCZOS), (left, i * height + 9))
                chart.save(path)
                result.append((path, height))
            return day, market, result


    todo = sorted(reports.items())
    print(f"{source} 发现 {len(todo)} 个待补月份", flush=True)
    store.state_dir.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(todo), 8):
        with TemporaryDirectory(prefix="metro-ocr-", dir=store.state_dir) as folder, ThreadPoolExecutor(max_workers=3) as workers:
            directory = Path(folder)
            results = []
            for item in todo[offset:offset + 8]:
                results.append((item, workers.submit(prepare, item, directory)))
            pending, paths = [], []
            for (day, _), future in results:
                try:
                    day, total, files = future.result()
                except (httpx.HTTPError, ValueError, OSError, subprocess.SubprocessError) as exc:
                    print(f"{source} {day}：{exc}", flush=True)
                    continue
                if files:
                    paths.extend(files)
                    pending.append((day, total))
            if not paths:
                continue
            charts = read_ocr([path for path, _ in paths], directory)
            parsed = [metro_chart_values(words, width) for words, (_, width) in zip(charts, paths)]
            rows, totals, done = [], [], []
            for (day, total), first, second in zip(pending, parsed[::2], parsed[1::2]):
                agreed = {}
                for row in first.keys() & second.keys():
                    city_a, value_a = first[row]
                    city_b, value_b = second[row]
                    names = {city for city in (city_a, city_b) if city in CITY_CODES}
                    if len(names) == 1 and value_a == value_b:
                        city, = names
                        agreed[city] = value_a
                if len(agreed) >= 8 and sum(agreed.values()) <= total * Decimal("1.015"):
                    rows.extend(rail_row(city, day, int(value * 10000)) for city, value in agreed.items())
                    if len(agreed) >= 30:
                        done.append(f"{day}#grid")
                if day not in national:
                    totals.append({"entity_id": "services:metro-china", "name": "全国城市轨道交通",
                                   "category": "城市轨道交通", "date": day, "visitor_count": int(total * 10000)})
            count = store.write(CATEGORY, source, "monthly", rows)
            total_added = store.write(CATEGORY, "metro_mot", "monthly", totals)
            store.mark_done(CATEGORY, source, done)
            print(f"{source} {pending[0][0]} 至 {pending[-1][0]}：城市 {count} 条，全国 {total_added} 条", flush=True)
