"""Transport Ministry city and province passenger counts, in reported units."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from io import BytesIO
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
        result = subprocess.run([curl, "-4", "-fLsS", "--connect-timeout", "8", "--max-time", "15", url],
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
