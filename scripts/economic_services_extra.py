"""Additional official transport and accommodation series."""

import csv
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from calendar import monthrange
from datetime import date
from decimal import Decimal, InvalidOperation
from hashlib import blake2s
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup
from openpyxl import load_workbook


CATEGORY = "services"
TAIPEI_DAILY = "https://data.gov.tw/dataset/128641"
TAIPEI_MONTHLY = (
    "https://tsis.dbas.gov.taipei/statis/webMain.aspx?sys=220&ymf=8701&kind=21"
    "&type=0&funid=a04002401&cycle=1&outmode=12&compmode=0&outkind=3&deflst=2&nzo=1"
)
MACAO_LRT = "https://www.mlm.com.mo/en/statistics.html"
MACAO_HOTEL = "https://dataplus.macaotourism.gov.mo/Indicator/HotelOccupancyRate/HotelOccupancyBar"
MACAO_REPORTS = "https://dataplus.macaotourism.gov.mo/Publication/StatisticalTables?lang=E"
TAIWAN_HOTELS = "https://admin.taiwan.net.tw/businessinfo/FilePage?a=10425"
MACAO_HOTEL_CLASSES = {
    "Total": ("total", "酒店业场所"),
    "Total (2~5-Star Hotels)": ("star", "二至五星酒店"),
    "5-Star Hotels": ("5-star", "五星级酒店"),
    "4-Star Hotels": ("4-star", "四星级酒店"),
    "3-Star Hotels": ("3-star", "三星级酒店"),
    "2-Star Hotels": ("2-star", "二星级酒店"),
    "Low-cost accommodation": ("budget", "经济型住宿"),
}


def decimal_value(value):
    try:
        numeric = Decimal(value.strip().replace(",", "").removesuffix("%"))
    except InvalidOperation:
        return None
    return numeric if numeric.is_finite() else None


def rail_record(key, city, name, observed, riders, **fields):
    return dict(entity_id=f"services:{key}", name=name, category="城市轨道交通", city=city,
                date=observed, visitor_count=riders, **fields)


def publish(store, source, frequency, batch, checkpoint):
    count = store.write(CATEGORY, source, frequency, batch)
    if count:
        store.mark_done(CATEGORY, source, [checkpoint])
    return count


def taipei_daily(store, client):
    source = "metro_taipei_daily"
    response = client.get(TAIPEI_DAILY)
    response.raise_for_status()
    listing = BeautifulSoup(response.content, "html.parser")
    pending = {}
    for item in listing.select("li.resource-item"):
        match = re.search(r"旅運量統計_(\d{4})(\d{2})", item.get_text(" ", strip=True))
        if not match:
            continue
        observed = date(int(match[1]), int(match[2]), 1)
        key = observed.isoformat()
        link = item.select_one('a[href*="data.taipei/api/dataset/"]')
        if link and store.start.replace(day=1) <= observed <= store.end and not store.is_done(CATEGORY, source, key):
            pending[key] = link["href"]

    def fetch(entry):
        key, url = entry
        try:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                response.encoding = "big5" if "big-5" in response.headers.get("content-type", "").lower() else "utf-8-sig"
                table = csv.reader(response.iter_lines())
                next(table, None)
                batch = []
                for row in table:
                    if len(row) != 5 or not all(value.strip().isdigit() for value in row[:3]):
                        continue
                    observed = date(*(int(value) for value in row[:3]))
                    amount = decimal_value(row[4])
                    if amount is not None and observed.isoformat()[:7] == key[:7]:
                        batch.append(rail_record("metro-taipei", "台北", "台北捷运全系统", observed, int(amount)))
            return key, batch
        except (httpx.HTTPError, ValueError) as exc:
            print(f"{source} {key} {exc}", flush=True)
            return key, []

    total = 0
    with ThreadPoolExecutor(max_workers=4) as workers:
        for key, batch in workers.map(fetch, sorted(pending.items())):
            if batch:
                total += publish(store, source, "daily", batch, key)
    print(f"{source} 日度写入 {total:,} 行", flush=True)


def taipei_monthly(store, client):
    source = "metro_taipei_monthly"
    if store.is_done(CATEGORY, source, TAIPEI_MONTHLY):
        return
    batch = []
    with client.stream("GET", TAIPEI_MONTHLY) as response:
        response.raise_for_status()
        response.encoding = "utf-8-sig"
        for row in csv.DictReader(response.iter_lines()):
            raw_date = re.fullmatch(r"(\d+)年\s*(\d+)月", row["統計期"].strip())
            if not raw_date:
                continue
            observed = date(int(raw_date[1]) + 1911, int(raw_date[2]), 1)
            if not store.start <= observed <= store.end:
                continue
            for suffix, name, label in (("", "台北捷运全系统", "總計"),
                                        ("-medium", "台北捷运中运量系统", "中運量"),
                                        ("-high", "台北捷运高运量系统", "高運量")):
                riders = decimal_value(row[f"客運人次/{label}[人次]"])
                revenue = decimal_value(row[f"客運收入/{label}[千元]"])
                if riders is not None or revenue is not None:
                    batch.append(rail_record(f"metro-taipei{suffix}", "台北", name, observed,
                                             int(riders) if riders is not None else None,
                                             revenue=float(revenue * 1000) if revenue is not None else None))
    print(f"{source} 月度写入 {publish(store, source, 'monthly', batch, TAIPEI_MONTHLY):,} 行", flush=True)


def macao_rail(store, client):
    source = "metro_macao_lrt_avg"
    if store.is_done(CATEGORY, source, MACAO_LRT):
        return
    response = client.get(MACAO_LRT)
    response.raise_for_status()
    batch = []
    for row in BeautifulSoup(response.content, "html.parser").select("tr"):
        cells = row.find_all("td", recursive=False)
        if len(cells) < 2:
            continue
        match = re.fullmatch(r"(\d{4})/(\d{1,2})", cells[0].get_text(strip=True))
        if match:
            observed = date(int(match[1]), int(match[2]), 1)
            raw = re.match(r"\s*([\d,]+)", cells[1].get_text(" ", strip=True))
            if raw and store.start <= observed <= store.end:
                riders = int(raw[1].replace(",", ""))
                batch.append(rail_record("metro-820000", "澳门", "澳门轻轨", observed, riders))
    print(f"{source} 月度写入 {publish(store, source, 'monthly', batch, MACAO_LRT):,} 行", flush=True)


def macao_hotel_occupancy(store, client):
    source = "hotels_macao_dsec"
    for kind, frequency, months in (("M", "monthly", 1), ("Q", "quarterly", 3), ("Y", "yearly", 12)):
        periods = 12 // months
        start = (store.start.year - 1999) * periods + (store.start.month - 1) // months + 1
        end = (store.end.year - 1999) * periods + (store.end.month - 1) // months + 1
        url = (f"{MACAO_HOTEL}?periodtype={kind}&start={start}&end={end}"
               "&hotelclass=80,70,50,40,30,20,10&csv&lang=E")
        if store.is_done(CATEGORY, source, url):
            continue
        batch = []
        with client.stream("GET", url) as response:
            response.raise_for_status()
            response.encoding = "utf-8-sig"
            for row in csv.DictReader(response.iter_lines()):
                category = MACAO_HOTEL_CLASSES.get(row["Hotel Establishments"])
                rate = decimal_value(row["Occupancy rate"])
                if not category or rate is None:
                    continue
                year = int(row["Year"])
                month = int(row["Month"]) if kind == "M" else (int(row["Quarter"]) - 1) * 3 + 1 if kind == "Q" else 1
                end_month = month + months - 1
                if date(year, end_month, monthrange(year, end_month)[1]) > store.end:
                    continue
                key, label = category
                batch.append(dict(entity_id=f"services:hotel-820000-{key}", name=f"澳门{label}",
                                  category="住宿", city="澳门", date=date(year, month, 1),
                                  occupancy_rate=float(rate / 100)))
        print(f"{source} {frequency} 写入 {publish(store, source, frequency, batch, url):,} 行", flush=True)


def macao_association_hotels(store, client):
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    source = "hotels_macao_mha"
    response = client.get(MACAO_REPORTS)
    response.raise_for_status()
    listing = BeautifulSoup(response.content, "html.parser")
    pending = {}
    for option in listing.select('option[data-year][data-period][value*="/HotelsOccupancyRate/"]'):
        year, month = int(option["data-year"]), int(option["data-period"])
        if not 1 <= month <= 12:
            continue
        observed = date(year, month, 1)
        if store.start <= observed <= store.end and not store.is_done(CATEGORY, source, observed.isoformat()):
            pending[observed] = urljoin(MACAO_REPORTS, option["value"])

    labels = {"所有酒店": ("total", "总体"), "五星級": ("5-star", "五星级"),
              "四星級": ("4-star", "四星级"), "三星級": ("3-star", "三星级")}

    def fetch(entry):
        observed, url = entry
        rows, seen = [], set()
        try:
            response = client.get(url)
            response.raise_for_status()
            report = PdfReader(io.BytesIO(response.content)).pages[0]
            page = report.extract_text(extraction_mode="layout")
            if not re.search(r"(?m)^\s*(所有酒店|五星級|四星級|三星級)", page):
                page = re.sub(r"(所有酒店|五星級|四星級|三星級) *\n", r"\1 ", report.extract_text())
            for line in page.splitlines():
                label = re.match(r"^\s*(所有酒店|五星級|四星級|三星級)", line)
                if not label or label[1] in seen:
                    continue
                # The report presents the month in its first table, followed by cumulative figures.
                seen.add(label[1])
                cells = re.sub(r"^\s*[345]\s+s\s*t\s*a\s*r\b", "", line[label.end():], flags=re.I)
                cells = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", cells)
                cells = re.sub(r"(?<=\d),\s+(?=\d{3}\b)", ",", cells)
                values = re.findall(r"[+-]?\s*\d[\d,]*(?:\.\d+)?%?|[—–]|(?<!\w)--?(?!\s*\d)", cells)
                if len(values) != 6:
                    continue
                occupancy, rate = (decimal_value(values[i].replace(" ", "")) for i in (0, 3))
                if (occupancy is not None and not 0 <= occupancy <= 100) or (rate is not None and rate < 0):
                    continue
                if occupancy is not None or rate is not None:
                    key, name = labels[label[1]]
                    rows.append(dict(entity_id=f"services:hotel-mha-820000-{key}",
                                     name=f"澳门酒店协会会员酒店（{name}）", category="住宿", city="澳门", date=observed,
                                     occupancy_rate=float(occupancy / 100) if occupancy is not None else None,
                                     price=float(rate) if rate is not None else None))
        except (httpx.HTTPError, PdfReadError, ValueError) as exc:
            print(f"{source} {observed} {exc}", flush=True)
        return observed, rows

    total = 0
    with ThreadPoolExecutor(max_workers=4) as workers:
        for observed, rows in workers.map(fetch, sorted(pending.items())):
            if len(rows) == len(labels):
                total += publish(store, source, "monthly", rows, observed.isoformat())
            elif rows:
                total += store.write(CATEGORY, source, "monthly", rows)
    print(f"{source} 月度写入 {total:,} 行", flush=True)


def hotel_sheet(content, fmt):
    width = 34
    if fmt == "XLSX":
        book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        try:
            yield from book.active.iter_rows(max_col=width, values_only=True)
        finally:
            book.close()
        return

    namespaces = {name: f"urn:oasis:names:tc:opendocument:xmlns:{name}:1.0"
                  for name in ("table", "text", "office")}
    table_ns, office_ns = namespaces["table"], namespaces["office"]
    with zipfile.ZipFile(io.BytesIO(content)) as book:
        with book.open("content.xml") as markup:
            table = ET.parse(markup).find(".//office:spreadsheet/table:table", namespaces)
        for raw in table.findall("table:table-row", namespaces):
            cells = []
            for cell in raw:
                text = "\n".join("".join(p.itertext()) for p in cell.findall("text:p", namespaces))
                value = cell.get(f"{{{office_ns}}}value", text)
                repeated = int(cell.get(f"{{{table_ns}}}number-columns-repeated", "1"))
                cells.extend([value] * min(repeated, width - len(cells)))
                if len(cells) == width:
                    break
            yield cells + [None] * (width - len(cells))


def taiwan_hotel_rows(content, fmt, observed):
    rows = {}
    region = city = None
    columns = {}
    groups = {"國際": ("international", "国际"), "一般": ("standard", "一般"),
              "小計": ("total", "合计"), "總計": ("total", "合计")}
    targets = {"hotel": r"^旅館名稱", "region": r"^(縣市|地區名稱)", "group": r"^類別(?:Kind|\s|$)",
               "occupancy_rate": r"^住用率", "price": r"^平均房價", "revenue": r"^總營業收入",
               "visitor_count": r"^(總住客人次|類別合計)", "reporting_rate": r"^填報率"}
    metrics = ("occupancy_rate", "price", "revenue", "visitor_count")
    area_pattern = r"[\u4e00-\u9fff]{2,3}(?:市|縣|地區)"
    for raw in hotel_sheet(content, fmt):
        cells = [str(value or "").strip() for value in raw]
        if any(cell.startswith(("列印日期", "資料期間")) for cell in cells):
            columns = {}
            city = next((cell for cell in cells if re.fullmatch(area_pattern, cell)), None)
            continue
        detected = {field: index for field, pattern in targets.items()
                    for index, cell in enumerate(cells) if re.match(pattern, cell)}
        if any(field in detected for field in metrics):
            columns = detected
            region = None
            continue
        if not columns or ("reporting_rate" in columns and str(raw[columns["reporting_rate"]]) in {"0", "0.0"}):
            continue

        if "hotel" in columns:
            name = re.sub(r"\s+", " ", cells[columns["hotel"]].split("\n")[0].lstrip("*＊").strip()).replace("臺", "台")
            if not re.search(r"[\u4e00-\u9fff]", name) or name.startswith(("總計", "小計", "合計", "註", "資料")):
                continue
            key = f"property|{name}"
            place = city
        else:
            place = cells[columns["region"]] if "region" in columns else "全台"
            group_text = (cells[columns["group"]] if "group" in columns else
                          next((cell for cell in cells if cell[:2] in groups), ""))
            if place.startswith(("全臺", "全台")) or group_text.startswith("總計"):
                place, group_text = "全台", "總計"
            elif re.fullmatch(area_pattern, place):
                region = place
            elif "region" in columns:
                place = region
            group = groups.get(group_text[:2])
            if not group or not place:
                continue
            place = place.replace("臺", "台")
            key = f"area|{place}|{group[0]}"
            name = f"{place}观光旅馆（{group[1]}）"

        values = {}
        for metric in metrics:
            if metric not in columns:
                continue
            value = decimal_value(str(raw[columns[metric]] if raw[columns[metric]] is not None else ""))
            if value is None or value < 0 or (metric == "price" and value == 0):
                continue
            if metric == "occupancy_rate":
                value = value / 100 if "%" in cells[columns[metric]] or value > 1 else value
                if value > 1:
                    continue
            values[metric] = int(value) if metric == "visitor_count" else float(value)
        if not values:
            continue
        entity = "services:hotel-tw-" + blake2s(key.encode(), digest_size=10).hexdigest()
        clean_city = place.replace("臺", "台").replace("縣", "县") if place and place.endswith(("市", "縣")) else None
        record = rows.setdefault(entity, dict(entity_id=entity, name=name, category="观光旅馆", city=clean_city, date=observed))
        if clean_city and not record["city"]:
            record["city"] = clean_city
        record.update(values)
    return [row for row in rows.values() if any(row.get(field, 0) > 0 for field in metrics)]


def taiwan_hotels(store, client):
    source = "hotels_taiwan_mota"
    pending = {}
    for page in range(1, 5):
        response = client.get(f"{TAIWAN_HOTELS}&P={page}")
        response.raise_for_status()
        for line in BeautifulSoup(response.content, "html.parser").select("tr"):
            cells = line.find_all("td", recursive=False)
            if len(cells) < 2:
                continue
            match = re.match(r"(20\d{2})(0[1-9]|1[0-2])(-12)?\s*觀光旅館", cells[1].get_text(" ", strip=True))
            if not match or (match[3] and match[2] != "01"):
                continue
            year, month = int(match[1]), int(match[2])
            observed = date(year, month, 1)
            frequency = "yearly" if match[3] else "monthly"
            end_month = 12 if frequency == "yearly" else month
            key = f"{frequency}:{observed.isoformat()}"
            if (observed < store.start or date(year, end_month, monthrange(year, end_month)[1]) > store.end
                    or store.is_done(CATEGORY, source, key)):
                continue
            for fmt in ("XLSX", "ODS"):
                asset = line.select_one(f'a[href][title*="檔案格式：{fmt}"]')
                if asset:
                    pending[frequency, observed, key] = (fmt, urljoin(str(response.url), asset["href"]))
                    break

    def fetch(entry):
        (frequency, observed, key), (fmt, url) = entry
        try:
            response = client.get(url)
            response.raise_for_status()
            rows = taiwan_hotel_rows(response.content, fmt, observed)
        except (httpx.HTTPError, zipfile.BadZipFile, ET.ParseError, ValueError) as exc:
            print(f"{source} {key} {exc}", flush=True)
            rows = []
        return frequency, key, rows

    counts = {"monthly": 0, "yearly": 0}
    with ThreadPoolExecutor(max_workers=4) as workers:
        for frequency, key, rows in workers.map(fetch, sorted(pending.items())):
            if rows:
                counts[frequency] += publish(store, source, frequency, rows, key)
    print(f"{source} 写入 {counts}", flush=True)


def collect(store, sources):
    collectors = {
        "metro_taipei_daily": taipei_daily,
        "metro_taipei_monthly": taipei_monthly,
        "metro_macao_lrt_avg": macao_rail,
        "hotels_macao_dsec": macao_hotel_occupancy,
        "hotels_macao_mha": macao_association_hotels,
        "hotels_taiwan_mota": taiwan_hotels,
    }
    with httpx.Client(follow_redirects=True, timeout=18) as client:
        for source, run in collectors.items():
            if sources is not None and source not in sources:
                continue
            try:
                run(store, client)
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                print(f"{source} {exc}", flush=True)
