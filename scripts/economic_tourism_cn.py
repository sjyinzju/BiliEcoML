"""Published China mainland regional tourism and mobility archives."""

from datetime import date, datetime
from io import BytesIO
import re
from zipfile import ZipFile

import fsspec
import httpx
from openpyxl import load_workbook


ZENODO_BAIDU = "https://zenodo.org/records/17852176/files/Baidu%20Migration%20Data.zip"


def baidu_zenodo(store, client):
    from scripts.economic_tourism import CATEGORY, baidu_names, economic_region, region_level

    source = "baiduqianxi_zenodo_in"
    names = baidu_names(client)
    region_names = {}
    for code, name in names.items():
        if not code.startswith(("71", "81", "82")):
            region_names.setdefault(name, []).append((code, name))
            if name.endswith(("市", "省")):
                region_names.setdefault(name[:-1], []).append((code, name))
    known = {name: codes[0] for name, codes in region_names.items() if len(codes) == 1}
    cache = 64 * 1024
    with fsspec.open(ZENODO_BAIDU, block_size=cache, cache_type="readahead") as body, ZipFile(body) as archive:
        members = []
        for info in archive.infolist():
            if not info.filename.startswith("Baidu Migration Data/") or not info.filename.endswith(".xlsx"):
                continue
            path = info.filename
            if not (info.flag_bits & 0x800):
                path = path.encode("cp437").decode("utf-8", errors="replace")
            match = re.fullmatch(r"Baidu Migration Data/(\d{8})/\1_规模\.xlsx", path)
            if match:
                observed = datetime.strptime(match[1], "%Y%m%d").date()
                if store.start <= observed <= store.end and not store.is_done(CATEGORY, source, str(observed)):
                    members.append((observed, info))
        rows, keys = [], []
        count = no_values = 0
        unmatched = set()
        def publish():
            nonlocal count
            count += store.write(CATEGORY, source, "daily", rows)
            store.mark_done(CATEGORY, source, keys)
            rows.clear()
            keys.clear()

        try:
            for observed, info in sorted(members, key=lambda item: item[1].header_offset):
                with BytesIO(archive.read(info)) as data:
                    book = load_workbook(data, read_only=True, data_only=True)
                    try:
                        values = iter(book.active.values)
                        headers = next(values)
                        city_index = headers.index("city_name")
                        measure_index = headers.index("move_in")
                        day_rows = {}
                        for cells in values:
                            name = str(cells[city_index] or "").strip()
                            value = cells[measure_index]
                            if not name or not isinstance(value, (float, int)) or isinstance(value, bool) or value <= 0:
                                continue
                            region = known.get(name) or known.get(name.removesuffix("市").removesuffix("省"))
                            if not region:
                                unmatched.add(name)
                                continue
                            code, canonical = region
                            if code in day_rows and day_rows[code]["migration_in"] != value:
                                raise ValueError(f"{observed} 同一地区 {code} 有两个迁入指数")
                            day_rows[code] = {
                                **economic_region(region_level(code), code, canonical),
                                "date": observed, "migration_in": value,
                            }
                    finally:
                        book.close()
                rows.extend(day_rows.values())
                no_values += not day_rows
                keys.append(str(observed))
                if len(keys) >= 35:
                    publish()
                    print(f"{source} 写入 {count:,} 条", flush=True)
        finally:
            publish()
        print(f"{source} 写入 {count:,} 条，{no_values} 个日期无合格观测，未匹配地名 {sorted(unmatched)}",
              flush=True)

MCT_BULLETINS = "https://zwgk.mct.gov.cn/zfxxgkml/tjxx/"
MCT_ANNUAL = {
    2020: "https://zwgk.mct.gov.cn/zfxxgkml/tjxx/202107/t20210705_926206.html",
    2021: "https://zwgk.mct.gov.cn/zfxxgkml/tjxx/202206/t20220629_934328.html",
    2022: "https://zwgk.mct.gov.cn/zfxxgkml/tjxx/202307/t20230713_945922.html",
    2023: "https://zwgk.mct.gov.cn/zfxxgkml/tjxx/202408/t20240830_954981.html",
    2024: "https://zwgk.mct.gov.cn/zfxxgkml/tjxx/202505/t20250530_960335.html",
    2025: "https://zwgk.mct.gov.cn/zfxxgkml/tjxx/202606/t20260602_966073.html",
}
HUNAN_BASE = "https://www.hunan.gov.cn/zqt/zcsd/202405/t20240506_33292610.html"
REGION_CATALOGS = {
    "海南": ("460000", "https://stats.hainan.gov.cn/tjj/tjgb/fzgb/"),
    "湖南": ("430000", "https://tjj.hunan.gov.cn/hntj/tjfx/tjgb/jjfzgb/"),
    "山东": ("370000", "https://tjj.shandong.gov.cn/col/col6196/index.html"),
}
REGION_REPORTS = {
    ("海南", 2021): "https://stats.hainan.gov.cn/tjj/tjgb/fzgb/n_83486/202202/t20220222_3146080.html",
    ("海南", 2023): "https://stats.hainan.gov.cn/tjj/tjgb/fzgb/2023/202402/t20240220_3598617.html",
    ("海南", 2024): "https://stats.hainan.gov.cn/tjj/tjgb/fzgb/2023_87039/202503/t20250313_3832017.html",
    ("海南", 2025): "https://stats.hainan.gov.cn/tjj/ywdt/xwfb/202601/t20260123_4015998.html",
    ("湖南", 2023): "https://hunan.gov.cn/hnyw/sy/hnyw1/202401/t20240127_32636347.html",
    ("湖南", 2025): "https://www.mct.gov.cn/whzx/qgwhxxlb/hn_7731/202601/t20260122_964310.htm",
    ("山东", 2025): "https://tjj.shandong.gov.cn/art/2026/3/3/art_6196_10322526.html",
}


def html_text(client, url):
    from bs4 import BeautifulSoup

    response = client.get(url)
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "html.parser")
    paragraphs = [re.sub(r"\s+", "", p.get_text()) for p in soup.select("p")]
    return soup, paragraphs or [re.sub(r"\s+", "", soup.get_text())]


def measured(text, pattern, units):
    from decimal import Decimal

    suffix = "元" if "收入" in pattern or "花费" in pattern else "人次?"
    if match := re.search(pattern + r"\s*([\d,.]+)\s*(万亿|亿|万)?" + suffix, text):
        multiplier = units[match[2]]
        return Decimal(match[1].replace(",", "")) * multiplier


REGION_UNITS = {None: 1, "万": 10_000, "亿": 100_000_000, "万亿": 1_000_000_000_000}


def mct_bulletins(store, client, category):
    from urllib.parse import urljoin

    sources = {"tourism": "mct_a_scenic", "services": "mct_cultural_visits"}
    source = sources[category]
    reports = dict(MCT_ANNUAL)
    try:
        index, _ = html_text(client, MCT_BULLETINS)
        for link in index.select("a[href]"):
            if match := re.search(r"(20\d{2})年文化和旅游发展统计公报", link.get_text(strip=True)):
                reports.setdefault(int(match[1]), urljoin(MCT_BULLETINS, link["href"]))
    except httpx.HTTPError as exc:
        print(f"{source} 文旅部目录：{exc}", flush=True)
    for year, url in sorted(reports.items()):
        if date(year, 12, 31) > store.end or date(year, 1, 1) < store.start:
            continue
        key = f"bulletin-v2:{year}"
        if store.is_done(category, source, key):
            continue
        try:
            _, paragraphs = html_text(client, url)
        except httpx.HTTPError as exc:
            print(f"{source} {year}：{exc}", flush=True)
            continue
        rows = []
        if category == "tourism":
            text = next((p for p in paragraphs if re.search(r"A级(?:旅游)?景区", p) and "接待" in p), "")
            visitors = measured(text, r"(?:全年)?接待(?:游客|总人数|旅游者)(?:共|达)?", REGION_UNITS)
            revenue = measured(text, r"(?:实现)?(?:旅游总收入|旅游收入|总收入)(?:共|达)?", REGION_UNITS)
            if visitors is not None:
                rows.append(dict(entity_id="tourism:china-a-scenic", name="全国A级旅游景区",
                                 category="A级景区总体", date=date(year, 1, 1), visitor_count=int(visitors),
                                 revenue=float(revenue) if revenue is not None else None))
        else:
            kinds = (
                ("public-library-cn", "全国公共图书馆", r"公共图书馆", r"(?:总)?流通人次(?:为|达)?"),
                ("museum-cn", "全国文物部门所属博物馆", r"文物部门所属博物馆", r"接待观众(?:人次)?(?:达)?"),
                ("art-venues-cn", "文化和旅游部门所属艺术表演场馆", r"文化和旅游部门所属艺术表演场馆",
                 r"观众(?:总)?人次(?:为|达)?"),
            )
            for key_id, label, scope, indicator in kinds:
                p = next((x for x in paragraphs if re.search(scope, x) and re.search(indicator, x)), "")
                value = measured(p, indicator, REGION_UNITS)
                if value is not None:
                    rows.append(dict(entity_id=f"services:{key_id}", name=label, category="文化场馆客流",
                                     date=date(year, 1, 1), visitor_count=int(value)))
        if rows:
            count = store.write(category, source, "yearly", rows)
            store.mark_done(category, source, [key])
            print(f"{source} {year} 写入 {count} 条", flush=True)


def regional_bulletins(store, client):
    from urllib.parse import urljoin
    import httpx
    from scripts.economic_tourism import CATEGORY, economic_region

    source = "local_tourism_bulletins"
    reports = dict(REGION_REPORTS)
    for region, (_, catalog) in REGION_CATALOGS.items():
        try:
            root, _ = html_text(client, catalog)
        except httpx.HTTPError as exc:
            print(f"{source} {region}：{exc}", flush=True)
            continue
        candidates = [(root, catalog)]
        if region == "海南":
            for link in root.select("a[href]"):
                label = link.get_text(" ", strip=True)
                if re.fullmatch(r"202[0-5](?:年)?", label):
                    href = urljoin(catalog, link["href"])
                    if href == catalog:
                        continue
                    try:
                        child, _ = html_text(client, href)
                        candidates.append((child, href))
                    except httpx.HTTPError:
                        continue
        for index, current in candidates:
            for link in index.select("a[href]"):
                title = link.get_text(" ", strip=True)
                if match := re.search(rf"(20\d{{2}})\s*年\s*{region}省?国民经济和社会发展统计公报", title):
                    reports.setdefault((region, int(match[1])), urljoin(current, link["href"]))
    for (region, year), url in sorted(reports.items()):
        observed = date(year, 1, 1)
        if observed < store.start or date(year, 12, 31) > store.end:
            continue
        key = f"{region}:{year}:{url}"
        if store.is_done(CATEGORY, source, key):
            continue
        try:
            _, paragraphs = html_text(client, url)
        except httpx.HTTPError as exc:
            print(f"{source} {region} {year}：{exc}", flush=True)
            continue
        code, _ = REGION_CATALOGS[region]
        domestic = (
            r"接待(?:国内游客|国内旅游者)(?:人数|人次)?(?:为|达|共)?",
            r"国内(?:旅游(?:总)?收入|游客(?:旅游)?总花费)(?:为|达|共)?",
        )
        whole = (
            r"接待(?:国内外游客|旅游总人数|旅游总人次|游客|旅游者)(?:人数|人次)?(?:为|达|共)?",
            r"(?:实现)?旅游(?:总收入|总花费)(?:为|达|共)?",
        )
        for scope, patterns in (("国内接待", domestic), ("全域接待", whole)):
            for position, p in enumerate(paragraphs):
                if "预计" in p or "目标" in p:
                    continue
                visitors = measured(p, patterns[0], REGION_UNITS)
                if visitors is None:
                    continue
                money = measured(p, patterns[1], REGION_UNITS)
                if money is None and position + 1 < len(paragraphs):
                    following = paragraphs[position + 1]
                    if "预计" not in following:
                        money = measured(following, patterns[1], REGION_UNITS)
                obj = economic_region("province", code, region)
                obj["entity_id"] += "-domestic-tourism" if scope == "国内接待" else "-all-tourism"
                obj["name"] += scope
                count = store.write(CATEGORY, source, "yearly", [
                    {**obj, "date": observed, "visitor_count": int(visitors),
                     "revenue": float(money) if money is not None else None},
                ])
                if count:
                    store.mark_done(CATEGORY, source, [key])
                    print(f"{source} {region} {year} {scope} 写入 {count} 条", flush=True)
                break


def hunan_baseline(store, client):
    from scripts.economic_tourism import CATEGORY, HUNAN_CITY_CODES
    from scripts.economic_services import number

    source = "hunan_city_official_2023"
    if not store.start <= date(2023, 1, 1) <= store.end or store.is_done(CATEGORY, source, HUNAN_BASE):
        return
    soup, _ = html_text(client, HUNAN_BASE)
    batches = []
    for table in soup.select("table"):
        raw = [list(tr.stripped_strings) for tr in table.select("tr") if tr.find_parent("table") is table]
        text = "".join(cell for row in raw[:3] for cell in row)
        if not ("市州" in text and "2023年" in text and "2024年" in text):
            continue
        field = "visitor_count" if ("接待人数" in text and "万人次" in text) else "revenue" if (
            "旅游" in text and "收入" in text and "亿元" in text
        ) else None
        if not field:
            continue
        result = {}
        for row in raw:
            if len(row) < 3:
                continue
            city = row[0].removesuffix("市")
            code = HUNAN_CITY_CODES.get(city + "市")
            if city == "湘西州":
                code = "433100"
            value = number(row[1])
            if code and value is not None:
                result[code] = (
                    city, int(value * 10000) if field == "visitor_count" else float(value * 100_000_000)
                )
        if len(result) >= 10:
            batches.append((field, result))
    merged = {}
    for field, values in batches:
        for key, (city, amount) in values.items():
            merged.setdefault(key, dict(entity_id=f"tourism:city-{key}", name=city, city=city,
                                        category="全域旅游", date=date(2023, 1, 1)))[field] = amount
    if merged:
        count = store.write(CATEGORY, source, "yearly", merged.values())
        store.mark_done(CATEGORY, source, [HUNAN_BASE])
        print(f"{source} 写入 {count} 条", flush=True)

HAINAN_MONTHLY = "https://stats.hainan.gov.cn/tjj/tjsu/jdsj/2026/18gb_list.html"


def hainan_monthly(store, client):
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    import subprocess
    from urllib.parse import urljoin

    source = "hainan_tourism_monthly"
    index, _ = html_text(client, HAINAN_MONTHLY)
    reports = {}
    indexes = {
        int(label): urljoin(HAINAN_MONTHLY, link["href"])
        for link in index.select("a[href]")
        if (label := link.get_text(strip=True)).isdigit()
        and store.start.year <= int(label) <= store.end.year
    }
    for year, link in indexes.items():
        if store.years and year not in store.years:
            continue
        page, _ = html_text(client, link)
        for entry in page.select("a[href]"):
            match = re.fullmatch(r"(20\d{2})年(\d{1,2})月统计月报", entry.get_text(strip=True))
            if match and int(match[1]) == year and entry["href"].lower().endswith(".pdf"):
                day = date(year, int(match[2]), 1)
                if store.start <= day <= store.end and not store.is_done("tourism", source, str(day)):
                    reports[day] = urljoin(link, entry["href"])

    def parse(item):
        day, url = item
        try:
            response = client.get(url)
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                raise ValueError("统计月报链接没有返回 PDF")
            program = ["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"]
            result = subprocess.run(program, input=response.content, capture_output=True, check=True, timeout=20)
            pages = result.stdout.decode("utf-8").split("\f")
            wanted = next((p for p in pages if "旅游基本情况" in p and (
                "接待游客总人数" in re.sub(r"\s+", "", p) or "旅游总人数" in re.sub(r"\s+", "", p)
            )), "")
            if not wanted:
                return day, []
            lines = wanted.splitlines()
            header = next((re.sub(r"\s+", "", line) for line in lines if re.search(r"指\s*标.*月", line)), "")
            if not re.search(rf"指标(?:单位)?{day.month}月(?:份)?1[-—－至]{day.month}月", header):
                raise ValueError("人次和花费表没有明确的当月列")
            values = {
                "all-tourism": ["海南全域接待", r"(?:接待游客总人数|旅游总人数|游客接待总人数)[（(]万人次[）)]",
                                r"旅游总(?:收入|花费)[（(]亿元[）)]"],
                "domestic-tourism": ["海南国内接待", r"(?:其中[:：])?(?:国内游客|接待国内游客)(?:[（(]万人次[）)])?",
                                    r"国内旅游(?:总)?(?:收入|花费)[（(]亿元[）)]"],
                "overnight-tourism": ["海南过夜游客", r"(?:其中[:：])?接待过夜游客(?:[（(]万人次[）)])?", None],
            }
            def monthly_value(pattern):
                if not pattern:
                    return None
                for line in lines:
                    match = re.fullmatch(r"\s*(?:[一二三四五六七八九十]+[、.])?\s*" + pattern
                                         + r"\s+([\d,.]+)\s+[\d,.]+(?:\s+.*)?", line)
                    if match:
                        return Decimal(match[1].replace(",", ""))
                return None
            rows = []
            for key, (label, visits_pattern, revenue_pattern) in values.items():
                visitors = monthly_value(visits_pattern)
                revenue = monthly_value(revenue_pattern)
                if visitors is not None:
                    rows.append({
                        "entity_id": f"tourism:province-460000-{key}", "name": label, "category": "省级地区",
                        "date": day, "visitor_count": int(visitors * 10000),
                        "revenue": float(revenue * 100_000_000) if revenue is not None else None,
                    })
            v = {row["entity_id"].rsplit("-", 2)[-2]: row["visitor_count"] for row in rows}
            if "all" in v and any(value > v["all"] for value in v.values()):
                raise ValueError("海南子项人数超过同月总量")
            return day, rows
        except (httpx.HTTPError, ValueError, subprocess.SubprocessError) as exc:
            print(f"{source} {day}：{exc}", flush=True)
            return day, []

    written = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        per_year = defaultdict(list)
        for day, url in sorted(reports.items()):
            per_year[day.year].append((day, url))
        for year, items in per_year.items():
            keys, rows = [], []
            for day, observations in pool.map(parse, items):
                if observations:
                    rows.extend(observations)
                    keys.append(str(day))
            count = store.write("tourism", source, "monthly", rows)
            store.mark_done("tourism", source, keys)
            written += count
            print(f"{source} {year}：{len(keys)}/{len(items)} 个月，写入 {count} 条", flush=True)
    print(f"{source} 合计 {written} 条", flush=True)
