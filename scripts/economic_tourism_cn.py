"""Published China mainland regional tourism and mobility archives."""

from calendar import monthrange
from datetime import date, datetime
from io import BytesIO
import re
from urllib.parse import urljoin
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


# Checked against the province and city tables in the image-only issues.
# Province columns: total visitors, total spending, domestic visitors, domestic spending, overnight visitors.
HAINAN_IMAGE_PROVINCE = {
    date(2025, 5, 1): ("P020250627546942935848.pdf", (756.65, 147.69, 746.37, 142.76, 506.19)),
    date(2025, 6, 1): ("P020250829566649541172.pdf", (673.74, 136.62, 662.92, 131.53, 488.41)),
    date(2025, 7, 1): ("P020250826564941248718.pdf", (706.87, 161.49, 696.00, 156.20, 546.91)),
}


def hainan_monthly_reports(store, client, source):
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
    return reports


def hainan_monthly(store, client):
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    import subprocess

    source = "hainan_tourism_monthly"
    reports = hainan_monthly_reports(store, client, source)

    def parse(item):
        day, url = item
        reviewed = HAINAN_IMAGE_PROVINCE.get(day)
        if reviewed and url.endswith(reviewed[0]):
            total, spending, domestic, domestic_spending, overnight = reviewed[1]
            return day, [
                {
                    "entity_id": f"tourism:province-460000-{key}", "name": label, "category": "省级地区",
                    "date": day, "visitor_count": round(visits * 10000),
                    "revenue": round(expense * 100_000_000) if expense is not None else None,
                }
                for key, label, visits, expense in (
                    ("all-tourism", "海南全域接待", total, spending),
                    ("domestic-tourism", "海南国内接待", domestic, domestic_spending),
                    ("overnight-tourism", "海南过夜游客", overnight, None),
                )
            ]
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


BAIDU_YANGTZE = "https://data.mendeley.com/public-files/datasets/5zp632d7wm/files/80036c80-9c33-48f4-b084-d5363647d004/file_downloaded"
YANGTZE_CITIES = {
    "Jiangsu Province": {
        "Nanjing": ("320100", "南京"), "Wuxi": ("320200", "无锡"), "Xuzhou": ("320300", "徐州"),
        "Changzhou": ("320400", "常州"), "Suzhou": ("320500", "苏州"), "Nantong": ("320600", "南通"),
        "Lianyungang": ("320700", "连云港"), "Huai'an": ("320800", "淮安"), "Yancheng": ("320900", "盐城"),
        "Yangzhou": ("321000", "扬州"), "Taizhou(JS)": ("321200", "泰州"),
    },
    "Zhejiang Province": {
        "Hangzhou": ("330100", "杭州"), "Ningbo": ("330200", "宁波"), "Wenzhou": ("330300", "温州"),
        "Jiaxin": ("330400", "嘉兴"), "Huzhou": ("330500", "湖州"), "Shaoxing": ("330600", "绍兴"),
        "Jinhua": ("330700", "金华"), "Quzhou": ("330800", "衢州"), "Zhoushan": ("330900", "舟山"),
        "Taizhou(ZJ)": ("331000", "台州"), "Lishui": ("331100", "丽水"),
    },
    "Shanghai": {"Shanghai": ("310000", "上海")},
}


def baidu_yangtze(store, client):
    from scripts.economic_tourism import economic_region

    source = "baiduqianxi_mendeley_yangtze"
    year = 2023
    if not store.start.year <= year <= store.end.year or (store.years and year not in store.years):
        return
    if store.is_done("tourism", source, "mendeley-v1"):
        return
    with store.connect() as con:
        existing = set(con.sql("""
            SELECT DISTINCT entity_id, date FROM tourism
            WHERE migration_in IS NOT NULL AND year(date) = 2023
        """).fetchall())
    response = client.get(BAIDU_YANGTZE)
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as archive:
        asset, = [item for item in archive.namelist() if item.lower().endswith(".xlsx")]
        book = load_workbook(BytesIO(archive.read(asset)), read_only=True, data_only=True)
        try:
            values = iter(book["migration index"].values)
            if tuple(str(cell).strip().lower() for cell in next(values)) != (
                "province/municipality", "city", "type", "date", "index",
            ):
                raise ValueError("迁徙档案字段无法核对")
            pending, conflicts = {}, set()
            for province, city, indicator, day, value in values:
                region = YANGTZE_CITIES.get(province, {}).get(city)
                if not region or indicator != "Move in" or not isinstance(value, (float, int)) or value <= 0:
                    continue
                stamp = str(day)
                observed = date.fromisoformat(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}")
                row = economic_region("city", *region)
                key = row["entity_id"], observed
                if observed.year != year or key in existing:
                    continue
                if key in pending and pending[key]["migration_in"] != value:
                    conflicts.add(key)
                pending[key] = {**row, "date": observed, "migration_in": value}
        finally:
            book.close()
    count = store.write("tourism", source, "daily", (row for key, row in pending.items() if key not in conflicts))
    store.mark_done("tourism", source, ["mendeley-v1"])
    print(f"{source} 写入 {count:,} 条，排除 {len(conflicts)} 个存在不同数值的城市日", flush=True)


BEIJING_TOURISM = "https://whlyj.beijing.gov.cn/zwgk/zxgs/tjxx/"
BEIJING_DISTRICTS = {
    "北京市": "110000", "东城区": "110101", "西城区": "110102", "朝阳区": "110105",
    "丰台区": "110106", "石景山区": "110107", "海淀区": "110108", "门头沟区": "110109",
    "房山区": "110111", "通州区": "110112", "顺义区": "110113", "昌平区": "110114",
    "大兴区": "110115", "怀柔区": "110116", "平谷区": "110117", "密云区": "110118", "延庆区": "110119",
}


def city_stat_pages(store, client, section):
    """Use the publisher's archive year and the period printed in each table."""
    from scripts.economic_services import links

    backlog = {}
    for year in range(store.start.year, store.end.year + 1):
        if store.years and year not in store.years:
            continue
        url = urljoin(BEIJING_TOURISM, f"history/{year}/{section}/")
        try:
            response = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
            if response.status_code in {403, 404}:
                continue
            response.raise_for_status()
        except httpx.HTTPError as exc:
            print(f"北京统计目录 {year}/{section}：{exc}", flush=True)
            continue
        for _, address in links(response):
            if re.search(r"/t20\d{6}_\d+\.html$", address) and f"/{section}/" in address:
                backlog[address] = year
    return backlog


def table_cells(table):
    return [[re.sub(r"\s+", "", td.get_text("", strip=True)) for td in tr.find_all(["td", "th"], recursive=False)]
            for tr in table.select("tr") if tr.find_parent("table") is table]


def beijing_tourism(store, client, districts):
    from bs4 import BeautifulSoup

    source = "beijing_tourism_districts" if districts else "beijing_scenic_activity"
    reports = city_stat_pages(store, client, "fqly" if districts else "lyqhd")
    if districts and store.start.year <= 2025 <= store.end.year:
        reports[urljoin(BEIJING_TOURISM, "202602/t20260224_4536369.html")] = 2025
    for url, year in sorted(reports.items(), key=lambda item: item[1]):
        if store.is_done("tourism", source, url):
            continue
        try:
            response = client.get(url)
            response.raise_for_status()
            page = BeautifulSoup(response.content, "html.parser")
            tables = [table_cells(table) for table in page.select("table")]
            if districts:
                batches = beijing_district_rows(tables, page, year)
            else:
                batches = beijing_scenic_rows(tables, year)
            written = 0
            for (series, frequency), rows in batches.items():
                months = {"yearly": 12, "quarterly": 3}.get(frequency, {"_h1": 6, "_q1_q3": 9}.get(series))
                if months and date(year, months, monthrange(year, months)[1]) > store.end:
                    continue
                written += store.write("tourism", source + series, frequency, rows)
            if written:
                store.mark_done("tourism", source, [url])
                print(f"{source} {year} 写入 {written} 条", flush=True)
        except (httpx.HTTPError, ValueError, IndexError) as exc:
            print(f"{source} {year} {url}：{exc}", flush=True)


def beijing_district_rows(tables, page, year):
    from scripts.economic_services import number

    heading = page.title.get_text("", strip=True) if page.title else ""
    heading = re.sub(r"\s+", "", heading)
    if f"{year}年" not in heading:
        return {}
    if "上半年" in heading:
        series, frequency = "_h1", "irregular"
    elif re.search(r"1[-—–－~至]3季度|前三季度", heading):
        series, frequency = "_q1_q3", "irregular"
    elif re.search(r"[1一第]季度|第一季度", heading):
        series, frequency = "", "quarterly"
    elif re.search(r"季度|半年|累计", heading):
        return {}
    else:
        series, frequency = "", "yearly"
    records = {}
    for grid in tables:
        header = next((r for r in grid[:6] if "净游客量" in r or "分区" in r and "合计" in r), [])
        if not header:
            continue
        if "净游客量" in header and any("万人次" in c for row in grid[:5] for c in row):
            field, column, multiplier = "visitor_count", header.index("净游客量"), 10000
        elif "合计" in header and any("亿元" in c for row in grid[:5] for c in row):
            field, column, multiplier = "revenue", header.index("合计"), 100000000
        else:
            continue
        for row in grid:
            if len(row) <= column or row[0] not in BEIJING_DISTRICTS:
                continue
            name = row[0]
            value = number(row[column])
            if value is None or value < 0:
                continue
            code = BEIJING_DISTRICTS[name]
            entity_id = f"tourism:{'city' if code == '110000' else 'district'}-{code}"
            record = records.setdefault(name, {
                "entity_id": entity_id, "name": name, "city": "北京", "date": date(year, 1, 1),
                "category": "北京全市旅游" if code == "110000" else "北京市分区旅游",
            })
            record[field] = int(value * multiplier) if field == "visitor_count" else float(value * multiplier)
    return {(series, frequency): list(records.values())} if records else {}


def beijing_scenic_rows(tables, year):
    from scripts.economic_services import number

    batches = {}
    for grid in tables:
        header = next((r for r in grid[:4] if "指标名称" in r and "计量单位" in r), [])
        if not header:
            continue
        slots = []
        for i, label in enumerate(header):
            if i < 2:
                continue
            if m := re.fullmatch(r"(\d{1,2})月", label):
                slots.append((i, "", "monthly", date(year, int(m[1]), 1)))
            elif re.fullmatch(r"1[-—－–]2月(?:累计)?", label):
                slots.append((i, "_jan_feb", "irregular", date(year, 1, 1)))
            elif re.fullmatch(r"1[-—－–]12月(?:累计)?|全年", label):
                slots.append((i, "", "yearly", date(year, 1, 1)))
        for i, series, frequency, observed in slots:
            row = {
                "entity_id": "tourism:beijing-scenic-sites", "name": "北京市旅游区（点）",
                "category": "景区收入与入园人次", "city": "北京", "date": observed,
            }
            for raw in grid:
                if len(raw) <= i:
                    continue
                value = number(raw[i])
                if value is None or value < 0:
                    continue
                if raw[:2] == ["营业收入", "万元"]:
                    row["revenue"] = float(value * 10000)
                if raw[:2] in (["接待人数", "万人次"], ["接待人数", "万人"]):
                    row["visitor_count"] = int(value * 10000)
            if "visitor_count" in row or "revenue" in row:
                batches.setdefault((series, frequency), []).append(row)
    return batches


SCENIC_FILINGS = {
    "huangshan-year": "https://static.cninfo.com.cn/finalpage/2025-04-19/1223151684.PDF",
    "huangshan-h1": "https://static.cninfo.com.cn/finalpage/2025-08-27/1224581878.PDF",
    "changbaishan-history": "https://static.cninfo.com.cn/finalpage/2024-04-24/1219771696.PDF",
    "changbaishan-2024": "https://static.cninfo.com.cn/finalpage/2025-05-01/1223444964.PDF",
    "changbaishan-2025": "https://static.cninfo.com.cn/finalpage/2026-03-27/1225034756.PDF",
}


def scenic_operator_counts(store, client):
    import subprocess
    from decimal import Decimal

    source = "scenic_operator_disclosures"
    for report, url in SCENIC_FILINGS.items():
        if store.is_done("tourism", source, url):
            continue
        try:
            response = client.get(url)
            response.raise_for_status()
            body = subprocess.run(
                ["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"], input=response.content,
                capture_output=True, check=True, timeout=25,
            ).stdout.decode("utf-8")
            text = re.sub(r"\s+", "", body)
            amount = r"([\d,.]+)万"
            if report.startswith("huangshan"):
                places = ("huangshan-scenic", "黄山景区", "黄山")
                values = re.search(r"黄山景区累计接待进山游客" + amount + r"人，较去年同期" + amount + "人", text)
                years = (2025, 2024) if report.endswith("h1") else (2024, 2023)
            else:
                places = ("changbaishan-scenic", "长白山景区", "长白山")
                if report == "changbaishan-history":
                    values = re.search(r"2023\s*年\s+2022\s*年\s+2021\s*年\s+2020\s*年\s+2019\s*年\s*\n"
                                       r"\s*游客接待人次[（(]万人次[）)]\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+[\d.]+", body)
                    years = (2023, 2022, 2021, 2020)
                elif report.endswith("2024"):
                    values = re.search(r"待游客" + amount + r"人?[，,]同比增长24\.06%", text)
                    years = (2024,)
                else:
                    values = re.search(r"长白山景区全年接待游客" + amount + "人次", text)
                    years = (2025,)
            if values is None:
                print(f"{source} 原文未匹配 {report}", flush=True)
                continue
            frequency = "irregular" if report.endswith("h1") else "yearly"
            key, name, city = places
            rows = [
                {"entity_id": f"tourism:{key}", "name": name, "city": city, "date": date(year, 1, 1),
                 "category": "景区接待游客（上半年）" if frequency == "irregular" else "景区接待游客",
                 "visitor_count": int(Decimal(value.replace(",", "")) * 10000)}
                for year, value in zip(years, values.groups())
            ]
            written = store.write("tourism", source, frequency, rows)
            if written:
                store.mark_done("tourism", source, [url])
                print(f"{source} {report} 写入 {written} 条", flush=True)
        except (httpx.HTTPError, subprocess.SubprocessError, OSError) as exc:
            print(f"{source} {report}：{exc}", flush=True)


def pudong_scenic_yearbook(store):
    collect_tourism_yearbook(store, "pudong_scenic_yearbook", "economic_tourism_pudong.csv")


def suzhou_tourism_yearbook(store):
    collect_tourism_yearbook(store, "suzhou_tourism_yearbook", "economic_tourism_suzhou.csv")


def collect_tourism_yearbook(store, source, filename):
    import csv
    from decimal import Decimal
    from hashlib import blake2s

    path = store.data_root.parent / "configs" / filename
    with path.open(encoding="utf-8", newline="") as file:
        rows = []
        for record in csv.DictReader(file):
            name = record["name"]
            key = f'{record["year"]}:{name}'
            if store.is_done("tourism", source, key):
                continue
            revenue = record["revenue_10k_yuan"]
            visitors = record["visitors_10k"]
            rows.append((key, {
                "entity_id": record.get("entity_id") or "tourism:shanghai-scenic-" + blake2s(name.encode(), digest_size=8).hexdigest(),
                "name": name, "category": record.get("category", "景区统计年鉴"),
                "city": record.get("city", "上海"),
                "date": date(int(record["year"]), 1, 1),
                "revenue": float(Decimal(revenue) * 10000) if revenue else None,
                "visitor_count": int(Decimal(visitors) * 10000) if visitors else None,
            }))
    written = store.write("tourism", source, "yearly", (row for _, row in rows))
    store.mark_done("tourism", source, (key for key, _ in rows))
    print(f"{source} 写入 {written} 条", flush=True)


def baidu_smoothed_archive(store, client):
    from collections import defaultdict
    from pypinyin import lazy_pinyin

    from scripts.economic_tourism import baidu_names, economic_region, region_level

    source = "baiduqianxi_research_smoothed_in"
    if not store.start.year <= 2022 <= store.end.year or (store.years and 2022 not in store.years):
        return
    paths = (
        "Fig S1/FigS1 a-c_Wave1_Biweekly_Inflow.xlsx",
        "Fig S2/FigS2 a-c_Wave2_Biweekly_Inflow.xlsx",
    )
    if all(store.is_done("tourism", source, path) for path in paths):
        return
    names = baidu_names(client)
    by_pinyin = defaultdict(set)
    for code, native in names.items():
        if region_level(code) != "city":
            continue
        names_for_city = {native, native.removesuffix("市")}
        if native.endswith("自治州"):
            names_for_city.add(native.split("自治州")[0])
        for name in names_for_city:
            by_pinyin["".join(lazy_pinyin(name)).lower()].add(code)
    corrections = {"bayannaoer": "150800", "haixi": "632800", "eerduosi": "150600",
                   "lasa": "540100", "rikaze": "540200", "hohhot": "150100",
                   "harbin": "230100"}
    homophones = {"Fujian_Fuzhou": "350100", "Jiangsu_Suzhou": "320500"}
    root = "https://raw.githubusercontent.com/Liping-Peng/COVID19_China/main/Data/"
    for path in paths:
        if store.is_done("tourism", source, path):
            continue
        response = client.get(root + path)
        response.raise_for_status()
        rows, unknown = {}, set()
        workbook = load_workbook(BytesIO(response.content), read_only=True, data_only=True)
        try:
            values = iter(workbook.active.values)
            headers = next(values)
            idx = [headers.index(field) for field in ("date", "city", "MobilityIndex")]
            for row in values:
                observed, city, estimate = [row[i] for i in idx]
                if observed is None or city is None or estimate is None:
                    continue
                slug = city.split("_", 1)[-1].replace("'", "").lower()
                codes = by_pinyin.get(slug, set())
                code = homophones.get(city) or corrections.get(slug) or (next(iter(codes)) if len(codes) == 1 else None)
                if not code:
                    unknown.add(city)
                    continue
                observed = date.fromisoformat(str(observed)[:10])
                identity = economic_region("city", code, names[code])
                key = (code, observed)
                previous = rows.get(key)
                if previous and previous["migration_in"] != estimate:
                    raise ValueError(f"复现表 {city} {observed} 迁入指数不一致")
                rows[key] = {**identity, "category": "城市迁入指数（七日滑动平均）",
                             "date": observed, "migration_in": estimate}
        finally:
            workbook.close()
        if unknown:
            raise ValueError(f"未识别研究城市 {sorted(unknown)}")
        written = store.write("tourism", source, "daily", rows.values())
        if written:
            store.mark_done("tourism", source, [path])
        print(f"{source} {path} 写入 {written} 条", flush=True)


HAINAN_CITY_CODES = {
    "海口市": "460100", "三亚市": "460200", "三沙市": "460300", "儋州市": "460400",
    "五指山市": "469001", "琼海市": "469002", "文昌市": "469005", "万宁市": "469006",
    "东方市": "469007", "定安县": "469021", "屯昌县": "469022", "澄迈县": "469023",
    "临高县": "469024", "白沙县": "469025", "昌江县": "469026", "乐东县": "469027",
    "陵水县": "469028", "保亭县": "469029", "琼中县": "469030",
}


# The image tables publish numbers in ten thousand visits. Physical PDF pages: May 38, June 47, July 38.
HAINAN_IMAGE_CITY_NAMES = (
    "海口市", "三亚市", "儋州市", "五指山市", "文昌市", "琼海市", "万宁市", "定安县", "屯昌县",
    "澄迈县", "临高县", "东方市", "乐东县", "琼中县", "保亭县", "陵水县", "白沙县", "昌江县",
)
HAINAN_IMAGE_CITY_COUNTS = {
    date(2025, 5, 1): (157.49, 175.70, 54.20, 8.25, 38.66, 42.65, 36.11, 6.23, 4.44,
                      17.46, 12.79, 21.54, 21.06, 5.31, 9.48, 44.23, 6.44, 10.86),
    date(2025, 6, 1): (141.70, 160.62, 51.80, 6.57, 35.29, 47.36, 35.00, 5.50, 4.24,
                      15.35, 10.77, 17.19, 18.59, 4.12, 7.42, 40.83, 5.30, 9.17),
    date(2025, 7, 1): (153.94, 210.56, 57.05, 8.05, 42.20, 53.59, 44.83, 5.32, 5.11,
                      16.00, 11.44, 14.51, 17.55, 4.99, 9.04, 53.91, 5.82, 9.12),
}


def hainan_city_overnight(store, client):
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    from subprocess import SubprocessError, check_output
    from unicodedata import normalize

    from scripts.economic_tourism import economic_region

    source = "hainan_tourism_city_monthly"
    reports = hainan_monthly_reports(store, client, source)

    def row_for(name, day, visits):
        return {**economic_region("city", HAINAN_CITY_CODES[name], name.removesuffix("市")),
                "category": "市县接待过夜游客", "date": day, "visitor_count": round(visits * 10000)}

    def read(item):
        day, url = item
        if day in HAINAN_IMAGE_CITY_COUNTS and url.endswith(HAINAN_IMAGE_PROVINCE[day][0]):
            return day, [row_for(name, day, visits) for name, visits in
                         zip(HAINAN_IMAGE_CITY_NAMES, HAINAN_IMAGE_CITY_COUNTS[day], strict=True)]
        try:
            response = client.get(url)
            response.raise_for_status()
            raw = check_output(["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"],
                               input=response.content, timeout=20).decode()
        except (httpx.HTTPError, SubprocessError) as exc:
            print(f"{source} {day}：{exc}", flush=True)
            return day, []
        rows = {}
        for page in normalize("NFKC", raw).split("\f"):
            lines = [line for line in page.splitlines() if line.strip()]
            if not lines or not re.fullmatch(r"分市县接待过夜人[数次]", re.sub(r"\s+", "", lines[0])):
                continue
            header = re.sub(r"\s+", "", "".join(lines[1:5]))
            if not re.search(rf"(?<!\d){day.month}月1[-—至]{day.month}月", header) or "(万人次)" not in header:
                continue
            for line in lines[4:]:
                match = re.match(r"\s*([^\d]+?)\s+([\d,.]+)\s+", line)
                if not match:
                    continue
                name = re.sub(r"\s+", "", match[1]).removesuffix("(含洋浦)")
                name = re.sub(r"(?:黎族苗族|黎族)自治县$", "县", name)
                if name in HAINAN_CITY_CODES:
                    rows[name] = row_for(name, day, Decimal(match[2].replace(",", "")))
        return day, list(rows.values())

    with ThreadPoolExecutor(max_workers=4) as pool:
        data = list(pool.map(read, sorted(reports.items())))
    rows = [row for _, group in data for row in group]
    written = store.write("tourism", source, "monthly", rows)
    store.mark_done("tourism", source, [str(day) for day, group in data if group])
    print(f"{source} {sum(bool(group) for _, group in data)}/{len(data)} 个月，写入 {written} 条", flush=True)
