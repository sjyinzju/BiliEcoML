"""Published China market sales and domestic publisher operating results."""

from calendar import monthrange
from datetime import date
from decimal import Decimal
from io import BytesIO
import re
import subprocess
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import httpx
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from scripts.economic_games_market import (
    DIANDIAN_SOURCE, QIMAI_SOURCE, QINGCI_SOURCE, collect_diandian, collect_qimai, collect_qingci,
)


CGIGC = "https://manage.cgigc.com.cn/api/"
TENCENT_RESULTS = "https://www.tencent.net.cn/investors/results/"
CN_MARKETS = {
    "all": ("中国大陆游戏市场", r"(?:中国|我国|国内)游戏市场"),
    "mobile": ("中国大陆移动游戏市场", r"移动游戏市场"),
    "client": ("中国大陆客户端游戏市场", r"客户端游戏市场"),
    "web": ("中国大陆网页游戏市场", r"网页游戏市场"),
    "console": ("中国大陆主机游戏市场", r"主机游戏市场"),
    "esports": ("中国大陆电子竞技游戏市场", r"电子竞技游戏市场"),
    "self-developed": ("中国自主研发游戏大陆市场", r"(?:中国)?(?:自主研发游戏(?:在)?国内市场|国内自主研发游戏)"),
}
REPORT_PERIOD = re.compile(r"(20\d{2})\s*年\s*(?:(1\s*[-—–―至]\s*6月|第[一二三四]季度|度)\s*)?中国游戏产业报告")
XD_FILINGS = {
    ("yearly", 2025): "https://www.hkexnews.hk/listedco/listconews/sehk/2026/0429/2026042903789_c.pdf",
    ("yearly", 2024): "https://www.hkexnews.hk/listedco/listconews/sehk/2025/0429/2025042902019_c.pdf",
    ("irregular", 2025): "https://www.hkexnews.hk/listedco/listconews/sehk/2025/0929/2025092900643_c.pdf",
    ("yearly", 2023): "https://www1.hkexnews.hk/listedco/listconews/sehk/2024/0425/2024042502850_c.pdf",
    ("yearly", 2022): "https://www1.hkexnews.hk/listedco/listconews/sehk/2023/0426/2023042600893_c.pdf",
    ("irregular", 2023): "https://www1.hkexnews.hk/listedco/listconews/sehk/2023/0926/2023092600397_c.pdf",
}


def report_text(html):
    return re.sub(r"\s+", "", BeautifulSoup(html, "html.parser").get_text(" ", strip=True))


def market_rows(body, observed):
    for key, (label, signature) in CN_MARKETS.items():
        match = re.search(signature + r"(?:的)?实际销售收入(?:为|共计|达到|达|共|约|为约)?([\d,.]+)亿元", body)
        if match:
            yield {
                "entity_id": f"games:cn-market-{key}", "name": label,
                "category": "中国大陆游戏市场", "date": observed,
                "revenue": float(Decimal(match[1].replace(",", "")) * 100_000_000),
            }


def cgigc_catalog(client, endpoint, title):
    reply = client.post(CGIGC + endpoint + "/Search", json={"Page": 1, "Limit": 100, "Title": title, "Type": ""})
    reply.raise_for_status()
    result = reply.json()
    if not result.get("Success"):
        raise ValueError(f"游戏工委公开目录不可读 {endpoint}")
    return result["Data"]["Data"]


def cgigc_detail(client, endpoint, identifier):
    reply = client.get(f"{CGIGC}{endpoint}/{identifier}")
    reply.raise_for_status()
    result = reply.json()
    if not result.get("Success"):
        raise ValueError(f"游戏工委报告不可读 {identifier}")
    return result["Data"]


def industry_reports(store, client):
    source = "cgigc_cn_sales"
    results = {}
    checkpoints = []
    for index in ("ReportInfo", "NewsInfo"):
        for item in cgigc_catalog(client, index, "中国游戏产业报告"):
            period = REPORT_PERIOD.search(item["Title"])
            if not period:
                continue
            year = int(period[1])
            if not store.start.year <= year <= store.end.year:
                continue
            term = re.sub(r"\s+", "", period[2] or "")
            if term.startswith("1"):
                frequency, observed, end = "irregular", date(year, 1, 1), date(year, 6, 30)
            elif term.startswith("第"):
                month = "一二三四".index(term[1]) * 3 + 1
                frequency, observed = "quarterly", date(year, month, 1)
                end = date(year, month + 2, monthrange(year, month + 2)[1])
            else:
                frequency, observed, end = "yearly", date(year, 1, 1), date(year, 12, 31)
            checkpoint = f"{index}:{item['ID']}"
            if end > store.end or store.is_done("games", source, checkpoint):
                continue
            try:
                article = cgigc_detail(client, index, item["ID"])
                body = report_text(article["Content"] or "")
                rows = list(market_rows(body, observed))
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                print(f"{source} {item['Title']}：{exc}", flush=True)
                continue
            if rows:
                for row in rows:
                    slot = frequency, observed, row["entity_id"]
                    prior = results.get(slot)
                    if prior and prior["revenue"] != row["revenue"]:
                        print(f"{source} {observed} {row['entity_id']} 公告版本不一致，采用报告目录数值", flush=True)
                        continue
                    results[slot] = row
                checkpoints.append(checkpoint)
    for frequency in ("yearly", "quarterly", "irregular"):
        rows = [row for (freq, _, _), row in results.items() if freq == frequency]
        count = store.write("games", source, frequency, rows)
        if count:
            print(f"{source} {frequency} 写入 {count} 条", flush=True)
    store.mark_done("games", source, checkpoints)


def pdf_text(client, url, max_pages):
    response = client.get(url)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        raise ValueError("公告链接返回非 PDF 正文")
    reader = PdfReader(BytesIO(response.content))
    return "\n".join(page.extract_text(extraction_mode="layout") for page in reader.pages[:max_pages])


def tencent_reports(store, client):
    source = "tencent_cn_game_revenue"
    response = client.get(TENCENT_RESULTS)
    response.raise_for_status()
    page = BeautifulSoup(response.content, "html.parser")
    quarter_numbers = {"First": 1, "Second": 2, "Third": 3, "Fourth": 4}
    observed_reports = {}
    for link in page.find_all("a", href=True):
        if link.get_text(" ", strip=True) not in {"Earnings Releases", "HKEX Announcement"}:
            continue
        heading = link.find_previous(["h2", "h3"])
        title = heading.get_text(" ", strip=True) if heading else ""
        period = re.search(r"(20\d{2}).*?(First|Second|Third|Fourth) Quarter Results", title, re.I)
        if not period:
            continue
        year, quarter = int(period[1]), quarter_numbers[period[2].title()]
        month = (quarter - 1) * 3 + 1
        observed = date(year, month, 1)
        if store.start <= observed and date(year, month + 2, monthrange(year, month + 2)[1]) <= store.end:
            observed_reports.setdefault(observed, []).append(link["href"])
    for observed, options in sorted(observed_reports.items()):
        if store.is_done("games", source, str(observed)):
            continue
        for url in options:
            try:
                body = " ".join(pdf_text(client, url, 9).split())
                match = re.search(r"Domestic Games revenues?\s+(?:(?:were|was)\s+|(?:(?!\bInternational\b)[^.]){0,95}?\bto\s+)"
                                  r"RMB\s*([\d,.]+)\s+billion", body, re.I)
                if not match:
                    continue
                revenue = float(Decimal(match[1].replace(",", "")) * 1_000_000_000)
                rows = [{"entity_id": "games:tencent-domestic", "name": "腾讯本土市场游戏业务",
                         "category": "中国大陆游戏发行商", "date": observed, "revenue": revenue}]
                count = store.write("games", source, "quarterly", rows)
                store.mark_done("games", source, [str(observed)])
                print(f"{source} {observed} 写入 {count} 条", flush=True)
                break
            except (httpx.HTTPError, ValueError, PdfReadError) as exc:
                print(f"{source} {observed}：{exc}", flush=True)


def xd_reports(store, client):
    source = "xd_hkex_cn"
    for (frequency, year), url in XD_FILINGS.items():
        key = f"filing-v2:{frequency}:{year}"
        if store.is_done("games", source, key):
            continue
        try:
            if year < store.start.year or date(year, 6 if frequency == "irregular" else 12, 30) > store.end:
                continue
            response = client.get(url)
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                raise ValueError("公告链接返回非 PDF 正文")
            result = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"],
                                    input=response.content, capture_output=True, check=True, timeout=20)
            body = result.stdout.decode("utf-8")
        except (httpx.HTTPError, ValueError, OSError, subprocess.SubprocessError) as exc:
            print(f"{source} {key}：{exc}", flush=True)
            continue
        lines = [re.sub(r"\s+", " ", line.strip()) for line in body.splitlines()]
        top = "\n".join(lines[:650])
        reported = re.search(r"TapTap\s*中[國国]版\s*(?:App\s*)?平均月活[躍跃]用[戶户]\s+([\d,]+)\s+([\d,]+)", top)
        rows = {}
        if reported:
            for year_observed, amount in ((year, reported[1]), (year - 1, reported[2])):
                series = "xd_taptap_cn_half" if frequency == "irregular" else "xd_taptap_cn"
                rows.setdefault(series, []).append({
                    "entity_id": "games:taptap-cn", "name": "TapTap 中国版平台",
                    "category": "中国大陆游戏分发平台的平均月活", "date": date(year_observed, 1, 1),
                    "active_players": int(amount.replace(",", "")) * 1000,
                })
        separate = re.search(r"遊戲運營收入[\s\S]{0,180}\n中[國国]大[陸陆]\s+([\d,]+)\s+([\d,]+)", "\n".join(lines))
        if separate:
            for year_observed, amount in ((year, separate[1]), (year - 1, separate[2])):
                series = "xd_games_cn_half" if frequency == "irregular" else "xd_games_cn"
                rows.setdefault(series, []).append({
                    "entity_id": "games:xd-china", "name": "心动中国大陆游戏运营",
                    "category": "中国大陆游戏发行商", "date": date(year_observed, 1, 1),
                    "revenue": int(amount.replace(",", "")) * 1000,
                })
        for series, entries in rows.items():
            count = store.write("games", series, frequency, entries)
            print(f"{series} {key} 写入 {count} 条", flush=True)
        if rows:
            store.mark_done("games", source, [key])


def collect(store, client, sources):
    handlers = {"cgigc_cn_sales": industry_reports, "cgigc_cn_monthly": cgigc_monthly,
                "tencent_cn_game_revenue": tencent_reports, "xd_hkex_cn": xd_reports,
                "gbit_cn_game_filings": gbit_product_reports, QIMAI_SOURCE: collect_qimai,
                DIANDIAN_SOURCE: collect_diandian, QINGCI_SOURCE: collect_qingci}
    for source, handler in handlers.items():
        if not sources or source in sources:
            try:
                handler(store, client)
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                print(f"{source}：{exc}", flush=True)

def cgigc_monthly(store, client):
    source = "cgigc_cn_sales"
    endpoint = "IndustryMonthlyInfo"
    original = "https://fileserver.cgigc.com.cn/2021-11-17/3297652ea91e4ab6b7e891c343d76112.pdf"
    anchored_day = date(2020, 8, 1)
    if store.start <= anchored_day <= store.end and not store.is_done("games", source, original):
        body = "".join(pdf_text(client, original, 31).split())
        match = re.search(r"中国游戏产业数据[（(]2020年8月[）)]", body)
        if match:
            rows = list(market_rows(body[match.start():], anchored_day))
            wrote = store.write("games", source, "monthly", rows)
            if rows:
                store.mark_done("games", source, [original])
                print(f"{source} 月刊 {anchored_day} 写入 {wrote} 条", flush=True)
    for item in cgigc_catalog(client, endpoint, "游戏产业资讯"):
        if str(store.start.year) not in item["Title"] and store.start.year > 2020:
            continue
        key = f"{endpoint}:{item['ID']}"
        if store.is_done("games", source, key):
            continue
        try:
            issue = cgigc_detail(client, endpoint, item["ID"])
            attachment = issue.get("MonthlyPdf")
            if not attachment:
                continue
            url = urljoin("https://fileserver.cgigc.com.cn/", attachment["Path"])
            url = url.replace("http:", "https:", 1)
            if url == original:
                continue
            pdf = client.get(url)
            pdf.raise_for_status()
            if not pdf.content.startswith(b"%PDF"):
                raise ValueError("月刊链接返回非 PDF")
            document = PdfReader(BytesIO(pdf.content))
            for i, page in enumerate(document.pages):
                if "/Contents" not in page:
                    continue
                text = re.sub(r"\s+", "", page.extract_text(extraction_mode="layout"))
                if match := re.search(r"中国游戏产业数据[（(](20\d{2})年(\d{1,2})月[）)]", text):
                    day = date(int(match[1]), int(match[2]), 1)
                    if not store.start <= day <= store.end:
                        break
                    topic = "".join(
                        re.sub(r"\s+", "", p.extract_text(extraction_mode="layout"))
                        for p in document.pages[i:i + 7] if "/Contents" in p
                    )
                    rows = list(market_rows(topic, day))
                    count = store.write("games", source, "monthly", rows)
                    if rows:
                        store.mark_done("games", source, [key])
                        print(f"{source} 月刊 {day} 写入 {count} 条", flush=True)
                    break
        except (httpx.HTTPError, KeyError, ValueError, PdfReadError) as exc:
            print(f"{source} {item['Title']}：{exc}", flush=True)


GBIT_TITLES = {
    "《问道》端游": ("gbit-wendao-pc-cn", "问道（大陆端游）", None),
    "《问道手游》": ("gbit-wendao-mobile-cn", "问道手游（大陆版）", None),
    "《一念逍遥（大陆版）》": ("gbit-yinianxiaoyao-cn", "一念逍遥（大陆版）", None),
    "《奥比岛：梦想国度》": ("gbit-aobidao-cn", "奥比岛：梦想国度（大陆版）", None),
    "《杖剑传说（大陆版）》": ("gbit-zhangjian-cn", "杖剑传说（大陆版）", date(2025, 5, 29)),
    "《问剑长生（大陆版）》": ("gbit-wenjian-cn", "问剑长生（大陆版）", date(2025, 1, 2)),
    "《道友来挖宝》": ("gbit-daoyou-cn", "道友来挖宝（大陆版）", date(2025, 5, 9)),
}
MONEY = r"([\d,]+(?:\.\d+)?)"
GBIT_FILINGS = {
    2023: "https://static.cninfo.com.cn/finalpage/2024-07-09/1220560057.PDF",
    2024: "https://static.cninfo.com.cn/finalpage/2025-03-28/1222922127.PDF",
    2025: "https://static.cninfo.com.cn/finalpage/2026-03-27/1225034641.PDF",
    2026: "https://static.cninfo.com.cn/finalpage/2026-08-14/1225471835.PDF",
}


def gbit_product_reports(store, client):
    source = "gbit_cn_game_filings"
    for filed, url in GBIT_FILINGS.items():
        if store.is_done("games", source, url):
            continue
        first_year = 2021 if filed == 2023 else filed
        if first_year > store.end.year or filed < store.start.year:
            continue
        response = client.get(url)
        response.raise_for_status()
        report = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"],
                                input=response.content, capture_output=True, check=True, timeout=25).stdout.decode("utf-8")
        groups = {}

        def include(title, year, series, amount=None, users=None, partial=False):
            key, name, released = GBIT_TITLES[title]
            scale = Decimal("100000000") if filed >= 2024 else Decimal("10000")
            observed = date(year, 2 if partial and year == 2021 else 1, 1)
            row = {
                "entity_id": f"games:{key}", "name": name, "release_date": released, "date": observed,
                "category": "大陆版本玩家充值流水" if series == "gbit_cn_game_receipts" else "大陆版本游戏运营",
                "revenue": float(Decimal(amount.replace(",", "")) * scale) if amount else None,
                "active_players": float(Decimal(users.replace(",", "")) * 10000) if users else None,
            }
            groups.setdefault((series, "irregular" if partial else "yearly"), []).append(row)

        if filed == 2023:
            metrics = {}
            title_pattern = re.compile(r"^\s*[1234][）)]\s*(《[^》]+》(?:端游)?)", re.M)
            for title in title_pattern.finditer(report):
                name = title[1]
                if name not in GBIT_TITLES:
                    continue
                detail = report[title.end():title.end() + 3100]
                detail = re.split(r"\n\s*[234][）)]《", detail, maxsplit=1)[0]
                if name == "《奥比岛：梦想国度》":
                    values = re.search(r"收入分别为\s*" + MONEY + r"\s*万元[、,，]\s*" + MONEY + r"\s*万元", detail)
                    if values:
                        for year, amount in zip((2022, 2023), values.groups()):
                            include(name, year, "gbit_cn_game_financials", amount)
                    continue
                for field, pattern in (
                    ("operating", r"营业收入（万元）"), ("gross", r"流水总额（万元）"), ("active", r"月均活跃用户数（万户）"),
                ):
                    if match := re.search(r"^\s*" + pattern + r"\s+([^\r\n]+)", detail, re.M):
                        values = [v for v in match[1].split() if re.fullmatch(MONEY, v)]
                        if len(values) != 3:
                            raise ValueError(f"{name} 在年报函中缺少三列 {field}")
                        metrics[field, name] = values
            for name in GBIT_TITLES.keys() - {"《奥比岛：梦想国度》"}:
                amounts = metrics.get(("operating", name))
                gross = metrics.get(("gross", name))
                active = metrics.get(("active", name))
                if not (amounts and gross and active):
                    continue
                for year, revenue, player_payments, users in zip((2023, 2022, 2021), amounts, gross, active):
                    partial = year == 2021 and name == "《一念逍遥（大陆版）》"
                    include(name, year, "gbit_cn_game_financials", revenue, users, partial)
                    include(name, year, "gbit_cn_game_receipts", player_payments, partial=partial)
        else:
            heading = re.search(r"(?:总流水|流水)[1¹]?\s*金额如下[：:]", report)
            if not heading:
                continue
            table = report[heading.end():heading.end() + 2100]
            if "单位：亿元" not in table:
                raise ValueError("主要产品流水表未标注亿元")
            for title in GBIT_TITLES:
                if match := re.search(r"^\s*" + re.escape(title) + r"\s+" + MONEY, table, re.M):
                    include(title, filed, "gbit_cn_game_receipts", match[1], partial=filed == 2026)

        if groups:
            count = 0
            for (series, frequency), rows in groups.items():
                count += store.write("games", series, frequency, rows)
            if count:
                store.mark_done("games", source, [url])
            print(f"{source} {filed} 写入 {count} 条", flush=True)
