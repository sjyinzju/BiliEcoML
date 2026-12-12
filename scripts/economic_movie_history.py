"""Public Film Fund weekly charts and Maoyan historical single-day rankings."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Decimal
from io import BytesIO
from pathlib import Path
import csv
import os
import re
from tempfile import TemporaryDirectory
from unicodedata import normalize
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import httpx

from scripts.economic_ocr import read_ocr


CATEGORY = "movies"
FILM_REPORTS = "https://www.zgdypw.cn/sc/sjbg/"
WEEK_SOURCE = "film_fund_weekly"
MAOYAN_RANK = "https://piaofang.maoyan.com/rankings/day"
RANK_SOURCE = "maoyan_day_rank"


def title_key(text):
    return re.sub(r"[\W_]+", "", normalize("NFKC", text)).casefold()


def film_index(store):
    by_title, by_month = {}, {}
    with store.connect() as con:
        rows = con.sql("""
            SELECT date, entity_id, name, release_date FROM movies
            WHERE source = 'endata_cn_monthly'
        """).fetchall()
    for day, entity_id, name, release in rows:
        key = title_key(name)
        item = (entity_id, name, release)
        by_title.setdefault(key, {})[entity_id] = item
        by_month.setdefault((key, day), {})[entity_id] = item
    return by_title, by_month


def resolve_film(index, title, day, last):
    by_title, by_month = index
    key = title_key(title)
    matches = {
        **by_month.get((key, day.replace(day=1)), {}),
        **by_month.get((key, last.replace(day=1)), {}),
    } or by_title.get(key, {})
    if len(matches) == 1:
        return next(iter(matches.values()))
    exact = [row for row in matches.values() if normalize("NFKC", row[1]) == normalize("NFKC", title)]
    return exact[0] if len(exact) == 1 else None


def charts(store, client):
    def get_links(url):
        response = client.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")
        links = {}
        for link in soup.select("a[href]"):
            name = link.get_text("", strip=True)
            match = re.search(r"全国电影票房周报[（(]\s*(\d{4})[.](\d{1,2})[.](\d{1,2})"
                              r"\s*[-—－至]\s*(?:(\d{4})[.])?(\d{1,2})[.](\d{1,2})", name)
            if not match:
                continue
            year, month, day, end_year, end_month, end_day = match.groups()
            begin = date(int(year), int(month), int(day))
            finish = date(int(end_year or year), int(end_month), int(end_day))
            if (store.start <= begin <= finish <= store.end and begin.weekday() == 0
                    and (finish - begin).days == 6 and (not store.years or begin.year in store.years)):
                links[begin] = urljoin(str(response.url), link["href"])
        return links, response.text

    reports, html = get_links(FILM_REPORTS)
    pages = re.search(r'createPageHTML\((\d+),\s*0,', html)
    if not pages:
        raise ValueError("专资办周报目录未显示分页")
    with ThreadPoolExecutor(max_workers=4) as pool:
        urls = [urljoin(FILM_REPORTS, f"index_{i}.shtml") for i in range(1, int(pages[1]))]
        for future in [pool.submit(get_links, url) for url in urls]:
            try:
                result, _ = future.result()
                reports.update(result)
            except httpx.HTTPError as exc:
                print(f"{WEEK_SOURCE} 目录：{exc}", flush=True)
    return sorted((day, url) for day, url in reports.items()
                  if not store.is_done(CATEGORY, WEEK_SOURCE, str(day)))


def chart_images(client, url, directory, day):
    from PIL import Image, ImageOps

    response = client.get(url)
    response.raise_for_status()
    page = BeautifulSoup(response.content, "html.parser")
    pictures = [image["src"] for image in page.select("img[src]") if re.search(r"(?:^|/)W0", image["src"])]
    if not pictures:
        return []
    asset = client.get(urljoin(str(response.url), pictures[0]))
    asset.raise_for_status()
    with Image.open(BytesIO(asset.content)) as original:
        width, height = original.size
        crop = original.crop((0, round(width * 0.40), width, min(height, round(width * 1.85))))
        crop = ImageOps.grayscale(crop)
        results = []
        for n, (target_width, variant) in enumerate(((1700, crop), (2100, ImageOps.autocontrast(crop, cutoff=0.3)))):
            path = directory / f"{day}-{n}.png"
            target_height = round(variant.height * target_width / width)
            variant.resize((target_width, target_height), Image.Resampling.LANCZOS).save(path)
            results.append((path, target_width))
    return results


def chart_number(text, whole=False):
    text = normalize("NFKC", text).replace(" ", "").replace("·", ".").replace("。", ".")
    if not whole and re.fullmatch(r"\d+,\d{1,2}", text):
        text = text.replace(",", ".")
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", text):
        text = text.replace(",", "")
    pattern = r"\d+" if whole else r"\d+(?:\.\d{1,2})?"
    return Decimal(text) if re.fullmatch(pattern, text) else None


def parse_chart(lines, width):
    # Locate the published top-15 header and use its column centres to bind OCR digits to rows.
    labelled = [("".join(w[0] for w in line), line) for line in lines if line]
    title = next((line for text, line in labelled
                  if re.search(r"前\s*1\s*5.{0,3}票房排", text)), None)
    if title is None:
        return {}
    top = title[0][2]
    headings = {}
    for text, line in labelled:
        x = (line[0][1] + line[-1][1] + line[-1][3]) / (2 * width)
        y = line[0][2]
        if not top < y < top + 0.13 * width:
            continue
        if "万元" in text and 0.49 < x < 0.67:
            headings["box_office"] = x
        if text == "人次" and 0.65 < x < 0.97:
            headings["audience_count"] = x
        if text == "场次" and 0.63 < x < 0.79:
            headings["screening_count"] = x
    if "box_office" not in headings:
        return {}
    if "audience_count" not in headings:
        # In the newer layout, the rightmost column is the cumulative receipt
        # (yuan with a 万 or 亿 suffix), and audience is the column to its left.
        rightmost = sum(line[0][1] > width * 0.82 and line[0][2] > top + width * 0.15
                        and bool(re.search(r"[万亿]", text)) for text, line in labelled)
        if rightmost >= 3:
            headings["audience_count"] = 0.762 if headings["box_office"] > 0.585 else 0.726
        elif "screening_count" in headings:
            headings["audience_count"] = 0.9
        else:
            return {}
    words = [(value, (x + w / 2) / width, (y + h / 2) / width)
             for line in lines for value, x, y, w, h in line if y > top]
    ranks = []
    for text, line in labelled:
        if line[0][1] < 0.11 * width and top < line[0][2] < top + width and re.fullmatch(r"\d{1,2}", text):
            rank = int(text)
            if 1 <= rank <= 15:
                ranks.append((rank, sum(w[2] + w[4] / 2 for w in line) / (width * len(line))))
    ranks.sort(key=lambda item: item[1])
    if not ranks or ranks[0][0] != 1:
        return {}

    rows = {}
    for rank, y in ranks:
        if rank in rows or (rows and rank <= max(rows)):
            break
        def cell(left, right, tolerance):
            selected = [(value, x, py) for value, x, py in words if left < x < right and abs(py - y) < tolerance]
            return "".join(value for value, x, py in sorted(selected, key=lambda w: (round((w[2] - y) / 0.024), w[1])))
        name = cell(0.09, headings["box_office"] - 0.083, 0.021)
        fields = {field: chart_number(cell(x - 0.068, x + 0.068, 0.017), field != "box_office")
                  for field, x in headings.items()}
        if name:
            rows[rank] = name, fields
    return rows


def weekly_rows(index, day, first, second):
    selected = {}
    for rank in sorted(first.keys() & second.keys()):
        a_name, a_fields = first[rank]
        b_name, b_fields = second[rank]
        a = resolve_film(index, a_name, day, day + timedelta(days=6))
        b = resolve_film(index, b_name, day, day + timedelta(days=6))
        if (not a and not b) or (a and b and a[0] != b[0]):
            continue
        entity_id, name, release_date = a or b
        confirmed = {key: value for key, value in a_fields.items() if value is not None and value == b_fields.get(key)}
        gross = confirmed.get("box_office")
        audience = confirmed.get("audience_count")
        if gross is None and audience is None:
            continue
        if gross and audience and not 7 <= gross * 10000 / audience <= 180:
            continue
        if entity_id in selected:
            continue
        selected[entity_id] = {
            "entity_id": entity_id, "name": name, "release_date": release_date,
            "category": "大陆院线周榜前15", "date": day,
            "box_office": float(gross * 10000) if gross is not None else None,
            "audience_count": int(audience) if audience is not None else None,
            "screening_count": int(confirmed["screening_count"]) if "screening_count" in confirmed else None,
        }
    return selected.values()


def verified_weekly_rows(store, index):
    # Original top-15 charts whose tinted layout produces incorrect OCR digits.
    path = store.data_root.parent / "configs/economic_movie_weekly.csv"
    weeks = {}
    with path.open(encoding="utf-8", newline="") as file:
        for entry in csv.DictReader(file):
            day = date.fromisoformat(entry["date"])
            weeks.setdefault(day, []).append(entry)
    for day, entries in weeks.items():
        if not store.start <= day <= day + timedelta(days=6) <= store.end:
            continue
        if store.is_done(CATEGORY, WEEK_SOURCE, str(day)):
            continue
        readings = {
            rank: (entry["name"], {
                "box_office": Decimal(entry["box_office_10k_yuan"]),
                "audience_count": Decimal(entry["audience_count"]),
            })
            for rank, entry in enumerate(entries, start=1)
        }
        rows = list(weekly_rows(index, day, readings, readings))
        if len(rows) != len(entries):
            raise ValueError(f"{day} 专资办人工核验表尚有影片或数值未匹配")
        written = store.write(CATEGORY, WEEK_SOURCE, "weekly", rows)
        store.mark_done(CATEGORY, WEEK_SOURCE, [str(day)])
        print(f"{WEEK_SOURCE} {day} 原图核验：{written} 条", flush=True)


def film_weekly(store):
    index = film_index(store)
    verified_weekly_rows(store, index)
    if os.name != "nt":
        print(f"{WEEK_SOURCE} 读取图表需要 Windows OCR", flush=True)
        return
    with httpx.Client(timeout=18, follow_redirects=True) as client, ThreadPoolExecutor(max_workers=4) as pool:
        reports = charts(store, client)
        print(f"{WEEK_SOURCE} 待解析 {len(reports)} 周", flush=True)
        store.state_dir.mkdir(parents=True, exist_ok=True)
        for offset in range(0, len(reports), 12):
            with TemporaryDirectory(prefix="film-week-", dir=store.state_dir) as temp:
                directory = Path(temp)
                items = {day: pool.submit(chart_images, client, url, directory, day)
                         for day, url in reports[offset:offset + 12]}
                paths, dates = [], []
                for day, future in items.items():
                    try:
                        images = future.result()
                    except (httpx.HTTPError, OSError, ValueError) as exc:
                        print(f"{WEEK_SOURCE} {day}：{exc}", flush=True)
                        continue
                    if images:
                        paths.extend(images)
                        dates.append(day)
                if not paths:
                    continue
                charts_data = read_ocr([path for path, _ in paths], directory)
                readings = [parse_chart(chart, width) for chart, (_, width) in zip(charts_data, paths)]
                batch, keys = [], []
                for i, day in enumerate(dates):
                    rows = list(weekly_rows(index, day, *readings[2 * i:2 * i + 2]))
                    if rows:
                        batch.extend(rows)
                        keys.append(str(day))
                written = store.write(CATEGORY, WEEK_SOURCE, "weekly", batch)
                store.mark_done(CATEGORY, WEEK_SOURCE, keys)
                print(f"{WEEK_SOURCE} {dates[0]} 至 {dates[-1]}：{written} 条，{len(keys)}/{len(dates)} 周", flush=True)

def maoyan_rank(store):
    key = f"{store.start}:{store.end}"
    if store.is_done(CATEGORY, RANK_SOURCE, key):
        return
    index = film_index(store)
    rows, ambiguous = {}, set()
    with httpx.Client(timeout=15, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}) as client:
        for tab, label in ((0, "单日票房"), (1, "首日票房")):
            response = client.get(MAOYAN_RANK, params={"tab": tab})
            response.raise_for_status()
            page = BeautifulSoup(response.content, "html.parser")
            table = next((t for t in page.select("table") if label in t.get_text() and "万元" in t.get_text()), None)
            if table is None:
                raise ValueError(f"猫眼{label}榜的表头无法核对")
            for tr in table.select("tbody tr[data-com]"):
                columns = tr.select("td")
                if len(columns) != 4:
                    continue
                name = columns[1].get_text("", strip=True)
                match = re.search(r"\d{4}-\d{2}-\d{2}", columns[3].get_text())
                amount = chart_number(columns[2].get_text("", strip=True))
                if not match or amount is None:
                    continue
                day = date.fromisoformat(match[0])
                if not store.start <= day <= store.end:
                    continue
                film = resolve_film(index, name, day, day)
                if not film:
                    continue
                entity_id, name, release_date = film
                item = (entity_id, day)
                entry = {
                    "entity_id": entity_id, "name": name, "release_date": release_date,
                    "category": f"猫眼大陆影片{label}排行", "date": day,
                    "box_office": float(amount * 10000),
                }
                if item in rows and rows[item]["box_office"] != entry["box_office"]:
                    ambiguous.add(item)
                else:
                    rows[item] = entry
    inserted = store.write(CATEGORY, RANK_SOURCE, "daily", (v for k, v in rows.items() if k not in ambiguous))
    if inserted:
        store.mark_done(CATEGORY, RANK_SOURCE, [key])
    print(f"{RANK_SOURCE} 写入 {inserted} 条，排除 {len(ambiguous)} 条同日冲突", flush=True)

def film_news_history(store):
    source = "china_film_news_history"
    path = store.data_root.parent / "configs/economic_movie_news.csv"
    index = film_index(store)
    with store.connect() as connection:
        official = set(connection.sql(
            "SELECT entity_id, date, frequency FROM movies WHERE source = 'film_fund_weekly'"
        ).fetchall())
    batches = {}
    unmatched = set()
    with path.open(encoding="utf-8", newline="") as file:
        for entry in csv.DictReader(file):
            day = date.fromisoformat(entry["date"])
            frequency = entry["frequency"]
            last = day + timedelta(days=6) if frequency == "weekly" else day
            if not store.start <= day <= last <= store.end:
                continue
            key = f'{frequency}:{day}:{entry["name"]}:{entry["url"]}'
            if store.is_done(CATEGORY, source, key):
                continue
            name = entry["name"]
            if name == "大盘":
                film = ("movies:cn-market", "大陆电影市场", None)
            else:
                alias = {
                    "数码宝贝：最后的进化": "数码宝贝大冒险：最后的进化",
                }.get(name, name)
                if name == "花木兰":
                    # 中国电影报的 2020 年 9 月周报明确指迪士尼真人版。
                    candidates = index[0][title_key(name)]
                    matches = [row for row in candidates.values() if row[2] == date(2020, 9, 11)]
                    film = matches[0] if len(matches) == 1 else None
                else:
                    film = resolve_film(index, alias, day, last)
                if not film:
                    unmatched.add(name)
                    continue
            entity_id, name, release = film
            if (entity_id, day, frequency) in official:
                continue
            batches.setdefault(frequency, []).append((key, {
                "entity_id": entity_id, "name": name, "release_date": release, "date": day,
                "category": "全国大陆票房" if entity_id == "movies:cn-market" else "大陆院线报道票房",
                "box_office": float(Decimal(entry["box_office_10k_yuan"]) * 10000),
                **{field: int(entry[field]) for field in ("audience_count", "screening_count") if entry[field]},
            }))
    for frequency, entries in batches.items():
        written = store.write(CATEGORY, source, frequency, (row for _, row in entries))
        store.mark_done(CATEGORY, source, {url for url, _ in entries})
        print(f"{source} {frequency} 写入 {written} 条", flush=True)
    if unmatched:
        print(f"{source} 未匹配片名 {sorted(unmatched)}", flush=True)
