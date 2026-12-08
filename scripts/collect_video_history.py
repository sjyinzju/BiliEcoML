"""Collect dated video metadata from public archives into the existing video table."""

import argparse
import asyncio
import ast
import calendar
import csv
import io
import json
import os
import re
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from html import unescape
from itertools import islice, zip_longest
from pathlib import Path
from threading import Event, Lock
from urllib.parse import parse_qs, urlencode, urlsplit
from zoneinfo import ZoneInfo

import httpx
import polars as pl
import yaml
from bpi import AsyncBpiClient
from bpi.errors import ApiError, BpiError
from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_url

from collect_archive_video_pages import INITIAL_STATE
from collect_video_details import text_or_null
from collect_archive_region_stats import ROUTE as LEGACY_REGION_ROUTE, observations as archived_observations
from collect_everyday import aid_to_bvid
from collect_hot_search import REQUEST_HEADERS, WAYBACK, decode_json_payload
from collect_interactions import AccessLimit, Bilibili, video_fields
from collect_videos import BVID, merge_month
from database import ParquetStore


START = date(2020, 1, 1)
END = date(2024, 12, 31)
CHINA_TIME = ZoneInfo("Asia/Shanghai")
HEADERS = {"User-Agent": "BiliEcoML/1.0 research collector"}
RANK_ROUTE = "/x/web-interface/newlist_rank"
RELATED_ROUTE = "/x/web-interface/archive/related"
RANKING_V2_ROUTE = "/x/web-interface/ranking/v2"
REGION_ARCHIVE_ROUTES = {LEGACY_REGION_ROUTE, RANKING_V2_ROUTE}
CREATOR_ARCHIVE_ROUTES = {"/x/space/arc/search", "/x/space/wbi/arc/search"}
SEARCH_ARCHIVE_ROUTES = {"/x/web-interface/search/type", "/x/web-interface/wbi/search/type"}
FAVORITES_ARCHIVE_ROUTE = "/x/v3/fav/resource/list"
HOME_FEED_ARCHIVE_ROUTE = "/x/web-interface/wbi/index/top/feed/rcmd"
DETAIL_ARCHIVE_ROUTE = "/x/web-interface/view/detail"
ARCHIVE_LIST_KEYS = {
    "/x/web-interface/newlist": "archives",
    "/x/web-interface/dynamic/region": "archives",
    HOME_FEED_ARCHIVE_ROUTE: "item",
    "/x/polymer/web-space/seasons_archives_list": "archives",
    "/x/polymer/space/seasons_archives_list": "archives",
    "/x/series/archives": "archives",
    FAVORITES_ARCHIVE_ROUTE: "medias",
}
LIST_ARCHIVE_ROUTES = CREATOR_ARCHIVE_ROUTES | SEARCH_ARCHIVE_ROUTES | set(ARCHIVE_LIST_KEYS) | {
    RANK_ROUTE, RELATED_ROUTE, DETAIL_ARCHIVE_ROUTE, "/x/web-interface/popular",
    "/x/web-interface/popular/series/one", "/x/web-interface/popular/precious",
}
SEARCH_HIGHLIGHT = re.compile(r"""</em>|<em class=["']keyword["']>""")
LINEAGE = {
    "artifact": pl.String, "observed_at": pl.String,
    "retrieved_at": pl.String, "reported_views": pl.Int64,
}
VIDEO_FIELDS = ("title", "description", "tags", "category", "topic")
ADVERTISEMENT = r"^\s*(?:【(?:广告|商业推广|商业广告|付费推广|广告投放)】|\[(?:广告|商业推广|商业广告|付费推广|广告投放)\]|(?:纯广告|本视频为广告|本视频为付费推广|广告投放)\s*[：:])"
PROMOTION = r"招商加盟|诚招代理|招代理商|招经销商|团购招募|广告投放|付费推广"
SALES_ACTION = r"联系招商|诚招代理|拨打\s*[\d -]{6,}|私信.{0,8}(?:下单|加盟|报价|拿货)|扫码.{0,8}(?:下单|领券|加盟)|加盟热线"
CREATIVE_USE = r"玩梗|广告梗|恶搞|吐槽|鬼畜|广告赏析|二创|模仿|考古"


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stage_rows(store, rows, destination):
    frame = pl.DataFrame(rows, schema={**store.schema("videos"), **LINEAGE})
    scratch = destination.with_suffix(".tmp")
    try:
        frame.write_parquet(scratch, compression=store.storage["compression"])
        scratch.replace(destination)
    finally:
        scratch.unlink(missing_ok=True)


def load_comap(client, url):
    for attempt in range(3):
        try:
            response = client.get(url)
            if response.status_code == 429:
                wait = response.headers.get("Retry-After", "30")
                time.sleep(int(wait) if wait.isdecimal() else 30)
                continue
            response.raise_for_status()
            return response.content
        except httpx.TransportError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        except httpx.HTTPStatusError as error:
            if error.response.status_code < 500 or attempt == 2:
                raise
            time.sleep(2 ** attempt)
    response.raise_for_status()


def comap_rows(content, path):
    retrieved = timestamp()
    for row in csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline="")):
        bvid = row["bilibili_bvid"]
        if row["item_type"] != "video" or not BVID.fullmatch(bvid or ""):
            continue
        try:
            published = datetime.fromisoformat(row["created_at"])
        except ValueError:
            continue
        if published.tzinfo is None:
            continue
        day = published.astimezone(CHINA_TIME).date()
        if not START <= day <= END:
            continue
        tags = list(dict.fromkeys(value.strip() for value in row["bilibili_tag"].split(",") if value.strip()))
        views = row["views"]
        yield {
            "bvid": bvid, "title": text_or_null(row["title"]), "description": text_or_null(row["text"]),
            "tags": tags or None, "category": text_or_null(row["bilibili_typename"]), "topic": None,
            "publish_date": day, "artifact": path, "observed_at": text_or_null(row["collected_at"]),
            "retrieved_at": retrieved, "reported_views": int(views) if views.isdecimal() else None,
        }


def collect_comap(store, work, raw=False):
    csv.field_size_limit(2**20)
    config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
    source = config["sources"]["comap_video_history"]
    target = work / ("comap_raw" if raw else "comap")
    target.mkdir(parents=True, exist_ok=True)
    entries = HfApi().list_repo_tree(
        source["repo_id"], "bilibili/raw" if raw else "bilibili/processed",
        repo_type="dataset", revision=source["revision"], token=False,
    )
    names = sorted(entry.path for entry in entries if entry.path.endswith(".csv"))
    # The publisher names each export for the first and last post dates in that file.
    paths = names if raw else [
        path for path in names if Path(path).stem.rsplit("_", 2)[-2].split("-")[0] <= END.strftime("%Y%m%d")
    ]
    print(f"COMAP: {len(paths):,}/{len(names):,} exports may contain historical videos", flush=True)
    with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=45) as client:
        def download(path):
            output = target / (Path(path).stem + ".parquet")
            if not output.is_file():
                url = hf_hub_url(source["repo_id"], path, repo_type="dataset", revision=source["revision"])
                stage_rows(store, list(comap_rows(load_comap(client, url), path)), output)
            return output

        with ThreadPoolExecutor(max_workers=5) as threads:
            for index, _ in enumerate(threads.map(download, paths), 1):
                if index % 60 == 0:
                    print(f"COMAP: {index:,}/{len(paths):,} exports read", flush=True)
    return sorted(target.glob("*.parquet"))


def categories(path):
    zones = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [value.strip() for value in line.split("|")]
        if len(parts) < 5:
            continue
        name, _, tid = parts[1:4]
        tid = tid.strip("~")
        if tid.isdecimal() and "主分区" not in name:
            zones[int(tid)] = name.split("<br>")[0].split("(")[0].strip("~")
    return zones


def rank_windows(zones, passes):
    months = [(year, month) for year in range(START.year, END.year + 1) for month in range(1, 13)]
    ids = list(zones)
    # Spread successive request blocks across the entire historical period.
    for wave in range(passes):
        for slot in range(16):
            for pos, (year, month) in enumerate(months):
                days = calendar.monthrange(year, month)[1]
                day = 1 + ((slot + pos * 3) % ((days + 1) // 2)) * 2
                if slot >= (days + 1) // 2:
                    continue
                start = date(year, month, min(day, days - 1))
                end = start + timedelta(days=1)
                tid = ids[(pos + slot * 43 + wave * 37) % len(ids)]
                order = "click" if (slot + pos + wave) % 11 == 0 else "pubdate"
                yield tid, start, end, order, 1


def deeper_pages(rank_totals, start_year, *, remaining=False):
    windows = []
    for key, total in rank_totals.items():
        first, tid, order = key.split("_")
        day = date.fromisoformat(first)
        if day.year < start_year or total <= 100:
            continue
        last = day + timedelta(days=1)
        pages = (total + 99) // 100
        if remaining:
            windows.append([(int(tid), day, last, order, page) for page in range(2, pages + 1)])
        else:
            yield int(tid), day, last, "click", max(2, pages - 1)
    for wave in zip_longest(*windows):
        yield from (query for query in wave if query is not None)


def tags_from_csv(value):
    return list(dict.fromkeys(part.strip() for part in (value or "").split(",") if part.strip())) or None


def rank_rows(data, category, artifact, observed, first, last, *, search=False):
    results = data.get("result")
    if not isinstance(results, list):
        return
    for row in results:
        if not isinstance(row, dict):
            continue
        bvid = row.get("bvid")
        if not BVID.fullmatch(bvid or ""):
            continue
        aid = str(row.get("aid") or row.get("id") or "")
        if aid.isdecimal() and aid_to_bvid(int(aid)) != bvid:
            continue
        published = str(row.get("pubdate") or "")
        try:
            day = epoch_day(published) if published.isdecimal() else datetime.fromisoformat(published).date()
        except ValueError:
            continue
        if day is None or not first <= day <= last:
            continue
        title, description = row.get("title"), row.get("description")
        if search:
            title = unescape(SEARCH_HIGHLIGHT.sub("", title or ""))
            description = unescape(SEARCH_HIGHLIGHT.sub("", description or row.get("desc") or ""))
        views = str(row.get("play") or "")
        yield dict(
            bvid=bvid, title=text_or_null(title), description=text_or_null(description),
            tags=tags_from_csv(row.get("tag")), category=text_or_null(row.get("typename")) or category,
            topic=None, publish_date=day,
            artifact=artifact, observed_at=observed, retrieved_at=observed,
            reported_views=int(views) if views.isdecimal() else None,
        )


async def site_json(api, route, query):
    async def read():
        response = await api.http.get(api.api_base + route, params=query)
        response.raise_for_status()
        payload = response.json()
        if payload["code"] == -509:
            raise AccessLimit
        if payload["code"] != 0:
            raise ApiError(payload["code"])
        return payload["data"]
    return await api.request(read)


async def rank_page(api, zones, tid, first, last, order, page):
    query = dict(search_type="video", view_type="hot_rank", cate_id=tid, pagesize=100, page=page,
                 order=order, time_from=first.strftime("%Y%m%d"), time_to=last.strftime("%Y%m%d"))
    data = await site_json(api, RANK_ROUTE, query)
    artifact = api.api_base + RANK_ROUTE + "?" + urlencode(query)
    rows = list(rank_rows(data, zones[tid], artifact, timestamp(), first, last))
    return rows, str(data.get("numResults") or 0)


def current_video(api, zones, view, tags, artifact):
    stamp = view.get("pubdate")
    if not isinstance(stamp, int) or stamp <= 0 or not BVID.fullmatch(view.get("bvid") or ""):
        return None
    day = api.posted_on(stamp)
    if not START <= day <= END:
        return None
    row = video_fields(view, tags, day, [])
    row["publish_date"] = day
    row["category"] = (
        text_or_null(row["category"]) or text_or_null(view.get("tname_v2")) or text_or_null(view.get("tnamev2"))
        or zones.get(view.get("tid"))
    )
    observed = timestamp()
    row.update(artifact=artifact,
               observed_at=observed, retrieved_at=observed, reported_views=(view.get("stat") or {}).get("view"))
    return row


async def video_detail(api, zones, bvid):
    try:
        view, tags = await api.video(bvid)
    except ApiError as error:
        if error.code in {-403, -404, 62002, 62004, 62012}:
            return [], str(error.code)
        raise
    if view.get("bvid") != bvid:
        return [], "missing_identity"
    row = current_video(api, zones, view, tags, f"{api.api_base}/x/web-interface/view/detail?bvid={bvid}")
    return ([row], "ok") if row else ([], "outside_period")


async def related_videos(api, zones, bvid):
    views = await site_json(api, RELATED_ROUTE, {"bvid": bvid})
    artifact = f"{api.api_base}{RELATED_ROUTE}?bvid={bvid}"
    rows = [row for view in (views or []) if (row := current_video(api, zones, view, None, artifact))]
    return rows, "ok"


async def collect_site(store, work, args):
    zone_file, seeds, seed_count = args.site, args.orphans, args.orphan_batch
    passes, requests, delay = args.passes, args.requests, args.delay
    zones = categories(zone_file)
    config = yaml.safe_load((store.root / "configs/config.yaml").read_text(encoding="utf-8"))
    source = config["sources"]["bpi_py"]
    cookie = os.environ.get(source["cookie_env"])
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bilibili.com/"}
    if cookie:
        headers["Cookie"] = cookie
    suffix = f"_{args.batch}" if args.batch else ""
    targets = {kind: work / f"bili_{kind}{suffix}" for kind in ("rank", "orphan", "deep", "related")}
    for path in targets.values():
        path.mkdir(parents=True, exist_ok=True)
    log = work / "bili-requests.csv"
    # An independently committed detail batch can resume using the same fetched-BV list.
    state_log = store.data_root / ".state" / "video_history" / "bili-requests.csv"
    completed = set()
    rank_totals = {}
    for path in (state_log, log):
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as stream:
                for kind, key, status, *_ in csv.reader(stream):
                    completed.add((kind, key))
                    if kind == "rank" and key.count("_") == 2 and status.isdecimal():
                        rank_totals[key] = int(status)
    read_pages = {key for kind, key in completed if kind in {"rank", "deep"}}
    count = 0
    async with AsyncBpiClient(cookie=cookie, timeout=15) as bpi:
        async with httpx.AsyncClient(headers=headers, timeout=20) as http:
            api = Bilibili(bpi, http, delay, cookie, CHINA_TIME, source["api_base"].rstrip("/"))
            selected = []
            if seeds and seed_count:
                ids = pl.read_parquet(seeds, columns=["bvid"])["bvid"]
                prioritized = (bvid for bvid in ids if BVID.fullmatch(bvid) and ("orphan", bvid) not in completed)
                selected.extend(("orphan", bvid) for bvid in islice(prioritized, seed_count))
            if args.related_seeds:
                ids = pl.read_parquet(args.related_seeds, columns=["bvid"])["bvid"].unique(maintain_order=True)
                selected.extend(("related", bvid) for bvid in ids if BVID.fullmatch(bvid))
            if args.deeper or args.remaining_pages:
                selected.extend(
                    ("deep", query) for query in
                    deeper_pages(rank_totals, args.start_year, remaining=args.remaining_pages)
                )
            if args.unqueried_days:
                visited_days = set()
                for kind, key in completed:
                    if kind == "rank":
                        first = date.fromisoformat(key.split("_", 1)[0])
                        visited_days.update((first, first + timedelta(days=1)))
                for query in rank_windows(zones, 1):
                    _, first, last, _, _ = query
                    if first not in visited_days or last not in visited_days:
                        selected.append(("rank", query))
                        visited_days.update((first, last))
            else:
                selected.extend(("rank", query) for query in rank_windows(zones, passes))
            for kind, job in selected:
                if requests is not None and count >= requests:
                    break
                if kind in {"orphan", "related"}:
                    key = job
                else:
                    tid, first, _, order, page = job
                    key = f"{first}_{tid}_{order}" if page == 1 else f"{first}_{tid}_{order}_{page}"
                    if first.year < args.start_year or key in read_pages:
                        continue
                path = targets[kind] / f"{key}.parquet"
                if (kind, key) in completed or path.exists():
                    continue
                count += 1
                try:
                    if kind == "orphan":
                        rows, status = await video_detail(api, zones, job)
                    elif kind == "related":
                        rows, status = await related_videos(api, zones, job)
                    else:
                        rows, status = await rank_page(api, zones, *job)
                except AccessLimit:
                    print(f"B 站暂停于 {kind} {job}，保留已完成分页", flush=True)
                    break
                except (BpiError, httpx.HTTPError) as error:
                    print(f"{kind} {job} {type(error).__name__} {getattr(error, 'code', '')}", flush=True)
                    continue
                stage_rows(store, rows, path)
                if kind in {"rank", "deep"}:
                    read_pages.add(key)
                with log.open("a", encoding="utf-8", newline="") as stream:
                    csv.writer(stream).writerow((kind, path.stem, status, len(rows), timestamp()))
                if count % 25 == 0:
                    print(f"B 站本批已访问 {count:,} 个历史分区页或未关联 BV", flush=True)


def epoch_day(value):
    return datetime.fromtimestamp(int(value), CHINA_TIME).date() if str(value).isdecimal() and int(value) > 0 else None


def mlp_rows(path):
    base = ("https://github.com/LUMOXu/Bilibili_MLP_Community_Dataset_241031/blob/"
            "f46e6bdb54c9fbd42fff3a36316979de5f33c504/1_video")
    members = {
        int(member.stem.split("_")[-2]): member for member in (path.parent / "tags").glob("data_*.json")
    }
    artifact = f"{base}/video_data.csv" + (f" | {base}/tags.7z" if members else "")
    active, tagged = None, []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for view in csv.DictReader(stream):
            day = epoch_day(view["pubdate"])
            aid = view["aid"].removesuffix(".0")  # The CSV stores integral AV IDs as decimals.
            if day is None or not START <= day <= END or not aid.isdecimal():
                continue
            if aid_to_bvid(int(aid)) != view["bvid"]:
                continue
            index = int(view["idx"])
            first = index - index % 1000
            if first != active:
                member = members.get(first)
                tagged = json.loads(member.read_text(encoding="utf-8-sig")) if member else []
                active = first
            tags = tagged[index - first] if index - first < len(tagged) else None
            row = video_fields(view, tags if isinstance(tags, list) else None, day, [])
            yield (
                row["bvid"], day, row["title"], row["description"], row["tags"],
                row["category"], row["topic"], artifact, "2024-11",
            )


def local_rows(store, source, path):
    if source in {"kaggle_computer", "hf_computer_other"}:
        artifact = {
            "kaggle_computer": "jessysisca/bilibili-computer-operation-video-metadata/bilibili_computer_video_info.jsonl",
            "hf_computer_other": (
                "James4Ever0/bilibili_computer_operation_video_download_links"
                "@f3a2805df2e0b2efb111c9d6bebb3823801c7f03/bilibili_other_video_info.jsonl"
            ),
        }[source]
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                item = json.loads(line)
                info = item["parsed_info"]
                bvid = item["vid"]
                link = BVID.search(item["link"])
                if not info.get("visitable") or not link or link.group() != bvid:
                    continue
                yield bvid, epoch_day(info["pubdate_timestamp"]), info["title"], info["description"], None, None, None, artifact, None
    elif source == "kaggle_homepage":
        from openpyxl import load_workbook

        filename = "AISummary_URL_1_7000_with_video_info_and_emotion_info.xlsx"
        artifact = "taylorhtl/biliblili-info-with-video-info-and-ai-summary@7/" + filename
        with zipfile.ZipFile(path) as archive:
            book = load_workbook(io.BytesIO(archive.read(filename)), read_only=True, data_only=True)
            try:
                rows = book.active.values
                fields = next(rows)
                for values in rows:
                    row = dict(zip(fields, values))
                    bvid = row["videoID"]
                    yield bvid, epoch_day(row["pudDate"]), row["title"], row["desc"], None, row["category"], None, artifact, None
            finally:
                book.close()
    elif source == "climate":
        artifact = "doi:10.17632/bd32wp6vhy.2/bilibili_metadata_20250409.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    day = datetime.strptime(row["video_publish_time"], "%Y/%m/%d %H:%M").date()
                except ValueError:
                    continue
                raw_tags = ast.literal_eval(row["video_tags"]) if row["video_tags"] else []
                tags = list(dict.fromkeys(tag for tag in raw_tags or () if text_or_null(tag))) or None
                yield row["video_id"], day, row["video_title"], row["video_description"], tags, None, None, artifact, "2025-04-09"
    elif source == "kaggle_kun":
        artifact = "hongbinmiao/kun-bilibili-b@2/datasets/kun_utils/kun_search.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                aid, bvid = row["aid"], row["bvid"]
                if row["type"] == "video" and aid.isdecimal() and aid_to_bvid(int(aid)) == bvid:
                    yield (
                        bvid, epoch_day(row["pubdate"]), row["title"], row["description"],
                        tags_from_csv(row["tag"]), row["typename"], None, artifact, None,
                    )

    elif source == "danmakutpp":
        archive = json.loads(path.read_text(encoding="utf-8"))
        for name, records in archive["files"]:
            artifact = f"FRENKIE-CHIANG/DanmakuTPPBench@{archive['revision']}/{name}"
            for row in records:
                bvid = row["bv"]
                source_url = urlsplit(row["url"])
                if source_url.hostname != "www.bilibili.com" or source_url.path.rstrip("/") != f"/video/{bvid}":
                    continue
                try:
                    day = datetime.strptime(row["creat_time"], "%Y-%m-%d").date()
                except ValueError:
                    continue
                yield bvid, day, row["title"], None, None, None, None, artifact, None

    elif source == "github_ai_danmaku_20261208":
        artifact = (
            "https://github.com/hl3805/Bilibili-AI-Danmaku-Model/blob/"
            "854025dbc535d1e867a4b98989c20883be665528/data/raw/bilibili_video_info.csv"
        )
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                aid, bvid = row["aid"], row["bvid"]
                if not aid.isdecimal() or aid_to_bvid(int(aid)) != bvid:
                    continue
                try:
                    day = datetime.fromisoformat(row["pubdate"]).date()
                except ValueError:
                    continue
                tags = list(dict.fromkeys(tag.strip() for tag in row["tags"].split("|") if tag.strip()))
                yield bvid, day, row["title"], row["desc"], tags or None, row["tname"], None, artifact, None

    elif source == "harvard_bilipicks_v1":
        artifact = "https://dataverse.harvard.edu/api/access/datafile/14379035"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                aid, bvid = row["aid"], row["bvid"]
                if not aid.isdecimal() or aid_to_bvid(int(aid)) != bvid:
                    continue
                collected = row["collected_at"]
                observed = datetime.fromtimestamp(int(collected), timezone.utc).isoformat() if collected.isdecimal() else None
                yield (
                    bvid, epoch_day(row["publication_timestamp_unix"]), row["title"], row["description"],
                    None, row["category"], None, artifact, observed,
                )

    elif source == "github_mlp_2024":
        yield from mlp_rows(path)

    elif source == "hf_masterpieces":
        artifact = "wencan2024/bilibili-masterpieces@b852a10364a498bdedba78efb4e44cf013b8310c/bilibili-masterpieces-v0.jsonl"
        declared = pl.read_ndjson(path).select("bvid", "title", "desc", "tname")
        # This export supplies text and category for known BV keys; publication dates come from the existing table.
        matches = (
            store.scan("videos").filter(pl.col("publish_date").is_between(START, END))
            .select("bvid", "publish_date").join(declared.lazy(), on="bvid", how="inner")
            .collect(engine="streaming")
        )
        for bvid, day, title, description, category in matches.iter_rows():
            yield bvid, day, title, description, None, category, None, artifact, None


def stage_local(store, work, source, path, start_year=START.year):
    target = work / source
    target.mkdir(parents=True, exist_ok=True)
    retrieved = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    first = date(start_year, 1, 1)
    rows = [
        dict(bvid=bvid, publish_date=day, title=text_or_null(title), description=text_or_null(description),
             tags=tags, category=text_or_null(category), topic=topic, artifact=artifact, observed_at=observed,
             retrieved_at=retrieved, reported_views=None)
        for bvid, day, title, description, tags, category, topic, artifact, observed in local_rows(store, source, path)
        if BVID.fullmatch(bvid or "") and day is not None and first <= day <= END
    ]
    stage_rows(store, rows, target / "metadata.parquet")
    print(f"{source}: {len(rows):,} dated video observations", flush=True)


def stage_ia_projections(store, work, source, files, start_year):
    target = work / source
    target.mkdir(parents=True, exist_ok=True)
    first = date(start_year, 1, 1)
    parts = {
        "archive_main": "#View",
        "archive_related": "#Related",
        "archive_collection": "#View.ugc_season",
    }
    for path in files:
        retrieved = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        rows = []
        for item in pl.read_parquet(path).iter_rows(named=True):
            published = datetime.fromisoformat(item["published_at"])
            if published.tzinfo is None or not BVID.fullmatch(item["bvid"] or ""):
                continue
            day = published.astimezone(CHINA_TIME).date()
            if first <= day <= END:
                rows.append({
                    "bvid": item["bvid"], "publish_date": day, "title": text_or_null(item.get("title")),
                    "description": text_or_null(item.get("description")), "tags": item.get("tags"),
                    "category": text_or_null(item.get("category")), "topic": text_or_null(item.get("topic")),
                    "artifact": item["source_url"] + parts.get(item.get("relation"), ""),
                    "observed_at": item.get("observed_at"), "retrieved_at": item.get("retrieved_at") or retrieved,
                    "reported_views": item.get("reported_views"),
                })
        stage_rows(store, rows, target / path.name)


def collect_curated_metadata(store, work):
    artifact = "zhuosun03/bilibili-must-watch/B_231009_1696842727.csv"
    url = "https://www.kaggle.com/api/v1/datasets/download/" + artifact
    with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=45) as client:
        response = client.get(url)
        response.raise_for_status()
    retrieved = timestamp()
    target = work / "kaggle_curated"
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        with archive.open(Path(artifact).name) as data:
            csv.field_size_limit(2**20)
            for raw in csv.DictReader(io.TextIOWrapper(data, encoding="utf-8-sig", newline="")):
                bvid = BVID.search(raw["视频链接"] or "")
                aid = raw["aid"]
                if not bvid or not aid.isdecimal() or aid_to_bvid(int(aid)) != bvid.group():
                    continue
                try:
                    day = datetime.fromisoformat(raw["发布时间"]).date()
                except ValueError:
                    continue
                if START <= day <= END:
                    views = raw["播放数"]
                    rows.append(dict(
                        bvid=bvid.group(), title=text_or_null(raw["标题"]), description=None,
                        tags=None, category=text_or_null(raw["视频类型"]),
                        topic=None, publish_date=day, artifact=artifact, observed_at=None, retrieved_at=retrieved,
                        reported_views=int(views) if views.isdecimal() else None,
                    ))
    stage_rows(store, rows, target / "metadata.parquet")
    print(f"Kaggle curated metadata: {len(rows):,} video observations", flush=True)


def archive_candidates(index):
    captures = defaultdict(dict)
    for stamp, url, length in json.loads(index.read_text(encoding="utf-8")):
        if not stamp.isdecimal() or not str(length).isdecimal():
            continue
        parsed = urlsplit(url)
        route = parsed.path.rstrip("/")
        if parsed.hostname != "api.bilibili.com" or route not in REGION_ARCHIVE_ROUTES | LIST_ARCHIVE_ROUTES:
            continue
        regional = route in REGION_ARCHIVE_ROUTES
        query = parse_qs(parsed.query)
        rid = query.get("rid" if regional else "cate_id", ["-1"])[0]
        rid = int(rid) if rid.isdecimal() else -1
        if (regional and rid == -1) or int(length) < (1000 if regional else 550):
            continue
        point = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        day = point.astimezone(CHINA_TIME).date()
        if day < START or (regional and day > END):
            continue
        key = (day, rid, "" if regional else url)
        month = day.strftime("%Y-%m")
        item = (int(length), stamp, url, point)
        if key not in captures[month] or item > captures[month][key]:
            captures[month][key] = item
    groups = []
    for month in sorted(captures):
        days = defaultdict(list)
        for (day, rid, _), entry in sorted(captures[month].items()):
            days[day].append((rid, entry))
        # Interleave capture dates and rotate the first region chosen on consecutive days.
        by_day = []
        for day, entries in sorted(days.items()):
            offset = day.toordinal() % len(entries)
            by_day.append(entries[offset:] + entries[:offset])
        groups.append([item for wave in zip_longest(*by_day) for item in wave if item])
    return [item for wave in zip_longest(*groups) for item in wave if item]


def read_archive(client, stamp, url, point):
    artifact = f"{WAYBACK}/web/{stamp}id_/{url}"
    response = client.get(artifact, follow_redirects=urlsplit(url).path in REGION_ARCHIVE_ROUTES)
    response.raise_for_status()
    actual = response.headers.get("Memento-Datetime")
    if actual and parsedate_to_datetime(actual) != point:
        return {}, artifact
    if not actual and f"/web/{stamp}id_/" not in response.url.path:
        return {}, artifact
    return decode_json_payload(response.content), artifact


def archived_collection_videos(view):
    season = view.get("ugc_season") if isinstance(view, dict) else None
    if not isinstance(season, dict):
        return
    for section in season.get("sections") or ():
        if not isinstance(section, dict):
            continue
        for episode in section.get("episodes") or ():
            archive = episode.get("arc") if isinstance(episode, dict) else None
            if not isinstance(archive, dict):
                continue
            aid = archive.get("aid")
            bvid = episode.get("bvid")
            if type(aid) is int and isinstance(bvid, str) and BVID.fullmatch(bvid) and aid_to_bvid(aid) == bvid:
                yield {**archive, "bvid": bvid, "tname": archive.get("tname") or archive.get("type_name")}


def archived_ranking_rows(data, rid, zones, artifact, observed, start, route=RANKING_V2_ROUTE):
    if not isinstance(data, dict) or data.get("code", 0) != 0:
        return
    body = data.get("data")
    last = min(END, observed.date())
    retrieved = timestamp()
    if route in SEARCH_ARCHIVE_ROUTES | {RANK_ROUTE} and isinstance(body, dict):
        for row in rank_rows(body, zones.get(rid), artifact, observed.isoformat(), start, last,
                             search=route in SEARCH_ARCHIVE_ROUTES):
            yield dict(row, retrieved_at=retrieved)
        return
    creator_list = route in CREATOR_ARCHIVE_ROUTES
    favorites = route == FAVORITES_ARCHIVE_ROUTE
    homepage = route == HOME_FEED_ARCHIVE_ROUTE
    primary = None
    if route == DETAIL_ARCHIVE_ROUTE and isinstance(body, dict):
        primary = body.get("View")
        videos = [primary, *(body.get("Related") or ())]
        collection_start = len(videos)
        videos.extend(archived_collection_videos(primary))
    elif creator_list and isinstance(body, dict):
        videos = (body.get("list") or {}).get("vlist") or ()
    elif isinstance(body, dict):
        videos = body.get(ARCHIVE_LIST_KEYS.get(route, "list")) or ()
    elif route == RELATED_ROUTE and isinstance(body, list):
        videos = body
    else:
        for stats, (bvid, title, _, tags, _, topic, published) in archived_observations(data, last, start):
            yield dict(
                bvid=bvid, title=text_or_null(title), description=None, tags=tags, category=zones.get(rid),
                topic=topic, publish_date=published, artifact=artifact, observed_at=observed.isoformat(),
                retrieved_at=retrieved, reported_views=stats[2],
            )
        return
    date_field = "pubdate"
    if creator_list:
        date_field = "created"
    elif favorites:
        date_field = "pubtime"
    observed_bvids = set()
    for index, video in enumerate(videos):
        if not isinstance(video, dict):
            continue
        if homepage and (video.get("goto") != "av" or video.get("business_info")):
            continue
        bvid = video.get("bvid") or video.get("bv_id")
        aid = video.get("id" if favorites or homepage else "aid")
        day = epoch_day(video.get(date_field))
        if not BVID.fullmatch(bvid or "") or type(aid) is not int or aid_to_bvid(aid) != bvid:
            continue
        if day is None or not start <= day <= last:
            continue
        if favorites or homepage:
            video = {**video, "bvid": bvid, "aid": aid}
        tags = body.get("Tags") if video is primary else None
        row = video_fields(video, tags, day, [])
        views = (video.get("stat") or {}).get("view")
        if favorites:
            row["description"] = text_or_null(video.get("intro"))
            views = (video.get("cnt_info") or {}).get("play")
        if creator_list:
            row["description"] = text_or_null(video.get("description"))
            row["category"] = zones.get(video.get("typeid"))
            play = str(video.get("play"))
            views = int(play) if play.isdecimal() else None
        origin = artifact
        if route == DETAIL_ARCHIVE_ROUTE:
            if index >= collection_start:
                if bvid in observed_bvids:
                    continue
                origin += "#View.ugc_season"
            else:
                origin += "#View" if video is primary else "#Related"
            observed_bvids.add(bvid)
        yield dict(
            row, publish_date=day, artifact=origin, observed_at=observed.isoformat(), retrieved_at=retrieved,
            reported_views=views if type(views) is int and views >= 0 else None,
        )


def collect_wayback(store, work, index, zone_file, limit, start_year, batch="wayback_region"):
    target = work / batch
    target.mkdir(parents=True, exist_ok=True)
    zones = categories(zone_file)
    start = START.replace(year=start_year)
    jobs = [job for job in archive_candidates(index) if job[1][3].astimezone(CHINA_TIME).date() >= start]
    pacing = Lock()
    paused = Event()
    next_request = 0.0

    def destination(job):
        rid, (_, stamp, url, _) = job
        key = str(rid) if urlsplit(url).path in REGION_ARCHIVE_ROUTES else sha256(url.encode()).hexdigest()[:16]
        return target / f"{stamp}_{key}.parquet"

    with httpx.Client(headers=REQUEST_HEADERS, follow_redirects=True, timeout=20) as client:
        def fetch(job):
            nonlocal next_request
            rid, (_, stamp, url, point) = job
            output = destination(job)
            if output.is_file() or paused.is_set():
                return
            with pacing:
                if paused.is_set():
                    return
                time.sleep(max(0.0, next_request - time.monotonic()))
                next_request = time.monotonic() + 1.0
            try:
                data, artifact = read_archive(client, stamp, url, point)
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                retry_after = error.response.headers.get("Retry-After")
                if status == 429 or (status == 503 and retry_after):
                    paused.set()
                    print(f"Wayback 返回 {status}，保留已读取快照。Retry-After {retry_after or '未提供'}", flush=True)
                if status in (302, 404, 410):
                    stage_rows(store, [], output)
                return f"HTTP {status}"
            except (httpx.TransportError, ValueError) as error:
                return type(error).__name__
            observed = point.astimezone(CHINA_TIME)
            rows = list(archived_ranking_rows(data, rid, zones, artifact, observed, start, urlsplit(url).path.rstrip("/")))
            stage_rows(store, rows, output)
            return "written"

        pending = [job for job in jobs if not destination(job).is_file()]
        print(f"Wayback 归档列表共 {len(jobs):,} 份，待处理 {len(pending):,} 份", flush=True)
        outcomes = Counter()
        transient_errors = {
            "ConnectError", "ConnectTimeout", "PoolTimeout", "ReadError", "ReadTimeout", "ProxyError", "RemoteProtocolError",
            "HTTP 502", "HTTP 503", "HTTP 504",
        }
        consecutive_failures = 0
        with ThreadPoolExecutor(max_workers=3) as threads:
            for index, outcome in enumerate(threads.map(fetch, pending[:limit]), 1):
                if outcome:
                    outcomes[outcome] += 1
                consecutive_failures = consecutive_failures + 1 if outcome in transient_errors else 0
                if consecutive_failures == 12:
                    paused.set()
                    print("Wayback 连续 12 次连接或网关错误，保留断点等候恢复。", flush=True)
                if index % 50 == 0 and not paused.is_set():
                    print(f"Wayback 本批已处理 {index:,} 个请求，写入 {outcomes['written']:,} 份快照", flush=True)
        failures = {name: count for name, count in outcomes.items() if name != "written"}
        if failures:
            print(f"Wayback 本批请求状态 {json.dumps(failures, ensure_ascii=False)}", flush=True)
    return not paused.is_set()


def video_id(url):
    match = re.fullmatch(r"/video/(BV[A-Za-z0-9]{10}|av[0-9]+)/?", urlsplit(url).path)
    if match:
        value = match[1]
        return aid_to_bvid(int(value[2:])) if value.startswith("av") else value


def archived_video_rows(body, bvid, observed, artifact, *, include_collections=False):
    page = body.decode("utf-8", errors="replace")
    marker = INITIAL_STATE.search(page)
    if not marker:
        return
    document, _ = json.JSONDecoder().raw_decode(page[marker.end():])
    view = document.get("videoData") or {}
    if view.get("bvid") != bvid and (
        view.get("bvid") or not isinstance(view.get("aid"), int) or aid_to_bvid(view["aid"]) != bvid
    ):
        return
    records = [(view, bvid, document.get("tags") or [], artifact)]
    if include_collections:
        records.extend(
            (episode, episode["bvid"], [], artifact + "#View.ugc_season")
            for episode in archived_collection_videos(view)
            if episode["bvid"] != bvid
        )
    last = min(END, observed.astimezone(CHINA_TIME).date())
    retrieved = timestamp()
    for video, video_bvid, tags, origin in records:
        stamp = video.get("pubdate")
        if not isinstance(stamp, int) or stamp <= 0:
            continue
        published = datetime.fromtimestamp(stamp, CHINA_TIME)
        if not START <= published.date() <= last or (video is not view and published > observed):
            continue
        row = video_fields({**video, "bvid": video_bvid}, tags, published.date(), [])
        views = (video.get("stat") or {}).get("view")
        yield dict(
            row, publish_date=published.date(), artifact=origin, observed_at=observed.isoformat(),
            retrieved_at=retrieved, reported_views=views if type(views) is int and views >= 0 else None,
        )


def archived_video_metadata(body, bvid, observed, artifact):
    return next(archived_video_rows(body, bvid, observed, artifact), None)


def archived_bvids_needing_metadata(store, bvids, start):
    fields = ("title", "description", "tags", "category")
    complete = store.scan("videos").select("bvid", "publish_date", *fields).join(
        pl.LazyFrame({"bvid": bvids}), on="bvid", how="semi",
    ).filter(
        ~pl.col("publish_date").is_between(start, END)
        | pl.all_horizontal(nonempty(field, field) for field in fields)
    ).select("bvid").collect(engine="streaming")["bvid"]
    return set(bvids).difference(complete)


def arquivo_entries(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["mime"] == "text/html" and row["status"] == "200":
                yield row["timestamp"], row["url"], int(row["length"])


def wayback_video_entries(paths):
    for path in paths:
        for stamp, origin, length in json.loads(path.read_text(encoding="utf-8")):
            yield stamp, origin, int(length)


def collect_archive_pages(
    store, work, entries, start_year, source, replay, *, workers=5, delay=0, read_known_anchors=False,
):
    target = work / source
    target.mkdir(parents=True, exist_ok=True)
    captures = {}
    for stamp, origin, length in entries:
        bvid = video_id(origin)
        if bvid is None:
            continue
        previous = captures.get(bvid)
        if previous is None or length > previous[2]:
            captures[bvid] = stamp, origin, length

    start = START.replace(year=start_year)
    pending = [bvid for bvid in captures if not (target / f"{bvid}.parquet").is_file()]
    if pending and not read_known_anchors:
        pending = sorted(archived_bvids_needing_metadata(store, pending, start))
    print(f"{source}: {len(captures):,} indexed BV, {len(pending):,} to read", flush=True)
    paused = Event()
    pacing = Lock()
    next_request = 0.0

    with httpx.Client(timeout=24, headers=HEADERS, follow_redirects=False) as client:
        def fetch(bvid):
            nonlocal next_request
            if delay:
                with pacing:
                    if paused.wait(max(0, next_request - time.monotonic())):
                        return 0
                    next_request = time.monotonic() + delay
            if paused.is_set():
                return 0
            stamp, origin, _ = captures[bvid]
            observed = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            url = f"{replay}/{stamp}id_/{origin}"
            try:
                response = client.get(url)
                status = response.status_code
                retry_after = response.headers.get("Retry-After")
                if status == 429 or (status == 503 and retry_after):
                    paused.set()
                    print(f"{source} 返回 {status}，保留已读取快照。Retry-After {retry_after or '未提供'}",
                          flush=True)
                    return 0
                if response.status_code >= 500:
                    return 0
                rows = []
                if response.status_code == 200:
                    memento = response.headers.get("Memento-Datetime")
                    if not memento or parsedate_to_datetime(memento) == observed:
                        rows = [
                            row for row in archived_video_rows(
                                response.content, bvid, observed, url, include_collections=True,
                            )
                            if row["publish_date"] >= start
                        ]
            except (httpx.TransportError, ValueError, OverflowError):
                return 0
            stage_rows(store, rows, target / f"{bvid}.parquet")
            return len(rows)

        count = 0
        with ThreadPoolExecutor(max_workers=workers) as workers:
            for index, added in enumerate(workers.map(fetch, pending), 1):
                count += added
                if not paused.is_set() and (index % 200 == 0 or index == len(pending)):
                    print(f"{source}: {index:,} checked, {count:,} target-year videos", flush=True)
    return not paused.is_set()


def nonempty(name, field):
    col = pl.col(name)
    value = col.list.len() if field == "tags" else col.str.strip_chars().str.len_chars()
    return (value > 0).fill_null(False)


def valid_metadata(frame, *, include_category=False):
    fields = VIDEO_FIELDS if include_category else ("title", "description", "tags", "topic")
    return frame.filter(
        pl.col("bvid").str.contains(r"^BV[A-Za-z0-9]{10}$")
        & pl.col("publish_date").is_between(START, END)
        & pl.any_horizontal(nonempty(field, field) for field in fields)
    )


def research_quality(frame):
    title = pl.col("title").fill_null("")
    description = pl.col("description").fill_null("")
    original = pl.any_horizontal(
        pl.col("title", "description", "topic").str.contains(r"[\p{L}\p{N}]").fill_null(False),
        pl.col("tags").list.eval(pl.element().str.contains(r"[\p{L}\p{N}]")).list.any().fill_null(False),
    )
    explicit_region = pl.col("category").str.strip_chars().is_in(
        ["广告", "商业广告", "商业推广", "广告营销"]
    ).fill_null(False)
    declared = title.str.contains(ADVERTISEMENT) | description.str.contains(ADVERTISEMENT)
    solicits = title.str.contains(PROMOTION) & description.str.contains(SALES_ACTION)
    promotional = explicit_region | ((declared | solicits) & ~title.str.contains(CREATIVE_USE))
    return frame.with_columns(original.alias("substantive_text"), promotional.alias("promotion"))


def plan_changes(store, files, *, month=None, identities=None, enrich_only=False, research_only=False):
    staged = pl.scan_parquet(files)
    if month is not None:
        first = date.fromisoformat(f"{month}-01")
        last = first.replace(day=calendar.monthrange(first.year, first.month)[1])
        staged = staged.filter(pl.col("publish_date").is_between(first, last))
    raw = staged.collect(engine="streaming")
    valid = valid_metadata(raw, include_category=enrich_only)
    exclusions = {}
    if research_only:
        checks = research_quality(valid)
        exclusions = checks.select(
            (~pl.col("substantive_text")).sum().alias("without_substantive_text"),
            (pl.col("substantive_text") & pl.col("promotion")).sum().alias("explicit_promotion"),
        ).row(0, named=True)
        valid = checks.filter(pl.col("substantive_text") & ~pl.col("promotion")).drop("substantive_text", "promotion")
    if identities is None:
        date_conflicts = valid.group_by("bvid").agg(pl.col("publish_date").n_unique().alias("dates")).filter(pl.col("dates") > 1)
    else:
        known_rows = identities.join(valid.lazy().select("bvid"), on="bvid", how="semi").collect(engine="streaming")
        date_conflicts = known_rows.filter("source_conflict")
    best = (
        valid.join(date_conflicts.select("bvid"), on="bvid", how="anti")
        .with_columns(pl.sum_horizontal(nonempty(field, field).cast(pl.UInt8) for field in VIDEO_FIELDS).alias("fields"))
        .sort(["fields", "observed_at", "artifact"], descending=[True, False, False], nulls_last=True, maintain_order=True)
        .unique("bvid", keep="first")
        .drop("fields")
    )
    if identities is None:
        known = (
            store.scan("videos").select("bvid", pl.col("publish_date").alias("known_date"))
            .join(best.lazy().select("bvid"), on="bvid", how="semi")
            .collect(engine="streaming")
        )
    else:
        known = known_rows.filter(~pl.col("source_conflict") & pl.col("known_date").is_not_null()).select(
            "bvid", "known_date",
        )
    joined = best.join(known, on="bvid", how="left", validate="1:1")
    conflicts = joined.filter(pl.col("known_date").is_not_null() & (pl.col("known_date") != pl.col("publish_date")))
    joined = joined.filter(pl.col("known_date").is_null() | (pl.col("known_date") == pl.col("publish_date")))
    before = joined.filter(pl.col("known_date").is_not_null())
    new = (
        joined.filter(pl.col("known_date").is_null() & pl.lit(not enrich_only))
        .drop("known_date")
        .with_columns(pl.lit(True).alias("new_video"))
    )
    sections = [new]
    for (month,), candidates in before.with_columns(pl.col("publish_date").dt.strftime("%Y-%m").alias("month")).partition_by(
        "month", as_dict=True, include_key=False
    ).items():
        have = (
            store.scan("videos", month=month).select("bvid", *VIDEO_FIELDS)
            .join(candidates.lazy().select("bvid"), on="bvid", how="semi")
            .collect(engine="streaming")
        )
        sections.append(
            candidates.join(have, on="bvid", how="inner", suffix="_stored", validate="1:1")
            .with_columns(
                pl.when(~nonempty(field + "_stored", field)).then(pl.col(field)).alias(field)
                for field in VIDEO_FIELDS
            )
            .filter(pl.any_horizontal(nonempty(field, field) for field in VIDEO_FIELDS))
            .select(*new.columns[:-1], pl.lit(False).alias("new_video"))
        )
    changes = pl.concat(sections)
    summary = {
        "staged_rows": raw.height, "valid_rows": valid.height, "unique_bvids": valid["bvid"].n_unique(),
        "source_date_conflicts": date_conflicts.height, "existing_date_conflicts": conflicts.height,
        "matched_existing": known.height, "new_videos": new.height, "enriched_videos": changes.height - new.height,
        "new_with_reported_views": new["reported_views"].drop_nulls().len(),
        "new_under_1000_views": new.filter(pl.col("reported_views").is_between(0, 999)).height,
        "new_1000_to_9999_views": new.filter(pl.col("reported_views").is_between(1000, 9999)).height,
        "new_at_least_100000_views": new.filter(pl.col("reported_views") >= 100000).height,
        "filled_fields": {
            field: changes.filter(~pl.col("new_video") & nonempty(field, field)).height for field in VIDEO_FIELDS
        },
        "new_by_year": {str(year): count for year, count in new.group_by(pl.col("publish_date").dt.year()).len().iter_rows()},
    }
    return changes, {**summary, **exclusions}


def write_json(path, value):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def save_site_checkpoints(state, work, source, staged):
    log = work / "bili-requests.csv"
    if not source.startswith("bili_") or not log.is_file():
        return
    kind, keys = source.split("_")[1], {path.stem for path in staged}
    checkpoint = state / log.name
    rows = {}
    if checkpoint.is_file():
        with checkpoint.open(encoding="utf-8", newline="") as stream:
            rows.update((tuple(row[:2]), row) for row in csv.reader(stream))
    with log.open(encoding="utf-8", newline="") as stream:
        rows.update((tuple(row[:2]), row) for row in csv.reader(stream) if row[0] == kind and row[1] in keys)
    scratch = checkpoint.with_suffix(".tmp")
    with scratch.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows.values())
    scratch.replace(checkpoint)


def apply_source(store, work, source, *, files=None, month=None, identities=None, lock=None,
                 enrich_only=False, research_only=False):
    state = store.data_root / ".state" / "video_history"
    state.mkdir(parents=True, exist_ok=True)
    final_summary = state / f"{source}.json"
    plan = work / f"{source}-changes.parquet"
    report = work / f"{source}-changes.json"
    with (lock or FileLock(store.data_root / ".state" / "videos.lock")):
        if final_summary.is_file():
            print(final_summary.read_text(encoding="utf-8"), flush=True)
            return
        files = files if files is not None else sorted((work / source).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(work / source)
        if report.is_file():
            changes = pl.read_parquet(plan)
            summary = json.loads(report.read_text(encoding="utf-8"))
        else:
            changes, summary = plan_changes(
                store, files, month=month, identities=identities, enrich_only=enrich_only, research_only=research_only,
            )
            changes.write_parquet(plan, compression=store.storage["compression"])
            summary["staged_files"] = len(files)
            write_json(report, summary)
        if month is None:
            partitioned = changes.with_columns(pl.col("publish_date").dt.strftime("%Y-%m").alias("month"))
            batches = sorted(partitioned.partition_by("month", as_dict=True).items())
        else:
            batches = [((month,), changes)]
        for (partition,), batch in batches:
            merge_month(store, partition, batch.select(store.schema("videos").names()).lazy(),
                        prefer_source=True, source_is_unique=True)
        if changes.height:
            lineage = changes.select(
                "bvid", "publish_date", "new_video", "artifact", "observed_at", "retrieved_at",
                pl.concat_list(pl.when(nonempty(field, field)).then(pl.lit(field)) for field in VIDEO_FIELDS)
                .list.drop_nulls().alias("fields"),
                *((
                    pl.when(nonempty("tags", "tags")).then(pl.col("tag_names_observed_at")).alias("tag_names_observed_at"),
                ) if "tag_names_observed_at" in changes.columns else ()),
            )
            scratch = state / f"{source}.tmp"
            lineage.write_parquet(scratch, compression=store.storage["compression"])
            scratch.replace(state / f"{source}.parquet")
        save_site_checkpoints(state, work, source, files)
        write_json(final_summary, summary)
        plan.unlink(missing_ok=True)
        report.unlink(missing_ok=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--comap", action="store_true")
    parser.add_argument("--comap-raw", action="store_true")
    parser.add_argument("--kaggle-curated", action="store_true")
    parser.add_argument("--site", type=Path, metavar="ZONE_CATALOG")
    parser.add_argument("--wayback", nargs=2, metavar=("INDEX", "ZONE_CATALOG"))
    parser.add_argument("--archive-batch", type=int)
    parser.add_argument("--orphans", type=Path)
    parser.add_argument("--orphan-batch", type=int, default=0)
    parser.add_argument("--batch", default="", help="为增量站点或网页归档回合命名")
    parser.add_argument("--related-seeds", type=Path)
    parser.add_argument("--deeper", action="store_true", help="读取已知日窗的后段页面")
    parser.add_argument("--remaining-pages", action="store_true", help="读取首轮日窗尚未访问的全部分页")
    parser.add_argument("--start-year", type=int, choices=range(START.year, END.year + 1), default=START.year,
                        help="分区采集和本地元数据导入的最早年份")
    parser.add_argument("--unqueried-days", action="store_true", help="按已完成分页记录补齐其余日窗")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--requests", type=int)
    parser.add_argument("--delay", type=float, default=1.3)
    parser.add_argument("--local", nargs=2, action="append", metavar=("SOURCE", "FILE"), default=[])
    parser.add_argument("--arquivo-index", type=Path, help="Arquivo.pt 的视频页 CDXJ 索引")
    parser.add_argument("--wayback-video-index", type=Path, nargs="+", metavar="INDEX",
                        help="Wayback 视频页的时间、URL 和大小三列 JSON 索引")
    parser.add_argument("--read-known-anchors", action="store_true",
                        help="读取已有视频的归档页，补采其中缺失的合集成员")
    parser.add_argument("--ia-projection", nargs="+", metavar="SOURCE_OR_FILE",
                        help="已闭合的 Internet Archive 批次名和投影 Parquet 文件")
    parser.add_argument("--apply", nargs="+", metavar="SOURCE", default=[])
    parser.add_argument("--research-quality", action="store_true", help="排除无有效原文和明确的商业推广")
    args = parser.parse_args()
    if any(value and not re.fullmatch(r"[a-z0-9_]+", value) for value in [*args.apply, args.batch]):
        parser.error("来源和批次名须使用小写字母、数字或下划线")
    store = ParquetStore()
    for raw, enabled in ((False, args.comap), (True, args.comap_raw)):
        if enabled:
            paths = collect_comap(store, args.work, raw=raw)
            frame = pl.scan_parquet(paths)
            print(json.dumps(frame.select(pl.len().alias("rows"), pl.col("bvid").n_unique()).collect().to_dicts()[0]))
    if args.site:
        if args.delay < 1:
            parser.error("B 站公开请求的间隔至少为 1 秒")
        asyncio.run(collect_site(store, args.work, args))
    if args.wayback:
        batch = args.batch or "wayback_region"
        if not collect_wayback(store, args.work, *(Path(value) for value in args.wayback),
                               args.archive_batch, args.start_year, batch):
            args.apply = [source for source in args.apply if source != batch]
    if args.kaggle_curated:
        collect_curated_metadata(store, args.work)
    for source, path in args.local:
        if source not in {
            "kaggle_computer", "kaggle_homepage", "climate", "kaggle_kun", "danmakutpp",
            "hf_masterpieces", "hf_computer_other", "github_mlp_2024", "harvard_bilipicks_v1",
            "github_ai_danmaku_20261208",
        }:
            parser.error(f"未知本地来源 {source}")
        stage_local(store, args.work, source, Path(path), args.start_year)
    if args.arquivo_index:
        batch = args.batch or "arquivo_video_history"
        if not collect_archive_pages(store, args.work, arquivo_entries(args.arquivo_index), args.start_year,
                                     batch, "https://arquivo.pt/noFrame/replay",
                                     read_known_anchors=args.read_known_anchors):
            args.apply = [source for source in args.apply if source != batch]
    if args.wayback_video_index:
        batch = args.batch or "wayback_videos"
        if not collect_archive_pages(store, args.work, wayback_video_entries(args.wayback_video_index),
                                     args.start_year, batch, f"{WAYBACK}/web", workers=4, delay=1,
                                     read_known_anchors=args.read_known_anchors):
            args.apply = [source for source in args.apply if source != batch]
    if args.ia_projection:
        source, *files = args.ia_projection
        if not files or not re.fullmatch(r"[a-z0-9_]+", source):
            parser.error("--ia-projection 需要一个批次名和至少一个 Parquet 文件")
        stage_ia_projections(store, args.work, source, [Path(path) for path in files], args.start_year)
    for source in args.apply:
        apply_source(store, args.work, source, research_only=args.research_quality)


if __name__ == "__main__":
    main()
