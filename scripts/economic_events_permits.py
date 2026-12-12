"""Collect the public Beijing performance approval archive as historical candidates."""

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import BytesIO
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from scripts.economic_events import get


SOURCE = "culture_beijing_permits"
ARCHIVE = "https://banshi.whlyj.beijing.gov.cn/cms/web/whj/index.jsp"
PDF = "https://banshi.whlyj.beijing.gov.cn/publish/{}.pdf"
TERMS = ("音乐节", "巡演", "脱口秀", "沉浸式")
CN_DATE = r"(20\d{2})年(\d{1,2})月(\d{1,2})日"
SHOW = re.compile(
    rf"(?:拟于|于){CN_DATE}(?:[至\-—]{CN_DATE})?在(.+?)举办的名为"
    r"(.+?)(?:[（(]共\d+场[）)]|营业性演出)"
)


def page_entries(reply, earliest, latest):
    soup = BeautifulSoup(reply.text, "html.parser")
    found = {}
    for link in soup.select('a[href^="content.jsp?id="]'):
        label = link.parent.get_text(" ", strip=True)
        match = re.search(r"(20\d{2}-\d\d-\d\d)\s+准予许可", label)
        if not match or not earliest <= date.fromisoformat(match[1]) <= latest:
            continue
        if re.search(r"[(（](?:取消|变更|补证)[）)]\s*$", label):
            continue
        found[link["href"].split("=", 1)[1]] = urljoin(ARCHIVE, link["href"])
    pages = re.search(r"分(\d+)页", soup.get_text(" ", strip=True))
    return found, int(pages[1]) if pages else 1


def parse_show(body, document_id, reference_url):
    body = re.sub(r"\s+", "", body)
    match = SHOW.search(body)
    if not match or "演出（申请）" not in body[match.start():]:
        return None
    try:
        start = date(*map(int, match.group(1, 2, 3)))
        end = date(*map(int, match.group(4, 5, 6))) if match[4] else start
    except ValueError:
        return None
    name = match[8].strip("《》；;")
    if not name:
        return None
    category = "演出"
    for pattern, label in (
        ("音乐节", "音乐节"), ("演唱会", "演唱会"), ("沉浸式", "沉浸式演出"),
        ("脱口秀|单口喜剧", "脱口秀"), ("livehouse", "Livehouse"), ("音乐会", "音乐会"),
    ):
        if re.search(pattern, name + match[7], re.I):
            category = label
            break
    return {
        "source_item": document_id, "city": "北京", "venue": match[7], "name": name,
        "category": category, "start": start, "end": end, "url": PDF.format(document_id),
        "reference_url": reference_url, "provider": "北京市文化和旅游局", "status": "准予许可",
        "metric_scope": "许可举办时间，属于历史候选",
    }


def listings(client, start, end):
    documents = {}
    earliest = start.replace(year=start.year - 1, month=1, day=1)

    def get_page(term, page=1):
        return page_entries(
            get(client, ARCHIVE, params={"name": term, "curPage": page}),
            earliest, end,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        for term in TERMS:
            first, pages = get_page(term)
            documents.update(first)
            for items, _ in pool.map(lambda page: get_page(term, page), range(2, pages + 1)):
                documents.update(items)

        def read_document(document):
            document_id, ref = document
            try:
                response = get(client, PDF.format(document_id))
                if not response.content.startswith(b"%PDF"):
                    return None
                body = PdfReader(BytesIO(response.content)).pages[0].extract_text()
                return parse_show(body, document_id, ref)
            except (httpx.HTTPError, PdfReadError, ValueError) as error:
                print(f"{SOURCE} {document_id} {error}", flush=True)
                return None

        yield from (item for item in pool.map(read_document, documents.items()) if item)
