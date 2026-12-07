"""KlearData monthly observations, kept in the project's economic partitions."""

import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from datetime import date

import httpx
import polars as pl
from filelock import FileLock

CATEGORY = "products"
FREQUENCY = "monthly"
API_ORIGIN = "https://api.kleardata.ai"
LEVELS = ("category_l1", "category_l2", "category_l3")
PLATFORM_LABELS = {"jd": "京东", "tmall": "天猫", "douyin": "抖音", "pdd": "拼多多"}
PLATFORMS = tuple(PLATFORM_LABELS)
DETAILS = {
    "jd": {
        "metrics": ("units", "gmv"),
        "labels": LEVELS,
        "fields": (
            "product_id", "title", "brand", "brand_id", "category_l1", "category_l2", "category_l3",
            "category_l1_id", "category_l2_id", "category_l3_id", "shop_id", "shop",
            "specification", "product_url", "month", "units", "gmv",
        ),
    },
    "tmall": {
        "metrics": ("count", "discount_sales"),
        "labels": ("category_1", "category_2", "category_3"),
        "fields": (
            "product_id", "title", "std_brand_name", "brand_name", "brand_id", "category_1", "category_2",
            "category_3", "category_4", "category_1_id", "category_2_id", "category_3_id", "category_4_id",
            "category_name", "category_id", "shop_id", "shop_name", "seller_id", "specification", "product_url",
            "is_live", "has_bybt", "bc_type", "month", "count", "discount_sales",
        ),
    },
    "douyin": {
        "metrics": ("volume", "sales"),
        "labels": LEVELS,
        "fields": (
            "product_id", "title", "brand", "category_l1", "category_l2", "category_l3", "category_l4",
            "category_l1_id", "category_l2_id", "category_l3_id", "category_l4_id", "category", "category_id",
            "shop_id", "shop", "seller_id", "product_url", "month", "volume", "sales",
        ),
    },
    "pdd": {
        "metrics": ("volume", "sales"),
        "labels": LEVELS,
        "fields": (
            "product_id", "title", "brand", "category_l1", "category_l2", "category_l3", "category_l4",
            "category_l1_id", "category_l2_id", "category_l3_id", "category", "category_id",
            "shop_id", "shop", "seller_id", "product_url", "month", "volume", "sales",
        ),
    },
}
METADATA_SCHEMA = pl.Schema({
    "entity_id": pl.String,
    "date": pl.Date,
    "layer": pl.String,
    "raw_product_id": pl.String,
    "category_l1": pl.String,
    "category_l2": pl.String,
    "category_l3": pl.String,
    "brand_id": pl.String,
    "shop_id": pl.String,
    "release_ref": pl.String,
    "certified": pl.Boolean,
    "price_basis": pl.String,
    "sample_role": pl.String,
    "request_id": pl.String,
    "attributes": pl.String,
})
COLLABORATION = re.compile(r"(?<!非)(?<!无)(?:官方联名|联名款|联名限定|联动款|联动限定)")
IP_NAMES = {"哪吒之魔童闹海": ("哪吒之魔童闹海", "哪吒2魔童闹海")}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def request_key(operation, inputs):
    return "biliecoml-" + hashlib.sha256(encode([operation, inputs]).encode()).hexdigest()


def part_key(value):
    if isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
        return value
    return hashlib.sha256(encode(value).encode()).hexdigest()[:24]


def label(value):
    return (str(value).strip() or None) if value is not None else None


def measure(value, issues):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        issues["invalid_numeric"] += 1
        return None
    if value < 0 or not math.isfinite(value):
        issues["invalid_numeric"] += 1
        return None
    return value


def rows_for_store(record, contract, start, end):
    """Keep one observed object-month; record ambiguous source keys in receipt quality."""
    arguments = record["payload"]["input"]
    platform = arguments["dataset"]
    selection = record.get("selection", {})
    group = arguments.get("group_by", [])
    reply = record["response"]
    extra = reply.get("meta", {})
    details = DETAILS[platform]
    month_scope = arguments["time"]
    raw_detail = record["payload"]["operation"] == "query_details"
    issues = Counter()
    accepted = {}
    conflicts = set()
    for raw in reply["data"]:
        month = str(raw.get("month", ""))
        try:
            observed = date.fromisoformat(month + "-01" if len(month) == 7 else month)
        except ValueError:
            issues["invalid_month"] += 1
            continue
        if (observed.day != 1 or not start <= observed <= end
                or not month_scope["start"] <= observed.isoformat()[:7] <= month_scope["end"]):
            issues["out_of_scope"] += 1
            continue

        raw_id = label(raw.get("product_id"))
        category_names = tuple(label(raw.get(field)) for field in (details["labels"] if raw_detail else LEVELS))
        brand = label(raw.get("brand") or raw.get("std_brand_name") or raw.get("brand_name"))
        if any(name and ("测试类目" in name or "测试分类" in name) for name in category_names):
            issues["test_category"] += 1
            continue
        depth = sum(field in group for field in LEVELS)
        selected_category = next((name for name in reversed(category_names) if name), None)
        if raw_id:
            layer, identity, name = "product", raw_id, label(raw.get("title"))
        elif raw_detail or "product_id" in group:
            issues["missing_product_id"] += 1
            continue
        elif "brand" in group:
            if not brand:
                issues["unidentified_brand"] += 1
                continue
            layer = f"brand-category{depth}" if depth else "brand"
            identity, name = [brand, *category_names[:depth]], brand
        elif depth:
            layer, identity, name = f"category{depth}", list(category_names[:depth]), category_names[depth-1]
        else:
            layer, identity, name = "platform", platform, PLATFORM_LABELS[platform]

        volume_field, amount_field = details["metrics"] if raw_detail else ("units", "gmv")
        volume, amount = (measure(raw.get(field), issues) for field in (volume_field, amount_field))
        if volume is None and amount is None:
            issues["missing_demand"] += 1
            continue
        reported_price = measure(raw.get("asp"), issues)
        computed_price = amount / volume if amount is not None and volume else None
        if reported_price is not None and computed_price is not None and not math.isclose(
            reported_price, computed_price, rel_tol=0.005, abs_tol=0.02,
        ):
            issues["asp_mismatch"] += 1
        price = computed_price if computed_price is not None else reported_price
        entity_id = f"products:kleardata-{platform}-{layer}-{part_key(identity)}"
        ip = next((ip for ip, aliases in IP_NAMES.items() if name and any(alias in name for alias in aliases)), None) if raw_id else None
        collaboration = COLLABORATION.search(name) if raw_id and name else None
        observation = {
            "entity_id": entity_id, "name": name, "category": selected_category,
            "brand": brand, "ip_name": ip, "is_collaboration": True if collaboration else None,
            "date": observed, "sales_volume": volume, "sales_amount": amount, "price": price,
        }

        key = (entity_id, observed)
        previous = accepted.get(key)
        if key in conflicts:
            continue
        if previous:
            if previous[0] == observation:
                issues["duplicate_rows"] += 1
            else:
                issues["conflicting_keys"] += 1
                del accepted[key]
                conflicts.add(key)
            continue
        metadata = {
            "entity_id": entity_id, "date": observed, "layer": layer, "raw_product_id": raw_id,
            **dict(zip(LEVELS, category_names)),
            "brand_id": label(raw.get("brand_id")), "shop_id": label(raw.get("shop_id")),
            "release_ref": contract.get("release_ref"), "certified": extra.get("certified"),
            "price_basis": "sales_amount/sales_volume" if computed_price is not None else ("provider_asp" if price is not None else None),
            "sample_role": selection.get("role"), "request_id": record.get("request_id"),
            "attributes": encode({
                "provider": {key: value for key, value in raw.items() if key not in {volume_field, amount_field, "month"}},
                "selection": selection, "ip_evidence": ip, "collaboration_evidence": collaboration.group() if collaboration else None,
            }),
        }
        accepted[key] = (observation, metadata)
    return accepted.values(), dict(issues)


def write_metadata(store, source, records):
    if not records:
        return
    frame = pl.from_dicts(records, schema=METADATA_SCHEMA).with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("_month"),
    )
    root = store.data_root / CATEGORY / "_metadata" / source / FREQUENCY
    for (month,), batch in frame.partition_by("_month", as_dict=True, include_key=False).items():
        path = root / month[:4] / f"{month}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".tmp")
        merged = batch.lazy()
        if path.is_file():
            merged = pl.concat([pl.scan_parquet(path, hive_partitioning=False), merged])
        try:
            merged.unique(subset=["entity_id", "date"], keep="last").sink_parquet(
                pending, compression=store.storage["compression"], engine="streaming",
            )
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def setup_journal(connection):
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS kleardata_contracts (
            dataset TEXT PRIMARY KEY, http INTEGER NOT NULL, request_id TEXT, contract TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS kleardata_receipts (
            item TEXT PRIMARY KEY, dataset TEXT NOT NULL, operation TEXT NOT NULL,
            inputs TEXT NOT NULL, selection TEXT NOT NULL, http INTEGER, request_id TEXT,
            query_id TEXT, credits INTEGER, balance INTEGER, rows INTEGER,
            truncated INTEGER, evidence TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS kleardata_candidates (
            dataset TEXT NOT NULL, trend_id TEXT NOT NULL, product_id TEXT NOT NULL,
            title TEXT, evidence TEXT NOT NULL,
            PRIMARY KEY(dataset, trend_id, product_id)
        ) WITHOUT ROWID;
    """)


class CreditsRequired(Exception):
    pass


class KlearCollector:
    def __init__(self, store, client=None):
        self.store = store
        self.client = client
        self.state = store.checkpoints
        setup_journal(self.state)
        self.pending = store.state_dir / "kleardata_pending"
        self.last_request = 0.0
        self.contracts = {}

    def request(self, method, path, **kwargs):
        wait = 6.2 - (time.monotonic() - self.last_request)
        if wait > 0:
            time.sleep(wait)
        self.last_request = time.monotonic()
        reply = self.client.request(method, path, **kwargs)
        if reply.status_code == 429 and reply.headers.get("retry-after", "").isdigit():
            time.sleep(max(6.2, int(reply.headers["retry-after"])))
            self.last_request = time.monotonic()
            reply = self.client.request(method, path, **kwargs)
        return reply

    def remember_contract(self, dataset, status, request_id, document):
        with self.state:
            self.state.execute(
                "INSERT OR REPLACE INTO kleardata_contracts VALUES (?, ?, ?, ?)",
                (dataset, status, request_id, encode(document)),
            )
        if status == 200:
            self.contracts[dataset] = document

    def describe(self, dataset):
        reply = self.request("GET", f"/v1/datasets/{dataset}")
        info = reply.json()
        document = info.get("data", info)
        if reply.is_success:
            keys = (
                "available_months", "time_grain", "time_range", "time_ranges", "release_ref",
                "contract_version", "catalog_only", "limits", "metrics", "limitations", "known_gaps",
                "detail_fields", "query_contract",
            )
            document = {key: document[key] for key in keys if key in document}
        self.remember_contract(dataset, reply.status_code, reply.headers.get("x-asklear-request-id"), document)
        print(f'{dataset} 数据契约 HTTP {reply.status_code} {document.get("release_ref", "")}', flush=True)
        return document if reply.is_success and not document.get("catalog_only") else None

    def ingest(self, record):
        body = record["payload"]
        operation, arguments = body["operation"], body["input"]
        dataset = arguments["dataset"]
        source = f"kleardata_{dataset}"
        item = body["idempotency_key"]
        result = record["response"]
        meta = result.get("meta", {})
        billing = meta.get("billing", {})
        error = result.get("error")
        rows = result.get("data")
        status = record["http"]
        selection = record.get("selection", {})
        loaded, issues = 0, {}

        if operation == "search_products" and isinstance(rows, dict):
            rows = rows.get("candidates") or rows.get("items") or []
        if operation == "search_values" and isinstance(rows, dict):
            rows = rows.get("values") or rows.get("items") or []
        if 200 <= status < 300 and isinstance(rows, list):
            if operation in {"query_metrics", "query_details"}:
                pairs, issues = rows_for_store(
                    record, self.contracts.get(dataset, {}), self.store.study_start, self.store.study_end,
                )
                observations, attributes = [], []
                for row, metadata in pairs:
                    if ((self.store.years and row["date"].year not in self.store.years)
                            or (self.store.objects and row["entity_id"] not in self.store.objects)):
                        continue
                    observations.append(row)
                    attributes.append(metadata)
                loaded = self.store.write(CATEGORY, source, FREQUENCY, observations)
                write_metadata(self.store, source, attributes)
            if operation == "search_products" and selection.get("trend_id"):
                with self.state:
                    self.state.executemany(
                        "INSERT OR REPLACE INTO kleardata_candidates VALUES (?, ?, ?, ?, ?)",
                        ((dataset, selection["trend_id"], str(row["product_id"]), row.get("title"),
                          encode({"query": arguments.get("query"), "candidate": row}))
                         for row in rows if row.get("product_id")),
                    )
        evidence = {
            "error": error, "quality": issues, "returned": len(rows) if isinstance(rows, list) else None,
            "definitions": meta.get("definitions"), "data_through": meta.get("data_through"),
            "certified": meta.get("certified"), "plan": meta.get("plan"),
            "price_version": (billing.get("detail") or {}).get("pricing_version"),
            "credit_detail": {key: billing[key] for key in ("charged_credits", "priced_credits", "delivery_rows") if key in billing},
            "task_ref": result.get("task_ref") or meta.get("task_ref"), "retry_after": record.get("retry_after"),
            "truncated": meta.get("truncated"),
        }
        if operation == "search_values" and isinstance(rows, list):
            evidence["values"] = rows
        with self.state:
            self.state.execute(
                "INSERT OR REPLACE INTO kleardata_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (item, dataset, operation, encode(arguments), encode(selection), status, record.get("request_id"),
                 meta.get("query_id"), billing.get("charged_credits"), (billing.get("balance_after") or {}).get("available"),
                 loaded, meta.get("truncated"), encode(evidence)),
            )
        if 200 <= status < 300 and isinstance(rows, list):
            self.store.mark_done(CATEGORY, source, [item])
        print(encode({"dataset": dataset, "operation": operation, "http": status, "published": loaded,
                      "credits": billing.get("charged_credits"), "balance": (billing.get("balance_after") or {}).get("available"),
                      "truncated": meta.get("truncated"), "error": error, "request_id": record.get("request_id")}), flush=True)
        return evidence

    def import_pending(self):
        self.contracts.update(
            (dataset, json.loads(document))
            for dataset, document in self.state.execute("SELECT dataset, contract FROM kleardata_contracts WHERE http=200")
        )
        paths = sorted(self.pending.glob("*.json"))
        first = self.store.state_dir / "kleardata_first_request.json"
        if first.is_file():
            paths.insert(0, first)
        for path in paths:
            record = json.loads(path.read_text(encoding="utf-8"))
            evidence = self.ingest(record)
            if not evidence["task_ref"] or isinstance(record["response"].get("data"), list):
                path.unlink()

    def submit(self, operation, inputs, selection=None):
        item = request_key(operation, inputs)
        previous = self.state.execute(
            "SELECT http, evidence FROM kleardata_receipts WHERE item=?", (item,),
        ).fetchone()
        if previous and previous[0] not in {402, 429}:
            return previous[0], json.loads(previous[1])

        body = {"operation": operation, "input": inputs, "idempotency_key": item, "wait_seconds": 25}
        receipt = {
            "payload": body, "selection": selection or {}, "http": 0,
            "response": {"error": {"code": "outcome_unknown", "message": "No settled response was captured"}},
        }
        self.pending.mkdir(exist_ok=True)
        path = self.pending / f"{item}.json"
        scratch = path.with_suffix(".tmp")
        scratch.write_text(encode(receipt), encoding="utf-8")
        scratch.replace(path)
        try:
            reply = self.request("POST", "/v1/agent/run", json=body)
            receipt.update(
                http=reply.status_code, request_id=reply.headers.get("x-asklear-request-id"),
                retry_after=reply.headers.get("retry-after"),
            )
            receipt["response"] = reply.json()
        except (httpx.TransportError, ValueError) as exc:
            if 200 <= receipt["http"] < 300:
                receipt["http"] = 0
            receipt["response"] = {"error": {"code": "outcome_unknown", "message": type(exc).__name__}}
        scratch.write_text(encode(receipt), encoding="utf-8")
        scratch.replace(path)
        evidence = self.ingest(receipt)
        if not evidence["task_ref"] or isinstance(receipt["response"].get("data"), list):
            path.unlink()
        error = evidence["error"] or {}
        if receipt["http"] == 402 or error.get("code") in {"insufficient_credits", "daily_credit_limit_exceeded"}:
            raise CreditsRequired(encode({"dataset": inputs["dataset"], "input": inputs, "error": error,
                                          "request_id": receipt.get("request_id")}))
        return receipt["http"], evidence

    def monthly(self, dataset, first, last, group, *, filters=(), metrics=("gmv", "units"), limit=1000):
        inputs = {"dataset": dataset, "time": {"start": first, "end": last},
                  "group_by": list(group), "metrics": list(metrics), "limit": limit}
        if filters:
            inputs["filters"] = list(filters)
        return self.submit("query_metrics", inputs)

    def detail(self, dataset, first, last, filters, limit, selection):
        contract_fields = {
            item["name"] for item in self.contracts[dataset].get("detail_fields", []) if isinstance(item, dict)
        }
        fields = [field for field in DETAILS[dataset]["fields"] if field in contract_fields]
        return self.submit(
            "query_details",
            {"dataset": dataset, "time": {"start": first, "end": last},
             "filters": list(filters), "fields": fields, "limit": limit},
            selection,
        )


def token():
    value = os.environ.get("ASKLEAR_API_KEY") or os.environ.get("KLEARDATA_CODEX_MCP_TOKEN")
    if not value:
        raise ValueError("请通过 ASKLEAR_API_KEY 或现有的 KLEARDATA_CODEX_MCP_TOKEN 提供 KlearData 凭据")
    return value


FOCUS = (
    ("P0", ("玩具", "潮玩", "动漫", "模型", "文创", "卡牌", "游戏", "玩偶", "毛绒",
            "食品", "饮料", "零食", "水饮", "咖啡", "茶", "服饰", "服装", "鞋", "箱包",
            "图书", "文具", "文娱", "音乐", "数码", "键盘", "耳机", "电脑、办公")),
    ("P1", ("美妆", "个护", "护肤", "香水", "珠宝", "饰品", "运动", "户外",
            "家居", "生活日用", "居家", "宠物", "杯具")),
    ("P2", ("清洁", "耗材", "纸品", "收纳", "厨房", "家用")),
)
TREND_SEARCHES = {
    "TR000001": ("小丑竟是我自己",),
    "TR000004": ("哪吒之魔童闹海", "我命由我不由天"),
    "TR000007": ("大狗大狗叫叫叫",),
}


def eq_filter(field, value):
    return {"field": field, "op": "eq", "value": value}


def windows(months, width):
    """Group consecutive months without scanning missing partitions."""
    current = []
    for month in sorted(set(months)):
        year, number = map(int, month.split("-"))
        ordinal = 12 * year + number
        if current and (ordinal != last + 1 or len(current) == width):
            yield current
            current = []
        current.append(month)
        last = ordinal
    if current:
        yield current


def month_span(start, end):
    return [
        f"{year}-{month:02d}"
        for year in range(start.year, end.year + 1)
        for month in range(1, 13)
        if (start.year, start.month) <= (year, month) <= (end.year, end.month)
    ]


def metadata_rows(store, dataset, *, where="TRUE", parameters=(), columns="*"):
    if not (store.data_root / CATEGORY / "_metadata" / f"kleardata_{dataset}").exists():
        return []
    with store.connect() as connection:
        return connection.execute(
            f"SELECT {columns} FROM products_kleardata_metadata WHERE source = ? AND ({where})",
            [f"kleardata_{dataset}", *parameters],
        ).fetchall()


def cover_period(collector, dataset):
    store = collector.store
    authorization = collector.contracts[dataset]
    coverage = authorization.get("time_range") or {}
    start = max(store.start.isoformat()[:7], coverage.get("from") or "")
    end = min(store.end.isoformat()[:7], coverage.get("to") or "9999-12")
    documented = authorization.get("available_months")
    eligible = [
        month for month in (documented or month_span(store.start, store.end))
        if start <= month[:7] <= end and (not store.years or int(month[:4]) in store.years)
    ]
    eligible = [month[:7] for month in eligible]
    annual = defaultdict(list)
    for month in eligible:
        annual[month[:4]].append(month)
    for year in sorted(annual, reverse=True):
        for block in windows(annual[year], 12):
            first, last = block[0], block[-1]
            status, evidence = collector.monthly(dataset, first, last, ("month",), limit=len(block))
            if status == 503 and len(block) > 3 and year == end[:4]:
                for quarter in windows(block, 3):
                    collector.monthly(dataset, quarter[0], quarter[-1], ("month",), limit=len(quarter))
            if status in {0, 429}:
                break
    registered = metadata_rows(store, dataset, columns="DISTINCT strftime(date, '%Y-%m')")
    return tuple(sorted(month for (month,) in registered if month in eligible))


def categories(collector, dataset, months, level=1):
    groups = ("month", *LEVELS[:level])
    if level == 1:
        stored = metadata_rows(collector.store, dataset, where="layer = 'category1'",
                               columns="DISTINCT strftime(date, '%Y-%m')")
        months = set(months) - {month for (month,) in stored}
        for block in windows(months, 6):
            _, evidence = collector.monthly(dataset, block[0], block[-1], groups)
            if evidence["truncated"] and len(block) > 1:
                for month in block:
                    collector.monthly(dataset, month, month, groups)
        return

    parents = metadata_rows(
        collector.store, dataset, where="layer = 'category1' AND category_l1 IS NOT NULL",
        columns="DISTINCT category_l1",
    )
    for (parent,) in sorted(parents):
        scope = (eq_filter("category_l1", parent),)
        for block in windows(months, 6):
            _, evidence = collector.monthly(dataset, block[0], block[-1], groups, filters=scope)
            if evidence["truncated"] and len(block) > 1:
                for month in block:
                    collector.monthly(dataset, month, month, groups, filters=scope)


def focal_categories(store, dataset):
    rows = metadata_rows(
        store, dataset, where="layer IN ('category1','category2','category3') AND category_l1 IS NOT NULL",
        columns="DISTINCT category_l1, category_l2, category_l3",
    )
    result = []
    for path in rows:
        parts = tuple(value for value in path if value)
        priority = next((tier for tier, words in FOCUS if any(word in " / ".join(parts) for word in words)), "P2")
        result.append((priority, parts))
    return sorted(set(result), key=lambda item: (item[0], -len(item[1]), item[1]))


def base_sample(collector, dataset, months, *, depths):
    if not months:
        return
    cohorts = {}
    for month in months:
        year, number = month.split("-")
        cohorts.setdefault((year, (int(number) - 1) // 3), month)

    for _, anchor in sorted(cohorts.items()):
        for priority, path in focal_categories(collector.store, dataset):
            if len(path) not in depths:
                continue
            filters = tuple(eq_filter(field, value) for field, value in zip(LEVELS, path))
            selection = {"role": "D", "anchor": anchor, "categories": path,
                         "priority": priority, "selection": "历史月份类目明细，受来源返回上限约束"}
            limit = {"P0": 160, "P1": 120, "P2": 80}[priority]
            status, evidence = collector.detail(dataset, anchor, anchor, filters, limit, selection)
            if status in {400, 422, 503}:
                collector.submit("query_metrics", {
                    "dataset": dataset, "time": {"start": anchor, "end": anchor},
                    "group_by": ["month", "product_id", "title", "brand", *LEVELS],
                    "metrics": ["gmv", "units"], "filters": list(filters), "limit": limit,
                }, selection | {"selection": "历史月份类目商品汇总，受来源返回上限约束"})
            if status in {0, 429}:
                return


def product_histories(collector, dataset, months):
    known = defaultdict(set)
    for product, observed in metadata_rows(
        collector.store, dataset, where="layer = 'product' AND raw_product_id IS NOT NULL",
        columns="raw_product_id, strftime(date, '%Y-%m')",
    ):
        known[product].add(observed)
    cohorts = defaultdict(list)
    for product, observed in sorted(known.items()):
        cohorts[tuple(sorted(set(months) - observed))].append(product)
    for missing, products in cohorts.items():
        for block in windows(missing, 12):
            size = min(64, 1000 // len(block))
            for index in range(0, len(products), size):
                identifiers = products[index:index + size]
                filters = ({"field": "product_id", "op": "in", "values": identifiers},)
                selection = {"role": "D", "selection": "已观测商品历史月份批量补齐"}
                limit = len(identifiers) * len(block)
                status, evidence = collector.detail(dataset, block[0], block[-1], filters, limit, selection)
                if status in {400, 422, 503}:
                    inputs = {
                        "dataset": dataset, "time": {"start": block[0], "end": block[-1]},
                        "group_by": ["month", "product_id", "title", "brand", *LEVELS],
                        "metrics": ["gmv", "units"], "filters": list(filters), "limit": limit,
                    }
                    status, evidence = collector.submit("query_metrics", inputs, selection)
                    if (status == 503 and len(block) > 1
                            and (evidence.get("error") or {}).get("code") == "data_executor_unavailable"):
                        for month in block:
                            collector.submit("query_metrics", inputs | {
                                "time": {"start": month, "end": month}, "limit": len(identifiers),
                            }, selection)
                if status in {0, 429}:
                    return


def brand_series(collector, dataset, months):
    for block in windows(months, 4):
        for month in block:
            collector.monthly(dataset, month, month, ("month", "brand"))
        for _, path in focal_categories(collector.store, dataset):
            if len(path) != 1:
                continue
            collector.monthly(
                dataset, block[0], block[-1], ("month", "category_l1", "brand"),
                filters=(eq_filter("category_l1", path[0]),),
            )


def discover_trend_products(collector, dataset, months):
    if not months:
        return
    path = collector.store.trend_root / "trends.parquet"
    if not path.is_file():
        return
    known = set(pl.read_parquet(path, columns=["trend_id"])["trend_id"])
    for trend_id, terms in TREND_SEARCHES.items():
        if trend_id not in known:
            continue
        for term in terms:
            collector.submit("search_products", {"dataset": dataset, "query": term, "limit": 50,
                             "time": {"start": months[-1], "end": months[-1]}},
                             {"role": "A_candidate", "trend_id": trend_id, "selection": "已确认潮流原文或作品名称"})


def related_histories(collector, dataset, months):
    if not months:
        return
    candidates = defaultdict(list)
    for trend_id, product_id, title in collector.state.execute(
        "SELECT trend_id, product_id, title FROM kleardata_candidates WHERE dataset=? ORDER BY trend_id, product_id",
        (dataset,),
    ):
        terms = TREND_SEARCHES.get(trend_id, ())
        if title and any(term in title for term in terms):
            candidates[trend_id].append(product_id)
    for trend_id, products in candidates.items():
        for block in windows(months, 8):
            size = min(50, 1000 // len(block))
            for index in range(0, len(products), size):
                ids = products[index:index + size]
                collector.submit("query_metrics", {
                    "dataset": dataset, "time": {"start": block[0], "end": block[-1]},
                    "group_by": ["month", "product_id", "title", "brand", *LEVELS],
                    "metrics": ["gmv", "units"], "limit": len(ids) * len(block),
                    "filters": [{"field": "product_id", "op": "in", "values": ids}],
                }, {"role": "A_candidate", "trend_id": trend_id, "selection": "精确名称候选历史序列"})


def publish_verified_links(store):
    trend_path = store.trend_root / "trends.parquet"
    link_path = store.trend_root / "trend_links.parquet"
    if not trend_path.is_file() or not link_path.is_file():
        return 0
    checked = pl.read_parquet(trend_path).filter(pl.col("trend_name") == "我命由我不由天")
    if checked.height != 1:
        return 0
    trend_id = checked["trend_id"][0]
    with store.connect() as connection:
        matches = connection.execute("""
            SELECT entity_id, min(date) FROM products
            WHERE starts_with(source, 'kleardata_') AND ip_name = '哪吒之魔童闹海'
            GROUP BY entity_id ORDER BY entity_id
        """).fetchall()
    if not matches:
        return 0
    links = pl.read_parquet(link_path)
    records = pl.from_dicts([
        {"trend_id": trend_id, "entity_type": "economic_object", "entity_id": entity_id,
         "relation_type": "direct_ip_product", "link_date": first_observed}
        for entity_id, first_observed in matches
    ], schema=links.schema)
    keys = ["trend_id", "entity_type", "entity_id", "relation_type"]
    merged = pl.concat([links, records]).group_by(keys).agg(pl.col("link_date").min()).select(links.columns).sort(keys)
    if merged.equals(links):
        return 0
    pending = link_path.with_suffix(".tmp")
    try:
        merged.write_parquet(pending, compression=store.storage["compression"])
        pending.replace(link_path)
    finally:
        pending.unlink(missing_ok=True)
    return merged.height - links.height


def collect(store, sources):
    store.state_dir.mkdir(parents=True, exist_ok=True)
    datasets = [dataset for dataset in PLATFORMS if f"kleardata_{dataset}" in sources]
    with FileLock(store.state_dir / "kleardata.lock", timeout=0), httpx.Client(
        base_url=API_ORIGIN, headers={"Authorization": "Bearer " + token()}, timeout=60,
    ) as client:
        collector = KlearCollector(store, client)
        for dataset in datasets:
            collector.describe(dataset)
        collector.import_pending()
        active = tuple(dataset for dataset in datasets if dataset in collector.contracts
                       and not collector.contracts[dataset].get("catalog_only"))
        deferred = []
        observed = {}

        def run_stage(dataset, name, action):
            try:
                return action()
            except CreditsRequired as exc:
                deferred.append((dataset, name))
                print(f"CREDITS_REQUIRED {exc}", flush=True)
                return None

        if store.objects:
            for dataset in active:
                prefix = f"products:kleardata-{dataset}-product-"
                identifiers = sorted(entity_id.removeprefix(prefix) for entity_id in store.objects
                                     if entity_id.startswith(prefix))
                if not identifiers:
                    continue
                # The raw ID is stored for IDs whose source value requires encoding.
                stored = dict(metadata_rows(store, dataset, where="layer = 'product' AND raw_product_id IS NOT NULL",
                                            columns="DISTINCT entity_id, raw_product_id"))
                ids = [stored.get(prefix + identifier, identifier) for identifier in identifiers]
                days = (month for month in month_span(store.start, store.end)
                        if not store.years or int(month[:4]) in store.years)
                for block in windows(days, 6):
                    for start in range(0, len(ids), 64):
                        part = ids[start:start + 64]
                        run_stage(dataset, "指定商品", lambda: collector.submit("query_metrics", {
                            "dataset": dataset, "time": {"start": block[0], "end": block[-1]},
                            "group_by": ["month", "product_id", "title", "brand", *LEVELS],
                            "filters": [{"field": "product_id", "op": "in", "values": part}],
                            "metrics": ["gmv", "units"], "limit": len(part) * len(block),
                        }))
        else:
            for dataset in active:
                observed[dataset] = run_stage(dataset, "平台覆盖", lambda: cover_period(collector, dataset)) or ()
                run_stage(dataset, "一级品类", lambda: categories(collector, dataset, observed[dataset]))
            for dataset in active:
                months = observed[dataset]
                run_stage(dataset, "已入库商品续采", lambda: product_histories(collector, dataset, months))
                run_stage(dataset, "潮流候选", lambda: discover_trend_products(collector, dataset, months))
                run_stage(dataset, "候选时间序列", lambda: related_histories(collector, dataset, months))
                run_stage(dataset, "基础商品", lambda: base_sample(collector, dataset, months, depths={1}))
            for dataset in active:
                months = observed[dataset]
                if not months:
                    continue
                run_stage(dataset, "二级品类", lambda: categories(collector, dataset, months, level=2))
                run_stage(dataset, "三级品类", lambda: categories(collector, dataset, months, level=3))
                run_stage(dataset, "历史品牌", lambda: brand_series(collector, dataset, months))
                run_stage(dataset, "细类基础商品", lambda: base_sample(collector, dataset, months, depths={2, 3}))
                run_stage(dataset, "新增商品续采", lambda: product_histories(collector, dataset, months))
        print(f"本次新增具有商品标题证据的 TrendData 关联 {publish_verified_links(store):,} 项", flush=True)
        if deferred:
            print(encode({"deferred_credit_scopes": deferred}), flush=True)
            raise SystemExit(12)
