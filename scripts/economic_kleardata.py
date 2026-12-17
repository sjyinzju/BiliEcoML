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
        if selection.get("stage") in {"facts_bulk", "target_facts"}:
            if not name or volume is None or amount is None:
                issues["incomplete_product_month"] += 1
                continue
            if selection["stage"] == "facts_bulk":
                raw = {**raw, "gmv_recovery": "direct"}
        reported_price = measure(raw.get("asp"), issues)
        computed_price = amount / volume if amount is not None and volume else None
        if reported_price is not None and computed_price is not None and not math.isclose(
            reported_price, computed_price, rel_tol=0.005, abs_tol=0.02,
        ):
            issues["asp_mismatch"] += 1
        price = computed_price if computed_price is not None else reported_price
        entity_id = f"products:kleardata-{platform}-{layer}-{part_key(identity)}"
        ip = label(raw.get("ip_name")) if raw_id else None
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
    """)


class CreditsRequired(Exception):
    pass


class RequestsReserved(Exception):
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
        self.balance = None
        self.requests_left = None
        self.requests_limit = None
        self.reset_at = None
        self.approval_threshold = 300

    def get_balance(self):
        reply = self.request("GET", "/v1/usage", business=False)
        reply.raise_for_status()
        result = reply.json()
        document = result.get("data", result)
        if document.get("balance") is not None:
            self.balance = document["balance"]
        credits = document.get("credits") or {}
        usage = document.get("usage") or {}
        daily = usage.get("daily") or {}
        self.requests_left = daily.get("remaining")
        self.requests_limit = daily.get("limit")
        self.reset_at = daily.get("reset_at")
        self.approval_threshold = credits.get("approval_threshold_credits") or self.approval_threshold
        print(encode({"stage": "usage", "balance": self.balance, "reserved": credits.get("daily_reserved_credits"),
                      "daily_charged_credits": credits.get("daily_charged_credits"),
                      "daily_requests": usage.get("daily")}), flush=True)
        return self.balance

    def request(self, method, path, *, business=True, **kwargs):
        if business and self.requests_left == 0:
            raise RequestsReserved(f"KlearData 日请求已用完，重置时间 {self.reset_at}")
        wait = 6.2 - (time.monotonic() - self.last_request)
        if wait > 0:
            time.sleep(wait)
        self.last_request = time.monotonic()
        try:
            reply = self.client.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            # TCP/TLS setup failed before the request body was sent.
            time.sleep(6.2)
            self.last_request = time.monotonic()
            reply = self.client.request(method, path, **kwargs)
        retry_after = reply.headers.get("retry-after", "")
        if reply.status_code == 429:
            error = (reply.json().get("error") or {})
            if error.get("metric") in {"daily_quota", "monthly_quota"}:
                self.requests_left = 0
                self.reset_at = error.get("reset_at") or self.reset_at
            elif retry_after.isdigit() and int(retry_after) <= 60:
                time.sleep(max(6.2, int(retry_after)))
                self.last_request = time.monotonic()
                reply = self.client.request(method, path, **kwargs)
        if business and self.requests_left is not None and reply.status_code != 429:
            self.requests_left = max(0, self.requests_left - 1)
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
        billing = meta.get("billing") or result.get("billing") or {}
        error = result.get("error")
        rows = result.get("data")
        status = record["http"]
        selection = record.get("selection", {})
        loaded, issues = 0, {}

        if (available := (billing.get("balance_after") or {}).get("available")) is not None:
            self.balance = available
        if operation == "search_products" and isinstance(rows, dict):
            rows = rows.get("candidates") or rows.get("items") or []
        if operation == "search_values" and isinstance(rows, dict):
            rows = rows.get("values") or rows.get("items") or []
        if 200 <= status < 300 and isinstance(rows, list):
            if operation in {"query_metrics", "query_details"} and not selection.get("defer"):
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
        evidence = {
            "error": error, "quality": issues, "returned": len(rows) if isinstance(rows, list) else None,
            "definitions": meta.get("definitions"), "data_through": meta.get("data_through"),
            "certified": meta.get("certified"), "plan": meta.get("plan"),
            "price_version": (billing.get("detail") or {}).get("pricing_version"),
            "credit_detail": {key: billing[key] for key in ("charged_credits", "priced_credits", "delivery_rows") if key in billing},
            "task_ref": result.get("task_ref") or meta.get("task_ref"), "retry_after": record.get("retry_after"),
            "truncated": meta.get("truncated"),
        }
        if selection.get("run"):
            evidence.update(request_id=record.get("request_id"), settled=200 <= status < 300 and isinstance(rows, list))
            if isinstance(result.get("results"), list):
                evidence["subresults"] = result["results"]
            if isinstance(rows, list):
                evidence["result_rows"] = rows
                evidence["result_meta"] = {key: meta[key] for key in ("certified", "data_through", "definitions") if key in meta}
        if operation == "search_products" and isinstance(rows, list):
            evidence["product_search"] = rows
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

    def execute(self, receipt):
        body = receipt["payload"]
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
            code = "data_executor_unavailable" if receipt["http"] in {502, 503, 504} else "outcome_unknown"
            receipt["response"] = {"error": {"code": code, "message": type(exc).__name__}}

    def recover_result(self, record):
        original = record["response"]
        query_id = (original.get("error") or {}).get("query_id") or (original.get("meta") or {}).get("query_id")
        if not query_id or not re.fullmatch(r"[A-Za-z0-9_-]+", query_id):
            return False
        reply = self.request("GET", f"/v1/results/{query_id}", params={"format": "json"})
        if not reply.is_success:
            return False
        saved = reply.json()
        if isinstance(saved, list):
            saved = {"data": saved}
        if not isinstance(saved.get("data"), list) and not isinstance(saved.get("results"), list):
            return False
        saved["meta"] = {"query_id": query_id, **(original.get("meta") or {}), **(saved.get("meta") or {})}
        record.update(http=200, response=saved)
        return True

    def import_pending(self, *, remote=False, run=None):
        self.contracts.update(
            (dataset, json.loads(document))
            for dataset, document in self.state.execute("SELECT dataset, contract FROM kleardata_contracts WHERE http=200")
        )
        paths = sorted(self.pending.glob("*.json"))
        for path in paths:
            record = json.loads(path.read_text(encoding="utf-8"))
            selected = record.get("selection", {}).get("run") == run
            if record["http"] == 0 and remote and selected and self.requests_left:
                self.execute(record)
            if record["http"] in {202, 409} and remote and selected and self.requests_left:
                self.recover_result(record)
            if not 200 <= record["http"] < 300 or record["http"] == 202:
                continue
            evidence = self.ingest(record)
            if not evidence["task_ref"] or evidence.get("settled"):
                path.unlink()

    def prior_receipt(self, item, retry_status):
        prior = self.state.execute("SELECT http, evidence FROM kleardata_receipts WHERE item=?", (item,)).fetchone()
        if not prior or prior[0] in retry_status:
            return None
        status, stored = prior
        info = json.loads(stored)
        error = info.get("error") or {}
        if status == 400 and error.get("code") == "invalid_query" and any(
            issue.get("type") == "extra_forbidden"
            and issue.get("loc", [])[-1:] == ["task_query"]
            for issue in error.get("issues", ())
        ):
            return None
        return status, info

    def fetch(self, operation, inputs, selection, cap, preview=False):
        prior = self.prior_receipt(request_key(operation, inputs), {0, 402, 429, 502, 503, 504})
        if prior:
            return prior[1]
        if self.requests_left == 0:
            raise RequestsReserved(f"KlearData 日请求已用完，重置时间 {self.reset_at}")
        if self.balance is not None:
            if self.balance <= 0:
                raise CreditsRequired("账户可用 Credits 已用完")
            cap = min(cap, self.balance)
        cap = min(cap, self.approval_threshold)
        if preview:
            quoted_input = {**inputs, "dry_run": True}
            quote = self.request("POST", "/v1/agent/run", json={
                "operation": operation, "input": quoted_input,
                "idempotency_key": request_key(operation, quoted_input),
                "wait_seconds": 0, "max_credits": cap,
            })
            if quote.status_code == 429:
                raise RequestsReserved(f"KlearData 暂停请求，重置时间 {self.reset_at}")
            try:
                report = quote.json()
            except ValueError:
                code = "data_executor_unavailable" if quote.status_code >= 500 else "quote_response_invalid"
                print(encode({"quote_http": quote.status_code, "dataset": inputs["dataset"],
                              "stage": selection["stage"], "error": code}), flush=True)
                return {"error": {"code": code}}
            quote_error = report.get("error") or {}
            if not quote.is_success and quote_error.get("code") != "cap_exceeded":
                print(encode({"quote_http": quote.status_code, "dataset": inputs["dataset"],
                              "stage": selection["stage"], "error": quote_error}), flush=True)
                return {"error": quote_error}
            meta = report.get("meta") or {}
            estimate = report.get("estimate") or meta.get("estimate") or {}
            plan = report.get("plan") or meta.get("plan") or {}
            price = next((value for value in (quote_error.get("upper_bound_credits"), meta.get("upper_bound_credits"),
                         estimate.get("upper_bound_credits"), plan.get("upper_bound_credits"),
                         estimate.get("credits"), plan.get("estimated_credits"))
                         if isinstance(value, (int, float))), None)
            if price is None or price > cap:
                print(encode({"dataset": inputs["dataset"], "stage": selection["stage"],
                              "quote_credits": price, "batch_ceiling": cap,
                              "quote_keys": sorted(report)}), flush=True)
                return {"error": {"code": "quote_above_cap", "upper_bound_credits": price}}
            cap = min(cap, max(1, math.ceil(price)))
        # The dry-run plan describes a different payload. Send the exact live query under the cap.
        status, evidence = self.submit(operation, inputs, selection, cap=cap)
        if status == 429:
            raise RequestsReserved(f"KlearData 暂停请求，重置时间 {self.reset_at}")
        return evidence

    def submit(self, operation, inputs, selection=None, *, cap=None):
        item = request_key(operation, inputs)
        previous = self.prior_receipt(item, {0, 402, 429, 502, 503, 504} if cap is not None else {402, 429})
        if previous:
            return previous

        body = {"operation": operation, "input": inputs, "idempotency_key": item, "wait_seconds": 25}
        if cap is not None:
            body["max_credits"] = cap
        receipt = {
            "payload": body, "selection": selection or {}, "http": 0,
            "response": {"error": {"code": "outcome_unknown", "message": "No settled response was captured"}},
        }
        self.pending.mkdir(exist_ok=True)
        path = self.pending / f"{item}.json"
        scratch = path.with_suffix(".tmp")
        scratch.write_text(encode(receipt), encoding="utf-8")
        scratch.replace(path)
        self.execute(receipt)
        scratch.write_text(encode(receipt), encoding="utf-8")
        scratch.replace(path)
        evidence = self.ingest(receipt)
        error = evidence["error"] or {}
        if (
            receipt["http"] not in {0, 202, 409} and (not evidence["task_ref"] or evidence.get("settled"))
            or error.get("code") == "approval_stale"
        ):
            path.unlink()
        if error.get("code") in {"insufficient_credits", "daily_credit_limit_exceeded"}:
            raise CreditsRequired(encode({"dataset": inputs["dataset"], "input": inputs, "error": error,
                                          "request_id": receipt.get("request_id")}))
        return receipt["http"], evidence

def token():
    value = os.environ.get("ASKLEAR_API_KEY") or os.environ.get("KLEARDATA_CODEX_MCP_TOKEN")
    if not value:
        raise ValueError("请通过 ASKLEAR_API_KEY 或现有的 KLEARDATA_CODEX_MCP_TOKEN 提供 KlearData 凭据")
    return value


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


def collect(store, sources):
    store.state_dir.mkdir(parents=True, exist_ok=True)
    datasets = [dataset for dataset in PLATFORMS if f"kleardata_{dataset}" in sources]
    from scripts.economic_kleardata_panel import RUN, run_market_panel

    if store.kleardata_plan:
        with FileLock(store.state_dir / "kleardata.lock", timeout=0):
            collector = KlearCollector(store)
            collector.import_pending()
            run_market_panel(collector, datasets)
        return
    with FileLock(store.state_dir / "kleardata.lock", timeout=0), httpx.Client(
        base_url=API_ORIGIN, headers={"Authorization": "Bearer " + token(), "Accept-Language": "zh-CN"},
        timeout=60,
    ) as client:
        collector = KlearCollector(store, client)
        collector.get_balance()
        collector.import_pending(remote=True, run=RUN)
        for dataset in datasets:
            if dataset not in collector.contracts and collector.requests_left != 0:
                collector.describe(dataset)
        active = tuple(dataset for dataset in datasets if dataset in collector.contracts
                       and not collector.contracts[dataset].get("catalog_only"))
        deferred = []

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
            try:
                run_market_panel(collector, tuple(dataset for dataset in active if dataset != "pdd"))
            except CreditsRequired as exc:
                print(f"CREDITS_REQUIRED {exc}", flush=True)
                raise SystemExit(12) from exc
        if deferred:
            print(encode({"deferred_credit_scopes": deferred}), flush=True)
            raise SystemExit(12)
