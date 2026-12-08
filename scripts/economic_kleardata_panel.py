"""Cost-capped sampling of historical KlearData product panels."""

import math
import json
import random
from collections import Counter, defaultdict
from itertools import islice

from scripts.economic_kleardata import (
    CATEGORY, FREQUENCY, LEVELS, CreditsRequired, RequestsReserved, encode, eq_filter, metadata_rows,
    month_span, rows_for_store, windows, write_metadata,
)

RUN = "2026-12-08-panel"
FLAGS = ("is_live", "has_bybt", "bc_type")
BASE_DIMS = ["month", "product_id", "product_url", "shop_id"]
THEMES = (
    ("动漫游戏及IP周边", "动漫|卡通|游戏|徽章|立牌|卡牌|二次元|手办|谷子"),
    ("潮玩文创", "玩具|潮玩|模玩|积木|毛绒|公仔|文创|民俗|工艺|模型"),
    ("食品饮料", "食品|零食|饮料|水饮|咖啡|茶饮|粮油|方便速食"),
    ("服装鞋包", "服饰|服装|女装|男装|箱包|鞋|内衣"),
    ("数码电子", "数码|键盘|耳机|电脑|办公耗材|手机|平板"),
    ("图书文娱", "书籍|图书|漫画|文娱|音乐|文具|文教|文化用品|乐器"),
    ("美妆个护", "美妆|个护|护肤|香水|护理|彩妆"),
    ("珠宝饰品", "珠宝|时尚饰品|黄金|饰品"),
    ("体育户外", "运动|体育|户外"),
    ("家居日用", "家居|居家|生活日用|厨房|餐饮厨具|杯具"),
    ("宠物用品", "宠物"),
    ("其他对照品类", "清洁|收纳|纸品|家庭|家用耗材"),
)
ANCHORS = {
    "jd": (("电脑、办公", "办公耗材", "硒鼓"), ("玩具乐器", "潮玩/动漫/IP周边", "手办/人偶"),
           ("玩具乐器", "潮玩/动漫/IP周边", "卡通/动漫周边"), ("食品饮料", "休闲食品", "熟食腊味")),
    "tmall": (("书籍/杂志/报纸", "考试/教材/教辅/论文", "小学教辅"),
              ("书籍/杂志/报纸", "儿童读物/童书", "儿童文学"),
              ("潮玩模玩/动漫娱乐周边/三坑娃圈", "卡通/动漫周边", "动漫徽章/立牌")),
    "douyin": (("休闲食品", "糕点/点心", "其他糕点/点心"), ("休闲食品", "其他零食", "其他零食"),
               ("休闲食品", "坚果炒货", "即食板栗")),
}


def domain(path):
    if path and "宠物" in path[0]:
        return "宠物用品"
    for value in reversed(path):
        for name, words in THEMES:
            if any(word in value for word in words.split("|")):
                return name
    return "其他对照品类"


def chunks(items, size):
    it = iter(items)
    while part := list(islice(it, size)):
        yield part


def unique_amount(units, asp):
    """Invert the provider's Float64 GMV/units only when the amount is unique."""
    if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in (units, asp)):
        return None
    middle = float(units) * float(asp)
    if not math.isfinite(middle) or middle < 2.2250738585072014e-308:
        return None
    lower = upper = middle
    candidates = {middle}
    for _ in range(3):
        lower = math.nextafter(lower, -math.inf)
        upper = math.nextafter(upper, math.inf)
        candidates.update((lower, upper))
    matches = [value for value in candidates if value > 0 and value / units == asp]
    return matches[0] if len(matches) == 1 else None


def month_of(row):
    return str(row.get("month", ""))[:7]


def identity(row):
    return str(row.get("product_id", "")), month_of(row)


def category_scope(path):
    return [eq_filter(field, value) for field, value in zip(LEVELS, path)]


def spec(dataset, first, last, inputs):
    return {"dataset": dataset, "time": {"start": first, "end": last}, **inputs}


def id_filter(ids):
    return {"field": "product_id", "op": "in", "values": sorted(ids)}


def flag_values(flags):
    return {item: None for item in flags} if flags and isinstance(flags[0], str) else dict(flags)


def flag_filters(flags):
    return [eq_filter(field, value) if value is not None else {"field": field, "op": "is_unknown"}
            for field, value in flag_values(flags).items()]


class Panel:
    def __init__(self, collector, active):
        self.collector = collector
        self.store = collector.store
        self.known = defaultdict(set)
        self.attempts = defaultdict(set)
        self.paths = defaultdict(set)
        self.existing = defaultdict(lambda: defaultdict(set))
        self.anchors = Counter()
        self.new = Counter()
        self.layers = defaultdict(set)
        self.buffer = defaultdict(list)
        self.bundle_unavailable = set()
        self.missing_amounts = {}
        self.amounts = defaultdict(lambda: defaultdict(list))
        self.started = self.collector.get_balance()
        with self.store.connect() as connection:
            if not any(self.store.data_root.joinpath("products", "_metadata").glob("kleardata_*")):
                return
            for source, pid, month, layer, run, *path in connection.execute("""
              SELECT source, raw_product_id, strftime(date, '%Y-%m'), layer,
                     json_extract_string(attributes, '$.selection.run'), category_l1, category_l2, category_l3
              FROM products_kleardata_metadata
            """).fetchall():
                dataset = source.removeprefix("kleardata_")
                if dataset not in active:
                    continue
                exact = tuple(x for x in path if x)
                if exact and not any("测试" in x for x in exact):
                    self.paths[dataset].add(exact)
                if pid is not None:
                    self.known[dataset].add((pid, month))
                    self.new[dataset] += run == RUN
                    if exact:
                        self.existing[dataset][exact].add(pid)
                        self.anchors[dataset, exact, month] += 1
                else:
                    self.layers[dataset].add((layer, exact, month))

    def flush(self):
        for dataset, pairs in self.buffer.items():
            if not pairs:
                continue
            records, metadata = zip(*pairs)
            source = f"kleardata_{dataset}"
            self.store.write(CATEGORY, source, FREQUENCY, records)
            write_metadata(self.store, source, metadata)
            pairs.clear()

    def fetch(self, operation, inputs, stage, path=(), cap=20, **selection):
        selection = sample_selection(stage, path, **selection)
        if stage in {"facts", "amount", "roster", "facts_bundle"}:
            return self.collector.fetch(operation, inputs, selection, cap)
        return self.collector.fetch(operation, inputs, selection, cap, preview=True)

    def save(self, dataset, path, rows, part, month, role="D"):
        for row in rows:
            if identity(row) in self.known[dataset]:
                continue
            key = identity(row)
            if not row.get("title") or row.get("gmv") is None or row.get("units") is None:
                continue
            row = dict(row)
            row.update(zip(LEVELS, path))
            if (ip := cultural_ip(str(row["title"]))) is not None:
                row["ip_name"] = ip
            sample_role = "A_candidate" if ip and role == "D" else role
            normalized, _ = rows_for_store({
                "payload": {"operation": "query_metrics", "input": spec(dataset, month, month, {"group_by": BASE_DIMS})},
                "selection": {"role": sample_role, "run": RUN, "stage": "facts", "domain": domain(path), "categories": path,
                              "selection": "类目分层历史商品队列，按自然月补齐"},
                "request_id": part.get("request_id"), "response": {"data": [row], "meta": part.get("result_meta", {})},
            }, self.collector.contracts[dataset], self.store.study_start, self.store.study_end)
            if normalized:
                self.buffer[dataset].extend(normalized)
                self.known[dataset].add(key)
                self.new[dataset] += 1
                self.anchors[dataset, tuple(path), month] += 1
        if len(self.buffer[dataset]) >= 600:
            self.flush()

    def restore(self):
        for dataset, inputs_json, selection_json, evidence_json in self.collector.state.execute("""
            SELECT dataset, inputs, selection, evidence FROM kleardata_receipts
            WHERE http = 200 AND json_extract(selection, '$.run') = ?
              AND json_extract(selection, '$.stage') = 'amount'
        """, (RUN,)):
            inputs, selection, info = map(json.loads, (inputs_json, selection_json, evidence_json))
            flags = tuple((f["field"], f.get("value")) for f in inputs.get("filters", ()) if f["field"] in FLAGS)
            self.keep_amounts(dataset, tuple(selection["categories"]), flags, info)
        receipts = self.collector.state.execute("""
            SELECT dataset, inputs, selection, evidence FROM kleardata_receipts
            WHERE http = 200 AND json_extract(selection, '$.run') = ?
              AND json_extract(selection, '$.stage') IN ('facts', 'facts_bundle')
        """, (RUN,)).fetchall()
        for dataset, inputs_json, selection_json, evidence_json in receipts:
            if dataset not in self.collector.months:
                continue
            inputs, selection, info = map(json.loads, (inputs_json, selection_json, evidence_json))
            if selection["stage"] == "facts_bundle":
                queries = [inputs, *inputs["additional_queries"]]
                for query, choice, child in zip(queries, selection["children"], bundle_children(info, len(queries))):
                    self.apply_facts({**query, "dataset": dataset}, choice, child)
            else:
                self.apply_facts(inputs, selection, info)
        self.flush()

    def keep_amounts(self, dataset, path, flags, info):
        months = self.collector.months.get(dataset, ())
        for row in info.get("result_rows", ()):
            pid, month = identity(row)
            if pid and month in months and row.get("gmv") is not None:
                value = {**row, **flag_values(flags), "gmv_lookup_request_id": info.get("request_id")}
                alternatives = self.amounts[dataset, path, month][pid]
                if value not in alternatives:
                    alternatives.append(value)

    def recover_amounts(self):
        groups = defaultdict(dict)
        for (dataset, path, pid, month), (row, info, flags) in self.missing_amounts.items():
            if (pid, month) not in self.known[dataset]:
                groups[dataset, path, flags][pid, month] = row, info
        for (dataset, path, flags), records in groups.items():
            rows = [row for row, _ in records.values()]
            for row in lookup(self, dataset, path, rows, flags):
                pid, month = identity(row)
                self.save(dataset, path, [row], records[pid, month][1], month)
                if (pid, month) in self.known[dataset]:
                    self.missing_amounts.pop((dataset, path, pid, month), None)

    def apply_facts(self, inputs, selection, info):
        dataset, month = inputs["dataset"], inputs["time"]["start"]
        if not info.get("settled") or month not in self.collector.months[dataset]:
            return
        path = tuple(selection["categories"])
        ids = next((f["values"] for f in inputs.get("filters", ())
                    if f["field"] == "product_id" and f["op"] == "in"), ())
        rows = info["result_rows"]
        finish_facts(self, dataset, path, month, rows, info, selection.get("attrs", {}),
                     selection.get("fixed_flags", ()))
        if not info.get("truncated"):
            self.attempts[dataset].update((pid, month, path) for pid in ids)


def sample_selection(stage, path, **selection):
    return {"run": RUN, "stage": stage, "categories": path, "domain": domain(path), "defer": True, **selection}


def bundle_children(info, count):
    found = {}
    for result in info.get("subresults", []):
        if not isinstance(result, dict):
            continue
        name = result.get("name") or result.get("query_name")
        child = result.get("result") or result.get("response") or result
        rows = child.get("data") if isinstance(child, dict) else child
        if name and isinstance(rows, list):
            meta = child.get("meta", {}) if isinstance(child, dict) else {}
            found[name] = {"result_rows": rows, "result_meta": meta, "settled": True,
                           "truncated": meta.get("truncated"), "request_id": info.get("request_id")}
        elif name and result.get("error"):
            found[name] = {"error": result["error"]}
    return [found.get(f"q{index}", {}) for index in range(count)]


def cultural_ip(title):
    for token, name in (("哪吒之魔童闹海", "哪吒之魔童闹海"), ("哪吒2", "哪吒之魔童闹海"),
                        ("赛马娘", "赛马娘"), ("Uma Musume", "赛马娘"),
                        ("绝区零", "绝区零"), ("Zenless Zone Zero", "绝区零")):
        if token.casefold() in title.casefold():
            return name
    return None


def panel_settings(store, dataset):
    return store.tables[CATEGORY]["sources"][f"kleardata_{dataset}"]["panel"]


def ready_months(store, dataset):
    since = panel_settings(store, dataset)["start"]
    return [m for m in month_span(store.start, store.end) if m >= since
            and (not store.years or int(m[:4]) in store.years)]


def aggregate(panel, dataset, months, path, group, limit=160, **extra):
    inputs = spec(dataset, months[0], months[-1], {
        "group_by": list(group), "metrics": ["units", "gmv"],
        "filters": category_scope(path), "limit": limit, **extra,
    })
    return panel.fetch("query_metrics", inputs, "auxiliary", path, 285, defer=False)


def supplement(panel, dataset, months, scopes):
    coverage = panel.layers[dataset]
    for root in dict.fromkeys(path[:1] for path in scopes[:14]):
        missing = [m for m in months if ("category1", root, m) not in coverage]
        for block in windows(missing, 6):
            aggregate(panel, dataset, block, root, ("month", "category_l1"), len(block))
    for path in scopes[:2]:
        for depth in (2, 3):
            layer = f"category{depth}"
            target = path[:depth]
            missing = [m for m in months if (layer, target, m) not in coverage]
            for block in windows(missing, 6):
                aggregate(panel, dataset, block, target, ("month", *LEVELS[:depth]), len(block))
    for path in scopes[:3]:
        candidates = ("brand-category3", path)
        sample = [m for m in months if (*candidates, m) not in coverage]
        for month in dict.fromkeys(sample[:1] + sample[-2:]):
            aggregate(panel, dataset, [month], path, ("month", *LEVELS, "brand"), 45)


def lookup(panel, dataset, path, rows, fixed_flags):
    dynamic_flags = [f for f in FLAGS if f not in flag_values(fixed_flags)] if dataset == "tmall" else []
    dims = BASE_DIMS + dynamic_flags
    filters = category_scope(path)
    filters.extend(flag_filters(fixed_flags))
    flags = FLAGS if dataset == "tmall" else ()

    def amount(raw):
        pid, month = identity(raw)
        candidates = [value for value in panel.amounts[dataset, path, month].get(pid, ())
                      if value.get("shop_id") == raw.get("shop_id")
                      and all(flag in value and flag in raw and value[flag] == raw[flag] for flag in flags)]
        values = {v["gmv"]: v for v in candidates if v.get("product_url") == raw.get("product_url")}
        if len(values) == 1:
            return next(iter(values.values()))
        if not values and len(candidates) == 1 and raw.get("units"):
            value = candidates[0]
            if (value.get("product_url") is None or raw.get("product_url") is None) and value["gmv"] / raw["units"] == raw.get("asp"):
                return value
        return None

    limit = 25 if dynamic_flags else 40
    need = defaultdict(set)
    targets = {identity(row): row for row in rows if amount(row) is None}
    for pid, month in targets:
        need[pid].add(month)
    batches_by_months = defaultdict(list)
    for pid, months in sorted(need.items()):
        for block in windows(months, limit):
            batches_by_months[tuple(block)].append(pid)

    def fetch_amounts(ids, months):
        inputs = spec(dataset, months[0], months[-1], {
            "group_by": dims, "metrics": ["gmv"], "filters": filters + [id_filter(ids)],
            "limit": len(ids) * len(months),
        })
        result = panel.fetch("query_metrics", inputs, "amount", path, (11 if dataset == "jd" else 22) + 5)
        panel.keep_amounts(dataset, path, fixed_flags, result)
        return result

    for months, ids in sorted(batches_by_months.items()):
        for sub in chunks(ids, limit // len(months)):
            result = fetch_amounts(sub, months)
            error = (result.get("error") or {}).get("code")
            if len(months) > 1 and (result.get("truncated") or error in {
                "data_executor_unavailable", "data_executor_execution_failed", "data_executor_capacity_exceeded",
            }):
                for month in months:
                    missing = [pid for pid in sub if amount(targets[pid, month]) is None]
                    if missing:
                        fetch_amounts(missing, (month,))
    for raw in rows:
        if (value := amount(raw)) is not None:
            yield {**raw, "gmv": value["gmv"], "gmv_recovery": "direct_lookup",
                   "gmv_lookup_request_id": value["gmv_lookup_request_id"]}


def finish_facts(panel, dataset, path, month, rows, info, known_attributes, fixed_flags):
    prepared = []
    flags = tuple(sorted(flag_values(fixed_flags).items()))
    for row in rows:
        row = dict(row)
        pid, returned = identity(row)
        if not pid or returned != month or (pid, month) in panel.known[dataset]:
            continue
        attrs = known_attributes.get(pid)
        if attrs:
            for field, value in attrs.items():
                if field in ("title", "brand", "shop", "product_url", "shop_id", "seller_id", "is_first_seen"):
                    row.setdefault(field, value)
        row.update(flags)
        if dataset == "douyin":
            if row.get("volume") is not None and row.get("sales") is not None:
                row.update(units=row["volume"], gmv=row["sales"], gmv_recovery="raw")
        else:
            amount = unique_amount(row.get("units"), row.get("asp"))
            row.update(gmv=amount, gmv_recovery="float64_unique" if amount is not None else None)
        prepared.append(row)
    frequencies = Counter(identity(row) for row in prepared)
    ready = [row for row in prepared if frequencies[identity(row)] == 1]
    panel.save(dataset, path, (row for row in ready if row.get("gmv") is not None), info, month)
    if dataset != "douyin":
        for row in ready:
            if row.get("gmv") is None:
                pid, _ = identity(row)
                panel.missing_amounts[dataset, path, pid, month] = row, info, flags


def facts(panel, dataset, path, months, ids, attributes=None, roster=None, fixed_flags=()):
    attributes = attributes or {}
    scope = category_scope(path)
    # Use dated title/brand when the historical catalogue returns multiple variants.
    dynamic = not attributes
    scope.extend(flag_filters(fixed_flags))
    if dataset == "douyin":
        limit = 40
        fields = BASE_DIMS + ["volume", "sales", "seller_id", "category_l1_id", "category_l2_id", "category_l3_id"]
        if dynamic:
            fields += ["title", "brand", "shop"]
    else:
        if dataset == "tmall":
            limit = 13 if dynamic else 25 if fixed_flags else 18
        else:
            limit = 16 if dynamic else 25
        fields = BASE_DIMS + (["title", "brand", "shop"] if dynamic else [])
        if dataset == "tmall":
            fields += [flag for flag in FLAGS if flag not in flag_values(fixed_flags)]
    def requests():
        for month in sorted(months, key=lambda m: -panel.anchors[dataset, path, m]):
            selected = roster.get(month, ()) if roster is not None else ids
            missing = sorted(pid for pid in selected if (pid, month) not in panel.known[dataset]
                             and (pid, month, path) not in panel.attempts[dataset])
            for sub in chunks(missing, limit):
                common = {"limit": len(sub), "filters": scope + [id_filter(sub)]}
                if dataset == "douyin":
                    inputs = spec(dataset, month, month, {**common, "fields": fields})
                else:
                    inputs = spec(dataset, month, month, {**common, "group_by": fields, "metrics": ["units", "asp"]})
                attrs = {pid: attributes[pid] for pid in sub if pid in attributes}
                yield inputs, sample_selection("facts", path, attrs=attrs, fixed_flags=fixed_flags), cap

    operation = "query_details" if dataset == "douyin" else "query_metrics"
    cap = panel_settings(panel.store, dataset)["facts_max_credits"]
    failed = 0
    for jobs in chunks(requests(), 1 if dataset == "douyin" else 4):
        if failed >= 3:
            return
        if len(jobs) == 1 or dataset in panel.bundle_unavailable:
            for inputs, selection, ceiling in jobs:
                info = panel.collector.fetch(operation, inputs, selection, ceiling)
                panel.apply_facts(inputs, selection, info)
                failed = 0 if info.get("settled") else failed + 1
                if failed >= 3:
                    return
            continue
        outer = panel.collector.fetch_bundle(jobs)
        if outer.get("settled") or outer.get("subresults"):
            children = bundle_children(outer, len(jobs))
            for (inputs, selection, _), info in zip(jobs, children):
                panel.apply_facts(inputs, selection, info)
            if not all(child for child in children):
                panel.bundle_unavailable.add(dataset)
                print(encode({"stage": "facts_bundle", "response_fields": sorted(outer),
                              "result_fields": [sorted(x) for x in outer.get("subresults", []) if isinstance(x, dict)],
                              "request_id": outer.get("request_id")}), flush=True)
            failed = 0 if any(child.get("settled") for child in children) else failed + 1
        else:
            panel.bundle_unavailable.add(dataset)
            if (outer.get("error") or {}).get("code") in {"invalid_arguments", "cap_exceeded", "data_executor_unavailable",
                                                       "data_executor_execution_failed"} and not outer.get("task_ref"):
                for inputs, selection, ceiling in jobs:
                    info = panel.collector.fetch(operation, inputs, selection, ceiling)
                    panel.apply_facts(inputs, selection, info)
                    failed = 0 if info.get("settled") else failed + 1
                    if failed >= 3:
                        return


def recent_candidates(panel, dataset, path, month, direction):
    dims = BASE_DIMS + ["title", "brand", "shop"]
    if dataset == "tmall":
        dims += list(FLAGS)
    limit, cap = (25, 28) if dataset == "jd" else (18, 39)
    filters = category_scope(path)
    inputs = spec(dataset, month, month, {
        "group_by": dims, "metrics": ["units", "asp"], "limit": limit,
        "order_by": [{"field": "product_id", "dir": direction}], "filters": filters,
    })
    info = panel.fetch("query_metrics", inputs, "facts", path, cap)
    rows = info.get("result_rows", [])
    if rows:
        finish_facts(panel, dataset, path, month, rows, info, {}, ())
    return {identity(row)[0] for row in rows if identity(row)[0]}


def one_cohort(panel, dataset, path, months, limit, direction):
    ordering = [{"field": "product_id", "dir": direction}]
    dims = ["product_id", "title", "brand", "shop_id", "shop", "product_url"]
    if dataset == "tmall":
        dims += list(FLAGS)
    periods = (months, [months[-1]]) if len(months) > 1 else (months,)
    for period in periods:
        inputs = spec(dataset, period[0], period[-1], {
            "group_by": dims, "metrics": ["asp"], "limit": limit, "order_by": ordering, "filters": category_scope(path),
        })
        result = panel.collector.cached("query_metrics", inputs)
        if not result:
            if dataset == "tmall":
                inputs["limit"] = min(33, limit)
            result = panel.fetch("query_metrics", inputs, "catalogue", path, 140 if dataset == "tmall" else 190)
        rows = result.get("result_rows", [])
        if not rows:
            if len(period) == 1:
                break
            continue
        by_product = defaultdict(list)
        for row in rows:
            if row.get("product_id") and row.get("title"):
                by_product[str(row["product_id"])].append(row)
        if (len(rows) >= inputs["limit"] or result.get("truncated")) and rows[-1].get("product_id"):
            by_product.pop(str(rows[-1]["product_id"]), None)
        ids = sorted(by_product)
        # Keep low, middle and high price bands and reproducible samples from each.
        ids.sort(key=lambda pid: (by_product[pid][0].get("asp") or -1, pid))
        rng = random.Random(encode([dataset, path, period, direction]))
        sample = []
        for band in chunks(ids, max(1, math.ceil(len(ids) / 3))):
            rng.shuffle(band)
            sample.extend(band)
        single = {pid: by_product[pid][0] for pid in sample if len(by_product[pid]) == 1}
        if dataset == "tmall":
            stable = defaultdict(dict)
            for pid, row in single.items():
                if all(f in row for f in FLAGS):
                    stable[tuple((f, row[f]) for f in FLAGS)][pid] = row
            covered = set()
            for flags, records in stable.items():
                facts(panel, dataset, path, period, list(records), records, fixed_flags=flags)
                covered.update(records)
            single = {pid: raw for pid, raw in single.items() if pid not in covered}
        else:
            covered = set()
        facts(panel, dataset, path, period, list(single), single)
        facts(panel, dataset, path, period, [pid for pid in sample if pid not in single and pid not in covered])
        return
    candidates = set()
    for index in sorted({0, len(months) // 2, len(months) - 1}):
        candidates.update(recent_candidates(panel, dataset, path, months[index], direction))
    if candidates:
        facts(panel, dataset, path, months, sorted(candidates))


def roster_cohort(panel, path, months, direction, size):
    selected = defaultdict(set)
    fields = BASE_DIMS + ["category_l1_id", "category_l2_id", "category_l3_id"]
    unknown = {}
    known, attempted = panel.known["douyin"], panel.attempts["douyin"]

    def include(month, info):
        for row in info.get("result_rows", []):
            if row.get("product_id") and month_of(row) == month:
                selected[str(row["product_id"])].add(month)

    def missing_products():
        return sorted(pid for pid, observed in selected.items()
                      if any((pid, month) not in known and (pid, month, path) not in attempted for month in observed))

    for month in months:
        inputs = spec("douyin", month, month, {"fields": fields, "filters": category_scope(path), "limit": 1000})
        info = panel.collector.cached("query_details", inputs)
        if info is None:
            unknown[month] = inputs
        else:
            include(month, info)
    ids = missing_products()
    if not ids and direction == "asc":
        for month, inputs in unknown.items():
            include(month, panel.fetch("query_details", inputs, "roster", path, 2))
        ids = missing_products()
    if not ids:
        return
    random.Random(encode([path, months])).shuffle(ids)
    ids.sort(key=lambda pid: -len(selected[pid]))
    ids = ids[:size]
    monthly_roster = {m: [pid for pid in ids if m in selected[pid]] for m in months}
    facts(panel, "douyin", path, months, ids, roster=monthly_roster)


def expand_taxonomy(panel, dataset, months):
    counts = Counter(domain(p) for p in panel.paths[dataset] if len(p) == 3)
    parents = defaultdict(list)
    for p in sorted(panel.paths[dataset]):
        if len(p) == 1 and (theme := domain(p)) != "其他对照品类":
            parents[theme].append(p)
    for theme, pp in parents.items():
        if theme in ("动漫游戏及IP周边", "潮玩文创") or counts[theme] < 2:
            for parent in pp[:2]:
                result = aggregate(panel, dataset, months[-1:], parent, ("month", *LEVELS), limit=65,
                                   order_by=[{"field": "units", "dir": "desc"}])
                for row in result.get("result_rows", []):
                    path = tuple(row.get(key) for key in LEVELS if row.get(key))
                    if path:
                        panel.paths[dataset].add(path)


def supported_scopes(panel, dataset):
    tiers = defaultdict(list)
    for p in sorted(panel.paths[dataset]):
        if len(p) == 3:
            tiers[domain(p)].append(p)
    for k, paths in tiers.items():
        paths.sort(key=lambda p: (not any(k in p[-1] for k in ("周边","联名","手办","徽章","盲盒","卡牌")), p))
    scopes = [path for path in ANCHORS[dataset] if path in panel.paths[dataset]]
    for i in range(max(map(len, tiers.values()), default=0)):
        for theme, _ in THEMES:
            if i < len(tiers[theme]):
                path = tiers[theme][i]
                if path not in scopes:
                    scopes.append(path)
    return scopes


def collect_product_scopes(panel, active, scopes, weights):
    collector = panel.collector
    for direction in ("asc", "desc"):
        for i in range(max(map(len, scopes.values()), default=0)):
            for dataset in sorted(active, key=lambda d: (panel.new[d] / weights[d], d)):
                months = collector.months[dataset]
                if not months or i >= len(scopes[dataset]):
                    continue
                path = scopes[dataset][i]
                if dataset == "douyin":
                    roster_cohort(panel, path, months, direction, 200)
                else:
                    for period in (months[:10], months[10:]):
                        if period:
                            one_cohort(panel, dataset, path, period, 105, direction)
                panel.recover_amounts()
                panel.flush()
                print(encode({"progress": RUN, "new_product_months": dict(panel.new),
                              "remaining_credits": collector.balance}), flush=True)

def fill_priority_jd(panel, scopes):
    collector = panel.collector
    available = set(collector.months["jd"])
    benchmark = {
        "宠物生活": ("2025-10", "desc", 600),
        "食品饮料": ("2025-04", "asc", 480),
        "电脑、办公": ("2025-11", "asc", 600),
    }
    roots = [(name,) for name in benchmark if (name,) in panel.paths["jd"]
             or any(path[:1] == (name,) for path in panel.paths["jd"])]
    # Fine classes keep culture and comparison samples available when a parent is partly filled.
    paths = roots + scopes
    covered = {(path, month) for dataset, path, month in panel.anchors if dataset == "jd" and path}
    candidates = []
    for path in paths:
        occupied = {month for seen, month in covered if seen[:len(path)] == path}
        preferred, order, size = benchmark.get(path[0], ("", "asc", 240))
        if len(path) > 1:
            size = 240
        blocks = list(windows(available - occupied, 3))
        blocks.sort(key=lambda block: (preferred not in block, block[0]))
        candidates.append((path, order, size, blocks))

    for index in range(max((len(blocks) for _, _, _, blocks in candidates), default=0)):
        for path, order, size, blocks in candidates:
            if collector.requests_left is not None and collector.requests_left < 2:
                return
            if collector.balance is None or collector.balance < 325:
                return
            if index >= len(blocks):
                continue
            block = blocks[index]
            if any(month in block and (seen[:len(path)] == path or path[:len(seen)] == seen)
                   for seen, month in covered):
                continue
            limit = min(size, int(collector.balance / 3.25))
            inputs = spec("jd", block[0], block[-1], {
                "group_by": BASE_DIMS + ["title", "brand", "shop", *LEVELS], "metrics": ["gmv", "units"],
                "filters": category_scope(path), "limit": limit,
                "order_by": [{"field": "product_id", "dir": order}, {"field": "month", "dir": "asc"}],
            })
            info = panel.fetch("query_metrics", inputs, "facts_bulk", path, math.ceil(3.25 * limit),
                               role="D", defer=False)
            if info.get("settled") and info.get("returned"):
                covered.update((path, month) for month in block)
                for row in info["result_rows"]:
                    panel.known["jd"].add(identity(row))


def run_market_panel(collector, active):
    for dataset in active:
        collector.months[dataset] = ready_months(collector.store, dataset)
    panel = Panel(collector, active)
    weights = {dataset: panel_settings(panel.store, dataset)["weight"] for dataset in active}
    try:
        # Publish already-paid pending facts before making another request.
        panel.restore()
        panel.recover_amounts()
        if "douyin" in active:
            for (path,) in collector.state.execute("""
                SELECT DISTINCT json_extract(selection, '$.categories')
                FROM kleardata_receipts
                WHERE http = 200 AND dataset = 'douyin'
                  AND json_extract(selection, '$.run') = ?
                  AND json_extract(selection, '$.stage') = 'roster'
                  AND json_extract(evidence, '$.returned') > 0
            """, (RUN,)):
                panel.paths["douyin"].add(tuple(json.loads(path)))
        scopes = {d: supported_scopes(panel, d) for d in active}
        final_day = panel.store.kleardata_final_day and "jd" in active
        if final_day:
            collector.reserve_requests = 80
        try:
            collect_product_scopes(panel, active, scopes, weights)
        except RequestsReserved:
            collector.reserve_requests = 0
        finally:
            collector.reserve_requests = 0
        if final_day:
            panel.recover_amounts()
            panel.flush()
            fill_priority_jd(panel, scopes["jd"])
            if collector.requests_left and collector.balance:
                collect_product_scopes(panel, active, scopes, weights)
        for dataset in active:
            months = collector.months[dataset]
            if months:
                expand_taxonomy(panel, dataset, months)
                supplement(panel, dataset, months, supported_scopes(panel, dataset))
    finally:
        panel.flush()
