"""Resume and collect historical product panels around documented Bilibili events."""

import json
import math
from collections import Counter, defaultdict
from itertools import islice

import polars as pl

from analysis.economic_culture import ProductSimilarity, culture_targets, event_candidates, title_matches
from processing.culture_corpus import compact
from scripts.economic_kleardata import (
    CATEGORY, DETAILS, FREQUENCY, LEVELS, CreditsRequired, RequestsReserved,
    encode, eq_filter, month_span, part_key, rows_for_store, windows, write_metadata,
)

RUN = "culture-targeted"
BASE_DIMS = ["month", "product_id", "product_url", "shop_id"]
FLAGS = ("is_live", "has_bybt", "bc_type")
ATTRS = ("title", "brand", "shop", "product_url", "shop_id", *FLAGS)
DIRECT = {"direct", "derivative", "collaboration"}
PRIORITY = ("jd", "tmall", "douyin")
UNCLASSIFIED_BRANDS = {None, "", "其他", "其它", "无品牌", "其他/OTHER", "其他品牌", "未知"}


def unique_amount(units, asp):
    """Invert Float64 GMV/units only when the source amount is unique."""
    if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
               for value in (units, asp)):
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
    matching = [value for value in candidates if value > 0 and value / units == asp]
    return matching[0] if len(matching) == 1 else None


def chunks(items, size):
    iterator = iter(items)
    while part := list(islice(iterator, size)):
        yield part


def month_key(raw):
    return str(raw.get("product_id") or ""), str(raw.get("month") or "")[:7]


def category_path(raw):
    return tuple(str(raw.get(field) or "") for field in LEVELS)


def scope(path, flags=()):
    return ([eq_filter(field, value) for field, value in zip(LEVELS, path) if value]
            + [eq_filter(field, value) if value is not None else {"field": field, "op": "is_unknown"}
               for field, value in flags])


def args_for(dataset, months, **fields):
    return {"dataset": dataset, "time": {"start": months[0], "end": months[-1]}, **fields}


def write_json(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(encode(value), encoding="utf-8")
    staging.replace(path)


def window(month, calendar, available, launch=None):
    if launch:
        start = launch["date"][:7]
        if start not in available:
            return (), ""
        pivot = calendar.index(start)
        months = set(calendar[pivot:pivot + 7]) & available
        return next(windows(months, 7)), "上市后"
    try:
        pivot = calendar.index(month)
    except ValueError:
        return (), ""
    if month not in available:
        observed = [date for date in calendar[max(0, pivot - 3):pivot + 4] if date in available]
        if observed and observed[0] < month < observed[-1]:
            return observed, "非连续观测"
        return (), ""
    for radius in (6, 3):
        if pivot >= radius and pivot + radius < len(calendar):
            block = calendar[pivot - radius:pivot + radius + 1]
            if set(block) <= available:
                return block, f"±{radius}"
    observed = set(calendar[max(0, pivot - 6):pivot + 7]) & available
    blocks = list(windows(observed, 13))
    if len(blocks) == 1:
        return blocks[0], "可用区间"
    return sorted(observed), "非连续观测"


class Panel:
    def __init__(self, collector, active):
        self.collector = collector
        self.store = collector.store
        self.root = self.store.state_dir.parent.parent
        self.active = [dataset for dataset in PRIORITY if dataset in active]
        self.settings = {dataset: self.store.tables[CATEGORY]["sources"][f"kleardata_{dataset}"]["panel"]
                         for dataset in PRIORITY}
        self.calendar = list(month_span(self.store.study_start, self.store.study_end))
        self.catalogue = defaultdict(list)
        self.known = defaultdict(set)
        self.baseline = set()
        self.new = set()
        self.available = {}
        self.facts = defaultdict(list)
        self.amounts = defaultdict(list)
        self.searched = defaultdict(set)
        self.attempted = defaultdict(set)
        self.pending_amounts = {}
        self.buffer = defaultdict(list)
        self.load()

    def add_catalogue(self, dataset, row, source, request, published=False):
        pid, month = month_key(row)
        if pid and row.get("title"):
            self.catalogue[dataset, pid].append({
                **{field: row[field] for field in (*ATTRS, "ip_name", "is_first_seen") if field in row},
                "path": category_path(row), "source": source, "request_id": request,
                "month": month, "published": published,
                "available_months": row.get("available_months") or [],
                "attribute_span": row.get("attribute_span"),
            })

    def load(self):
        dates = defaultdict(set)
        if any((self.store.data_root / CATEGORY / "_metadata").glob("kleardata_*")):
            with self.store.connect() as connection:
                for source, pid, month, name, brand, ip, l1, l2, l3, request, attributes in connection.execute("""
                    SELECT p.source, m.raw_product_id, strftime(p.date, '%Y-%m'), p.name, p.brand, p.ip_name,
                           m.category_l1, m.category_l2, m.category_l3, m.request_id, m.attributes
                    FROM products p JOIN products_kleardata_metadata m USING (source,frequency,entity_id,date)
                    WHERE m.layer='product' AND p.name IS NOT NULL
                      AND p.sales_volume IS NOT NULL AND p.sales_amount IS NOT NULL
                """).fetchall():
                    dataset = source.removeprefix("kleardata_")
                    if dataset not in self.active or not pid:
                        continue
                    document = json.loads(attributes) if attributes else {}
                    target = self.new if document.get("selection", {}).get("run") == RUN else self.baseline
                    target.add((dataset, pid, month))
                    self.known[dataset, pid].add(month)
                    dates[dataset].add(month)
                    self.add_catalogue(dataset, {
                        **document.get("provider", {}), **dict(zip(LEVELS, (l1, l2, l3))),
                        "product_id": pid, "month": month, "title": name, "brand": brand, "ip_name": ip,
                    }, "数据库", request, True)
        for dataset in self.active:
            contract = self.collector.contracts.get(dataset, {})
            limits = contract.get("time_range") or {}
            period = contract.get("available_months") or dates[dataset] or self.calendar
            self.available[dataset] = {m for m in period if m in self.calendar
                                       and (not self.store.years or int(m[:4]) in self.store.years)
                                       and max(self.settings[dataset]["start"], limits.get("from") or "") <= m
                                       <= (limits.get("to") or "9999-99")}
        for dataset, operation, inputs, selection, request, evidence in self.collector.state.execute("""
            SELECT dataset,operation,inputs,selection,request_id,evidence FROM kleardata_receipts
            WHERE http=200 AND (operation='search_products' OR json_extract(selection,'$.stage') IN
              ('facts','catalogue','amount','facts_bundle','target_facts','target_amount'))
        """):
            if dataset not in self.active:
                continue
            args, chosen, info = map(json.loads, (inputs, selection, evidence))
            info.setdefault("request_id", request)
            if chosen.get("stage") != "facts_bundle":
                self.index_receipt(dataset, operation, args, chosen, info)
                continue
            queries = [args, *args["additional_queries"]]
            for result in info.get("subresults", []):
                name = result.get("name") or result.get("query_name") or ""
                child = result.get("result") or result.get("response") or result
                if name.startswith("q") and name[1:].isdigit() and isinstance(child.get("data"), list):
                    index = int(name[1:])
                    self.index_receipt(dataset, operation, queries[index], chosen["children"][index],
                                       {**info, "result_rows": child["data"], "result_meta": child.get("meta", {})})

    def index_receipt(self, dataset, operation, args, selection, info):
        start = args.get("time", {}).get("start")
        end = args.get("time", {}).get("end")
        request = info.get("request_id")
        if operation == "search_products":
            self.searched[dataset, args["query"]].add((start, end))
            for row in info.get("product_search", ()):
                self.add_catalogue(dataset, {**row, "month": start if start == end else None}, "已付商品检索", request)
            return
        path = tuple(selection.get("categories", ()))
        stage = selection.get("stage")
        filters = args.get("filters", ())
        flags = {field["field"]: field.get("value") for field in filters if field["field"] in FLAGS}
        if stage == "target_facts" and not info.get("truncated"):
            ids = next((f["values"] for f in filters if f["field"] == "product_id" and f["op"] == "in"), ())
            for pid in ids:
                self.attempted[dataset, pid, path].update(m for m in self.available[dataset] if start <= m <= end)
        rows = info.get("result_rows", ())
        cohort_size = Counter(month_key(row)[0] for row in rows) if stage == "catalogue" else {}
        cutoff = (month_key(rows[-1])[0] if rows and
                  (info.get("truncated") or len(rows) >= args.get("limit", math.inf)) else None)
        for raw in rows:
            row = {**dict(zip(LEVELS, path)), **raw, **flags}
            pid, month = month_key(row)
            attrs = selection.get("attrs", {}).get(pid, {})
            if stage == "target_facts":
                attrs = attrs.get(month, {})
            row = {**attrs, **{key: value for key, value in row.items() if value is not None or key in FLAGS}}
            if operation == "query_details":
                details = DETAILS[dataset]
                volume, amount = details["metrics"]
                row.update(units=raw.get(volume), gmv=raw.get(amount))
            if stage in {"facts", "catalogue", "target_facts"}:
                span = [start, end] if cohort_size.get(pid) == 1 and pid != cutoff and start != end else None
                self.add_catalogue(dataset, {**row, "month": month or (start if start == end else ""),
                                             "attribute_span": span}, "已付历史属性", request)
            if not pid or not month or month in self.known[dataset, pid]:
                continue
            key = dataset, pid, month
            if stage in {"amount", "target_amount"} and row.get("gmv") is not None:
                self.amounts[key].append((row, request))
            elif stage in {"facts", "target_facts"} and row.get("units") is not None:
                self.facts[key].append((row, info, stage == "target_facts"))

    def dated_attributes(self, key, path, month):
        versions = [r for r in self.catalogue[key] if r["path"] == path]
        historical = [r for r in versions if r["month"]]
        exact = [r for r in historical if r["month"] == month]
        spans = [r for r in versions if r["attribute_span"]
                 and r["attribute_span"][0] <= month <= r["attribute_span"][1]]
        if (not exact and not spans
                and (not historical or not min(r["month"] for r in historical) < month < max(r["month"] for r in historical))):
            return {}
        selection = exact or (historical + spans)
        fields = ATTRS if exact else tuple(f for f in ATTRS if f not in FLAGS)
        if len({tuple(r.get(f) for f in fields) for r in selection}) != 1:
            return {}
        return {**{f: selection[0][f] for f in fields if f in selection[0]},
                "attribute_months": sorted({r["month"] for r in selection if r["month"]}),
                "attribute_spans": sorted({tuple(r["attribute_span"]) for r in selection if r["attribute_span"]}),
                "attribute_requests": sorted({r["request_id"] for r in selection if r["request_id"]})}

    def recovered(self, key, row):
        candidates = [(other, ref) for other, ref in self.amounts[key]
                      if all(row.get(field) == other.get(field) for field in (*LEVELS, *FLAGS, "shop_id"))]
        values = {other["gmv"]: ref for other, ref in candidates if other.get("product_url") == row.get("product_url")}
        if len(values) == 1:
            return next(iter(values.items()))
        if not values and len(candidates) == 1 and row.get("units"):
            other, ref = candidates[0]
            if (None in (other.get("product_url"), row.get("product_url"))
                    and other["gmv"] / row["units"] == row.get("asp")):
                return other["gmv"], ref
        return None, None

    def restore(self, targets):
        for key, target in targets.items():
            dataset, pid, month = key
            if month in self.known[dataset, pid]:
                continue
            resolved, pending = {}, {}
            for raw, info, targeted in self.facts.get(key, ()):
                row = {**target["attrs"], **raw}
                if not row.get("title") or (not targeted and category_path(row) != target["path"]):
                    continue
                identity = tuple(row.get(f) for f in (*LEVELS, *ATTRS, "units"))
                gmv, ref, method = row.get("gmv"), None, "raw"
                if gmv is None:
                    gmv, method = unique_amount(row.get("units"), row.get("asp")), "float64_unique"
                if gmv is None:
                    (gmv, ref), method = self.recovered(key, row), "direct_lookup"
                if gmv is None:
                    pending[identity] = row
                else:
                    resolved[identity, gmv] = row, info, gmv, ref, method
            if len(resolved) == 1 and set(pending) <= {next(iter(resolved))[0]}:
                row, info, amount, ref, method = next(iter(resolved.values()))
                self.save(key, target, row, info, amount, ref, method)
            elif not resolved and len(pending) == 1:
                self.pending_amounts[key] = next(iter(pending.values()))

    def save(self, key, target, raw, info, amount, ref, method):
        dataset, pid, month = key
        links = sorted(target["links"], key=lambda pair: (pair[1] not in DIRECT, pair))
        row = {**raw, "gmv": amount, "gmv_recovery": method, "gmv_lookup_request_id": ref}
        name, role = links[0]
        if role in {"derivative", "collaboration"} and name in target["ips"] and (
            compact(target["ips"][name]) in compact(row["title"])
        ):
            row["ip_name"] = name
        evidence = {
            "payload": {"operation": "query_metrics", "input": args_for(dataset, (month,), group_by=BASE_DIMS)},
            "selection": {"run": RUN, "stage": "target_facts", "role": role,
                          "events": [{"name": n, "role": r} for n, r in links]},
            "request_id": info.get("request_id"),
            "response": {"data": [row], "meta": info.get("result_meta", {})},
        }
        pairs, _ = rows_for_store(evidence, self.collector.contracts.get(dataset, {}),
                                  self.store.study_start, self.store.study_end)
        if pairs:
            self.buffer[dataset].extend(pairs)
            self.known[dataset, pid].add(month)
            self.new.add(key)
            self.pending_amounts.pop(key, None)
        if len(self.buffer[dataset]) >= 400:
            self.flush()

    def flush(self):
        for dataset, pairs in self.buffer.items():
            if pairs:
                records, metadata = zip(*pairs)
                source = f"kleardata_{dataset}"
                self.store.write(CATEGORY, source, FREQUENCY, records)
                write_metadata(self.store, source, metadata)
                pairs.clear()

    def fees(self):
        return dict(self.collector.state.execute("""
            SELECT json_extract(selection,'$.stage'),sum(coalesce(credits,0)) FROM kleardata_receipts
            WHERE json_extract(selection,'$.run')=? GROUP BY 1
        """, (RUN,)))

    def fetch(self, operation, args, stage, cap, preview=False, **choice):
        cap = min(cap, self.store.kleardata_budget - sum(self.fees().values()))
        if cap <= 0:
            raise CreditsRequired("本轮采购额度已用完")
        selection = {"run": RUN, "stage": stage, "defer": True, **choice}
        info = self.collector.fetch(operation, args, selection, cap, preview=preview)
        if info.get("settled"):
            self.index_receipt(args["dataset"], operation, args, selection, info)
        return info

def get_events(panel):
    path = panel.store.state_dir / "kleardata_culture_candidates.json"
    if panel.store.kleardata_rebuild_candidates or not path.is_file():
        first = min(setting["start"] for setting in panel.settings.values())
        months = [month for month in panel.calendar if month >= first]
        write_json(path, event_candidates(panel.root, months))
    events = json.loads(path.read_text(encoding="utf-8"))["events"]
    launches = culture_targets(panel.root).get("launches", {})
    for event in events:
        if event["name"] in launches:
            event["launch"] = launches[event["name"]]
    return events


def search(panel, events, matches, budget, *, reserve_requests):
    """Use dated searches where the paid catalogue has thin event coverage."""
    starting_fees = panel.fees().get("target_search", 0)
    quoted = set()
    for dataset in ("tmall", "jd", "douyin"):
        if dataset not in panel.active:
            continue
        candidates = []
        for event in events:
            name, date = event["name"], event["event_month"]
            months, span = window(date, panel.calendar, panel.available[dataset], event.get("launch"))
            if not months or event["open_candidate"] or not event["evidence"]:
                continue
            related = [(key, match) for key, match in matches.get(name, {}).items()
                       if key[0] == dataset and match["role"] in DIRECT]
            observed = Counter(m for key, _ in related for m in panel.known[key].intersection(months))
            roots = Counter(item["item"]["path"][0] for _, item in related if item["item"]["path"][0])
            filters = [eq_filter("category_l1", roots.most_common(1)[0][0])] if dataset == "jd" and roots else []
            aliases = [alias for alias in event["aliases"] if len(alias) >= 2]
            if event["kind"] == "collaboration":
                queries = [f"{''.join(aliases)}联名"] if aliases else []
            elif event["kind"] == "ip" and aliases:
                queries = [f"{aliases[0]}{suffix}" for suffix in ("周边", "手办", "联名", "盲盒")]
            else:
                queries = aliases[:2]
            pivot = panel.calendar.index(date)
            for month in months:
                distance = abs(panel.calendar.index(month) - pivot)
                if observed[month] >= 18:
                    continue
                for rank, query in enumerate(queries):
                    if any(a and b and a <= month <= b for a, b in panel.searched[dataset, query]):
                        continue
                    # Cover adjacent months for a phenomenon before extending far from its evidence.
                    order = (rank, distance > 2, observed[month] >= 5, distance,
                             span not in {"±6", "±3"}, -event["event_titles"], month)
                    candidates.append((order, name, query, month, filters, tuple(months)))
        for _, name, query, month, filters, months in sorted(candidates):
            spend = panel.fees().get("target_search", 0) - starting_fees
            if spend >= budget - 3 or (panel.collector.requests_left is not None
                                      and panel.collector.requests_left <= reserve_requests):
                return
            if any(a and b and a <= month <= b for a, b in panel.searched[dataset, query]):
                continue
            # JD exposes dated appearances across multiple months. Tmall indexes one month.
            dates = (month,)
            if dataset == "jd" and filters:
                index = panel.calendar.index(month)
                adjacent = set(panel.calendar[max(0, index - 1):index + 2])
                dates = next(block for block in windows(set(months) & adjacent, 3) if month in block)
            unit = 1 if dataset == "jd" else 2
            size = min(36 if dataset == "jd" else 30, (budget - spend) // unit)
            args = args_for(dataset, dates, query=query, limit=size)
            if filters:
                args["filters"] = filters
            reply = panel.fetch("search_products", args, "target_search", size * unit,
                                preview=dataset not in quoted, event=name)
            quoted.add(dataset)
            if not reply.get("settled"):
                panel.searched[dataset, query].add((dates[0], dates[-1]))


def choose_cohorts(panel, events, matches):
    local = {key: latest for key, rows in panel.catalogue.items()
             if (latest := max((r for r in rows if r["published"]), key=lambda r: r["month"], default=None))}
    by_path = defaultdict(list)
    for key, row in local.items():
        if any(row["path"]):
            by_path[key[0], row["path"]].append(key)
    associated = {key for group in matches.values() for key in group}
    semantic = ProductSimilarity(panel.root, events, local)
    cohorts = []
    for event in events:
        name, month = event["name"], event["event_month"]
        for dataset in panel.active:
            months, span = window(month, panel.calendar, panel.available[dataset], event.get("launch"))
            if not months:
                continue
            linked = [(key, ref) for key, ref in matches.get(name, {}).items()
                      if key[0] == dataset and (ref["item"]["month"] in months or not ref["item"]["month"]
                                               or panel.known[key].intersection(months))]
            linked.sort(key=lambda item: (item[1]["role"] not in DIRECT,
                                          -len(panel.known[item[0]].intersection(months)),
                                          -item[1]["quality"][0], item[0]))
            reference_paths = defaultdict(list)
            limit = 20 if dataset == "jd" else 12
            for index, (key, match) in enumerate(linked):
                attr = match["item"]
                role = match["role"]
                if index < limit:
                    cohorts.append((event, key, role, attr, match["alias"], months, span))
                if any(attr["path"]) and (index < limit or role in DIRECT and panel.known[key].intersection(months)):
                    reference_paths[attr["path"]].append(attr)

            pivot = panel.calendar.index(month)
            centered = []
            if not event.get("launch"):
                for radius in (6, 3, 2, 1):
                    block = set(panel.calendar[max(0, pivot - radius):pivot + radius + 1])
                    if len(block) == 2 * radius + 1 and block.issubset(months):
                        centered.append(block)
            comparisons = defaultdict(list)
            for path, series in reference_paths.items():
                options = [key for key in by_path[dataset, path]
                           if key not in associated and panel.known[key].intersection(months)]
                scores = semantic.scores([row["title"] for row in series[:limit]], options)
                brands = {row.get("brand") for row in series} - UNCLASSIFIED_BRANDS
                for key in options:
                    item = local[key]
                    known = panel.known[key]
                    if item.get("brand") in brands:
                        role = "brand_spillover"
                    elif scores[key] >= 0.48:
                        role = "substitute"
                    elif any(m < month for m in known):
                        role = "control"
                    else:
                        continue
                    complete = next((rank for rank, block in enumerate(centered) if block <= known), len(centered))
                    comparisons[role].append((complete, -len(known.intersection(months)), -scores[key], key))
            for role, options in sorted(comparisons.items()):
                for _, _, _, key in sorted(options)[:6]:
                    item = local[key]
                    cohorts.append((event, key, role, item, item["path"][-1], months, span))
    return cohorts, getattr(semantic, "semantic_source", "")


def missing_targets(panel, events, cohorts, matches):
    result = {}

    def add(event, key, role, item, expression, months, span, dated):
        dataset, pid = key
        known = panel.known[key]
        covered = len(known.intersection(months))
        for month in months:
            if month in known or (dated and month not in dated):
                continue
            priority = (role not in DIRECT, not dated, span not in {"±6", "±3"},
                        -covered, -event["event_titles"], panel.active.index(dataset))
            identity = dataset, pid, month
            target = result.setdefault(identity, {"links": set(), "ips": {},
                                                  "priority": priority, "path": item["path"]})
            if priority < target["priority"]:
                target["priority"], target["path"] = priority, item["path"]
            target["links"].add((event["name"], role))
            if event["kind"] == "ip" and role in DIRECT:
                target["ips"][event["name"]] = expression

    for event, key, role, item, expression, months, span in cohorts:
        if role != "control":
            add(event, key, role, item, expression, months, span, set())
    for event in events:
        for key, match in matches.get(event["name"], {}).items():
            if match["role"] not in DIRECT:
                continue
            months, span = window(event["event_month"], panel.calendar, panel.available[key[0]], event.get("launch"))
            item = match["item"]
            appearances = {m for row in panel.catalogue[key] if row["path"] == item["path"]
                           for m in (*row["available_months"], row["month"]) if m in months}
            if appearances:
                add(event, key, match["role"], item, match["alias"], months, span, appearances)
    for (dataset, pid, month), target in result.items():
        target["attrs"] = panel.dated_attributes((dataset, pid), target["path"], month)
    return result


def batches(panel, targets, amount):
    by_month = defaultdict(set)
    for (dataset, pid, month), target in targets.items():
        if month in panel.known[dataset, pid]:
            continue
        raw = panel.pending_amounts.get((dataset, pid, month))
        if amount != (raw is not None):
            continue
        path = category_path(raw) if amount else target["path"]
        if not path[0] or (not amount and (
            month in panel.attempted[dataset, pid, path] or month in panel.attempted[dataset, pid, path[:1]]
        )):
            continue
        attrs = raw if amount else target["attrs"]
        flags = ()
        if dataset == "tmall" and all(field in attrs for field in FLAGS):
            # Amount recovery matches all flags to the existing volume row after delivery.
            flags = tuple((field, attrs[field]) for field in FLAGS if not amount or attrs[field] is not None)
        stable = bool(attrs) and dataset != "douyin" and not amount
        by_month[dataset, path, flags, stable, month].add(pid)

    if not amount:
        by_root = defaultdict(list)
        for (dataset, path, flags, stable, month), ids in by_month.items():
            if dataset == "jd" and path[-1]:
                confirmed = {pid for pid in ids if not targets[dataset, pid, month]["priority"][1]}
                if confirmed:
                    by_root[dataset, path[:1], flags, stable, month].append((path, confirmed))
        for root, members in by_root.items():
            if len(members) < 2 or sum(len(ids) for _, ids in members) < 20:
                continue
            dataset, _, flags, stable, month = root
            for path, ids in members:
                by_month[dataset, path, flags, stable, month].difference_update(ids)
                by_month[root].update(ids)

    by_product_set = defaultdict(set)
    for (dataset, path, flags, stable, month), ids in by_month.items():
        if not ids:
            continue
        by_product_set[dataset, path, flags, stable, tuple(sorted(ids))].add(month)
    grouped = [
        ((dataset, path, flags, stable, tuple(block)), ids)
        for (dataset, path, flags, stable, ids), months in by_product_set.items()
        for block in windows(months, 1 if dataset == "douyin" or len(path) == 1 else 6)
    ]
    def batch_priority(group):
        (dataset, _, _, _, dates), ids = group
        relation, unconfirmed, window_rank, coverage, evidence, platform = min(
            targets[dataset, pid, month]["priority"] for pid in ids for month in dates
        )
        size = len(ids) * len(dates)
        return relation, size < 6, unconfirmed, -size, window_rank, dataset != "tmall", coverage, evidence, platform, dates

    return sorted(grouped, key=batch_priority)


def buy(panel, targets, amount=False, *, reserve_requests=0):
    quoted = set()
    unavailable = Counter()
    for (dataset, path, flags, stable, block), ids in batches(panel, targets, amount):
        if reserve_requests and panel.collector.requests_left is not None and (
            panel.collector.requests_left <= reserve_requests
        ):
            break
        if unavailable[dataset] >= 3:
            continue
        dims = BASE_DIMS + ([f for f in FLAGS if f not in dict(flags)] if dataset == "tmall" else [])
        cap = panel.settings[dataset]["facts_max_credits"]
        rows_per_target = 1
        if amount:
            grouped_flags = dataset == "tmall" and len(dims) > len(BASE_DIMS)
            limit, cap = (12 if grouped_flags else 40), 27 if dataset == "tmall" else 16
            rows_per_target = 3 if grouped_flags else 1
            stage, operation = "target_amount", "query_metrics"
        elif dataset == "douyin":
            limit = 40
            stage, operation = "target_facts", "query_details"
        else:
            limit = (54 if len(path) == 1 else 42) if dataset == "jd" else 30
            if dataset == "jd" and len(block) > 1:
                # Quoted, fully classified month-by-product panels avoid serial month fallbacks.
                cap = max(cap, 70)
            stage, operation = "target_facts", "query_metrics"

        def purchase(selected, months, categories=path):
            if unavailable[dataset] >= 3:
                return
            pooled = len(categories) == 1
            if operation == "query_details":
                columns = {"fields": BASE_DIMS + ["volume", "sales", "seller_id", "category_l1_id",
                                                  "category_l2_id", "category_l3_id", "title", "brand", "shop"]}
            else:
                columns = {"group_by": dims + (list(LEVELS[1:]) if pooled else [])
                           + ([] if stable or amount else ["title", "brand", "shop"]),
                           "metrics": ["gmv"] if amount else ["units", "asp"]}
            choices = {(dataset, pid, m): targets[dataset, pid, m] for pid in selected for m in months
                       if m not in panel.known[dataset, pid]}
            if not choices:
                return
            filters = scope(categories, flags) + [{"field": "product_id", "op": "in", "values": sorted(selected)}]
            args = args_for(dataset, months, **columns, filters=filters,
                            limit=min(limit, len(selected) * len(months) * rows_per_target))
            attrs = {pid: {m: choices[dataset, pid, m]["attrs"] for m in months} for pid in selected} if stable else {}
            preview = pooled or len(months) > 1 or len(selected) >= 25 or dataset not in quoted
            if reserve_requests and panel.collector.requests_left is not None and (
                panel.collector.requests_left <= reserve_requests + int(preview)
            ):
                return
            ceiling = cap
            if pooled:
                ceiling = min(110, max(cap, 2 * len(selected)))
            elif dataset == "jd" and not amount and len(selected) >= 25:
                ceiling = max(cap, 70)
            info = panel.fetch(operation, args, stage, ceiling, preview=preview,
                               categories=categories, attrs=attrs, fixed_flags=flags)
            quoted.add(dataset)
            panel.restore(choices)
            if not amount and len(panel.pending_amounts) >= 35:
                buy(panel, targets, amount=True)
            error = info.get("error") or {}
            reason = error.get("code")
            if pooled and (reason or info.get("truncated")):
                month, = months
                by_category = defaultdict(list)
                for pid in selected:
                    if (month not in panel.known[dataset, pid]
                            and (dataset, pid, month) not in panel.pending_amounts):
                        by_category[targets[dataset, pid, month]["path"]].append(pid)
                for category, batch in by_category.items():
                    purchase(batch, months, category)
                return
            if len(months) == 1 and reason in {"cap_exceeded", "quote_above_cap"}:
                upper_bound = error.get("upper_bound_credits")
                remaining_credits = panel.store.kleardata_budget - sum(panel.fees().values())
                if len(selected) == 1 and isinstance(upper_bound, (int, float)) and remaining_credits < min(cap, upper_bound):
                    raise CreditsRequired(f"本段剩余 {remaining_credits} Credits，已报价批次需要 {upper_bound}")
            if info.get("settled"):
                unavailable[dataset] = 0
            elif len(months) == 1 and reason in {"cap_exceeded", "quote_above_cap",
                                                "data_executor_capacity_exceeded"} and len(selected) > 1:
                middle = len(selected) // 2
                purchase(selected[:middle], months, categories)
                purchase(selected[middle:], months, categories)
            elif len(months) == 1 and reason == "data_executor_unavailable":
                unavailable[dataset] += 1
                if unavailable[dataset] == 3:
                    print(encode({"dataset": dataset, "stage": stage, "status": "单月执行器连续三批不可用"}), flush=True)
            if len(months) > 1 and (reason in {"cap_exceeded", "quote_above_cap", "approval_stale",
                                               "data_executor_unavailable", "data_executor_execution_failed",
                                               "data_executor_capacity_exceeded"} or info.get("truncated")):
                for month in months:
                    pending = [pid for pid in selected if month not in panel.known[dataset, pid]
                               and ((dataset, pid, month) in panel.pending_amounts) == amount]
                    if pending:
                        purchase(pending, (month,), categories)

        for group in chunks(sorted(ids), max(1, limit // (len(block) * rows_per_target))):
            purchase(group, block)


def publish_cohorts(panel, events, cohorts, semantic, targets):
    cohorts = list(cohorts)
    included = {(event['name'], key) for event, key, *_ in cohorts}
    # Keep every purchased direct observation available to researchers.
    # Follow-up purchase priorities come from the selected portfolio.
    matches = title_matches(events, panel.catalogue)
    for event in events:
        for key, match in matches.get(event['name'], {}).items():
            item, role = match['item'], match['role']
            if role not in DIRECT or (event['name'], key) in included:
                continue
            months, span = window(event['event_month'], panel.calendar, panel.available[key[0]],
                                  event.get('launch'))
            if any((*key, month) in panel.new for month in months):
                cohorts.append((event, key, role, item, match['alias'], months, span))

    records, groups, role_products = [], defaultdict(list), defaultdict(set)
    unique_months, direct, potential, covered = set(), set(), set(), set()
    for event, key, role, item, reason, months, span in cohorts:
        dataset, pid = key
        seen = sorted(panel.known[key].intersection(months))
        observed = {(dataset, pid, m) for m in seen}
        unique_months.update(observed)
        if seen:
            role_products[role].add(key)
            if role in DIRECT:
                direct.add(key)
                covered.add(event["name"])
            elif role != "control":
                potential.add(key)
        record = {
            "event": event["name"], "event_month": event["event_month"], "kind": event["kind"], "dataset": dataset,
            "product_id": pid, "entity_id": f"products:kleardata-{dataset}-product-{part_key(pid)}",
            "role": role, "name": item["title"], "brand": item.get("brand"),
            "launch_date": (event.get("launch") or {}).get("date"),
            "launch_source": (event.get("launch") or {}).get("source"),
            "category": list(item["path"]), "expression": reason, "title_source": item["source"],
            "title_month": item["month"], "attribute_request_id": item["request_id"],
            "window": span, "target_months": months, "observed_months": seen,
            "reused_months": [m for m in seen if (dataset, pid, m) in panel.baseline],
            "months_before": sum(m < event["event_month"] for m in seen),
            "months_after": sum(m > event["event_month"] for m in seen),
            "longest_streak": max(map(len, windows(seen, 13)), default=0),
            "first_observed_month": min(panel.known[key], default=None),
            "reported_first_seen": item.get("is_first_seen") is True,
            "complete": len(seen) == len(months),
        }
        groups[event["name"], dataset].append(record)
        records.append(record)
    if records:
        path = panel.store.state_dir / "kleardata_culture_cohorts.parquet"
        scratch = path.with_suffix(".tmp")
        pl.from_dicts(records, infer_schema_length=None).write_parquet(scratch, compression="zstd")
        scratch.replace(path)
    complete, bounded, balanced_windows = [], [], []
    for key, rows in groups.items():
        pivot = panel.calendar.index(rows[0]["event_month"])
        for radius in (6, 3):
            if pivot < radius or pivot + radius >= len(panel.calendar):
                continue
            period = panel.calendar[pivot - radius:pivot + radius + 1]
            expected = set(period)
            balanced = [r for r in rows if expected.issubset(r["observed_months"])]
            treated = sum(r["role"] in DIRECT for r in balanced)
            comparisons = len(balanced) - treated
            if treated >= 5 and comparisons >= 5:
                complete.append(key)
                balanced_windows.append({
                    "event": key[0], "dataset": key[1], "radius": radius, "start": period[0], "end": period[-1],
                    "direct": treated, "comparisons": comparisons,
                })
                break
        available = [r for r in rows if r["complete"] and r["window"] == "可用区间"
                     and r["months_before"] and r["months_after"]]
        treated = sum(r["role"] in DIRECT for r in available)
        if treated >= 5 and len(available) - treated >= 5:
            bounded.append(key)
    new_keys = {k[:2] for k in panel.new} - {k[:2] for k in panel.baseline}
    direct_months = {(r["dataset"], r["product_id"], m) for r in records if r["role"] in DIRECT
                     for m in r["observed_months"]}
    fees = panel.fees()
    exposure = [r for r in records if r["role"] in DIRECT and r["observed_months"]]
    missing = sum(month not in panel.known[dataset, pid] for dataset, pid, month in targets)
    stats = {
        "candidates": len(events), "cohort_portfolios": len(groups), "events_with_data": sorted(covered),
        "complete_panels": sorted(complete), "bounded_panels": sorted(bounded),
        "complete_panel_windows": sorted(balanced_windows, key=lambda row: (row["event"], row["dataset"])),
        "direct_products": len(direct),
        "potential_products": len(potential - direct), "products_by_role": {r: len(p) for r, p in role_products.items()},
        "observed_ip_events": sorted({r["event"] for r in exposure if r["kind"] == "ip"}),
        "observed_brands": sorted({r["brand"] for r in exposure} - UNCLASSIFIED_BRANDS),
        "observed_root_categories": sorted({r["category"][0] for r in exposure if r["category"][0]}),
        "linked_product_months": len(unique_months), "reused_product_months": len(unique_months & panel.baseline),
        "new_product_months": len(panel.new), "new_products": len(new_keys),
        "new_direct_products": len(new_keys & direct), "new_potential_products": len(new_keys & (potential - direct)),
        "filled_direct_products": len({k[:2] for k in panel.new & direct_months}),
        "new_direct_product_months": len(panel.new & direct_months),
        "new_linked_product_months": len(unique_months & panel.new), "unobserved_priority_product_months": missing,
        "unresolved_amount_product_months": len(panel.pending_amounts),
        "fees_by_stage": fees, "spent_credits": sum(fees.values()),
        "semantic_source": semantic, "available_months": {k: sorted(v) for k, v in panel.available.items()},
        "quota_reset": panel.collector.reset_at, "requests_remaining": panel.collector.requests_left,
    }
    write_json(panel.store.state_dir / "kleardata_culture_summary.json", stats)
    print(encode(stats), flush=True)


def run_market_panel(collector, active):
    if not active:
        return
    panel = Panel(collector, active)
    events = get_events(panel)
    matches = title_matches(events, panel.catalogue)
    cohorts, semantic = choose_cohorts(panel, events, matches)
    targets = missing_targets(panel, events, cohorts, matches)
    starting_budget = panel.store.kleardata_budget - sum(panel.fees().values())
    try:
        panel.restore(targets)
        if not panel.store.kleardata_plan and collector.requests_left != 0 and not panel.store.kleardata_reuse_catalogue:
            dated = {key: item for key, item in targets.items() if not item["priority"][1]}
            reserve = round(0.80 * (collector.requests_limit or collector.requests_left or 0))
            buy(panel, dated, amount=True)
            buy(panel, dated, reserve_requests=reserve)
            buy(panel, dated, amount=True)
            headroom = panel.store.kleardata_budget - sum(panel.fees().values())
            search(panel, events, matches, min(round(starting_budget * 0.38), headroom // 2),
                   reserve_requests=min(150, (collector.requests_left or 0) // 2))
            matches = title_matches(events, panel.catalogue)
            cohorts, semantic = choose_cohorts(panel, events, matches)
            targets = missing_targets(panel, events, cohorts, matches)
            panel.restore(targets)
        if not panel.store.kleardata_plan and collector.requests_left != 0:
            buy(panel, targets, amount=True)
            buy(panel, targets, reserve_requests=min(15, (collector.requests_left or 0) // 10))
            buy(panel, targets, amount=True)
            buy(panel, targets)
            buy(panel, targets, amount=True)
    except (CreditsRequired, RequestsReserved) as exc:
        print(str(exc), flush=True)
    finally:
        panel.flush()
        publish_cohorts(panel, events, cohorts, semantic, targets)
