"""Audit observed KlearData partitions and their durable collection receipts."""

import json
from collections import Counter, defaultdict

from scripts.economic_audit import records


def run_kleardata_audit(store, *, include_requests=True):
    start = store.study_start
    end = store.study_end
    study_months = (end.year - start.year) * 12 + end.month - start.month + 1

    with store.connect() as db:
        tables = {name for (name,) in db.execute("SHOW TABLES").fetchall()}
        data = {}
        if "products_kleardata_metadata" in tables:
            db.execute("""
                CREATE TEMP VIEW market_observations AS
                SELECT p.*, m.layer, m.raw_product_id, m.category_l1, m.category_l2, m.category_l3,
                       m.brand_id, m.shop_id, m.certified, m.release_ref, m.sample_role, m.request_id,
                       json_extract_string(m.attributes, '$.selection.run') AS collection_run,
                       json_extract_string(m.attributes, '$.selection.domain') AS domain,
                       json_extract_string(m.attributes, '$.provider.gmv_recovery') AS amount_method,
                       json_extract_string(m.attributes, '$.provider.product_url') AS product_url,
                       coalesce(
                           isfinite(p.sales_volume) AND p.sales_volume >= 0
                           AND isfinite(p.sales_amount) AND p.sales_amount >= 0
                           AND (p.sales_volume > 0 OR p.sales_amount = 0)
                           AND (m.layer <> 'product' OR m.raw_product_id IS NOT NULL),
                           false
                       ) AS valid_demand
                FROM products p
                JOIN products_kleardata_metadata m USING (source, frequency, entity_id, date)
            """)
            populated = ", ".join(f'count("{field}") AS "{field}"' for field in store.tables["products"]["fields"])
            data["sources"] = records(db, f"""
                SELECT source, layer, min(date) AS first_month, max(date) AS last_month,
                       count(DISTINCT date) AS months, count(DISTINCT date) / {study_months} AS study_month_coverage,
                       count(DISTINCT entity_id) AS objects, count(*) AS observations,
                       count(*) FILTER (WHERE sales_volume IS NOT NULL OR sales_amount IS NOT NULL) AS demand_rows,
                       count(*) FILTER (WHERE valid_demand) AS valid_rows,
                       count(DISTINCT entity_id) FILTER (WHERE valid_demand) AS valid_objects,
                       list(DISTINCT strftime(date, '%Y-%m') ORDER BY strftime(date, '%Y-%m')) AS observed_months,
                       count(DISTINCT brand) AS brands,
                       count(DISTINCT (category_l1, category_l2, category_l3))
                           FILTER (WHERE category_l1 IS NOT NULL) AS category_paths,
                       count(raw_product_id) AS raw_product_ids, count(brand_id) AS brand_ids,
                       count(shop_id) AS shop_ids, count(product_url) AS product_urls,
                       {populated}
                FROM market_observations GROUP BY ALL ORDER BY source, layer
            """)
            data["months"] = records(db, """
                SELECT source, layer, date, count(*) AS observations, count(DISTINCT category_l1) AS categories_l1,
                       count(DISTINCT (category_l1, category_l2, category_l3))
                           FILTER (WHERE category_l1 IS NOT NULL) AS category_paths
                FROM market_observations GROUP BY ALL ORDER BY source, layer, date
            """)
            data["categories"] = records(db, """
                SELECT source, layer, category_l1, category_l2, category_l3, min(date) AS first_month,
                       max(date) AS last_month, count(DISTINCT date) AS months,
                       count(*) AS observations, count(DISTINCT entity_id) AS objects
                FROM market_observations
                WHERE category_l1 IS NOT NULL GROUP BY ALL
                ORDER BY source, layer, category_l1, category_l2, category_l3
            """)
            data["continuity"] = records(db, """
                WITH observed AS (
                    SELECT source, entity_id, date,
                           date_diff('month', DATE '2000-01-01', date)
                               - row_number() OVER (PARTITION BY source, entity_id ORDER BY date) AS run
                    FROM market_observations WHERE layer = 'product' AND valid_demand
                ), runs AS (
                    SELECT source, entity_id, count(*) AS length FROM observed GROUP BY source, entity_id, run
                ), objects AS (
                    SELECT source, entity_id, sum(length)::INTEGER AS months, max(length) AS longest
                    FROM runs GROUP BY source, entity_id
                )
                SELECT source, count(*) AS products, count(*) FILTER (WHERE months = 1) AS single_month,
                       min(months) AS minimum_months, median(months) AS median_months, max(months) AS maximum_months,
                       count(*) FILTER (WHERE longest >= 6) AS consecutive_6,
                       count(*) FILTER (WHERE longest >= 12) AS consecutive_12,
                       count(*) FILTER (WHERE longest >= 18) AS consecutive_18,
                       count(*) FILTER (WHERE longest >= 20) AS consecutive_20,
                       count(*) FILTER (WHERE longest >= 24) AS consecutive_24,
                       count(*) FILTER (WHERE longest >= 36) AS consecutive_36,
                       max(longest) AS longest
                FROM objects GROUP BY source ORDER BY source
            """)
            data["series_distribution"] = records(db, """
                WITH periods AS (
                    SELECT source, entity_id, count(DISTINCT date) AS months, year(min(date)) AS cohort_year
                    FROM market_observations WHERE layer = 'product' AND valid_demand GROUP BY source, entity_id
                )
                SELECT source, cohort_year, months, count(*) AS products
                FROM periods GROUP BY ALL ORDER BY source, cohort_year, months
            """)
            data["strata"] = records(db, """
                WITH products_with_brand AS (
                    SELECT *, count(*) OVER (PARTITION BY source, date, brand) AS brand_sample_size
                    FROM market_observations WHERE layer = 'product'
                ), classified AS (
                    SELECT source, year(date) AS year,
                        CASE WHEN price IS NULL THEN 'missing' WHEN price < 30 THEN '0–29.99'
                             WHEN price < 100 THEN '30–99.99' WHEN price < 300 THEN '100–299.99'
                             WHEN price < 1000 THEN '300–999.99' ELSE '1000+' END AS price_band,
                        CASE WHEN sales_volume IS NULL THEN 'missing' WHEN sales_volume = 0 THEN '0'
                             WHEN sales_volume < 10 THEN '<10' WHEN sales_volume < 100 THEN '10–99'
                             WHEN sales_volume < 1000 THEN '100–999' ELSE '1000+' END AS volume_band,
                        CASE WHEN brand IS NULL THEN 'missing' WHEN brand_sample_size < 3 THEN '1–2'
                             WHEN brand_sample_size < 20 THEN '3–19' ELSE '20+' END AS observed_brand_size
                    FROM products_with_brand
                )
                SELECT source, year, price_band, volume_band, observed_brand_size, count(*) AS observations
                FROM classified GROUP BY ALL ORDER BY source, year, price_band, volume_band, observed_brand_size
            """)
            data["sample_roles"] = records(db, """
                SELECT source, coalesce(sample_role, '未标注') AS role, count(*) AS observations,
                       count(DISTINCT entity_id) AS objects
                FROM market_observations WHERE layer = 'product' GROUP BY ALL ORDER BY source, role
            """)
            data["domains"] = records(db, """
                SELECT source, coalesce(domain, '未标注') AS domain, count(*) AS observations,
                       count(DISTINCT entity_id) AS products,
                       count(DISTINCT (category_l1, category_l2, category_l3))
                           FILTER (WHERE category_l1 IS NOT NULL) AS category_paths,
                       count(DISTINCT brand) AS brands
                FROM market_observations
                WHERE layer = 'product' AND valid_demand GROUP BY ALL ORDER BY source, domain
            """)
            data["brands"] = records(db, """
                SELECT source, brand, count(*) AS observations, count(DISTINCT entity_id) AS products,
                       count(DISTINCT date) AS months
                FROM market_observations
                WHERE layer = 'product' AND valid_demand AND brand IS NOT NULL
                GROUP BY ALL ORDER BY source, observations DESC, brand
            """)
            data["amount_recovery"] = records(db, """
                SELECT source, collection_run, coalesce(amount_method, 'historical') AS method,
                       count(*) AS observations, count(*) FILTER (WHERE valid_demand) AS valid_rows
                FROM market_observations WHERE layer = 'product'
                GROUP BY ALL ORDER BY source, collection_run, method
            """)
            data["quality"] = records(db, f"""
                SELECT source, count(*) - count(DISTINCT (entity_id, date)) AS duplicate_keys,
                       count(*) FILTER (WHERE date < DATE '{start}' OR date > DATE '{end}' OR day(date) <> 1) AS invalid_date,
                       count(*) FILTER (WHERE sales_volume < 0 OR sales_amount < 0 OR price < 0
                                              OR NOT isfinite(sales_volume) OR NOT isfinite(sales_amount)
                                              OR NOT isfinite(price)) AS invalid_numeric,
                       count(*) FILTER (WHERE sales_volume = 0) AS zero_sales,
                       count(*) FILTER (WHERE sales_volume = 0 AND sales_amount > 0) AS amount_without_units,
                       count(*) FILTER (WHERE sales_volume > 0 AND sales_amount IS NOT NULL
                                            AND abs(price - sales_amount / sales_volume)
                                                > greatest(0.02, 0.005 * sales_amount / sales_volume)) AS price_discrepancies
                FROM market_observations GROUP BY source ORDER BY source
            """)
            data["identity"] = records(db, """
                WITH observed AS (
                    SELECT source, raw_product_id, count(DISTINCT name) AS titles,
                           count(DISTINCT brand_id) AS brand_ids, count(DISTINCT category_l1) AS category_l1s
                    FROM market_observations WHERE layer = 'product' GROUP BY ALL
                )
                SELECT source, count(*) FILTER (WHERE titles > 1) AS changed_title,
                       count(*) FILTER (WHERE brand_ids > 1) AS changed_brand_id,
                       count(*) FILTER (WHERE category_l1s > 1) AS changed_category_l1
                FROM observed GROUP BY source ORDER BY source
            """)
            data["orphans"] = records(db, """
                SELECT source, count(*) AS observations_missing_metadata
                FROM products p ANTI JOIN products_kleardata_metadata m USING (source, frequency, entity_id, date)
                WHERE starts_with(source, 'kleardata_') GROUP BY source
            """)

    state = store.checkpoints
    if not state.execute("SELECT 1 FROM sqlite_master WHERE name = 'kleardata_receipts'").fetchone():
        return {"study_months": study_months, **data}
    columns = ("dataset", "operation", "inputs", "selection", "http", "request_id",
               "query_id", "credits", "balance", "rows", "truncated", "evidence")
    receipts = []
    receipt_summary = defaultdict(Counter)
    confirmed_credits = 0
    for row in state.execute(f"SELECT {', '.join(columns)} FROM kleardata_receipts ORDER BY dataset, operation, item"):
        receipt = dict(zip(columns, row))
        selection = json.loads(receipt["selection"])
        evidence = json.loads(receipt["evidence"])
        credits = receipt["credits"] or 0
        confirmed_credits += credits
        key = (selection.get("run") or "", receipt["dataset"], selection.get("stage") or "", receipt["operation"])
        totals = receipt_summary[key]
        totals.update(
            attempts=1, credits=credits, billed_attempts=int(credits > 0),
            failed_attempts=int(not 200 <= (receipt["http"] or 0) < 300),
            returned=evidence.get("returned") or 0, published=receipt["rows"] or 0,
        )
        if evidence.get("quality"):
            totals.update({f"quality_{issue}": count for issue, count in evidence["quality"].items()})
        if isinstance(evidence.get("error"), dict) and (code := evidence["error"].get("code")):
            totals[f"error_{code}"] += 1
        if include_requests:
            receipt.update(inputs=json.loads(receipt["inputs"]), selection=selection, evidence=evidence)
            receipts.append(receipt)
    contracts = [
        {"dataset": dataset, "http": status, "request_id": request_id, "contract": json.loads(raw)}
        for dataset, status, request_id, raw in state.execute("SELECT * FROM kleardata_contracts ORDER BY dataset")
    ]
    targeted = store.state_dir / "kleardata_culture_summary.json"
    return {
        "study_months": study_months, **data,
        **({"culture_targeted": json.loads(targeted.read_text(encoding="utf-8"))} if targeted.is_file() else {}),
        "contracts": contracts, "confirmed_credits": confirmed_credits,
        "receipt_summary": [
            {"run": run, "dataset": dataset, "stage": stage, "operation": operation, **counts}
            for (run, dataset, stage, operation), counts in sorted(receipt_summary.items())
        ],
        **({"requests": receipts} if include_requests else {}),
    }
