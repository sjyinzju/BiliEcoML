"""Unified demand observations over the existing economic Parquet views."""

from datetime import date

from scripts.economic_audit import any_value, as_sql_strings, records


UNITS = {
    "sales_amount": "CNY", "revenue": "CNY", "box_office": "CNY",
    "sales_volume": "件", "downloads": "次", "new_reviews": "条", "review_count": "条",
    "active_players": "人", "audience_count": "人次", "visitor_count": "人次",
    "tickets_sold": "张", "attendance": "人次", "order_count": "单",
    "occupancy_rate": "比例", "migration_in": "指数", "travel_activity": "指数",
}
PERIOD_MONTHS = {
    2: ("nbs_goods_retail", "beijing_scenic_activity_jan_feb", "beijing_key_hotels",
        "city_statistics", "mot_province_urban_jan_feb", "shanghai_catering_monthly"),
    6: ("cgigc_cn_sales", "xd_games_cn_half", "xd_taptap_cn_half", "beijing_tourism_districts_h1",
        "mct_domestic_h1", "scenic_operator_disclosures"),
    9: ("beijing_tourism_districts_q1_q3", "mct_domestic_q1_q3"),
}
# Same entity, period and measurement. A preferred record can replace only a populated metric.
ALTERNATE_SOURCES = {
    "movies": {"maoyan_day_rank": "film_fund_daily_archive"},
    "tourism": {"hunan_city_total": "hunan_city_official_2023"},
    "services": {"metro_official": "mot_center_urban", "mot_province_urban": "metro_mot_city_monthly"},
}
SCOPES = {
    "games": {
        "gbit_cn_game_financials": "大陆版运营披露", "gbit_cn_game_receipts": "玩家充值流水",
        "qingci_cn_game_filings": "大陆版运营披露", "xd_games_cn": "大陆游戏运营确认收入",
        "xd_games_cn_half": "大陆游戏运营确认收入", "xd_taptap_cn_half": "平均月活跃用户",
        "qimai_cn_iphone": "七麦中国区 iPhone 估算", "diandian_cn_appstore": "点点中国区 App Store 估算",
    },
    "movies": {
        "endata_cn_monthly": "大陆院线单片当月统计，票房含服务费",
        "film_fund_weekly": "大陆院线周榜前15", "china_film_news_history": "中国电影报原报",
        "maoyan_day_rank": "猫眼历史榜单",
    },
    "tourism": {
        "mct_domestic_survey": "国内旅游抽样调查", "mct_domestic_h1": "国内旅游抽样调查",
        "mct_domestic_q1_q3": "国内旅游抽样调查", "mct_holidays": "国内旅游假日测算",
        "mct_agency_organized": "旅行社组织国内旅游", "mct_agency_received": "旅行社接待国内旅游",
        "hunan_city_domestic": "国内旅游", "hunan_city_total": "全域旅游",
        "hunan_city_official_2023": "全域旅游", "baiduqianxi_research_smoothed_in": "七日移动平均",
        "scenic_operator_disclosures": "景区运营方披露",
    },
    "events": {
        "deeptrail_finishers": "ITRA 实体越野赛分组完赛", "performance_market_reports": "演出票务市场监测",
        "culture_market_reports": "演出市场统计样本",
    },
    "services": {
        "beijing_metro_daily": "运营商实报", "metro_shenzhen_operator": "深圳地铁运营商实报",
        "metro_mot_city_monthly": "交通运输部当月客流", "mot_province_urban": "交通运输部累计差分客流",
        "mot_province_urban_jan_feb": "交通运输部1至2月合计",
    },
}
MCT_ESTIMATES = ("mct_domestic_survey", "mct_domestic_h1", "mct_domestic_q1_q3", "mct_holidays")


def case_map(expression, mapping, otherwise="NULL"):
    if not mapping:
        return otherwise
    cases = " ".join(f"WHEN {as_sql_strings([key])} THEN {value}" for key, value in mapping.items())
    return f"CASE {expression} {cases} ELSE {otherwise} END"


def date_literal(day):
    return f"DATE '{day}'"


def known_intervals():
    from scripts.economic_games_market import market_config
    from scripts.economic_tourism import HOLIDAY_DATES, holiday_window

    config = market_config()
    reports = {}
    for source, group in (("diandian_cn_appstore", "diandian_reports"), ("qingci_cn_game_filings", "qingci_filings")):
        reports[source] = {
            (report.get("period_start") or date.fromisoformat(report["month"] + "-01")).isoformat():
                date_literal(report["period_end"])
            for report in config[group] if report.get("frequency") == "irregular"
        }
    holidays = {}
    for year, windows in HOLIDAY_DATES.items():
        for window in filter(None, windows):
            start, end = holiday_window(year, window)
            holidays[str(start)] = date_literal(end)
    return reports, holidays


def period_end_sql(domain, reports, holidays, has_service_metadata):
    irregular = [
        f"WHEN r.source IN ({as_sql_strings(sources)}) THEN last_day(r.date + INTERVAL {months - 1} MONTH)"
        for months, sources in PERIOD_MONTHS.items() if domain != "events"
    ]
    if domain == "games":
        irregular += [f"WHEN r.source = '{source}' THEN {case_map('r.date::VARCHAR', dates)}"
                      for source, dates in reports.items()]
        irregular += ["""WHEN r.source IN ('gbit_cn_game_receipts', 'gbit_cn_game_financials')
                          THEN make_date(year(r.date), CASE WHEN month(r.date) = 2 THEN 12 ELSE 6 END,
                                         CASE WHEN month(r.date) = 2 THEN 31 ELSE 30 END)"""]
    if domain == "tourism":
        irregular += [f"WHEN r.source = 'mct_holidays' THEN {case_map('r.date::VARCHAR', holidays)}"]
    if domain == "services":
        irregular += ["""WHEN r.source = 'camet_holiday_rail'
                          THEN try_cast(regexp_extract(r.category, '止于([0-9]{4}-[0-9]{2}-[0-9]{2})', 1) AS DATE)"""]
        if has_service_metadata:
            irregular += ["WHEN r.source = 'culture_linked_services' THEN m.period_end"]
    if domain == "events":
        return "CASE WHEN r.frequency = 'daily' THEN r.date ELSE r.end_date END"
    return f"""CASE r.frequency WHEN 'daily' THEN r.date WHEN 'weekly' THEN r.date + 6
                   WHEN 'monthly' THEN last_day(r.date)
                   WHEN 'quarterly' THEN last_day(r.date + INTERVAL 2 MONTH)
                   WHEN 'yearly' THEN last_day(r.date + INTERVAL 11 MONTH)
                   ELSE CASE {' '.join(irregular)} END END"""


def preferred_source(domain, alias):
    return case_map(f"{alias}.source", {
        key: as_sql_strings([value]) for key, value in ALTERNATE_SOURCES.get(domain, {}).items()
    })


def demand_fields(table):
    return table["audit"]["actual"] + table["audit"]["proxy"]


def register_demand(connection, store, metadata_views):
    reports, holidays = known_intervals()
    views = []
    for domain, table in store.tables.items():
        fields = demand_fields(table)
        roles = table["audit"]
        auxiliary = as_sql_strings(store.auxiliary.get(domain, ()))
        estimated = (*roles.get("estimated_sources", ()), *(MCT_ESTIMATES if domain == "tourism" else ()))
        proxy = roles["proxy"]
        # Units and fields remain aligned with the source schema so the metric name locates its raw value.
        values = ", ".join(f"('{name}', r.{name}::DOUBLE, '{UNITS[name]}')" for name in fields)
        join, details = "", "NULL"
        has_service_metadata = domain == "services" and "services_observation_metadata" in metadata_views
        if domain == "products" and "products_kleardata_metadata" in metadata_views:
            join = """LEFT JOIN products_kleardata_metadata m
                      ON (r.source, r.frequency, r.entity_id, r.date) = (m.source, m.frequency, m.entity_id, m.date)"""
            details = "m.layer"
        if domain == "events" and "events_culture_metadata" in metadata_views:
            join = """LEFT JOIN events_culture_metadata m
                      ON (r.source, r.entity_id, r.date) = (m.source, m.entity_id, m.date)"""
            details = "m.metric_scope"
        if has_service_metadata:
            join = """LEFT JOIN services_observation_metadata m
                      ON (r.source, r.entity_id, r.date) = (m.source, m.entity_id, m.date)"""
            details = "m.metric_scope"
        scope = case_map("r.source", {key: as_sql_strings([value]) for key, value in SCOPES.get(domain, {}).items()})
        metric_scope = {
            "games": """CASE WHEN v.metric = 'active_players' THEN '统计期平均月活'
                            WHEN r.source IN ('gbit_cn_game_financials','qingci_cn_game_filings')
                            THEN '发行商确认收入' END""",
            "services": "CASE WHEN r.source = 'metrodb' AND r.frequency = 'yearly' THEN '年内日均客流' END",
        }.get(domain, "NULL")
        unit = {
            "services": """CASE WHEN r.source = 'metrodb' AND r.frequency = 'yearly' AND v.metric = 'visitor_count'
                            THEN '人次/日' ELSE v.unit END""",
            "events": "CASE WHEN r.source = 'deeptrail_finishers' THEN '人' ELSE v.unit END",
        }.get(domain, "v.unit")
        city = "nullif(trim(r.city), '')" if "city" in table["fields"] else "NULL"
        same_metric = " ".join(f"WHEN '{name}' THEN p.{name} IS NOT NULL" for name in fields)
        alternates = ""
        if domain in ALTERNATE_SOURCES:
            alternates = f"""AND NOT EXISTS (
                SELECT 1 FROM {domain} p
                WHERE p.source = {preferred_source(domain, 'r')}
                  AND (p.entity_id, p.date, p.frequency) = (r.entity_id, r.date, r.frequency)
                  AND CASE v.metric {same_metric} END
            )"""
        pattern = store.storage["partition_path"]
        path = f"{store.data_root.name}/{pattern}".format(
            category=domain, source="' || r.source || '", frequency="' || r.frequency || '",
            year="' || strftime(r.date, '%Y') || '", year_month="' || strftime(r.date, '%Y-%m') || '",
        )
        views.append(f"""
            SELECT r.entity_id, nullif(trim(r.name), '') AS name, '{domain}' AS domain,
                   nullif(trim(r.category), '') AS category, r.date AS period_start,
                   {period_end_sql(domain, reports, holidays, has_service_metadata)} AS period_end,
                   r.frequency, v.metric, v.value, {unit} AS unit,
                   CASE WHEN v.metric IN ({as_sql_strings(proxy)}) THEN 'proxy'
                        WHEN r.source IN ({as_sql_strings(estimated)}) THEN 'estimated'
                        ELSE 'actual' END AS data_kind,
                   concat_ws('｜', '中国大陆', {city}, nullif(trim(r.category), ''),
                             {scope}, {metric_scope}, {details}) AS scope,
                   r.source, '{path}' AS raw_file
            FROM {domain} r {join}, LATERAL (VALUES {values}) v(metric, value, unit)
            WHERE NOT coalesce(r.source IN ({auxiliary}), false)
              AND v.value IS NOT NULL AND isfinite(v.value) AND v.value >= 0
              AND (v.metric <> 'occupancy_rate' OR v.value <= 1)
              {alternates}
        """)
    connection.execute("CREATE VIEW economic_demand AS " + " UNION ALL ".join(views))


def audit_demand(store):
    result = {}
    with store.connect(include_auxiliary=True) as connection:
        for domain, table in store.tables.items():
            fields = demand_fields(table)
            auxiliary = f"coalesce(source IN ({as_sql_strings(store.auxiliary.get(domain, ()))}), false)"
            numeric = any_value(fields)
            controls = any_value(table["audit"]["control"])
            raw = records(connection, f"""
                SELECT source, frequency, count(*) AS raw_rows, count(DISTINCT entity_id) AS raw_objects,
                       count(*) FILTER (WHERE {auxiliary}) AS auxiliary_rows,
                       count(*) FILTER (WHERE NOT ({auxiliary} OR {numeric}) AND {controls}) AS control_only_rows,
                       count(*) FILTER (WHERE NOT ({auxiliary} OR {numeric} OR {controls})) AS object_only_rows,
                       count(*) FILTER (WHERE {numeric} AND NOT {auxiliary}) AS rows_with_demand
                FROM {domain} GROUP BY GROUPING SETS ((), (source, frequency))
                ORDER BY source NULLS FIRST, frequency
            """)
            counts = records(connection, f"""
                SELECT count(*) AS observations, count(DISTINCT entity_id) AS objects,
                       count(*) FILTER (WHERE value = 0) AS zeros,
                       min(period_start) AS first_period, max(period_end) AS last_period,
                       count(*) FILTER (WHERE period_end IS NULL OR period_end < period_start
                           OR period_start < DATE '{store.study_start}' OR period_end > DATE '{store.study_end}')
                           AS invalid_periods,
                       count(*) - count(DISTINCT (source, frequency, entity_id, period_start, period_end, metric))
                           AS duplicate_keys
                FROM economic_demand WHERE domain = '{domain}'
            """)[0]
            metrics = reconcile_metrics(connection, domain, fields, auxiliary)
            populations = {(row["source"], row["frequency"]): row["raw_rows"] for row in raw[1:]}
            for row in metrics:
                row["missing"] = populations.get((row["source"], row["frequency"]), 0) - row["raw_values"]
            counts["raw_files"] = len(store.paths(domain))
            counts["missing_metric_cells"] = sum(row["missing"] for row in metrics if row["raw_values"])
            counts["alternate_observations"] = sum(row["alternates"] for row in metrics)
            if (counts["invalid_periods"] or counts["duplicate_keys"]
                    or counts["observations"] != sum(row["observations"] for row in metrics)
                    or any(row["unmatched"] for row in metrics)):
                raise ValueError(f"{domain} 需求观测验收异常 {counts} {metrics}")
            result[domain] = {
                **{key: value for key, value in raw[0].items() if key not in ("source", "frequency")},
                **counts, "raw_by_source": raw[1:], "metrics": metrics,
                "series": demand_continuity(connection, domain),
            }
    return result


def reconcile_metrics(connection, domain, fields, auxiliary):
    columns = ", ".join(f"{name}::DOUBLE AS {name}" for name in fields)
    names = ", ".join(fields)
    other_values = " ".join(f"WHEN '{name}' THEN p.{name}" for name in fields)
    replacements = ALTERNATE_SOURCES.get(domain)
    replaced = "FALSE"
    if replacements:
        replaced = f"""EXISTS (SELECT 1 FROM {domain} p
            WHERE p.source IN ({as_sql_strings(replacements.values())})
              AND (p.source, p.entity_id, p.date, p.frequency) =
                  ({preferred_source(domain, 'r')}, r.entity_id, r.period_start, r.frequency)
              AND (CASE r.metric {other_values} END) IS NOT NULL)"""
    return records(connection, f"""
        WITH raw_cells AS (
            UNPIVOT (SELECT entity_id, date AS period_start, source, frequency, {columns}
                     FROM {domain} WHERE NOT {auxiliary})
            ON {names} INTO NAME metric VALUE value
        ), expected AS (
            SELECT r.*, {replaced} AS replaced FROM raw_cells r
        ), observed AS (
            SELECT * FROM economic_demand WHERE domain = '{domain}'
        )
        SELECT coalesce(r.source, d.source) AS source, coalesce(r.frequency, d.frequency) AS frequency,
               coalesce(r.metric, d.metric) AS metric,
               count(r.value) AS raw_values,
               count(*) FILTER (WHERE r.value IS NOT NULL AND replaced AND d.metric IS NULL) AS alternates,
               count(d.metric) AS observations,
               count(*) FILTER (WHERE
                   (r.value IS NOT NULL AND NOT replaced AND d.metric IS NULL)
                   OR (d.metric IS NOT NULL AND (r.value IS DISTINCT FROM d.value OR replaced)))
                   AS unmatched
        FROM expected r FULL JOIN observed d USING (entity_id, period_start, source, frequency, metric)
        GROUP BY ALL ORDER BY source, frequency, metric
    """)


def demand_continuity(connection, domain):
    return records(connection, f"""
        WITH periods AS (
            SELECT source, frequency, metric, data_kind, unit, entity_id, period_start, period_end,
                   CASE frequency WHEN 'daily' THEN 'day' WHEN 'weekly' THEN 'week'
                       WHEN 'monthly' THEN 'month' WHEN 'quarterly' THEN 'quarter'
                       WHEN 'yearly' THEN 'year' END AS date_unit
            FROM economic_demand WHERE domain = '{domain}'
        ), objects AS (
            SELECT source, frequency, metric, data_kind, unit, entity_id, date_unit,
                   count(*) AS observed,
                   min(period_start) AS first_period, max(period_end) AS last_period,
                   count(*) FILTER (WHERE lag_gap > 1) > 0 AS has_gap,
                   date_diff(date_unit, min(period_start), max(period_start)) + 1 - count(*) AS missing_periods
            FROM (
                SELECT *, date_diff(date_unit, lag(period_start) OVER (
                    PARTITION BY source, frequency, metric, entity_id ORDER BY period_start
                ), period_start) AS lag_gap FROM periods
            ) GROUP BY source, frequency, metric, data_kind, unit, entity_id, date_unit
        )
        SELECT source, frequency, metric, data_kind, unit, count(*) AS objects, sum(observed) AS observations,
               min(first_period) AS first_period, max(last_period) AS last_period,
               median(observed) AS median_observed_periods,
               count(*) FILTER (WHERE has_gap) AS objects_with_gaps,
               sum(missing_periods) AS internal_missing_periods
        FROM objects GROUP BY ALL ORDER BY source, frequency, metric
    """)
