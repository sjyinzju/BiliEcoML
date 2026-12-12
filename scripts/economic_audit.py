"""Audit observed demand and the continuity of individual source series."""

from calendar import monthrange
from collections import Counter
from datetime import timedelta


def records(connection, query):
    result = connection.sql(query)
    return [dict(zip(result.columns, row)) for row in result.fetchall()]


def any_value(fields):
    return "(" + " OR ".join(f'"{field}" IS NOT NULL' for field in fields) + ")" if fields else "FALSE"


def as_sql_strings(values):
    return ", ".join("'" + value.replace("'", "''") + "'" for value in values) or "NULL"


def period_count(frequency, first, last):
    if frequency == "irregular" or first > last:
        return None
    if frequency == "daily":
        return (last - first).days + 1
    if frequency == "weekly":
        monday = first + timedelta(days=(-first.weekday()) % 7)
        return (last - monday).days // 7 + ((last - monday).days % 7 == 6)
    months = (last.year - first.year) * 12 + last.month - first.month + 1
    months -= last.day != monthrange(last.year, last.month)[1]
    return months // {"monthly": 1, "quarterly": 3, "yearly": 12}[frequency]


def continuity(connection, category, fields, first, last):
    if not fields:
        return []
    release = "release_date" if category in {"games", "movies"} else "NULL::DATE AS release_date"
    metrics = ", ".join(f'"{field}"::DOUBLE AS "{field}"' for field in fields)
    activity_end = "last_date" if category == "movies" else (
        f"CASE WHEN frequency = 'daily' THEN DATE '{last}' ELSE "
        f"(date_trunc(date_unit, DATE '{last}' + INTERVAL 1 DAY) - INTERVAL 1 DAY)::DATE END"
    )
    long_monthly = 3 if category == "movies" else 12
    names = ", ".join(f'"{field}"' for field in fields)
    return records(connection, f"""
        WITH base AS (
            SELECT source, frequency, entity_id, date, {release}, {metrics},
                   CASE frequency WHEN 'daily' THEN 'day' WHEN 'weekly' THEN 'week'
                                  WHEN 'monthly' THEN 'month' WHEN 'quarterly' THEN 'quarter'
                                  WHEN 'yearly' THEN 'year' END AS date_unit
            FROM {category} WHERE frequency <> 'irregular'
        ), observations AS (
            UNPIVOT base ON {names} INTO NAME metric VALUE value
        ), periods AS (
            SELECT source, frequency, date_unit, entity_id, metric, date, min(release_date) AS release_date,
                   date_diff(date_unit, DATE '{first}', date) AS period_index
            FROM observations GROUP BY ALL
        ), runs AS (
            SELECT *, period_index - row_number() OVER (
                PARTITION BY source, frequency, entity_id, metric ORDER BY date
            ) AS run_id FROM periods
        ), run_lengths AS (
            SELECT source, frequency, date_unit, entity_id, metric, run_id, count(*) AS length,
                   min(date) AS first_date, max(date) AS last_date, min(release_date) AS release_date
            FROM runs GROUP BY ALL
        ), per_object AS (
            SELECT source, frequency, date_unit, entity_id, metric, sum(length) AS observed_periods,
                   max(length) AS longest_run, min(first_date) AS first_date, max(last_date) AS last_date,
                   min(release_date) AS release_date
            FROM run_lengths GROUP BY ALL
        ), coverage AS (
            SELECT *, observed_periods / (1 + date_diff(date_unit, first_date, last_date)) AS span_share,
                   observed_periods / greatest(1, 1 + date_diff(date_unit,
                       greatest(DATE '{first}', least(coalesce(release_date, DATE '{first}'), first_date)),
                       {activity_end})) AS study_share,
                   CASE frequency WHEN 'daily' THEN 90 WHEN 'weekly' THEN 26 WHEN 'monthly' THEN {long_monthly}
                                  WHEN 'quarterly' THEN 8 WHEN 'yearly' THEN 4 END AS long_series
            FROM per_object
        )
        SELECT source, frequency, metric, count(*) AS objects, min(first_date) AS first_date,
               max(last_date) AS last_date, median(observed_periods) AS median_observed_periods,
               quantile_cont(span_share, 0.1) AS span_p10, median(span_share) AS span_p50,
               quantile_cont(span_share, 0.9) AS span_p90,
               quantile_cont(study_share, 0.1) AS study_p10, median(study_share) AS study_p50,
               quantile_cont(study_share, 0.9) AS study_p90,
               count(*) FILTER (WHERE longest_run >= long_series) AS long_unbroken_objects,
               count(*) FILTER (WHERE observed_periods >= long_series AND study_share >= 0.8) AS study_80_objects,
               max(longest_run) AS max_run
        FROM coverage GROUP BY ALL ORDER BY source, frequency, metric
    """)


def run_audit(store):
    summary = {}
    with store.connect(include_auxiliary=True) as connection:
        for category, table in store.tables.items():
            fields = table["fields"]
            roles = table["audit"]
            actual, proxy, controls = map(any_value, (roles["actual"], roles["proxy"], roles["control"]))
            estimated_sources = roles.get("estimated_sources", ())
            estimated = "FALSE"
            proxy_only = proxy
            if estimated_sources:
                estimated_source = f"source IN ({as_sql_strings(estimated_sources)})"
                estimated = f"({actual} AND {estimated_source})"
                actual = f"({actual} AND NOT {estimated_source})"
                proxy = f"({proxy} OR {estimated})"
                proxy_only = f"({proxy_only} AND NOT {estimated})"
            auxiliary = f"source IN ({as_sql_strings(store.auxiliary.get(category, ()))})"
            auxiliary = f"coalesce({auxiliary}, false)"
            indicators = f"({actual} OR {proxy})"
            group_fields = (
                "actual", "estimated", "proxy_only", "proxy", "demand",
                "auxiliary", "control_only", "metadata_only",
            )
            flags = {
                "actual": f"NOT {auxiliary} AND {actual}",
                "estimated": f"NOT {auxiliary} AND {estimated}",
                "proxy_only": f"NOT {auxiliary} AND {proxy_only}",
                "proxy": f"NOT {auxiliary} AND {proxy}",
                "demand": f"NOT {auxiliary} AND {indicators}",
                "auxiliary": auxiliary,
                "control_only": f"NOT {auxiliary} AND NOT {indicators} AND {controls}",
                "metadata_only": f"NOT {auxiliary} AND NOT {indicators} AND NOT {controls}",
            }
            counts = ", ".join(
                f"count(*) FILTER (WHERE {flag}) AS {kind}_rows, "
                f"count(DISTINCT entity_id) FILTER (WHERE {flag}) AS {kind}_objects"
                for kind, flag in flags.items()
            )
            common = f"count(*) AS records, count(DISTINCT entity_id) AS objects, {counts}"
            populated = ", ".join(f'count("{f}") AS "{f}"' for f in fields)
            period_population = ", ".join(
                f'count(DISTINCT entity_id) FILTER (WHERE "{f}" IS NOT NULL) AS "{f}"' for f in fields
            )
            paths = store.paths(category)
            sizes = Counter()
            for path in paths:
                sizes[path.parts[-4], path.parts[-3]] += path.stat().st_size
            overall, *partitions = records(connection, f"""
                SELECT source, frequency, {common}, min(date) AS first_date, max(date) AS last_date,
                       count(DISTINCT date) AS period_starts,
                       count(DISTINCT date_trunc('month', date)) AS months_observed,
                       count(*) - count(DISTINCT (source, frequency, entity_id, date)) AS duplicate_rows,
                       {populated}
                FROM {category} GROUP BY GROUPING SETS ((source, frequency), ())
                ORDER BY source NULLS FIRST, frequency
            """)
            for row in (overall, *partitions):
                src, freq = row.pop("source"), row.pop("frequency")
                row["bytes"] = sizes[src, freq] if src else sum(sizes.values())
                row["non_null"] = {field: row.pop(field) for field in fields}
                if src:
                    row.update(source=src, frequency=freq)
                    eligible = period_count(freq, store.study_start, store.study_end)
                    row["study_period_coverage"] = row["period_starts"] / eligible if eligible else None
                    row["study_month_coverage"] = row["months_observed"] / period_count(
                        "monthly", store.study_start, store.study_end,
                    )
            city = "nullif(trim(city), '')" if "city" in fields else "NULL::VARCHAR"
            area = "NULL::VARCHAR"
            if category == "tourism":
                area = "CASE WHEN starts_with(entity_id, 'tourism:province-') THEN regexp_replace(name, '(全域接待|国内接待|过夜游客)$', '') END"
            if category == "services":
                area = "CASE WHEN starts_with(category, '省级') THEN regexp_extract(name, '^(.*?)(城市轨道交通|公共汽电车客运|出租汽车客运)$', 1) END"
            spatial = f"coalesce({city}, nullif({area}, ''), '全国或地点未列')"
            years = records(connection, f"""
                SELECT year(date) AS year, {common} FROM {category} GROUP BY ALL ORDER BY year
            """)
            regions = records(connection, f"""
                SELECT year(date) AS year, {spatial} AS region, {common}
                FROM {category} WHERE NOT {auxiliary} GROUP BY ALL ORDER BY year, region
            """)
            metric_objects = records(connection, f"SELECT {period_population} FROM {category} WHERE NOT {auxiliary}")[0]
            object_counts = records(connection, f"""
                WITH objects AS (
                    SELECT entity_id, {', '.join(f'bool_or({flags[k]}) AS {k}' for k in group_fields)}
                    FROM {category} GROUP BY entity_id
                )
                SELECT count(*) FILTER (WHERE control_only AND NOT demand) AS control_only_objects,
                       count(*) FILTER (WHERE metadata_only AND NOT control_only AND NOT demand) AS metadata_only_objects,
                       count(*) FILTER (WHERE auxiliary AND NOT demand AND NOT control_only AND NOT metadata_only)
                           AS auxiliary_only_objects
                FROM objects
            """)[0]
            issues = quality_issues(connection, category, fields, store.study_start, store.study_end)
            issues["overlapping_source_periods"] = records(connection, f"""
                SELECT count(*) AS periods, count(DISTINCT entity_id) AS objects
                FROM (
                    SELECT entity_id, date, frequency FROM {category}
                    WHERE {flags['demand']} GROUP BY ALL HAVING count(DISTINCT source) > 1
                )
            """)[0]
            series = continuity(connection, category, roles["actual"] + roles["proxy"],
                                store.study_start, store.study_end)
            auxiliary_sources = set(store.auxiliary.get(category, ()))
            if category == "events":
                issues["cfl_schedule_matches"] = records(connection, """
                    SELECT count(*) AS scheduled,
                           count(*) FILTER (WHERE actual_attendance) AS with_attendance,
                           count(*) FILTER (WHERE city_known) AS with_city
                    FROM (
                        SELECT entity_id, date, bool_or(source = 'cfl_schedule') AS scheduled,
                               bool_or(attendance IS NOT NULL) AS actual_attendance,
                               bool_or(city IS NOT NULL) AS city_known
                        FROM events WHERE starts_with(entity_id, 'events:cfl-') GROUP BY ALL
                    ) WHERE scheduled
                """)[0]
            summary[category] = {
                **overall, **object_counts, "files": len(paths), "partitions": partitions,
                "metric_objects_mainland": metric_objects, "by_year": years, "by_year_and_region": regions,
                "series": [row for row in series if row["source"] not in auxiliary_sources],
                "auxiliary_series": [row for row in series if row["source"] in auxiliary_sources],
                "quality": issues,
            }
    return summary


def quality_issues(connection, category, fields, start, end):
    numbers = [name for name, dtype in fields.items() if dtype in {"int64", "float64"}]
    invalid = " OR ".join(f'("{field}" < 0 OR NOT isfinite("{field}"::DOUBLE))' for field in numbers)
    if "occupancy_rate" in fields:
        invalid += ' OR "occupancy_rate" > 1'
    event_dates = " OR end_date < start_date OR date < start_date OR date > end_date" if category == "events" else ""
    checks = records(connection, f"""
        SELECT count(*) FILTER (WHERE {invalid}) AS invalid_values,
               count(*) FILTER (WHERE date IS NULL OR date < DATE '{start}' OR date > DATE '{end}'
                   OR (frequency IN ('monthly', 'quarterly', 'yearly') AND day(date) <> 1)
                   OR (frequency = 'quarterly' AND mod(month(date) - 1, 3) <> 0)
                   OR (frequency = 'yearly' AND month(date) <> 1){event_dates}) AS invalid_dates
        FROM {category}
    """)[0]
    if category in {"games", "movies"}:
        checks["before_release_by_source"] = records(connection, f"""
            SELECT source, frequency, count(*) AS records, count(DISTINCT entity_id) AS objects
            FROM {category}
            WHERE date + CASE frequency WHEN 'weekly' THEN INTERVAL 7 DAY WHEN 'monthly' THEN INTERVAL 1 MONTH
                     WHEN 'quarterly' THEN INTERVAL 3 MONTH WHEN 'yearly' THEN INTERVAL 1 YEAR
                     ELSE INTERVAL 1 DAY END <= release_date
            GROUP BY ALL ORDER BY source, frequency
        """)
    return checks
