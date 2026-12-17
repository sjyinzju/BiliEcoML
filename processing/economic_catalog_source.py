"""Read economic object evidence through the existing DuckDB source views."""

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata

from processing.culture_corpus import compact, normalized
from scripts.collect_economic import AGENCY_SOURCES
from scripts.economic_audit import any_value, as_sql_strings, records


DISPLAY = {"products": "商品", "games": "游戏", "movies": "电影", "tourism": "旅游",
           "events": "赛事活动", "services": "服务消费"}
BRAND_PLACEHOLDERS = {"未知", "其他", "其它", "其他other", "other", "无", "无品牌", "通用", "noclass", "oem", "自有品牌"}
MOVIE_SCOPES = ("票房", "周榜", "日冠军", "首日", "点映", "单片院线")
TICKET_MARKUP = re.compile(r"[【\[]\s*(?:官方旗舰店|旗舰店|官方正品|正品保障|包邮|现货|新品上市|限时特惠)\s*[】\]]")
SCOPE_SUFFIX = re.compile(r"（止于\d{4}-\d{2}-\d{2}）$")
CHINESE_TITLE = re.compile(r"[《「『]([^》」』]{2,48})[》」』]")
DOMESTIC_EDITION = re.compile(r"[（(]大陆版[)）]$")
SOFTWARE_CATEGORIES = {"animationmodeling", "audioproduction", "designillustration", "gamedevelopment",
                       "photoediting", "softwaretraining", "utilities", "videoproduction", "webpublishing"}


def text(value):
    return " ".join(unicodedata.normalize("NFC", value or "").split())


def unique(values):
    return tuple(dict.fromkeys(value for raw in values if (value := text(raw))))


def alternatives(values):
    return sorted({value for raw in (values or []) if (value := text(raw))})


def name_for_matching(name, domain):
    if domain == "products":
        return normalized(TICKET_MARKUP.sub(" ", name))
    if domain == "games":
        return normalized(DOMESTIC_EDITION.sub("", name))
    return normalized(name)


def category_values(domain, categories, metadata):
    categories = alternatives(categories)
    if domain == "games":
        categories = [value.split("／", 1)[0] for value in categories]
        categories = [value for value in categories if not value.startswith(("大陆版本", "中国大陆游戏"))]
    elif domain == "movies":
        categories = [value for value in categories if not any(scope in value for scope in MOVIE_SCOPES)]
    elif domain == "services":
        categories = [SCOPE_SUFFIX.sub("", value) for value in categories]
    return unique([*(metadata.get("leaf") or []), *categories])


def family_tokens(*values):
    return frozenset(token for value in values for part in re.split(r"\s*/\s*|[｜|]", value)
                     if (token := compact(part)))


@dataclass(frozen=True, slots=True)
class Object:
    entity_id: str
    domain: str
    name: str
    aliases: tuple
    categories: tuple
    taxonomy: tuple
    traits: tuple
    brands: tuple
    ips: tuple
    series: tuple
    cities: tuple
    venues: tuple
    editions: tuple
    dates: tuple
    end_dates: tuple
    sources: tuple
    layer: str
    phase: str
    kinds: tuple

    @property
    def title(self):
        return name_for_matching(self.name, self.domain)

    @property
    def scopes(self):
        return family_tokens(*self.categories)

    @property
    def metric_scope(self):
        key = self.entity_id.split(":", 1)[1]
        if self.domain == "products":
            return self.layer or "aggregate"
        if self.domain == "movies":
            return "aggregate" if key.startswith("cn-market") else "title"
        if self.domain == "games":
            if key.startswith(("cn-market-", "xd-", "taptap-")):
                return "aggregate"
            return "software" if self.scopes.intersection(SOFTWARE_CATEGORIES) else "title"
        if self.domain == "events":
            if key.startswith(("culture-market-", "performance-")) or set(self.sources) <= {
                "culture_market_reports", "performance_market_reports",
            }:
                return "aggregate"
            return "fixture" if key.startswith("cfl-") else "edition"
        if self.domain == "tourism":
            if key.startswith(("city-", "province-", "district-", "china", "xpcc", "beijing-scenic", "scenic-4a")):
                return "region"
            return "site"
        if key.startswith(("metro-", "urban-")):
            if "运营商" in " ".join(self.categories) or key.endswith(("-szmc", "-bjsubway", "-mtr")):
                return "operator"
            if key.endswith(("-high-capacity", "-medium-capacity", "-low-capacity")):
                return "network_segment"
            return "network"
        return "service"

    def document(self):
        names = unique(name_for_matching(value, self.domain) for value in (self.name, *self.aliases))
        attributes = unique((*self.categories, *self.traits, *self.brands, *self.ips, *self.series))
        return " ｜ ".join((*names, *(normalized(value) for value in attributes)))


def metadata_rows(connection, store):
    values = {name for (name,) in connection.execute("SHOW TABLES").fetchall()}
    metadata = {}
    if "products_kleardata_metadata" in values:
        metadata.update({r.pop("entity_id"): r for r in records(connection, """
            SELECT entity_id, min(layer) AS layer,
                   list(DISTINCT category_l1 ORDER BY category_l1) FILTER (WHERE category_l1 IS NOT NULL) AS top,
                   list(DISTINCT category_l2 ORDER BY category_l2) FILTER (WHERE category_l2 IS NOT NULL) AS middle,
                   list(DISTINCT category_l3 ORDER BY category_l3) FILTER (WHERE category_l3 IS NOT NULL) AS leaf,
                   list(DISTINCT json_extract_string(attributes, '$.provider.title')
                        ORDER BY json_extract_string(attributes, '$.provider.title')) AS historical_titles
            FROM products_kleardata_metadata GROUP BY entity_id
        """)})
    if "events_culture_metadata" in values:
        fields = ("venue", "series", "ip", "artists", "edition", "province", "locality", "event_start")
        lists = ", ".join(f"list(DISTINCT {field} ORDER BY {field}) FILTER (WHERE {field} IS NOT NULL) AS {field}"
                          for field in fields)
        metadata.update({r.pop("entity_id"): r for r in records(connection, f"""
            SELECT entity_id, {lists} FROM events_culture_metadata GROUP BY entity_id
        """)})
    # Existing provenance keeps its original keys. Its contents remain in the source sidecars.
    coverage = {}
    for view in ("products_kleardata_metadata", "events_culture_metadata", "services_observation_metadata"):
        if view in values:
            coverage[view] = connection.execute(
                f"SELECT count(*), count(DISTINCT entity_id) FROM {view}"
            ).fetchall()[0]
    trail = store.data_root / "events/deeptrail_finishers/_sources.parquet"
    if trail.is_file():
        coverage["deeptrail_finishers"] = connection.read_parquet(str(trail)).aggregate(
            "count(*), count(DISTINCT entity_id)"
        ).fetchall()[0]
    return metadata, coverage


def read_objects(store):
    result = []
    with store.connect(include_auxiliary=True) as connection:
        metadata, coverage = metadata_rows(connection, store)
        for domain, table in store.tables.items():
            raw_fields = table["fields"]
            extra = [c for c in ("brand", "ip_name", "city", "release_date", "start_date", "end_date") if c in raw_fields]
            identity_row = f"source NOT IN ({as_sql_strings(AGENCY_SOURCES)})" if domain == "tourism" else "TRUE"
            extra_sql = "".join(
                f", coalesce(list(DISTINCT {c} ORDER BY {c}) FILTER (WHERE {c} IS NOT NULL AND {identity_row}), "
                f"list(DISTINCT {c} ORDER BY {c}) FILTER (WHERE {c} IS NOT NULL)) AS {c}" for c in extra
            )
            control = any_value(table["audit"]["control"])
            auxiliary = set(store.auxiliary.get(domain, ()))
            rows = records(connection, f"""
                SELECT entity_id,
                       arg_max(name, struct_pack(consistent := {identity_row}, observed := date, original := name))
                           AS preferred,
                       coalesce(list(DISTINCT name ORDER BY name) FILTER (WHERE name IS NOT NULL AND {identity_row}),
                                list(DISTINCT name ORDER BY name) FILTER (WHERE name IS NOT NULL)) AS names,
                       coalesce(list(DISTINCT category ORDER BY category) FILTER (WHERE category IS NOT NULL AND {identity_row}),
                                list(DISTINCT category ORDER BY category) FILTER (WHERE category IS NOT NULL)) AS categories,
                       list(DISTINCT source ORDER BY source) AS sources,
                       bool_or({control}) AS has_control {extra_sql}
                FROM {domain} GROUP BY entity_id ORDER BY entity_id
            """)
            observed = dict(connection.execute(f"""
                SELECT entity_id, list(DISTINCT data_kind ORDER BY data_kind)
                FROM economic_demand WHERE domain = '{domain}' GROUP BY entity_id
            """).fetchall())
            for raw in rows:
                key = raw["entity_id"]
                attrs = metadata.get(key, {})
                preferred = text(raw["preferred"])
                if not preferred:
                    preferred = (alternatives(raw["names"]) or [key])[0]
                aliases = unique([preferred, *(raw["names"] or []), *(attrs.get("historical_titles") or [])])
                categories = category_values(domain, raw["categories"], attrs)
                brands = tuple(b for b in alternatives(raw.get("brand")) if compact(b) not in BRAND_PLACEHOLDERS)
                ips = unique([*(raw.get("ip_name") or []), *(attrs.get("ip") or [])])
                names_in_titles = [title for name in aliases for title in CHINESE_TITLE.findall(name)]
                phase = "observed" if key in observed else (
                    "auxiliary" if auxiliary.intersection(raw["sources"]) else
                    "control" if raw["has_control"] else "directory"
                )
                result.append(Object(
                    key, domain, preferred, aliases, categories,
                    unique([*(attrs.get("middle") or []), *(attrs.get("top") or [])]),
                    unique([*(attrs.get("middle") or []), *(attrs.get("top") or []),
                            *(attrs.get("artists") or []), *names_in_titles]),
                    brands, ips, unique(attrs.get("series") or []), unique(raw.get("city") or []),
                    unique(attrs.get("venue") or []), unique(attrs.get("edition") or []),
                    tuple(sorted(set([*(raw.get("release_date") or []), *(raw.get("start_date") or []),
                                       *(attrs.get("event_start") or [])]))),
                    tuple(raw.get("end_date") or ()),
                    tuple(raw["sources"]), attrs.get("layer") or "", phase, tuple(observed.get(key, ())),
                ))
    return result, {"metadata": coverage, "availability": {
        d: dict(Counter(r.phase for r in result if r.domain == d)) for d in DISPLAY
    }}


def read_aliases(store, references):
    """Resolve individually reviewed source records using their native IDs."""
    if not references:
        return {}
    variants = {}
    with store.connect(include_auxiliary=True) as connection:
        for domain in store.tables:
            requests = [r.split("@", 2) + [r] for r in sorted(references) if r.startswith(domain + ":")]
            if not requests:
                continue
            rows = ", ".join("(?, ?, ?, ?)" for _ in requests)
            found = connection.execute(f"""
                WITH wanted(entity_id, source, alias, reference) AS (VALUES {rows})
                SELECT w.reference, w.entity_id, w.source,
                       arg_max(r.name, struct_pack(day := r.date, title := r.name))
                FROM wanted w JOIN {domain} r USING (entity_id, source)
                WHERE (w.alias = '' OR w.alias = r.name) AND r.name IS NOT NULL GROUP BY ALL
            """, [value for request in requests for value in request]).fetchall()
            variants.update({reference: (entity, source, name) for reference, entity, source, name in found})
    if missing := references - variants.keys():
        raise ValueError(f"未找到监督样本指定的原始记录 {sorted(missing)}")
    return variants
