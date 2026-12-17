"""Build and audit the sole formal economic object catalogue."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from itertools import combinations
import json
from math import ceil
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from processing.culture_corpus import compact
from processing.culture_graph import edge_keys
from processing.economic_catalog_source import DISPLAY, read_aliases, read_objects, unique
from processing.economic_catalog_learning import (
    RELATIONS, Representations, fit_attributes, fit_relations, identity_metrics, retrieve_pairs,
)
from processing.economic_catalog_graph import (
    collapsed_graph, discover_communities, graph_scores, object_id, resolve_identities,
)
from scripts.collect_economic import EconomicStore
from scripts.database import ROOT
from scripts.economic_audit import records


SCHEMA = {
    "economic_id": pl.String, "name": pl.String, "domain": pl.String, "category": pl.String,
    "level": pl.String, "parent_ids": pl.List(pl.String), "keywords": pl.List(pl.String),
    "functions": pl.List(pl.String), "demand_types": pl.List(pl.String), "source_entity_ids": pl.List(pl.String),
}
LABELS_FILE = ROOT / "analysis/economic_catalog_supervision.json"
EVALUATION_FILE = ROOT / "analysis/economic_catalog_evaluation.json"


def supervision(store, objects, label_file):
    labelled = json.loads(label_file.read_text(encoding="utf-8"))
    attributes, relations = [], []
    partitions = {}

    def partition(reference, block):
        entity = reference.split("@", 1)[0]
        split = block["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"监督样本分区错误 {split}")
        if partitions.setdefault(entity, split) != split:
            raise ValueError(f"原始 ID 跨训练与评估分区 {entity}")

    for block in labelled["attributes"]:
        for native in block["ids"]:
            partition(native, block)
            attributes.append({k: block[k] for k in ("family", "split", "functions", "demand_types")}
                              | {"entity_id": native})
        if block.get("peer_relation"):
            for a, b in combinations(block["ids"], 2):
                relations.append(dict(left=a, right=b, label=block["peer_relation"], family=block["family"],
                                      split=block["split"], note=block["evidence"]))
    for block in labelled["relations"]:
        for a, b, label, note in block["pairs"]:
            if label not in RELATIONS:
                raise ValueError(f"关系标注错误 {label}")
            partition(a, block)
            partition(b, block)
            relations.append(dict(left=a, right=b, label=label, family=block["family"], split=block["split"], note=note))
    index = {row.entity_id: i for i, row in enumerate(objects)}
    family_splits = {}
    for block in (*labelled["attributes"], *labelled["relations"]):
        if family_splits.setdefault(block["family"], block["split"]) != block["split"]:
            raise ValueError(f"监督家族跨分区 {block['family']}")
    structural_families = defaultdict(set)
    for key, split in sorted(partitions.items()):
        row = objects[index[key]]
        for name in (*row.ips, *row.series):
            family = compact(name)
            if len(family) >= 3:
                structural_families[family].add(split)
    leaking = {key: sorted(values) for key, values in structural_families.items() if len(values) > 1}
    if leaking:
        raise ValueError(f"原始 IP 或活动系列跨监督分区 {leaking}")
    originals = len(objects)
    aliases = read_aliases(store, {row[side] for row in relations for side in ("left", "right") if "@" in row[side]})
    for reference, (entity, source, name) in aliases.items():
        index[reference] = len(objects)
        objects.append(replace(objects[index[entity]], name=name, aliases=(name,), sources=(source,)))
    validated = {}
    for row in relations:
        row["a"], row["b"] = index[row["left"]], index[row["right"]]
        if row["a"] == row["b"] or objects[row["a"]].domain != objects[row["b"]].domain:
            raise ValueError(f"关系样本两端需为同领域的两个原始表述 {row}")
        key = tuple(sorted((row["a"], row["b"])))
        prior = validated.setdefault(key, row)
        if prior["label"] != row["label"]:
            raise ValueError(f"重复对象对的监督标签不一致 {row}")
    seen = set()
    for row in attributes:
        row["i"] = index[row["entity_id"]]
        if row["i"] in seen:
            raise ValueError(f"重复属性样本 {row['entity_id']}")
        seen.add(row["i"])
    return originals, list(validated.values()), attributes


def consensus(members, predictions, fraction):
    labels = Counter(label for i in members for label in predictions[i])
    minimum = ceil(len(members) * fraction)
    return sorted((label for label, n in labels.items() if n >= minimum), key=lambda label: (-labels[label], label))


def catalog_rows(objects, originals, leader, groups, communities, parents, predictions):
    rows = []
    discoveries = {c.economic_id: c.name for c in communities}
    for node in np.flatnonzero(leader == np.arange(originals)):
        members = groups.get(int(node), [int(node)])
        evidence = [objects[i] for i in members]
        primary = min(evidence, key=lambda r: (-bool(r.series), -bool(r.categories), -len(r.name), r.entity_id))
        named = [word for row in evidence for word in (*row.brands, *row.ips, *row.series)]
        aliases = [alias for row in evidence for alias in row.aliases if alias != primary.name]
        category = next((row.categories[0] for row in [primary, *evidence] if row.categories), DISPLAY[primary.domain])
        affiliations = sorted(set(parents.get(int(node), ())))
        descriptive_entities = [term for row in evidence for term in row.traits if term not in row.categories]
        facets = [part.strip() for row in evidence for field in row.categories
                  for part in re.split(r"\s*/\s*", field) if part != category]
        title_components = [term for row in evidence if row.domain in {"movies", "games"}
                            for term in re.split(r"[：:]", row.name) if term != row.name and len(term.strip()) >= 2]
        rows.append({
            "economic_id": object_id(primary.domain, "specific", objects[node].entity_id),
            "name": primary.name, "domain": primary.domain, "category": category, "level": "specific",
            "parent_ids": affiliations, "keywords": unique([*named, *aliases, *descriptive_entities, *title_components, *facets,
                                                            *(discoveries[key] for key in affiliations)]),
            "functions": consensus(members, predictions["functions"], .5),
            "demand_types": consensus(members, predictions["demand_types"], .5),
            "source_entity_ids": [row.entity_id for row in evidence],
        })
    for group in communities:
        members = sorted(group.members)
        rows.append({
            "economic_id": group.economic_id, "name": group.name, "domain": group.domain,
            "category": group.category, "level": "general", "parent_ids": [], "keywords": unique(group.aliases),
            "functions": consensus(members, predictions["functions"], .45),
            "demand_types": consensus(members, predictions["demand_types"], .45),
            "source_entity_ids": [],
        })
    return pl.DataFrame(rows, schema=SCHEMA).sort(["domain", "level", "name", "economic_id"])


def evaluate_graph(objects, pairs, edges, leader, groups, identities, communities, parents):
    keys = edge_keys(*edges)
    native_index = {row.entity_id: i for i, row in enumerate(objects[:len(leader)])}
    tested = [(native_index[objects[r["a"]].entity_id], native_index[objects[r["b"]].entity_id], r)
              for r in pairs if r["split"] == "test" and objects[r["a"]].entity_id != objects[r["b"]].entity_id]
    truth, matched = [], []
    by_class = defaultdict(Counter)
    for i, j, row in tested:
        label = row["label"]
        key = edge_keys(np.array([i]), np.array([j]))[0]
        position = np.searchsorted(keys, key)
        retrieved = position < len(keys) and keys[position] == key
        same_group = leader[i] == leader[j]
        common_parents = set(parents.get(int(leader[i]), ())) & set(parents.get(int(leader[j]), ()))
        truth.append(label == "same")
        matched.append(same_group)
        by_class[label].update({"pairs": 1, "retrieved": int(retrieved), "shared_general": bool(common_parents)})
    feedback = {
        "held_out_relations_in_full_graph": {label: dict(v) for label, v in by_class.items()},
        "identity_test_after_retrieval": identity_metrics(np.asarray(truth, bool), np.asarray(matched, bool)),
        "retrieved_pairs": len(keys), "accepted_identity_edges": len(identities), "by_domain": {},
    }
    for domain in DISPLAY:
        published = sorted((g for g in communities if g.domain == domain), key=lambda g: g.economic_id)
        involved = Counter(i for g in published for i in g.members)
        selection = random.Random(665).sample(published, min(len(published), 7))
        feedback["by_domain"][domain] = {
            "identity_groups": sum(objects[i].domain == domain for i in groups),
            "general_groups": len(published), "specific_with_parents": len(involved),
            "multiple_parents": sum(x > 1 for x in involved.values()),
            "group_evidence": dict(Counter(group.basis for group in published)),
            "median_topic_support": float(np.median([g.support for g in published])) if published else None,
            "median_internal_edge": float(np.median([g.score for g in published])) if published else None,
            "median_members": float(np.median([len(g.members) for g in published])) if published else None,
            "largest_members": max((len(g.members) for g in published), default=0),
            "review_sample": [dict(id=g.economic_id, name=g.name, category=g.category, basis=g.basis,
                                   support=round(g.support, 3),
                                   size=len(g.members), examples=[
                                       {"id": objects[i].entity_id, "name": objects[i].name}
                                       for i in random.Random(g.economic_id).sample(sorted(g.members), min(6, len(g.members)))
                                   ]) for g in selection],
        }
    feedback["merged_objects"] = [
        {"economic_id": object_id(objects[root].domain, "specific", objects[root].entity_id),
         "members": [{"id": objects[i].entity_id, "name": objects[i].name, "sources": objects[i].sources}
                     for i in members],
         "weakest_link": round(min(identities[a, b] for a, b in combinations(members, 2)), 4)}
        for root, members in sorted(groups.items())
    ]
    return feedback


def validate_catalog(store, path):
    with TemporaryDirectory(prefix="economic-catalog-") as temporary, store.connect(include_auxiliary=True) as connection:
        connection.execute("SET temp_directory = ?", [temporary])
        store.register_catalog(connection, path)
        connection.execute("""CREATE VIEW object_map AS SELECT domain, economic_id, unnest(source_entity_ids) AS entity_id
                              FROM economic_catalog WHERE level = 'specific'""")
        expected = " UNION ALL ".join(f"SELECT DISTINCT '{d}' AS domain, entity_id FROM {d}" for d in store.tables)
        stats = records(connection, f"""
            WITH raw AS ({expected}),
            raw_coverage AS (
                SELECT coalesce(r.domain, m.domain) AS domain, count(r.entity_id) AS raw_objects,
                       count(m.entity_id) AS mapped_ids,
                       count(*) FILTER (WHERE r.entity_id IS NULL OR m.entity_id IS NULL) AS orphan_ids
                FROM raw r FULL JOIN object_map m USING (domain, entity_id) GROUP BY 1
            ), totals AS (
                SELECT domain, count(*) FILTER (WHERE level = 'specific') AS specific,
                       count(*) FILTER (WHERE level = 'general') AS general,
                       count(*) FILTER (WHERE len(demand_types) > 0 AND level = 'specific') AS labelled,
                       count(*) FILTER (WHERE len(functions) > 0 AND level = 'specific') AS with_functions
                FROM economic_catalog GROUP BY domain
            )
            SELECT * FROM totals JOIN raw_coverage USING (domain) ORDER BY domain
        """)
        for row in stats:
            domain = row["domain"]
            row["demand_observations"] = connection.execute(
                "SELECT count(*) FROM economic_demand WHERE domain = ?", [domain],
            ).fetchall()[0][0]
            row.update(records(connection, f"""
                SELECT count(*) AS linked_rows, count(economic_id) AS linked_observations
                FROM economic_catalog_demand WHERE domain = '{domain}'
            """)[0])
        next(row for row in stats if row["domain"] == "tourism")["remapped_observations"] = connection.execute("""
            SELECT count(*) FROM economic_catalog_demand d JOIN object_map m USING (domain, entity_id)
            WHERE d.domain = 'tourism' AND d.source IN ('mct_agency_organized', 'mct_agency_received')
                AND d.economic_id IS DISTINCT FROM m.economic_id
        """).fetchall()[0][0]
        invalid = records(connection, """
            WITH c AS (SELECT * FROM economic_catalog),
            memberships AS (SELECT domain, unnest(parent_ids) AS id FROM c WHERE level = 'specific')
            SELECT (SELECT count(*) - count(DISTINCT economic_id) FROM c) AS duplicate_ids,
                   (SELECT count(*) - count(DISTINCT (domain, entity_id)) FROM object_map) AS duplicate_sources,
                   (SELECT count(*) FROM memberships m ANTI JOIN c p
                    ON m.id = p.economic_id AND p.level = 'general' AND m.domain = p.domain) AS invalid_parents,
                   (SELECT count(*) FROM c WHERE economic_id IS NULL OR name IS NULL OR trim(name) = ''
                    OR level NOT IN ('specific', 'general')
                    OR (level = 'specific' AND len(source_entity_ids) = 0)
                    OR (level = 'general' AND (len(parent_ids) > 0 OR len(source_entity_ids) > 0))) AS invalid_rows
        """)[0]
        if any(invalid.values()) or any(row["orphan_ids"] or row["raw_objects"] != row["mapped_ids"]
                or row["demand_observations"] != row["linked_observations"]
                or row["demand_observations"] != row["linked_rows"] for row in stats):
            raise ValueError((invalid, stats))
        distribution = records(connection, """
            SELECT domain, level, demand_type, count(*) AS objects
            FROM (SELECT domain, level, unnest(demand_types) AS demand_type FROM economic_catalog)
            GROUP BY ALL ORDER BY domain, level, objects DESC, demand_type
        """)
        agency_pairs = records(connection, """
            SELECT count(*) AS duplicate_resolved_agency_keys FROM (
                SELECT economic_id, source, metric, frequency, period_start, period_end
                FROM economic_catalog_demand
                WHERE source IN ('mct_agency_organized', 'mct_agency_received')
                GROUP BY ALL HAVING count(*) > 1
            )
        """)[0]
        if agency_pairs["duplicate_resolved_agency_keys"]:
            raise ValueError(agency_pairs)
        invalid.update(agency_pairs)
    return {"by_domain": stats, "integrity": invalid, "demand_distribution": distribution}


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    try:
        with pending.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(frame.columns)
            for row in frame.iter_rows():
                values = ["；".join(value) if isinstance(value, list) else value for value in row]
                writer.writerow(["'" + value if value and value[0] in "=+-@" else value for value in values])
        with pending.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if header != frame.columns or sum(1 for _ in reader) != frame.height:
                raise ValueError("导出与正式目录的字段或行数不一致")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def run(store, label_file, catalogue, evaluation, export):
    objects, audit = read_objects(store)
    print(f"读入 {len(objects):,} 个原始对象", flush=True)
    originals, supervised, attributes = supervision(store, objects, label_file)
    with threadpool_limits(limits=4):
        features = Representations(objects, originals)
        relations, cutoff, relation_report = fit_relations(features, supervised)
        predictions, attribute_report, confirmed = fit_attributes(features, attributes)
        print("关系与需求属性模型已拟合", flush=True)
        edges = retrieve_pairs(features)
        identities, keys, weights = graph_scores(features, edges, relations, cutoff)
        leader, groups = resolve_identities(objects[:originals], identities)
        communities, parents = discover_communities(objects[:originals], *collapsed_graph(leader, keys, weights),
                                                   predictions["functions"], confirmed, leader)
    print(f"全量图发现 {len(communities):,} 个广义集合，归并 {len(groups):,} 组具体对象", flush=True)
    graph_report = evaluate_graph(objects, supervised, edges, leader, groups, identities, communities, parents)
    frame = catalog_rows(objects, originals, leader, groups, communities, parents, predictions)
    catalogue.parent.mkdir(parents=True, exist_ok=True)
    evaluation.parent.mkdir(parents=True, exist_ok=True)
    pending, summary_tmp = catalogue.with_suffix(".tmp"), evaluation.with_suffix(".tmp")
    with FileLock(catalogue.with_suffix(".lock")):
        try:
            frame.write_parquet(pending, compression=store.storage["compression"])
            quality = validate_catalog(store, pending)
            summary = dict(input=audit, relations=relation_report, attributes=attribute_report, graph=graph_report,
                           catalogue=quality)
            summary_tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            if export:
                write_csv(frame, export)
            pending.replace(catalogue)
            summary_tmp.replace(evaluation)
        finally:
            pending.unlink(missing_ok=True)
            summary_tmp.unlink(missing_ok=True)
    print(json.dumps(quality["by_domain"], ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="生成并验收 Q2.1 经济对象主表")
    parser.add_argument("--labels", type=Path, default=LABELS_FILE)
    parser.add_argument("--catalogue", type=Path)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_FILE)
    parser.add_argument("--export", type=Path, help="导出带 UTF-8 BOM 的完整 CSV")
    parser.add_argument("--audit", action="store_true", help="仅验收现有主表和需求回连")
    args = parser.parse_args()
    store = EconomicStore()
    catalogue = args.catalogue or store.catalog_path
    if args.audit:
        print(json.dumps(validate_catalog(store, catalogue), ensure_ascii=False, indent=2))
    else:
        run(store, args.labels, catalogue, args.evaluation, args.export)


if __name__ == "__main__":
    main()
