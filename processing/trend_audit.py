"""Score a frozen trend publication against independently reviewed B 站 materials."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
import re
from pathlib import Path

import polars as pl

from processing.trend_corpus import ROOT, Run, group_sources, read_json, write_json
from processing.trend_semantic import normalized

CASES = Path(__file__).with_name("trend_audit_cases.json")
ACTIVE_USE = {"reuse", "participate"}
EXPLICIT = re.compile("二创|模仿|挑战|复刻|翻跳|改编|改唱|翻唱|混剪|还原")


def archived_witness_rows(run, table, ids_by_month):
    archive = run.store.data_root / "processed" / "video_quality" / "partition_removals" / table
    frames = [
        pl.scan_parquet(path).filter(pl.col("bvid").is_in(ids))
        for month, ids in sorted(ids_by_month.items())
        if (path := archive / f"{month}.parquet").is_file()
    ]
    return pl.concat(frames) if frames else pl.DataFrame(schema=run.store.schema(table)).lazy()


def load_cases(run, *, regression=False):
    stored = read_json(CASES)
    panel = {"method": stored["method"], "pairs": stored["pairs"] if regression else {},
             "cases": stored["cases" if regression else "independent_cases"]}
    witnesses = [doc for case in panel["cases"] for doc in case["witnesses"]]
    ids = {doc["bvid"] for doc in witnesses}
    host_months = sorted({doc.get("published_date", doc["date"])[:7] for doc in witnesses})
    videos = pl.concat([
        run.store.scan("videos", month=month).filter(pl.col("bvid").is_in(ids))
        for month in host_months
    ]).with_columns(run.reference()).collect(engine="streaming")
    hosts = {row["bvid"]: row for row in videos.iter_rows(named=True)}
    missing_by_month = defaultdict(set)
    for doc in witnesses:
        if doc["bvid"] not in hosts:
            missing_by_month[doc.get("published_date", doc["date"])[:7]].add(doc["bvid"])
    archived_videos = (archived_witness_rows(run, "videos", missing_by_month)
                       .with_columns(run.reference()).collect(engine="streaming"))
    archived_hosts = {row["bvid"]: row for row in archived_videos.iter_rows(named=True)}
    hosts.update(archived_hosts)
    interaction_months = sorted({doc["date"][:7] for doc in witnesses if doc["channel"] != "video"})
    messages = defaultdict(list)
    if interaction_months:
        archived_interaction_ids = defaultdict(set)
        for doc in witnesses:
            if doc["channel"] != "video" and doc["bvid"] in archived_hosts:
                archived_interaction_ids[doc["date"][:7]].add(doc["bvid"])
        interactions = pl.concat([
            *(run.store.scan("interactions", month=month).filter(pl.col("bvid").is_in(ids))
              for month in interaction_months),
            archived_witness_rows(run, "interactions", archived_interaction_ids),
        ]).collect(engine="streaming")
        for bvid, channel, text, day in interactions.iter_rows():
            if text:
                messages[bvid, channel, day].append(text)
    archive_terms = [case["archive_keyword"] for case in panel["cases"] if "archive_keyword" in case]
    archive = run.store.scan("hot_search").filter(
        pl.col("keyword").is_in(archive_terms)
    ).sort("best_rank", "date").group_by("keyword", maintain_order=True).first().collect()
    ranks = {row["keyword"]: row for row in archive.iter_rows(named=True)}
    for case in panel["cases"]:
        if case.get("archive_keyword"):
            case["archive"] = ranks[case["archive_keyword"]]
        for doc in case["witnesses"]:
            host = hosts.get(doc["bvid"])
            event_date = date.fromisoformat(doc["date"])
            if not host or not host["reference"] or host["publish_date"] > event_date:
                raise ValueError(f"验收 BV 未在保留分桶找到有效宿主：{doc['bvid']} {doc['date']}")
            video_text = "\n".join(field for field in (
                host["title"], host["description"], "\n".join(host["tags"] or []), host["topic"],
            ) if field)
            if doc["channel"] == "video":
                candidates = [video_text] if event_date == host["publish_date"] else []
            else:
                candidates = messages[doc["bvid"], doc["channel"], event_date]
            text = next((item for item in candidates if doc["quote"] in item), None)
            if text is None:
                raise ValueError(f"原始记录与保留引用不符：{doc['bvid']} {doc['date']} {doc['quote']}")
            doc.update({field: host[field] for field in ("title", "description", "tags", "publish_date")})
            doc.update(text=text, region=host["category"], candidate=case["candidate"],
                       archive_only=doc["bvid"] in archived_hosts)
    for pair, phrase in panel["pairs"].items():
        month = next(case["month"] for case in panel["cases"] if case.get("pair") == pair)
        n_titles = run.store.scan("videos", month=month).filter(
            pl.col("title").str.to_lowercase().str.contains(phrase, literal=True)
        ).select(pl.col("bvid").n_unique()).collect(engine="streaming").item()
        panel["pairs"][pair] = {"phrase": phrase, "month": month, "attention_title_bvs": n_titles}
    return panel


def formal_readback(run, confirmed):
    from processing.trend_propagation import formal_keywords

    path = ROOT / run.cfg["output"]
    frame = pl.read_parquet(path)
    if dict(frame.schema) != run.table_schema() or frame["trend_id"].n_unique() != frame.height:
        raise ValueError(f"正式表字段或标识校验失败：{path}")
    by_id = {row["trend_id"]: row for row in confirmed}
    if set(frame["trend_id"]) != set(by_id):
        raise ValueError("正式表和当轮确认记录的潮流 ID 不一致")
    for row in frame.iter_rows(named=True):
        proof = by_id[row["trend_id"]]
        rule = proof["rule"]
        expected = formal_keywords(proof)
        if (row["trend_name"] != rule["name"] or row["category"] != rule["category"]
                or str(row["start_date"]) != proof["time"]["start_date"]
                or (str(row["end_date"]) if row["end_date"] else None) != proof["time"]["end_date"]
                or not expected or row["keywords"] != expected or not proof["adoption_examples"]):
            raise ValueError(f"正式表的名称、日期、关键词或证据不一致：{row['trend_id']}")
    return frame


def identity_match(value, terms):
    text = normalized(value)
    return any(term in text for term in terms)


def candidate_trace(dispositions, terms):
    return [
        {field: row[field] for field in ("key", "name", "term", "status", "reason", "sources") if field in row}
        for row in dispositions
        if identity_match(" ".join(str(row.get(field, "")) for field in ("name", "term", "hint", "anchor")), terms)
    ]


def score_cases(panel, publication, model, context):
    from processing.trend_evidence import Rules, replay_verdict, this_candidate_source

    rules = [
        {**row["rule"], "branches": [b["terms"] for b in row["branches"]]}
        for row in publication["confirmed"]
    ]
    by_key = {row["rule"]["key"]: row for row in publication["confirmed"]}
    engine = Rules(rules, context) if rules else None
    dispositions = publication["candidate_disposition"]
    for case in panel["cases"]:
        terms = [normalized(term) for term in case["terms"]]
        yes = case["expected"] == "adoption"
        per_rule = defaultdict(set)
        witnesses = case["witnesses"]
        families = group_sources(witnesses)
        for doc in witnesses:
            doc.update(families[doc["bvid"]])
            if doc["channel"] != "video":
                doc["source_relation"] = this_candidate_source(doc)["source_relation"]
        expected = [doc for doc in witnesses if doc["expected_use"] in ACTIVE_USE]
        judged = expected if yes else witnesses
        masked = [{
            **doc,
            **{field: EXPLICIT.sub("", doc[field] or "") for field in ("candidate", "text", "title", "description")},
            "tags": [EXPLICIT.sub("", tag) for tag in doc["tags"] or []],
        } for doc in witnesses]
        matches = model.predict(witnesses)
        masked_matches = model.predict(masked)
        for doc, prediction, masked_prediction in zip(witnesses, matches, masked_matches, strict=True):
            doc["prediction"] = prediction
            doc["prediction_without_explicit_cues"] = masked_prediction
            raw, _ = engine.check(normalized(doc["text"]), doc["channel"], branch_info=True) if engine else ({}, {})
            matched = sorted(raw)
            records = [{**doc, "candidate": by_key[key]["branches"][raw[key][0]]["terms"][0]} for key in matched]
            for record in records:
                if record["channel"] != "video":
                    record["source_relation"] = this_candidate_source(record)["source_relation"]
            doc["formal_matches"] = []
            for key, record, prediction in zip(matched, records, model.predict(records), strict=True):
                rule = by_key[key]["rule"]
                verdict = replay_verdict(record, rule, prediction)
                identity = " ".join((rule["name"], rule.get("definition", ""), *(
                    term for branch in rule["branches"] for term in branch
                )))
                doc["formal_matches"].append({
                    "trend_id": by_key[key].get("trend_id", key), "name": rule["name"],
                    "branches": raw[key], "prediction": verdict,
                })
                if doc in judged and verdict["active"] and identity_match(identity, terms):
                    per_rule[key].add(doc["source_group"])
        case["classifier_active_families"] = len({
            doc["source_group"] for doc in judged if doc["prediction"]["active"]
        })
        case["group_adopted"] = case["classifier_active_families"] >= 2
        case["group_adopted_without_explicit_cues"] = len({
            doc["source_group"] for doc in judged if doc["prediction_without_explicit_cues"]["active"]
        }) >= 2
        case["catalog_ids"] = sorted(by_key[key].get("trend_id", key) for key, bvs in per_rule.items() if len(bvs) >= 2)
        trace = candidate_trace(dispositions, terms)
        case["candidate_trace"] = dict(Counter((item.get("status") or "unknown") for item in trace))
        case["trace_examples"] = trace[:5]
        case["variant_witnesses"] = [
            {"bvid": doc["bvid"], "quote": doc["quote"], "matched": (
                any(hit["prediction"]["active"] and hit["trend_id"] in case["catalog_ids"]
                    for hit in doc["formal_matches"])
            )}
            for doc in expected if doc["role"] == "variant"
        ]
    positives = [row for row in panel["cases"] if row["expected"] == "adoption"]
    negatives = [row for row in panel["cases"] if row["expected"] == "attention"]
    kept = [row for row in positives if row["catalog_ids"]]
    variants = [doc for case in kept for doc in case["variant_witnesses"]]
    controls = [doc for row in panel["cases"] for doc in row["witnesses"] if doc["role"] == "control"]
    panel["metrics"] = {
        "reuse_groups_recognized": [sum(row["group_adopted"] for row in positives), len(positives)],
        "attention_groups_rejected": [sum(not row["group_adopted"] for row in negatives), len(negatives)],
        "reuse_groups_recognized_without_explicit_cues": [
            sum(row["group_adopted_without_explicit_cues"] for row in positives), len(positives)
        ],
        "attention_groups_rejected_without_explicit_cues": [
            sum(not row["group_adopted_without_explicit_cues"] for row in negatives), len(negatives)
        ],
        "ordinary_control_texts_predicted_active": [sum(doc["prediction"]["active"] for doc in controls), len(controls)],
        "positive_groups_found_in_catalog": [len(kept), len(positives)],
        "attention_groups_matching_catalog_as_adoption": [sum(bool(row["catalog_ids"]) for row in negatives), len(negatives)],
        "positives_without_catalog_group": [row["id"] for row in positives if not row["catalog_ids"]],
        "positives_without_candidate_trace": [row["id"] for row in positives if not row["candidate_trace"] and not row["catalog_ids"]],
        "matched_variant_witnesses_in_found_groups": [sum(doc["matched"] for doc in variants), len(variants)],
    }
    return panel


def final_stratified(confirmed, dispositions):
    by_stratum = defaultdict(list)
    for row in confirmed:
        time, rule = row["time"], row["rule"]
        regions = {r for window in time["active_windows"] for r in window.get("regions", [])}
        key = (
            time["start_date"][:4], tuple(rule.get("sources", [])),
            "multi_region" if len(regions) > 1 else "one_region",
        )
        by_stratum[key].append(row)
    samples = []
    for key, rows in sorted(by_stratum.items()):
        row = min(rows, key=lambda r: hashlib.blake2s(r.get("trend_id", r["rule"]["key"]).encode(), digest_size=8).digest())
        samples.append({
            "stratum": key, "trend_id": row.get("trend_id"), "key": row["rule"]["key"], "name": row["rule"]["name"],
            "definition": row["rule"].get("definition"), "time": row["time"],
            "adoption_examples": row["adoption_examples"][:4],
            "attention_only_examples": row.get("attention_only_examples", [])[:3],
        })
    rejected = {}
    for row in dispositions:
        key, status = row["key"], row.get("status")
        if status in {"confirmed", "merged"}:
            continue
        stratum = (status, tuple(row.get("sources", [])), bool(row.get("examples")), bool(row.get("active_windows")))
        signature = hashlib.blake2s(key.encode(), digest_size=8).digest()
        if stratum not in rejected or signature < rejected[stratum][0]:
            rejected[stratum] = signature, {"key": key, **row}
    return {"formal": samples, "rejected_or_pending": [row for _, row in rejected.values()]}


def prepare(run, publication=None, use_model=None):
    from processing.trend_association import fit_use_model

    postpublication = publication is None
    if postpublication:
        publication = read_json(ROOT / run.runtime["permanent_evidence"])
    confirmed = publication["confirmed"]
    frame = formal_readback(run, confirmed) if postpublication else None
    panel = load_cases(run)
    context = run.cfg["discovery"]["evidence"]["context_chars"]
    model = use_model if use_model is not None else fit_use_model(run)
    score_cases(panel, publication, model, context)
    regression = load_cases(run, regression=True)
    score_cases(regression, publication, model, context)
    panel["historical_regression"] = regression
    panel["formal_summary"] = {
        "rows": len(confirmed),
        "read_back": frame is not None,
        "by_category": dict(Counter(row["rule"].get("category") for row in confirmed)),
        "by_year": dict(Counter(row["time"]["start_date"][:4] for row in confirmed)),
        "by_end_status": dict(Counter(row["time"].get("end_status") for row in confirmed)),
    }
    dispositions = publication["candidate_disposition"]
    panel["catalog_sample"] = final_stratified(confirmed, dispositions)
    panel["panel_role"] = "unseen_phenomena_with_reference_bvids"
    panel["signature"] = run.signature
    panel["replay_signature"] = publication.get("replay_signature")
    if not postpublication:
        write_json(run.work / "reference_results.json", panel)
    return panel


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--material-only", action="store_true")
    mode.add_argument("--before-publication", action="store_true")
    args = parser.parse_args()
    run = Run(args.preset)
    if args.material_only:
        result = load_cases(run)
        print(json.dumps({
            "groups": len(result["cases"]),
            "witnesses": sum(len(case["witnesses"]) for case in result["cases"]),
            "pairs": result["pairs"],
        }, ensure_ascii=False, default=str))
    else:
        decisions = read_json(run.work / "decisions.json") if args.before_publication else None
        result = prepare(run, publication=decisions)
        print(json.dumps({"metrics": result["metrics"], "formal_summary": result["formal_summary"]},
                         ensure_ascii=False, default=str, indent=2))
