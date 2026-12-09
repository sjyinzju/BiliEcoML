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
INDEPENDENT_SUPPLEMENT = CASES.with_name("trend_audit_supplement.json")
ACTIVE_USE = {"reuse", "participate"}
EXPLICIT = re.compile("二创|模仿|挑战|复刻|翻跳|改编|改唱|翻唱|混剪|还原")
CATALOG_SAMPLE_SIZE = 60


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
    if not regression:
        supplement = read_json(INDEPENDENT_SUPPLEMENT)
        panel["supplement_method"] = supplement["method"]
        panel["cases"].extend(supplement["independent_cases"])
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


def candidate_traces(dispositions, cases):
    from processing.trend_lexical import make_automaton

    by_term = defaultdict(set)
    for case in cases:
        for term in case["terms"]:
            by_term[normalized(term)].add(case["id"])
    matcher = make_automaton(list(by_term))
    identity_fields = ("name", "term", "hint", "anchor", "terms")
    traces = defaultdict(list)
    for row in dispositions:
        value = normalized(" ".join(str(row[field]) for field in identity_fields if field in row))
        matched = {case_id for _, (_, term) in matcher.iter(value) for case_id in by_term[term]}
        if matched:
            trace = {field: row[field] for field in (
                "key", "name", "term", "terms", "status", "reason", "sources", "target"
            ) if field in row}
            for case_id in matched:
                traces[case_id].append(trace)
    return traces


def motif_original(doc):
    return {field: doc.get(field) or "" for field in ("channel", "title", "text", "description")}


def motif_prototypes(row, reserved):
    originals = {}
    for branch in row["branches"]:
        for doc in branch.get("examples", ()):
            if (doc.get("cohort") == "discovery" and doc.get("motif_use") and doc["bvid"] not in reserved):
                originals.setdefault(doc.get("source_group") or doc["bvid"], motif_original(doc))
    return list(originals.values())[:3]


def semantic_motif_index(prototypes, encoder):
    sources = [(key, doc) for key, docs in prototypes.items() for doc in docs]

    def passage(doc):
        return "\n".join(dict.fromkeys(doc[field] for field in ("text", "title", "description") if doc.get(field)))[:640]

    catalog = None

    def retrieve(witnesses, raw):
        nonlocal catalog
        unmatched = [i for i, hits in enumerate(raw) if not (prototypes.keys() & hits.keys())]
        if not unmatched or not sources:
            return
        if catalog is None:
            catalog = encoder.encode([passage(doc) for _, doc in sources])
        queries = encoder.encode([passage(witnesses[i]) for i in unmatched])
        for index, similarities in zip(unmatched, queries @ catalog.T, strict=True):
            nearest = {}
            for (key, _), similarity in zip(sources, similarities, strict=True):
                nearest[key] = max(nearest.get(key, -1.), float(similarity))
            for key in sorted(nearest, key=lambda key: (-nearest[key], key))[:3]:
                yield index, key

    return retrieve


def motif_predictions(key, rule, prototypes, members, witnesses, judge):
    from processing.trend_motif import adoption_witnesses

    positions = sorted(members)
    docs = [witnesses[index] for index in positions]
    packet_id = hashlib.blake2s(
        repr((key, [(doc["bvid"], doc["channel"], doc["date"], doc["text"]) for doc in docs])).encode(),
        digest_size=12,
    ).hexdigest()
    packet = {"id": packet_id, "motif": rule["definition"], "prototypes": prototypes,
              "passages": [motif_original(doc) for doc in docs]}
    result = judge(packet)
    if result["id"] != packet_id:
        raise ValueError("独立验收的模型判断与原文批次不一致")
    adopted = (dict(zip(result["adoption_ids"], adoption_witnesses(packet, result), strict=True))
               if result["relation"] == "same_cultural_use" else {})
    observations = {doc["id"]: doc for doc in result["observations"]}
    predictions = {}
    for index, position in enumerate(positions, 1):
        observation = observations.get(index, {})
        use = adopted.get(index, {}).get("motif_use", {})
        active = bool(use.get("quote"))
        predictions[position] = {"active": active, "label": "adoption" if active else observation.get("role", "unclear"),
                                 "method": "motif_model", "use_evidence": use.get("action"),
                                 "quote": use.get("quote"), "form_kind": use.get("form_kind")}
        if result.get("inference_error"):
            predictions[position]["inference_error"] = result["inference_error"]
    return predictions


def score_cases(panel, publication, model, context, *, motif_judge=None, motif_encoder=None):
    from processing.trend_evidence import Rules, predict_replay_adoption, representative_cue, this_candidate_source
    from processing.trend_motif import judge_packet
    from processing.trend_propagation import formal_keywords

    rules, identities, catalog_keywords = [], {}, {}
    by_key = {row["rule"]["key"]: row for row in publication["confirmed"]}
    reserved = {doc["bvid"] for case in panel["cases"] for doc in case["witnesses"]}
    prototypes = {key: motif_prototypes(row, reserved) for key, row in by_key.items()
                  if row.get("heldout_description", {}).get("method") == "motif_model"}
    for row in publication["confirmed"]:
        approved = row["branches"]
        rule = {**row["rule"], "branches": [item["terms"] for item in approved]}
        if "branch_channels" in rule:
            rule["branch_channels"] = [rule["branch_channels"][item["branch_index"]] for item in approved]
        rules.append(rule)
        identities[rule["key"]] = " ".join((
            rule["name"],
            (rule.get("definition") or "") if rule["key"] in prototypes else "",
            *(term for branch in rule["branches"] for term in branch),
            *(alias["text"] for alias in row.get("attested_aliases", ())),
        ))
        catalog_keywords[row.get("trend_id", rule["key"])] = normalized(" ".join(formal_keywords(row)))
    replay_rules = {key: row["rule"] for key, row in by_key.items()}
    judge = motif_judge if motif_judge is not None else judge_packet
    retrieve = semantic_motif_index(prototypes, motif_encoder) if motif_encoder is not None else None
    engine = Rules(rules, context) if rules else None
    traces = candidate_traces(publication["candidate_disposition"], panel["cases"])
    for case in panel["cases"]:
        terms = [normalized(term) for term in case["terms"]]
        yes = case["expected"] == "adoption"
        retrieved = defaultdict(set)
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
        raw = [engine.check(normalized(doc["text"]), doc["channel"], branch_info=True)[0]
               if engine else {} for doc in witnesses]
        routes = defaultdict(set)
        for position, hits in enumerate(raw):
            for key in prototypes.keys() & hits.keys():
                routes[key].add(position)
        semantic = defaultdict(set)
        if retrieve is not None:
            for position, key in retrieve(witnesses, raw):
                semantic[position].add(key)
                routes[key].add(position)
        motif_results = {key: motif_predictions(key, replay_rules[key], prototypes[key], positions, witnesses, judge)
                         for key, positions in sorted(routes.items())}
        if motif_results:
            case["motif_comparisons"] = {"packets": len(motif_results),
                                         "inference_errors": sum(
                                             any(doc.get("inference_error") for doc in docs.values())
                                             for docs in motif_results.values())}
        matches = model.predict(witnesses)
        masked_matches = model.predict(masked)
        for position, (doc, prediction, masked_prediction) in enumerate(
            zip(witnesses, matches, masked_matches, strict=True)
        ):
            doc["prediction"] = prediction
            doc["prediction_without_explicit_cues"] = masked_prediction
            hits = raw[position]
            matched = [(key, by_key[key]["branches"][index]) for key in sorted(hits) for index in sorted(hits[key])]
            records = [{**doc, "key": key, "branch": branch["branch_index"],
                        "candidate": representative_cue(branch["terms"])} for key, branch in matched if key not in prototypes]
            for record in records:
                if record["channel"] != "video":
                    record["source_relation"] = this_candidate_source(record)["source_relation"]
            doc["formal_matches"] = []
            legacy = iter(predict_replay_adoption(model, records, replay_rules))
            for key, branch in [*matched, *((key, None) for key in sorted(semantic[position]))]:
                rule = replay_rules[key]
                verdict = motif_results[key][position] if key in prototypes else next(legacy)
                branch_index = branch["branch_index"] if branch is not None else None
                branch_roles = rule.get("branch_roles")
                role = (branch.get("role") or (branch_roles[branch_index] if branch_roles else
                        "primary" if branch_index == 0 else "variant")) if branch is not None else None
                expected_identity = identity_match(identities[key], terms) or (key in prototypes and verdict["active"])
                doc["formal_matches"].append({
                    "trend_id": by_key[key].get("trend_id", key), "name": rule["name"],
                    "branch_index": branch_index, "role": role, "terms": branch["terms"] if branch is not None else [],
                    "retrieval": "literal" if branch is not None else "semantic",
                    "prediction": verdict, "expected_identity": expected_identity,
                })
                if doc in judged and expected_identity:
                    retrieved[key].add(doc["source_group"])
                    if verdict["active"]:
                        per_rule[key].add(doc["source_group"])
        case["classifier_active_families"] = len({
            doc["source_group"] for doc in judged if doc["prediction"]["active"]
        })
        case["group_adopted"] = case["classifier_active_families"] >= 2
        case["group_adopted_without_explicit_cues"] = len({
            doc["source_group"] for doc in judged if doc["prediction_without_explicit_cues"]["active"]
        }) >= 2
        case["retrieved_ids"] = sorted(by_key[key].get("trend_id", key) for key, families in retrieved.items()
                                       if len(families) >= 2)
        case["catalog_ids"] = sorted(by_key[key].get("trend_id", key) for key, families in per_rule.items()
                                     if len(families) >= 2)
        case["missing_related_terms"] = [
            term for term in case.get("related_terms", ())
            if not any(normalized(term) in catalog_keywords[trend_id] for trend_id in case["catalog_ids"])
        ]
        trace = traces[case["id"]]
        case["candidate_trace"] = dict(Counter((item.get("status") or "unknown") for item in trace))
        case["trace_examples"] = trace[:5]
        variant_witnesses = []
        for doc in expected:
            if doc["role"] not in {"variant", "derivative"}:
                continue
            uses = [hit for hit in doc["formal_matches"]
                    if hit["prediction"]["active"] and hit["trend_id"] in case["catalog_ids"]]
            roles = {hit["role"] for hit in uses if hit["role"]}
            variant_witnesses.append({"bvid": doc["bvid"], "quote": doc["quote"], "role": doc["role"],
                                      "matched": bool(uses), "matched_roles": sorted(roles)})
        case["variant_witnesses"] = variant_witnesses
    positives = [row for row in panel["cases"] if row["expected"] == "adoption"]
    negatives = [row for row in panel["cases"] if row["expected"] == "attention"]
    kept = [row for row in positives if row["catalog_ids"]]
    variants = [doc for case in kept for doc in case["variant_witnesses"] if doc["role"] == "variant"]
    extensions = [doc for case in positives for doc in case["variant_witnesses"] if doc["role"] == "derivative"]
    controls = [doc for row in panel["cases"] for doc in row["witnesses"] if doc["role"] == "control"]
    catalog_phenomena = defaultdict(list)
    for case in positives:
        for trend_id in case["catalog_ids"]:
            catalog_phenomena[trend_id].append(case["id"])
    correctly_grouped = sum(
        len(row["catalog_ids"]) == 1 and len(catalog_phenomena[row["catalog_ids"][0]]) == 1
        for row in kept
    )
    panel["metrics"] = {
        "correctly_grouped_positive_phenomena": [correctly_grouped, len(positives)],
        "reuse_groups_recognized": [sum(row["group_adopted"] for row in positives), len(positives)],
        "attention_groups_rejected": [sum(not row["group_adopted"] for row in negatives), len(negatives)],
        "reuse_groups_recognized_without_explicit_cues": [
            sum(row["group_adopted_without_explicit_cues"] for row in positives), len(positives)
        ],
        "attention_groups_rejected_without_explicit_cues": [
            sum(not row["group_adopted_without_explicit_cues"] for row in negatives), len(negatives)
        ],
        "ordinary_control_texts_predicted_active": [sum(doc["prediction"]["active"] for doc in controls), len(controls)],
        "positive_groups_with_candidate_trace": [sum(bool(row["candidate_trace"]) for row in positives), len(positives)],
        "positive_groups_retrieved_by_published_rules": [
            sum(bool(row["retrieved_ids"]) for row in positives), len(positives)
        ],
        "positive_groups_found_in_catalog": [len(kept), len(positives)],
        "positive_groups_split_across_catalog_ids": [sum(len(row["catalog_ids"]) > 1 for row in positives), len(positives)],
        "catalog_ids_merging_distinct_positive_groups": {
            trend_id: groups for trend_id, groups in catalog_phenomena.items() if len(groups) > 1
        },
        "missing_related_terms": {row["id"]: row["missing_related_terms"] for row in positives
                                  if row["missing_related_terms"]},
        "attention_groups_matching_catalog_as_adoption": [sum(bool(row["catalog_ids"]) for row in negatives), len(negatives)],
        "ordinary_controls_matching_catalog_as_adoption": [
            sum(any(hit["expected_identity"] and hit["prediction"]["active"] for hit in doc["formal_matches"])
                for doc in controls), len(controls)
        ],
        "positives_without_catalog_group": [row["id"] for row in positives if not row["catalog_ids"]],
        "positives_without_candidate_trace": [row["id"] for row in positives if not row["candidate_trace"] and not row["catalog_ids"]],
        "matched_variant_witnesses_in_found_groups": [sum(doc["matched"] for doc in variants), len(variants)],
        "matched_derivative_witnesses_on_derivative_branch": [
            sum("derivative" in doc["matched_roles"] for doc in extensions), len(extensions)
        ],
    }
    return panel


def final_stratified(confirmed, dispositions):
    population = []
    for row in confirmed:
        time, rule = row["time"], row["rule"]
        windows = time["active_windows"]
        regions = {r for window in windows for r in window.get("regions", [])}
        support = max(window.get("corroborated_holdout_families", window.get("holdout_families", 0))
                      for window in windows)
        stratum = (
            time["start_date"][:4], rule.get("category") or "",
            0 if support <= 2 else 1 if support <= 5 else 2,
            tuple(sorted(rule.get("sources", ()))), len(regions) > 1,
        )
        signature = hashlib.blake2s(rule["key"].encode(), digest_size=8).digest()
        population.append((stratum, signature, row))
    population.sort(key=lambda item: item[:2])
    size = min(CATALOG_SAMPLE_SIZE, len(population))
    samples = []
    for i in range(size):
        stratum, _, row = population[(2 * i + 1) * len(population) // (2 * size)]
        rule = row["rule"]
        samples.append({
            "stratum": stratum, "trend_id": row.get("trend_id"), "key": rule["key"], "name": rule["name"],
            "definition": rule.get("definition"), "time": row["time"],
            "evidence_method": row.get("heldout_description", {}).get("method"),
            "branches": [{**{k: branch[k] for k in ("terms", "role", "branch_index") if k in branch},
                          **({"channels": rule["branch_channels"][branch["branch_index"]]}
                             if "branch_channels" in rule else {})}
                         for branch in row["branches"]],
            "adoption_examples": row["adoption_examples"][:4],
            "discovery_witnesses": row.get("heldout_description", {}).get("discovery_witnesses", [])[:4],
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
    return {"formal_population": len(population), "formal": samples,
            "rejected_or_pending": [row for _, row in rejected.values()]}


def prepare(run, publication=None, use_model=None, *, motif_input=None, motif_judge=None, motif_encoder=None):
    from processing.trend_association import fit_use_model

    postpublication = publication is None and motif_input is None
    if motif_input is not None:
        if publication is not None:
            raise ValueError("Choose an existing publication or a motif input folder")
        motif_input = Path(motif_input)
        publication = read_json(motif_input / "decisions.json")
    elif postpublication:
        publication = read_json(ROOT / run.runtime["permanent_evidence"])
    confirmed = publication["confirmed"]
    frame = formal_readback(run, confirmed) if postpublication else None
    panel = load_cases(run)
    regression = load_cases(run, regression=True)
    context = run.cfg["discovery"]["evidence"]["context_chars"]
    model = use_model if use_model is not None else fit_use_model(run)
    if motif_input is not None and motif_encoder is None:
        motif_encoder = getattr(getattr(model, "features", None), "dense", None)
    score_cases(panel, publication, model, context, motif_judge=motif_judge, motif_encoder=motif_encoder)
    score_cases(regression, publication, model, context, motif_judge=motif_judge, motif_encoder=motif_encoder)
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
        write_json((motif_input or run.work) / "reference_results.json", panel)
    return panel


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--material-only", action="store_true")
    mode.add_argument("--before-publication", action="store_true")
    mode.add_argument("--motif-input", type=Path, help="Audit an existing motif adjudication folder locally")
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
        result = prepare(run, publication=decisions, motif_input=args.motif_input)
        print(json.dumps({"metrics": result["metrics"], "formal_summary": result["formal_summary"]},
                         ensure_ascii=False, default=str, indent=2))
