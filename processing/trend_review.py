"""Read explicit decisions from the delivered candidate review workbook."""

from collections import defaultdict
from datetime import date

import numpy as np
import polars as pl
from openpyxl import load_workbook


APPROVED = {"热梗", "潮流"}
MERGE = "合并到其他候选"
VERDICTS = APPROVED | {MERGE, "不纳入", "暂缓判断"}
SHEETS = {
    "待判清单": ("候选编号", "候选编号", (("发现组原文", "发现组出处"), ("留出组原文", "留出组出处"))),
    "补充候选": ("记录编号", "原始记录标识", (("原文一", "出处一"), ("原文二", "出处二"))),
}


def resolve_candidate_merges(records):
    """Return the final approved display ID for each explicitly merged row."""
    resolved = {}
    for display_id, record in records.items():
        if record["verdict"] != MERGE or display_id in resolved:
            continue
        chain, seen = [], set()
        current = display_id
        while current not in resolved:
            if current in seen:
                raise ValueError(f"候选归并形成循环：{' → '.join([*chain, current])}")
            destination = records.get(current)
            if destination is None:
                raise ValueError(f"候选 {display_id} 的归并目标 {current} 不存在或未填写判断")
            verdict = destination["verdict"]
            if verdict in APPROVED:
                break
            if verdict != MERGE or not destination["target"]:
                raise ValueError(f"候选 {display_id} 的归并目标 {current} 尚未确认为热梗或潮流")
            chain.append(current)
            seen.add(current)
            current = destination["target"]
        root = resolved.get(current, current)
        resolved.update((member, root) for member in chain)
    return resolved


def read_candidate_review(path):
    """Read the filled decisions and their original candidate IDs."""
    workbook = load_workbook(path, read_only=True, keep_links=False)
    records, seen = {}, {}
    try:
        for name, (display_col, source_col, evidence_cols) in SHEETS.items():
            if name not in workbook.sheetnames:
                raise ValueError(f"工作簿缺少「{name}」工作表")
            rows = workbook[name].iter_rows(min_row=6, values_only=True)
            header = next(rows, ())
            required = {display_col, source_col, "你的判断", "并入候选编号", "备注",
                        *(label for pair in evidence_cols for label in pair)}
            irregular = sorted(label for label in required if header.count(label) != 1)
            if irregular:
                raise ValueError(f"「{name}」第 6 行缺少或重复表头：{'、'.join(irregular)}")
            columns = {label: header.index(label) for label in required}
            for number, row in enumerate(rows, 7):
                def cell(label):
                    index = columns[label]
                    value = row[index] if index < len(row) else None
                    return "" if value is None else str(value)

                where = f"「{name}」第 {number} 行"
                display_id, verdict = cell(display_col).strip(), cell("你的判断")
                if display_id:
                    if display_id in seen:
                        raise ValueError(f"{where}的编号 {display_id} 已在{seen[display_id]}出现")
                    seen[display_id] = where
                if not verdict.strip():
                    continue
                if not display_id:
                    raise ValueError(f"{where}已填写判断，但缺少{display_col}")
                if verdict not in VERDICTS:
                    raise ValueError(f"{where}的判断值无效：{verdict!r}")
                source_key = cell(source_col)
                if not source_key.strip():
                    raise ValueError(f"{where}已填写判断，但缺少{source_col}")
                target = cell("并入候选编号").strip()
                if verdict == MERGE and not target:
                    raise ValueError(f"{where}选择了归并，但未填写并入候选编号")
                if verdict != MERGE and target:
                    raise ValueError(f"{where}仅在选择归并时填写并入候选编号")
                evidence = []
                for text_col, source_ref_col in evidence_cols:
                    text, source = cell(text_col), cell(source_ref_col)
                    if text.strip() or source.strip():
                        evidence.append({"text": text, "source": source})
                records[display_id] = {
                    "source_key": source_key,
                    "verdict": verdict,
                    "target": target,
                    "note": cell("备注"),
                    "evidence": evidence,
                }
    finally:
        workbook.close()
    return records


def reviewed_catalog(run, workbook, work):
    from processing.trend_corpus import ROOT, read_json
    from processing.trend_evidence import json_array_records
    from processing.trend_propagation import grid, replay_counts, replay_families
    from processing.trend_semantic import normalized

    decisions = read_candidate_review(workbook)
    groups = {key: [key] for key, row in decisions.items() if row["verdict"] in APPROVED}
    if not groups:
        return None
    merged = resolve_candidate_merges(decisions)
    for member, owner in merged.items():
        groups[owner].append(member)
    accepted = {key: decisions[key]["source_key"] for members in groups.values() for key in members}
    if len(set(accepted.values())) != len(accepted):
        raise ValueError("同一原始候选在工作簿中重复确认，请保留一处判断")

    spread = read_json(run.work / "propagation.json")
    checkpoint = read_json(run.work / "matched" / "signature.json")
    if spread["months"] != run.months or sorted(checkpoint["months"]) != run.months or (
        spread["replay_signature"] != checkpoint["signature"]
    ):
        raise ValueError("候选传播结果和回放档案须对应同一个完整研究期")
    keys = set(accepted.values())
    measured = {key: time for key, time in spread["candidates"].items() if key in keys and time["active_windows"]}
    rules = {row["key"]: row for row in json_array_records(run.work / "frozen_rules.json", "rules")
             if row["key"] in measured}
    routes_path = run.work / "review_routes.json"
    supplementary = {}
    if missing := keys - rules.keys():
        if routes_path.exists():
            supplementary = {key: row for key, row in read_json(routes_path).items() if key in missing}
        if unresolved := missing - supplementary.keys():
            raise ValueError("以下已确认候选还缺传播档案：" + "、".join(sorted(unresolved)))
        rules.update(supplementary)

    replay_groups = {accepted[root]: [accepted[item] for item in members]
                     for root, members in groups.items() if len(members) > 1 or accepted[root] in supplementary}
    standalone = [accepted[root] for root in groups if accepted[root] not in replay_groups]
    families = replay_families(run)
    frames = []
    if standalone:
        branches = [(key, i) for key in standalone for i in range(len(rules[key]["branches"]))]
        counts, _, _ = replay_counts(run, branches, families, complete_keys=standalone)
        frames.append(counts)
    combined_rules, combined_time = {}, {}
    if replay_groups:
        counts, combined_rules, classified = reviewed_groups(run, replay_groups, rules, families, work, supplementary)
        days = np.arange(np.datetime64(run.bounds[0]), np.datetime64(run.bounds[1]) + np.timedelta64(1, "D"))
        denominators = grid(run).partition_by("channel", "region", as_dict=True)
        by_key = counts.partition_by("key", as_dict=True)
        unclassified = set()
        for key, members in replay_groups.items():
            group_branches = {(member, i) for member in members for i in range(len(rules[member]["branches"]))}
            assigned = group_branches & classified
            if not assigned:
                unclassified.add(key)
            member_times = [measured[member] for member in members if member in measured]
            examples = [doc for member in members for doc in supplementary.get(member, {}).get("examples", ())]
            combined_time[key] = combined_lifecycle(run, key, by_key.get((key,), counts.clear()), denominators,
                                                    days, member_times, examples, bool(assigned))
            combined_time[key]["classified_branches"] = len(assigned)
            combined_time[key]["total_branches"] = len(group_branches)
        frames.append(counts.lazy().with_columns(
            pl.when(pl.col("key").is_in(sorted(unclassified))).then(None).otherwise(pl.col(field)).alias(field)
            for field in ("active_c", "independent_c")
        ))
    catalogue = []
    for root, members in groups.items():
        key = accepted[root]
        rule = {**rules[key], **combined_rules.get(key, {})}
        rule.setdefault("status", "candidate")
        rule["category"] = rule.get("category") or ("网络表达" if decisions[root]["verdict"] == "热梗" else "独立参与")
        time = combined_time[key] if key in combined_time else measured[key]
        evidence = [row for member in members for row in decisions[member]["evidence"]]
        if not evidence:
            evidence = [doc for member in members for doc in supplementary.get(accepted[member], {}).get("examples", ())]
        branch_roles = rule.get("branch_roles", ())
        branches = [{"branch_index": i, "terms": terms,
                     "role": branch_roles[i] if i < len(branch_roles) else ("primary" if i == 0 else "variant")}
                    for i, terms in enumerate(rule["branches"])]
        catalogue.append({"rule": rule, "time": time, "branches": branches, "adoption_examples": evidence,
                          "member_candidate_keys": [accepted[item] for item in members], "reviewer_category": decisions[root]["verdict"],
                          "heldout_description": {"method": "workbook_confirmation"}})

    selected_names = {normalized(row["rule"]["name"]) for row in catalogue}
    selected_by_key = {row["rule"]["key"]: row for row in catalogue}
    declined = {row["source_key"] for row in decisions.values() if row["verdict"] == "不纳入"}
    previous = ROOT / run.runtime["permanent_evidence"]
    if previous.is_file():
        for old in json_array_records(previous, "confirmed"):
            key = old["rule"]["key"]
            if key in selected_by_key:
                selected_by_key[key]["prior_trend_id"] = old["trend_id"]
                if "rule_first_available_at" in old:
                    selected_by_key[key]["rule_first_available_at"] = old["rule_first_available_at"]
            if key not in keys | declined and normalized(old["rule"]["name"]) not in selected_names:
                catalogue.append({**old, "carried_forward_reviewed": True})
    dispositions = [{"key": row["source_key"], "status": row["verdict"], "note": row["note"],
                     **({"target": accepted[merged[display]]} if display in merged else {})}
                    for display, row in decisions.items()]
    study = {"months": run.months, "signature": run.signature, "replay_signature": spread["replay_signature"],
             "generation_method": "workbook_confirmation", "review_workbook": workbook.name,
             "confirmed": catalogue, "candidate_disposition": dispositions}
    return study, pl.concat(frames)


def combined_lifecycle(run, key, counts, denominators, days, member_times, examples, classified):
    from processing.trend_propagation import estimate_windows

    measured = (estimate_windows(run, key, counts, denominators, days, int(days[0].astype(int))) if classified
                else {"key": key, "active_windows": [], "reason": "occurrence_assignment_pending"})
    if measured["active_windows"]:
        return measured
    if not counts.is_empty():
        series = counts.group_by("date").agg(pl.col("c").sum()).sort("date")
        measured["observed_attention"] = {"first_date": str(series["date"][0]), "last_date": str(series["date"][-1]),
                                         "peak_date": str(series["date"][series["c"].arg_max()]),
                                         "peak_carrier_bvid_days": int(series["c"].max())}
    if member_times:
        start = min(time["start_date"] for time in member_times)
        measured["member_windows"] = [{"key": time["key"], "windows": time["active_windows"]} for time in member_times]
        basis = "member_windows"
    else:
        start = min(row["date"] for row in examples)
        basis = "first_archived_example"
    return {**measured, "start_date": start, "start_basis": basis, "end_date": None,
            "end_status": "followup_inconclusive"}


def supplemental_adoptions(run, supplementary):
    from copy import copy

    from processing.trend_corpus import read_json
    from processing.trend_propagation import replay_families, with_source_root

    by_archive = defaultdict(list)
    for key, rule in supplementary.items():
        for index, bindings in enumerate(rule.get("adoption_bindings", ())):
            for binding in bindings:
                by_archive[rule["occurrence_archive"]].append((binding["key"], binding["branch"], key, index))
    families, adoptions, classified = [], [], set()
    for archive_name, bindings in by_archive.items():
        archive_path = run.base / archive_name
        events_path = archive_path / "adopted.parquet"
        if not events_path.is_file():
            continue
        manifest = read_json(archive_path / "manifest.json")
        complete = set(manifest.get("completed_keys", ()))
        selected = [binding for binding in bindings if binding[0] in complete]
        if not selected:
            continue
        classified.update((key, index) for _, _, key, index in selected)
        scope = pl.DataFrame(selected, schema={"key": pl.String, "branch": pl.Int64, "review_key": pl.String,
                                                "review_branch": pl.Int64}, orient="row").lazy()
        archive = copy(run)
        archive.work = archive_path / manifest.get("replay_work", ".")
        family_rows, roots = replay_families(archive)

        def map_to_review(rows):
            return (with_source_root(rows, roots).join(scope, on=["key", "branch"], how="inner")
                    .with_columns(pl.col("review_key").alias("key"), pl.col("review_branch").alias("branch"))
                    .drop("review_key", "review_branch"))

        families.append(map_to_review(family_rows))
        adoptions.append(map_to_review(pl.scan_parquet(events_path)))
    return families, adoptions, classified


def reviewed_groups(run, groups, rules, source_families, work, supplementary):
    from processing.trend_corpus import DEPTH_STRATUM
    from processing.trend_evidence import CHANNELS, Rules, replay
    from processing.trend_propagation import replay_count_frames, with_source_root

    compiled, bindings = {}, []
    for root, members in groups.items():
        channels = defaultdict(set)
        branch_indices, roles = {}, {}
        for member in members:
            rule = rules[member]
            allowed = set(rule.get("channels") or CHANNELS)
            for i, terms in enumerate(rule["branches"]):
                channel = allowed.intersection(rule["branch_channels"][i]) if "branch_channels" in rule else allowed
                if not channel:
                    continue
                signature = tuple(terms)
                index = branch_indices.setdefault(signature, len(branch_indices))
                channels[signature].update(channel)
                branch_roles = rule.get("branch_roles", ())
                role = branch_roles[i] if i < len(branch_roles) else "variant"
                roles.setdefault(signature, role if member == root or role != "primary" else "variant")
                bindings.append((member, i, root, index))
        compiled[root] = {"key": root, "branches": list(map(list, branch_indices)),
                          "branch_channels": [sorted(channels[terms]) for terms in branch_indices],
                          "branch_roles": [roles[terms] for terms in branch_indices]}

    mapping = pl.DataFrame(bindings, schema={"key": pl.String, "branch": pl.Int64, "root": pl.String,
                                           "root_branch": pl.Int64}, orient="row").lazy()
    archive_paths = [run.work / "matched" / f"{month}.branches.parquet" for month in run.months]
    # The original replay stores every matching BV/day for multi-branch rules.
    reusable = {root for root, members in groups.items()
                if all(member not in supplementary and len(rules[member]["branches"]) > 1 for member in members)}
    if reusable and not all(path.is_file() for path in archive_paths):
        reusable.clear()
    raw_parts = []
    if reusable:
        scope = mapping.filter(pl.col("root").is_in(sorted(reusable))).with_columns(pl.col("branch").cast(pl.Int32))
        members = sorted({member for root in reusable for member in groups[root]})
        for path in archive_paths:
            raw_parts.append(
                pl.scan_parquet(path).filter(pl.col("key").is_in(members))
                .join(scope, on=["key", "branch"], how="inner")
                .group_by("root", *DEPTH_STRATUM).agg(pl.col("bvid").n_unique().cast(pl.UInt64).alias("c"))
                .rename({"root": "key"}).collect(engine="streaming").lazy()
            )
    fresh = [rule for key, rule in compiled.items() if key not in reusable]
    if fresh:
        matcher = Rules([{**rule, "classification_fraction": dict.fromkeys(CHANNELS, 0)} for rule in fresh],
                        run.cfg["discovery"]["evidence"]["context_chars"])
        for month in run.months:
            replay(run, month, matcher, None, output_folder=work)
            for suffix in (".branches.parquet", ".families.parquet", ".adopted.parquet", ".json.gz"):
                (work / f"{month}{suffix}").unlink()
        raw_parts.append(pl.scan_parquet([work / f"{month}.parquet" for month in run.months]))
    raw = pl.concat(raw_parts)
    families, source_roots = source_families
    events = pl.scan_parquet([run.work / "matched" / f"{month}.adopted.parquet" for month in run.months])

    def remap(rows):
        rows = (rows.join(mapping, on=["key", "branch"], how="inner")
                .with_columns(pl.col("root").alias("key"), pl.col("root_branch").alias("branch"))
                .drop("root", "root_branch"))
        return with_source_root(rows, source_roots)

    supplemental_families, supplemental_events, classified = supplemental_adoptions(run, supplementary)
    classified.update((member, index) for members in groups.values() for member in members
                      if member not in supplementary for index in range(len(rules[member]["branches"])))
    fields = ["key", *DEPTH_STRATUM, "bvid", "source_group", "branch"]
    adoption = remap(pl.concat([rows.select(fields) for rows in [events, *supplemental_events]])).unique()
    family_rows = remap(pl.concat([rows.select(fields) for rows in [families, *supplemental_families]]))
    counts, _, _ = replay_count_frames(raw, family_rows, adoption)
    return counts.collect(engine="streaming"), compiled, classified
