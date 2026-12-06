"""Inspect independent reference texts after all discovery and validation rules are frozen."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import re

import polars as pl

from processing.trend_corpus import ROOT, Run, normalize, read_json, write_json, write_parquet
from processing.trend_evidence import Rules, diverse_docs, get_examples, rows_for_run
from processing.trend_lexical import admissible
from processing.trend_semantic import normalized, word_tokens


def archive_probes(run):
    source = run.cfg["inputs"]["hot_search"]
    data = (
        run.store.scan(source["table"]).filter(pl.col("best_rank").is_not_null())
        .with_columns(
            normalize(pl.col("keyword")).str.strip_chars().alias("term"),
            pl.col("date").dt.year().alias("year"), pl.col("date").dt.quarter().alias("quarter"),
        )
        .filter(pl.col("term").str.len_chars().is_between(3, 45))
        .group_by("year", "quarter", "term").agg(
            pl.len().alias("archived_days"), pl.col("best_rank").min(),
            pl.col("date").sort_by("best_rank", "date").first().alias("archive_date"),
        )
        .sort(["year", "quarter", "best_rank", "archived_days", "term"],
              descending=[False, False, False, True, False])
        .group_by("year", "quarter", maintain_order=True).head(6)
        .collect(engine="streaming")
    )
    return data.to_dicts()



def fold_mask():
    # Compare old and new using the subset held out of their respective development samples.
    return pl.col("reference") & ((pl.col("bvid").hash(seed=42) % 10) < 2)


def archive_contexts(run):
    index = defaultdict(list)
    for probe in archive_probes(run):
        index[probe["archive_date"].strftime("%Y-%m")].append(probe)
    path = run.work / "audit"
    observations = []
    for month, cases in sorted(index.items()):
        target = path / f"{month}.parquet"
        terms = sorted({row["term"] for row in cases})
        if not target.exists():
            partitions = []
            for batch in rows_for_run(run, month):
                found = (
                    batch.filter(fold_mask()).select("date", "bvid", "region", "channel", "text")
                    .with_columns(normalize(pl.col("text")).str.extract_many(terms, overlapping=True)
                                  .list.unique().alias("term"))
                    .filter(pl.col("term").list.len() > 0).explode("term")
                    .with_columns(pl.struct("bvid", "term").hash(seed=921).alias("order"))
                    .group_by("term").agg(pl.struct("bvid", "date", "region", "channel", "text", "order")
                                          .bottom_k_by("order", k=12).alias("records"))
                )
                partitions.append(found)
            frame = (pl.concat(partitions).explode("records").unnest("records").sort("order")
                     .unique(subset=["term", "bvid"], maintain_order=True).group_by("term", maintain_order=True).head(12))
            write_parquet(target, frame)
        frame = pl.read_parquet(target)
        for probe in cases:
            term = probe["term"]
            examples = diverse_docs(frame.filter(pl.col("term") == term).to_dicts(), 7, term=term)
            observ = {**probe, "source": "archive", "id": f"H-{month}-{term}",
                      "hint": term, "examples": examples}
            observations.append(observ)
    return observations


CONTROL_FAMILIES = {
    "常规问候与弹幕反应": r"^(?:哈哈+h*|太好看了|好听|支持|辛苦了|早上好|晚上好|来了|第一|笑死|泪目|[6！! ]{3,})[。！!~]*$",
    "平台活动文案": r"活动规则|活动时间|投稿规则|活动详情|投稿瓜分|创作激励|点击参与活动",
    "常规作品讨论": r"第[一二三四五六七八九十0-9]+[集话]剧情|全剧情流程|关卡攻略|章节攻略|版本更新内容",
    "稳定投稿惯例": r"日常打卡|今日打卡|本周周常|每日任务|录播存档|直播回放",
}
CREATIVE = re.compile(r"梗的由来|是什么梗|模仿|二创|翻跳|新玩法|改编|整活|空耳|仿妆|同款|鬼畜|复刻|谐音|打卡")


def corpus_reference(run):
    expressions, controls = defaultdict(list), defaultdict(list)
    for month in run.months:
        rows = (pl.read_parquet(run.corpus / f"{month}.reference.parquet")
                .filter((pl.col("bvid").hash(seed=42) % 10) < 2).to_dicts())
        for row in rows:
            text = normalized(row["text"])
            year = month[:4]
            for kind, expression in CONTROL_FAMILIES.items():
                if re.search(expression, text[:150]):
                    controls[year, kind].append(row)
            if not CREATIVE.search(text[:160]):
                continue
            detail = text.split("\n", 1)[0][:95]
            pieces = re.findall(r"[「“『《【]([^】》』”」]{2,20})[】》』”」]", detail)
            pieces.extend(word for word in word_tokens(detail) if 3 <= len(word) <= 12)
            for term in set(pieces):
                if admissible(term) and not CREATIVE.fullmatch(term):
                    expressions[year, term].append(row)
    candidate_cases, by_year = [], defaultdict(list)
    for (year, term), records in expressions.items():
        witnesses = diverse_docs(records, 8, term=term)
        if len(witnesses) >= 2:
            # Evidence comes from two different BV and texts, with a stable
            # randomized ordering independent of either catalog's match.
            by_year[year].append((hashlib.blake2s(term.encode(), digest_size=8).digest(), term, witnesses))
    for year, content in by_year.items():
        for _, term, witnesses in sorted(content)[:12]:
            candidate_cases.append({"id": f"X-{year}-{term}", "source": "independent_corpus",
                                    "hint": term, "examples": witnesses})
    for (year, kind), rated in sorted(controls.items()):
        witnesses = diverse_docs(rated, 9)
        if witnesses:
            candidate_cases.append({"id": f"N-{year}-{kind}", "source": "ordinary_probe",
                                    "hint": kind, "examples": witnesses})
    return candidate_cases


def compare(reference, old, new, context, old_context=96):
    engines = {}
    for label, rules in (("old", old), ("new", new)):
        engines[label] = Rules(rules, old_context if label == "old" else context), {item["key"]: item for item in rules}
    for item in reference:
        for label, (engine, rules) in engines.items():
            evidence = defaultdict(list)
            for doc in item["examples"]:
                actual, _ = engine.check(normalized(doc["text"]), doc["channel"])
                for key in actual:
                    evidence[key].append(doc["bvid"])
            item[label] = [{"key": key, "name": rules[key]["name"], "definition": rules[key]["definition"],
                            "bvids": list(dict.fromkeys(bvids))}
                           for key, bvids in evidence.items()]
    return reference


def final_stratified(accepted):
    by_stratum, output = defaultdict(list), []
    for row in accepted:
        time, rule = row["time"], row["rule"]
        breadth = "one_region" if len(time["scopes"]) == 1 else "multiple_regions"
        by_stratum[time["start_date"][:4], breadth, rule["path"]].append(row)
    for stratum, rows in sorted(by_stratum.items()):
        rows.sort(key=lambda r: hashlib.blake2s(r["rule"]["key"].encode(), digest_size=8).digest())
        for row in rows[:2]:
            output.append({
                "key": row["rule"]["key"], "name": row["rule"]["name"],
                "definition": row["rule"]["definition"], "stratum": stratum,
                "verified_terms": [branch["terms"] for branch in row["branches"]],
                "evidence": [item for branch in row["branches"] for item in branch["support"] if item["label"] == "A"][:4],
                "controls": row["ordinary_controls"][:4],
                "time": {"start": row["time"]["start_date"], "end": row["time"]["end_date"], "scopes": row["time"]["scopes"]},
            })
    return output


def reference_source(run):
    path = run.work / "reference_source.json"
    if path.exists():
        return read_json(path)
    archives = archive_contexts(run)
    outside = corpus_reference(run)
    payload = {"cases": archives + outside, "archive_probes": len(archives), "other_probes": len(outside)}
    write_json(path, payload)
    print(f"Independent reference material: {len(archives)} archive and {len(outside)} other probes", flush=True)
    return payload


def prepare(run):
    dest = run.work / "reference_candidates.json"
    if dest.exists():
        return read_json(dest)
    current = read_json(run.work / "decisions.json")
    previous = read_json(ROOT / run.runtime["permanent_evidence"])
    new = [{**item["rule"], "branches": [b["terms"] for b in item["branches"]]} for item in current["confirmed"]]
    old = [item["rule"] for item in previous.get("confirmed", []) if item["rule"].get("branches")]
    source = reference_source(run)
    cases = compare(source["cases"], old, new, run.cfg["discovery"]["evidence"]["context_chars"])
    payload = {"cases": cases, "stratified_output": final_stratified(current["confirmed"]),
               "old_archive_misses": previous.get("archive_check", {}).get("misses_found", [])}
    write_json(dest, payload)
    print(f"Independent comparison: {source['archive_probes']} archive, {source['other_probes']} other probes, "
          f"{len(payload['stratified_output'])} catalog rows sampled", flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    parser.add_argument("--material-only", action="store_true")
    args = parser.parse_args()
    (reference_source if args.material_only else prepare)(Run(args.preset))
