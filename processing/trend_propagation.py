"""Fit discovery-only exposure baselines and validate independently timed spread."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import re
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, xlogy
from scipy.stats import beta, binom, false_discovery_control, nbinom, poisson

from processing.trend_corpus import DEPTH_STRATUM, ROOT, Run, exposures, read_json, write_json, write_parquet
from processing.trend_evidence import diverse_docs, freeze, indexes, key_text, match_files, observed_aliases, review_records, separate_copies
from processing.trend_semantic import normalized


def fitted_mean(y, exposure, group, alpha):
    totals = np.bincount(group, weights=y)
    rate = totals / np.bincount(group, weights=exposure)
    positive = rate > 0
    for _ in range(24):
        predicted = exposure * rate[group]
        denom = 1 + alpha * predicted
        gradient = np.bincount(group, weights=(y - predicted) / denom)
        curvature = np.bincount(group, weights=predicted * (1 + alpha * y) / denom**2)
        step = np.divide(gradient, curvature, out=np.zeros_like(gradient), where=positive)
        rate *= np.exp(np.clip(step, -2, 2))
        if np.max(np.abs(step)) < 1e-6:
            break
    return exposure * rate[group]


def nb_fit(y, exposure, group):
    """NB2 likelihood with log(exposure) as a fixed offset and group intercepts."""
    observations = len(y)
    active = np.bincount(group, weights=y)[group] > 0
    # Groups with all zero counts have a zero fitted mean and contribute
    # exactly zero to the profile likelihood.
    y, exposure = y[active], exposure[active]
    _, group = np.unique(group[active], return_inverse=True)
    def likelihood(log_alpha, *, keep_mean=False):
        alpha = np.exp(log_alpha)
        size = 1 / alpha
        mean = fitted_mean(y, exposure, group, alpha)
        ll = np.sum(
            gammaln(y + size) - gammaln(size) - gammaln(y + 1)
            - size * np.log1p(alpha * mean) + xlogy(y, alpha * mean / (1 + alpha * mean))
        )
        return (float(ll), mean, float(alpha)) if keep_mean else -ll

    fitted = minimize_scalar(likelihood, bounds=(-12, 8), method="bounded", options={"xatol": .08})
    log_likelihood, mean, alpha = likelihood(fitted.x, keep_mean=True)
    parameters = group.max() + 2
    expanded = np.zeros(observations, dtype=float)
    expanded[active] = mean
    return expanded, alpha, -2 * log_likelihood + parameters * np.log(observations)

def regime_column(run):
    phase = (pl.col("date") >= date.fromisoformat(run.cfg["observation"]["video_break"])).cast(pl.UInt8)
    for cutoff in run.cfg["observation"]["interaction_collection_boundaries"]:
        phase += ((pl.col("date") >= date.fromisoformat(cutoff)) & (pl.col("channel") != "video")).cast(pl.UInt8)
    return phase.alias("regime")


def grid(run):
    return (
        exposures(run).group_by("date", "region", "channel", "depth")
        .agg(
            pl.col("n").filter(~pl.col("holdout")).sum().alias("dn"),
            pl.col("n").filter(pl.col("holdout")).sum().alias("vn"),
        ).with_columns(regime_column(run)).collect(engine="streaming")
    )


def offset_fit(weekly, with_depth):
    groups = ["region", "regime"] + (["depth"] if with_depth else [])
    sample = weekly.filter(pl.col("dn") > 0)
    n = sample["dn"].to_numpy().astype(float)
    c = sample["dc"].to_numpy().astype(float)
    g = sample.select(pl.struct(groups).rank(method="dense").cast(pl.UInt32) - 1).to_series().to_numpy()
    # Give never-hit cells a small pooled prior, then estimate typical use.
    # Candidate peak weeks should not set their own normal baseline.
    smooth = np.bincount(g, weights=n)
    total = np.bincount(g, weights=c)
    pooled = total.sum() / n.sum()
    rate = (total + .3) / (smooth + .3 / max(pooled, 1e-10))
    estimate = rate[g] * n
    cap = np.maximum(estimate + 3.5 * np.sqrt(estimate + 1), 3)
    target = np.minimum(c, cap)
    target += .20 * n / smooth[g]
    predicted, alpha, bic = nb_fit(target, n, g)
    rates = sample.select(groups).with_columns(pl.Series("rate", predicted / n)).group_by(groups).agg(
        pl.col("rate").mean()
    )
    return rates, alpha, bic


def fit_channel(frame, channel):
    frame = frame.with_columns((pl.col("date").cast(pl.Int32) // 7).alias("week"))
    weekly = frame.group_by("week", "region", "regime", "depth").agg(pl.col("dc", "dn").sum())
    common = offset_fit(weekly, False)
    deep = offset_fit(weekly, True) if channel != "video" and weekly["depth"].n_unique() > 1 else None
    use_depth = bool(deep is not None and deep[2] < common[2])
    fitted, alpha, bic = deep if use_depth else common
    keys = ["region", "regime", "depth"] if use_depth else ["region", "regime"]
    # Learn from discovery only. Keep holdout exposure out of the likelihood.
    frame = frame.join(fitted, on=keys, how="inner").with_columns(
        (pl.col("rate") * pl.col("dn")).alias("dm"),
        (pl.col("rate") * pl.col("vn")).alias("vm"),
    ).with_columns(
        (pl.col("dm") + alpha * pl.col("dm").pow(2)).alias("dv"),
        (pl.col("vm") + alpha * pl.col("vm").pow(2)).alias("vv"),
    )
    return frame, {"channel": channel, "depth_control": use_depth, "alpha": alpha, "bic": bic,
                   "bic_without_depth": common[2]}


def survival(values, means, variances):
    values, means, variances = np.broadcast_arrays(np.asarray(values), np.asarray(means), np.asarray(variances))
    probs = poisson.sf(values - 1, means)
    use_nb = (variances > means + 1e-12) & (means > 0.)
    if use_nb.any():
        extra = variances[use_nb] - means[use_nb]
        size = means[use_nb] ** 2 / extra
        probs[use_nb] = nbinom.sf(values[use_nb] - 1, size, size / (size + means[use_nb]))
    return probs


SERIES = ("dc", "vc", "dn", "vn", "dm", "vm", "dv", "vv")


def calendar(frame, days, origin):
    by_day = frame.group_by("date").agg(
        pl.col("regime").first(), pl.col(*SERIES).sum()
    ).with_columns((pl.col("date").cast(pl.Int32) - origin).alias("offset"))
    offsets = by_day["offset"].to_numpy()
    series = {k: np.zeros(len(days), dtype=float) for k in SERIES}
    for key, values in series.items():
        values[offsets] = by_day[key].to_numpy()
    regime = np.full(len(days), -1, dtype=np.int16)
    regime[offsets] = by_day["regime"].to_numpy()
    return series, regime


def windows_for_scope(series, phase, lengths, scope):
    seen = series["dn"] > 0.
    prior = {k: np.r_[0., v.cumsum()] for k, v in series.items() if k in {"dc", "dn", "dm", "dv"}}
    efforts = np.r_[0, seen.cumsum()]
    slots = []
    for width in lengths:
        if width > len(phase):
            continue
        sums = {k: x[width:] - x[:-width] for k, x in prior.items()}
        trials = efforts[width:] - efforts[:-width]
        steps = np.flatnonzero(
            (trials >= np.ceil(width * .55)) & (phase[:len(trials)] >= 0)
            & (phase[:len(trials)] == phase[width-1:])
            & (sums["dc"] >= 2) & (sums["dc"] > sums["dm"])
        )
        if not len(steps):
            continue
        p = survival(sums["dc"][steps], sums["dm"][steps], sums["dv"][steps])
        slots.extend((float(q), int(i), int(i+width-1), scope) for i, q in zip(steps, p) if q < .08)
    return slots


def followup(series, phase, last, end_i, close_days):
    start, stop = last["offset_start"], last["offset_end"]
    groups = phase[stop]
    valid = (np.arange(len(phase)) > stop) & (phase == groups) & (series["vn"] > 0)
    inds = np.flatnonzero(valid)
    active_n = float(series["vn"][start:stop+1].sum())
    active_c = float(series["vc"][start:stop+1].sum())
    post_n = float(series["vn"][inds].sum())
    post_c = float(series["vc"][inds].sum())
    active_mean = float(series["vm"][start:stop+1].sum())
    post_mean = float(series["vm"][inds].sum())
    p = 1.
    if min(active_mean, post_mean, active_c) > 0:
        # The fitted discovery-side offsets also account for changes in
        # the observed mix of regions and interaction depths during follow-up.
        share = post_mean / (post_mean + active_mean)
        p = float(binom.cdf(post_c, post_c + active_c, share))
    terminal = end_i - stop <= close_days
    if p < .05:
        status = "declined"
    elif terminal:
        status = "active_at_study_end"
    else:
        status = "followup_inconclusive"
    return {"status": status, "validation_active_c": int(active_c), "validation_active_n": int(active_n),
            "validation_followup_c": int(post_c), "validation_followup_n": int(post_n),
            "validation_active_expected": active_mean, "validation_followup_expected": post_mean,
            "validation_decline_p": p, "last_comparable_followup_offset": int(inds[-1]) if len(inds) else None}


def evaluate_one(run, key, counts, denoms, days, origin):
    if counts.is_empty() or counts.filter(~pl.col("holdout"))["independent_c"].sum() <= 1:
        return {"key": key, "active_windows": [], "reason": "no_independent_discovery_propagation"}
    stats = counts.group_by("date", "region", "channel", "depth").agg(
        pl.col("independent_c").filter(~pl.col("holdout")).sum().alias("dc"),
        pl.col("independent_c").filter(pl.col("holdout")).sum().alias("vc"),
        pl.col("c").sum().alias("raw_c"),
    )
    selected_regions = counts.filter(~pl.col("holdout")).group_by("channel", "region").agg(
        pl.col("independent_c").sum()
    ).filter(pl.col("independent_c") > 1).select("channel", "region")
    if selected_regions.is_empty():
        selected_regions = stats.select("channel", "region").unique()
    cells = denoms.join(selected_regions, on=["channel", "region"], how="semi").join(
        stats, on=["date", "region", "channel", "depth"], how="left",
    ).with_columns(pl.col("dc", "vc", "raw_c").fill_null(0))
    settings = run.cfg["propagation"]
    lengths, false_rate = settings["time_windows"], settings["false_discovery_rate"]
    kits, suspects, fits = {}, [], []
    working = {}
    for (channel,), scope in cells.group_by("channel"):
        if scope["dc"].sum() <= 1 or scope["dn"].sum() == 0:
            continue
        fitted, info = fit_channel(scope, channel)
        fits.append(info)
        working[channel] = fitted
        local = fitted.group_by("region").agg(pl.col("dc").sum()).filter(pl.col("dc") > 1)
        regions = local["region"].to_list()
        regional = {r: fitted.filter(pl.col("region") == r) for r in regions}
        # Region-specific views are kept even when the broader view is weak.
        candidates = list(regional.items())
        if len(regions) > 1:
            candidates.append(("*", fitted.filter(pl.col("region").is_in(regions))))
        for region, sub in candidates:
            trace, phase = calendar(sub, days, origin)
            scope_key = channel, region
            kits[scope_key] = (trace, phase, regions if region == "*" else [region])
            suspects.extend(windows_for_scope(trace, phase, lengths, scope_key))

    if not suspects:
        return {"key": key, "active_windows": [], "reason": "no_calibrated_discovery_interval", "fits": fits}
    # Discovery picks one window outward from each distinct excess. No holdout
    # labels, counts or exposure are used in selecting these candidates.
    accepted, tested = defaultdict(list), []
    scan_counts = {scope: max(1, int((part[1] >= 0).sum()) * len(lengths) * len(kits))
                   for scope, part in kits.items()}
    eligible = (row for row in suspects if row[0] * scan_counts[row[3]] <= false_rate)
    for p, start, stop, scope_key in sorted(eligible):
        if any(start <= end and stop >= begin for begin, end in accepted[scope_key]):
            continue
        channel, region = scope_key
        trace, phase, regions = kits[scope_key]
        scans = scan_counts[scope_key]
        accepted[scope_key].append((start, stop))
        active = np.flatnonzero((trace["dc"][start:stop+1] > trace["dm"][start:stop+1])
                                & (trace["dc"][start:stop+1] > 0))
        if not len(active):
            continue
        # Refine the boundaries using discovery alone.
        start, stop = start + int(active[0]), start + int(active[-1])
        measured = slice(start, stop + 1)
        values = {name: float(trace[name][measured].sum()) for name in SERIES}
        q = 1.
        if values["vc"] >= 2 and values["vn"] > 0 and values["vm"] > 0:
            q = survival(np.array([values["vc"]]), np.array([values["vm"]]), np.array([values["vv"]]))[0]
        observed = working[channel].filter(
            pl.col("date").is_between(date.fromisoformat(str(days[start])), date.fromisoformat(str(days[stop])))
            & pl.col("region").is_in(regions)
        ).group_by("region").agg(pl.col("dc", "vc").sum()).filter((pl.col("dc") > 0) & (pl.col("vc") > 0))
        tested.append({
            "channel": channel, "scope": "pooled_regions" if region == "*" else "region",
            "regions": sorted(observed["region"].to_list()), "start": str(days[start]), "last_active": str(days[stop]),
            "offset_start": start, "offset_end": stop, "discovery_p": p,
            "discovery_trials": int(scans), "holdout_p": float(q), **values,
            "_scope": scope_key,
        })
    info = {"key": key, "fits": fits, "proposed_windows": len(tested), "active_windows": []}
    if not tested:
        return {**info, "reason": "discovery_or_holdout_support_too_weak"}
    adjusted = false_discovery_control([item["holdout_p"] for item in tested], method="bh")
    windows = []
    for row, q in zip(tested, adjusted):
        if q > false_rate or not row['regions']:
            continue
        row["holdout_q"] = float(q)
        row["followup"] = followup(*kits[row.pop("_scope")][:2], row, len(days)-1, min(lengths))
        windows.append(row)
    if not windows:
        return {**info, "reason": "holdout_failed_after_exposure_adjustment"}
    windows.sort(key=lambda row: (row["start"], row["last_active"], row["channel"]))
    last_date = max(row["last_active"] for row in windows)
    last = [row for row in windows if row["last_active"] == last_date]
    statuses = {row["followup"]["status"] for row in last}
    status = "declined" if statuses == {"declined"} else (
        "active_at_study_end" if "active_at_study_end" in statuses else "followup_inconclusive"
    )
    return {**info, "active_windows": windows, "start_date": windows[0]["start"],
            "end_date": last_date if status == "declined" else None, "end_status": status,
            "scopes": sorted({region for row in windows for region in row["regions"]}),
            "channels": sorted({row["channel"] for row in windows}), "duplicate_discount": int(
                counts["c"].sum() - counts["independent_c"].sum()),
            "long_tail_from": last_date}




def break_diagnostics(run, counts=None):
    """Compare the same regional and depth mix across collection changes."""
    if counts is None:
        counts = pl.scan_parquet(match_files(run, "parquet"))
    strata = ["region", "channel", "depth"]
    month_expr = pl.col("date").dt.strftime("%Y-%m").alias("month")
    observed = exposures(run).filter(~pl.col("holdout")).with_columns(month_expr).group_by(
        "month", *strata
    ).agg(pl.col("n").sum())
    observed_hits = counts.filter(~pl.col("holdout") & ~pl.col("key").str.contains("~", literal=True)).with_columns(
        month_expr
    ).group_by("key", "month", *strata).agg(pl.col("independent_c").sum().alias("c"))
    results = []
    for before, after, channels in (
        ("2025-01", "2025-02", ["video", "comment", "danmaku"]),
        ("2025-10", "2025-11", ["comment", "danmaku"]),
        ("2025-11", "2025-12", ["comment", "danmaku"]),
        ("2025-12", "2026-01", ["comment", "danmaku"]),
    ):
        if before not in run.months or after not in run.months:
            continue
        left, right = (observed.filter(pl.col("month") == month).drop("month").rename({"n": name})
                       for month, name in ((before, "n0"), (after, "n1")))
        shared = left.join(right, on=strata, how="inner").filter(
            (pl.col("n0") > 0) & (pl.col("n1") > 0) & pl.col("channel").is_in(channels)
        )
        left, right = (observed_hits.filter(pl.col("month") == month).drop("month").rename({"c": name})
                       for month, name in ((before, "c0"), (after, "c1")))
        diff = left.join(right, on=["key", *strata], how="full", coalesce=True).join(
            shared, on=strata, how="inner"
        ).with_columns(pl.col("c0", "c1").fill_null(0)).with_columns(
            (pl.col("c0") / pl.col("n0")).alias("p0"), (pl.col("c1") / pl.col("n1")).alias("p1"),
            pl.min_horizontal("n0", "n1").alias("common_n"),
        )
        # Both periods use the same region-depth exposure. These comparisons
        # diagnose archive sensitivity and are kept out of candidate fitting.
        scored = diff.group_by("key", "channel").agg(
            pl.col("c0", "c1").sum(),
            (pl.col("p0") * pl.col("common_n")).sum().alias("adjusted0"),
            (pl.col("p1") * pl.col("common_n")).sum().alias("adjusted1"),
        ).collect(engine="streaming")
        for channel in channels:
            slice_ = scored.filter(pl.col("channel") == channel)
            results.append({
                "before": before, "after": after, "channel": channel,
                "candidates": slice_.height,
                "raw_excess": slice_.filter((pl.col("c1")-pl.col("c0")) >
                    1.96*(pl.col("c1")+pl.col("c0")+1).sqrt()).height,
                "matched_excess": slice_.filter((pl.col("adjusted1")-pl.col("adjusted0")) >
                    1.96*(pl.col("adjusted1")+pl.col("adjusted0")+1).sqrt()).height,
                "shared_region_depth_cells": shared.filter(pl.col("channel") == channel).collect().height,
            })
    return results




def build(run):
    frozen = freeze(run)
    destination = run.work / "propagation.json"
    if destination.exists():
        cached_result = read_json(destination)
        if set(cached_result["candidates"]) == {rule["key"] for rule in frozen["rules"]}:
            return cached_result
    start, end = np.datetime64(run.bounds[0]), np.datetime64(run.bounds[1])
    days = np.arange(start, end + np.timedelta64(1, "D"))
    origin = int(start.astype(int))
    denoms = grid(run)
    paths = match_files(run, "parquet")
    scan = pl.scan_parquet(paths)
    rules = sorted(frozen["rules"], key=lambda item: item["key"])
    waiting = []
    candidates = {}
    for rule in rules:
        key = rule["key"]
        cached = run.work / "timelines" / f"{key}.json"
        if cached.exists():
            candidates[key] = read_json(cached)
        else:
            waiting.append(key)
    workers = run.runtime["local"]["propagation_workers"]
    started = datetime.now()
    print(f"Spread: {len(candidates):,} cached, {len(waiting):,} awaiting fit", flush=True)
    batch = 96
    for offset in range(0, len(waiting), batch):
        keys = waiting[offset:offset+batch]
        frame = scan.filter(pl.col("key").is_between(pl.lit(keys[0]), pl.lit(keys[-1]))
                            & pl.col("key").is_in(keys)).collect(engine="streaming")
        strata = frame.partition_by("key", as_dict=True, include_key=False)
        empty = frame.head(0).drop("key")
        def fit(key):
            result = evaluate_one(run, key, strata.get((key,), empty), denoms, days, origin)
            write_json(run.work / "timelines" / f"{key}.json", result)
            return key, result
        with ThreadPoolExecutor(max_workers=workers) as pool:
            candidates.update(pool.map(fit, keys))
        passed = sum(bool(row["active_windows"]) for row in candidates.values())
        print(f"Spread: {len(candidates):,}/{len(rules):,} {passed:,} with independent windows in "
              f"{(datetime.now()-started).total_seconds():.1f}s", flush=True)
    info = {"months": run.months, "candidates": candidates, "fit_on": "discovery",
            "break_diagnostics": break_diagnostics(run)}
    write_json(destination, info)
    return info


def adequate_branch(rows):
    # This lower bound uses independent examples of actual usage. A
    # single repeatedly posted video or an ambiguous retrieval cannot pass.
    used = [row for row in rows if row["label"] == "A" and row["in_window"]]
    total = len(rows)
    good = sum(row["label"] == "A" for row in rows)
    if not total or len({row["example"]["bvid"] for row in used}) < 2:
        return False
    return float(beta.sf(.5, good + 1, total - good + 1)) >= .90



def verification_groups(run, *, named_only=False):
    source = "verify_named_inputs.json" if named_only else "verify_inputs.json"
    cases = read_json(run.work / source)["cases"]
    review = "verify_named_reviews.jsonl" if named_only else "verify_reviews.jsonl"
    labels = review_records(run.work / review)
    by_branch, controls = defaultdict(list), defaultdict(list)
    for case in cases:
        if case["branch"] < -1:
            continue
        verdict = labels[case["id"]]
        item = {**case, **verdict}
        if case["branch"] >= 0:
            by_branch[case["key"], case["branch"]].append(item)
        if verdict["label"] == "B":
            controls[case["key"]].append(case)
    verified = defaultdict(list)
    for (key, _), evidence in by_branch.items():
        if adequate_branch(evidence):
            verified[key].extend(row for row in evidence if row["label"] == "A" and row["in_window"])
    group_cases = []
    for key, evidence in verified.items():
        distinct = diverse_docs([row["example"] for row in evidence], 5)
        if len(distinct) < 2:
            continue
        rule = evidence[0]
        ordinary = sorted(controls[key], key=lambda case: not case["in_window"])
        group_cases.append({"id": f"{key}|use", "key": key, "branch": -2,
                            "name": rule["name"], "definition": rule["definition"], "basis": rule["basis"],
                            "group_examples": distinct, "counterexamples": diverse_docs(
                                [row["example"] for row in ordinary], 2,
                            )})
    filename = "verify_named_group_inputs.json" if named_only else "verify_group_inputs.json"
    if named_only and group_cases:
        existing = read_json(run.work / "verify_group_inputs.json")["cases"]
        print(f"Named uses with independently supported context rules: {len(group_cases):,}", flush=True)
        use_model = classify_cultural_use(run, freeze(run), existing + group_cases)
        cutoff = use_model["model"]["operating_cutoff"]
        group_cases = [case for case in group_cases if use_model["scores"][case["key"]] >= cutoff]
    write_json(run.work / filename, {"cases": group_cases})
    print(f"Concrete-use group review: {len(group_cases):,} with independently supported context rules", flush=True)


def compact_episode(windows):
    groups = []
    for row in sorted(windows, key=lambda item: item["start"]):
        start, end = row["start"], row["last_active"]
        if groups and date.fromisoformat(start) <= date.fromisoformat(groups[-1]["last_active"]) + timedelta(days=1):
            groups[-1]["last_active"] = max(end, groups[-1]["last_active"])
            groups[-1]["channels"] = sorted(set(groups[-1]["channels"]) | {row["channel"]})
            groups[-1]["regions"] = sorted(set(groups[-1]["regions"]) | set(row["regions"]))
        else:
            groups.append({"start": start, "last_active": end,
                           "channels": [row["channel"]], "regions": row["regions"]})
    return groups



def classify_cultural_use(run, frozen, cases):
    from processing.trend_association import fit_use_model
    from processing.trend_semantic import OnnxBge

    groups = [row for row in cases if row["branch"] == -2]
    if not groups:
        return {"scores": {}, "model": {"operating_cutoff": run.cfg["discovery"]["evidence"]["use_validation_cutoff"]}}
    destination = run.work / "cultural_use_scores.json"
    keys = {row["key"] for row in groups}
    result = read_json(destination) if destination.exists() else {}
    if not keys.issubset(result.get("scores", {})):
        learning = [(rule["name"], rule["discovery_examples"]) for rule in frozen["rules"]
                    if rule["path"] != "named_use"]
        named = run.work / "review_named_uses.json"
        if named.exists():
            learning.extend((case["hint"], case["examples"]) for case in read_json(named)["cases"])
        evidence = run.work / "use_training_examples.json"
        if evidence.exists():
            reviewed = read_json(evidence)
        else:
            previous = ROOT / run.runtime["permanent_evidence"]
            reviewed = read_json(previous).get("use_training_examples", []) if previous.exists() else []
        scores, parameters = fit_use_model(learning, [(row["name"], row["group_examples"]) for row in groups],
                                          reviewed, encode=OnnxBge(run).encode)
        result = {"model": parameters, "scores": {row["key"]: score for row, score in zip(groups, scores)},
                  "reviewed_discovery_examples": reviewed}
    evaluation = run.work / "use_validation_examples.json"
    operating = run.cfg["discovery"]["evidence"].get("use_validation_cutoff", result["model"]["threshold"])
    result["model"]["operating_cutoff"] = operating
    if evaluation.exists():
        reference = read_json(evaluation)
        result["validation"] = {
            "specific": sum(row["label"] == 1 for row in reference),
            "ordinary": sum(row["label"] == 0 for row in reference),
            "specific_found": sum(row["label"] == 1 and result["scores"].get(row["key"], -1) >= operating
                                  for row in reference),
            "ordinary_admitted": sum(row["label"] == 0 and result["scores"].get(row["key"], -1) >= operating
                                     for row in reference),
        }
    write_json(destination, result)
    print(f"Cultural-use classifier applied to {len(groups):,} validation groups", flush=True)
    return result


def use_description_inputs(run):
    cases = read_json(run.work / "verify_group_inputs.json")["cases"]
    named = run.work / "verify_named_group_inputs.json"
    if named.exists():
        cases.extend(read_json(named)["cases"])
    write_json(run.work / "verify_use_inputs.json", {"cases": cases})
    print(f"Describe concrete use from {len(cases):,} held-out groups", flush=True)


def describe_use(record, examples):
    value = record.get("description", [])
    if len(value) != 6 or not all(isinstance(field, str) for field in value):
        return {"status": "insufficient", "reason": "no_structured_heldout_description"}
    status, name, usage, citations, quote, category = (field.strip() for field in value)
    if status != "具体":
        return {"status": "excluded" if status == "普通" else "insufficient",
                "reason": "ordinary_or_undefined_heldout_use", "explanation": usage}
    matched = [examples[i] for i in indexes(citations, len(examples))]
    cues = [quote.strip("'\"“”‘’「」《》"), *re.findall(r"[‘“「《']([^’”」》']{2,50})[’”」》']", quote)]
    cited = [normalized(doc["text"]) for doc in matched]
    grounded = [token for token in cues if len(token) >= 2 and any(normalized(token) in doc for doc in cited)]
    if not name or len(usage) < 5 or not grounded:
        return {"status": "insufficient", "reason": "description_not_tied_to_heldout_originals",
                "explanation": usage}
    return {"status": "concrete", "name": name, "explanation": usage, "cues": list(dict.fromkeys(grounded)),
            "examples": matched, "category": category}



def adjudicate(run):
    from processing.trend_association import BATCH_FILENAME, FILE_CONTEXT

    frozen = freeze(run)
    timelines = build(run)["candidates"]
    cases = [case for case in read_json(run.work / "verify_inputs.json")["cases"] if case["branch"] >= -1]
    cases.extend(read_json(run.work / "verify_group_inputs.json")["cases"])
    labels = review_records(run.work / "verify_reviews.jsonl")
    if any(rule["path"] == "named_use" for rule in frozen["rules"]):
        cases.extend(read_json(run.work / "verify_named_inputs.json")["cases"])
        cases.extend(read_json(run.work / "verify_named_group_inputs.json")["cases"])
        labels.update(review_records(run.work / "verify_named_reviews.jsonl"))
    missing_labels = {case["id"] for case in cases} - labels.keys()
    if missing_labels:
        raise ValueError(f"Held-out review incomplete: {len(missing_labels):,} missing judgments")
    use_model = classify_cultural_use(run, frozen, cases)
    description_path = run.work / "verify_use_reviews.jsonl"
    descriptions = review_records(description_path)
    expected = {case["id"] for case in cases if case["branch"] == -2}
    if expected - descriptions.keys():
        raise ValueError(f"Held-out use descriptions incomplete: {len(expected - descriptions.keys()):,} missing descriptions")
    cutoff = use_model["model"]["operating_cutoff"]
    proof = defaultdict(list)
    start, end = (np.datetime64(value) for value in run.bounds)
    days = np.arange(start, end + np.timedelta64(1, "D"))
    observed = grid(run)
    counts = pl.scan_parquet(match_files(run, "parquet"))
    confirmed, disposition = [], frozen["disposition"].copy()
    overrides_path = run.work / "release_adjudications.json"
    overrides = read_json(overrides_path) if overrides_path.exists() else {}
    rejected_matchers = {
        tuple(tuple(branch) for branch in rule["branches"]): overrides[rule["key"]]
        for rule in frozen["rules"] if overrides.get(rule["key"], {}).get("same_matcher")
    }
    for case in cases:
        record = labels[case["id"]]
        proof[case["key"], case["branch"]].append({
            **({"pair_trials": record["pair_trials"]} if "pair_trials" in record else {}),
            "label": record["label"], "probabilities": record["probabilities"],
            "example": case.get("example"), "in_window": case.get("in_window"),
            "group_examples": case.get("group_examples"),
            "explanation": record.get("explanation"), "citations": record.get("citations"),
        })
    for frozen_rule in frozen["rules"]:
        rule = frozen_rule.copy()
        key = rule["key"]
        result = timelines[key]
        if not result.get("active_windows"):
            disposition[key] = {"status": "excluded", "reason": result["reason"],
                                "name": rule["name"], "path": rule["path"]}
            continue
        judgment = proof[key, -2]
        if not judgment or judgment[0]["label"] != "A":
            score = use_model["scores"].get(key)
            if judgment:
                reason = "concrete_use_not_verified_across_videos"
            else:
                reason = "specific_cultural_use_classifier" if score is not None else "no_context_rule_replicated_in_holdout"
            disposition[key] = {"status": "excluded" if judgment and judgment[0]["label"] == "B" else "insufficient",
                                "reason": reason, "name": rule["name"], "path": rule["path"], "use_score": score,
                                "group_evidence": judgment}
            continue
        score = use_model["scores"][key]
        source = judgment[0]
        detail = describe_use(descriptions[f"{key}|use"], source["group_examples"])
        hearing = overrides.get(key, rejected_matchers.get(tuple(map(tuple, rule["branches"])), {}))
        if hearing.get("status") in {"excluded", "insufficient", "merged"}:
            disposition[key] = {**hearing, "name": rule["name"], "path": rule["path"]}
            continue
        if detail["status"] == "excluded" and not hearing:
            disposition[key] = {**detail, "name": rule["name"], "path": rule["path"], "use_score": score,
                                "group_evidence": judgment}
            continue
        if score < cutoff:
            disposition[key] = {"status": "insufficient", "reason": "specific_cultural_use_classifier",
                                "name": rule["name"], "path": rule["path"], "use_score": score,
                                "group_evidence": judgment}
            continue
        wanted = hearing.get("verified_branches", list(range(len(rule["branches"]))))
        branch_evidence = []
        for index, clause in enumerate(rule["branches"]):
            rows = proof[key, index]
            if index in wanted and adequate_branch(rows):
                branch_evidence.append({"terms": clause, "support": rows, "branch_index": index})
        if not branch_evidence:
            disposition[key] = {"status": "insufficient", "reason": "no_context_rule_replicated_in_holdout",
                                "name": rule["name"], "path": rule["path"],
                                "examples": [row for i in range(len(rule["branches"])) for row in proof[key, i]][:6]}
            continue
        valid = {b["branch_index"] for b in branch_evidence}
        if len(valid) < len(rule["branches"]):
            replay = verified_counts(counts, key, valid).collect(engine="streaming")
            result = evaluate_one(run, key, replay, observed, days, int(start.astype(int)))
            if not result.get("active_windows"):
                disposition[key] = {"status": "insufficient", "reason": "verified_branches_lack_independent_spread",
                                    "name": rule["name"], "path": rule["path"]}
                continue
        # Require two distinct verified samples to support each retained
        # network episode across the scopes and channels it was attributed to.
        supporting = [x["example"] for i in valid for x in proof[key, i] if x["label"] == "A"]
        reproduced = {example["bvid"] for example in supporting}
        primary_uses = [source["group_examples"][number - 1] for number in source["citations"]]
        references = [example for example in primary_uses if example["bvid"] in reproduced]
        if len({example["bvid"] for example in references}) < 2:
            disposition[key] = {"status": "insufficient", "reason": "group_citations_not_supported_by_verified_contexts",
                                "name": rule["name"], "path": rule["path"], "group_evidence": judgment}
            continue
        independent = set()
        for example in separate_copies(references):
            if example["channel"] == "video":
                heading, _, context = example["text"].partition("\n")
                filename_only = FILE_CONTEXT.search(heading) or BATCH_FILENAME.search(heading)
                if filename_only and (len(context.strip()) < 24 or FILE_CONTEXT.search(context)
                                      or BATCH_FILENAME.search(context)):
                    continue
                text = re.sub(r"第[0-9一二三四五六七八九十百]+[天回]", "", example["text"])
                independent.add(("video", key_text(text, "video")))
            else:
                independent.add((example["channel"], example["bvid"]))
        if len(independent) < 2:
            disposition[key] = {"status": "insufficient", "reason": "heldout_evidence_from_one_serial_template",
                                "name": rule["name"], "path": rule["path"], "group_evidence": judgment}
            continue
        covered = []
        for window in result["active_windows"]:
            support = {ex["bvid"] for ex in supporting
                       if window["start"] <= ex["date"] <= window["last_active"]
                       and ex["channel"] == window["channel"] and ex["region"] in window["regions"]}
            if len(support) >= 2:
                covered.append(window)
        if not covered:
            disposition[key] = {"status": "insufficient", "reason": "active_window_not_supported_by_valid_branches",
                                "name": rule["name"], "path": rule["path"]}
            continue
        result = restrict_timeline(result, covered)
        result["episodes"] = compact_episode(result["active_windows"])
        rule.update({field: hearing[field] for field in ("name", "definition", "category") if field in hearing})
        confirmed.append({"rule": rule, "time": result, "branches": branch_evidence,
                          "heldout_description": {field: value for field, value in detail.items() if field != "examples"},
                          "review_override": hearing,
                          "ordinary_controls": proof[key, -1], "group_evidence": judgment,
                          "confirmation": "matched_independent_bv_concrete_use_and_spread", "use_score": score})
        disposition[key] = {"status": "confirmed", "name": rule["name"], "path": rule["path"]}
    def signature(row):
        return (tuple(sorted(row["rule"].get("channels", []))),
                tuple(sorted(tuple(branch["terms"]) for branch in row["branches"])))

    best = {}
    for row in sorted(confirmed, key=lambda item: (
        -item["use_score"], -len(item["rule"]["discovery_examples"]), item["rule"]["key"],
    )):
        best.setdefault(signature(row), row)
    confirmed.sort(key=lambda row: (row["time"]["start_date"], row["rule"]["name"], row["rule"]["key"]))
    seen = set()
    distinct = []
    for row in confirmed:
        rule = row["rule"]
        representative = best[signature(row)]["rule"]
        if representative["key"] != rule["key"]:
            same_name = rule["name"].casefold() == representative["name"].casefold()
            disposition[rule["key"]] = {
                "status": "merged" if same_name else "insufficient",
                "reason": "duplicate_verified_matcher", "name": rule["name"],
                "into": representative["key"],
            }
            continue
        plain = re.sub(r"[\W_]+", "", rule["name"]).lower()
        if not plain:
            disposition[rule["key"]] = {"status": "insufficient", "reason": "missing_concrete_name"}
            continue
        if plain in seen:
            qualifying = " + ".join(row["branches"][0]["terms"])
            new_name = rule["name"] + "（" + qualifying + "）"
            new_plain = re.sub(r"[\W_]+", "", new_name).lower()
            if new_plain in seen or qualifying in rule["name"]:
                disposition[rule["key"]] = {"status": "insufficient", "reason": "unresolved_usage_overlap",
                                            "name": rule["name"]}
                continue
            rule["name"], plain = new_name, new_plain
        seen.add(plain)
        distinct.append(row)
    keys = {item["rule"]["key"] for item in distinct}
    links = [row for row in frozen["relations"] if row["left"] in keys and row["right"] in keys]
    payload = {"months": run.months, "coverage": read_json(run.work / "coverage.json"),
               "rule_frozen_at": frozen["frozen_at"], "confirmed": distinct,
               "disposition": disposition, "relations": links, "use_classifier": use_model["model"],
               "use_classifier_validation": use_model.get("validation"),
               "use_training_examples": use_model.get("reviewed_discovery_examples", []),
               "release_adjudications": overrides,
               "break_diagnostics": build(run).get("break_diagnostics", [])}
    write_json(run.work / "decisions.json", payload)
    print(f"Automatic acceptance: {len(distinct):,} verified phenomena", flush=True)
    return payload


def restrict_timeline(result, windows):
    final_day = max(w["last_active"] for w in windows)
    statuses = {w["followup"]["status"] for w in windows if w["last_active"] == final_day}
    status = "active_at_study_end" if "active_at_study_end" in statuses else (
        "declined" if statuses == {"declined"} else "followup_inconclusive"
    )
    return {**result, "active_windows": windows, "start_date": min(w["start"] for w in windows),
            "end_date": final_day if status == "declined" else None, "end_status": status,
            "scopes": sorted({region for w in windows for region in w["regions"]}),
            "channels": sorted({w["channel"] for w in windows}), "long_tail_from": final_day}


def verified_counts(counts, key, selected):
    # Different valid branches can match the same video. The maximum cell
    # count is a conservative union when an ambiguous branch was dropped.
    branches = sorted(f"{key}~{branch}" for branch in selected)
    return counts.filter(pl.col("key").is_between(pl.lit(branches[0]), pl.lit(branches[-1]))
                         & pl.col("key").is_in(branches)).group_by(
        DEPTH_STRATUM
    ).agg(pl.col("c", "independent_c").max()).with_columns(pl.lit(key).alias("key"))



def internal_counts(run, confirmed):
    """Keep sparse verified rule matches with their observed denominators."""
    keys = {(row["rule"]["key"]): row["trend_id"] for row in confirmed}
    observed = pl.scan_parquet(match_files(run, "parquet"))
    changed = {row["rule"]["key"]: [branch["branch_index"] for branch in row["branches"]]
               for row in confirmed if len(row["branches"]) < len(row["rule"]["branches"])}
    traces = [observed.filter(pl.col("key").is_in(set(keys) - set(changed)))]
    traces.extend(verified_counts(observed, key, choices).select(traces[0].collect_schema().names())
                  for key, choices in changed.items())
    observed = pl.concat(traces).join(exposures(run), on=DEPTH_STRATUM, how="left", validate="m:1").with_columns(pl.col("key").replace_strict(keys, return_dtype=pl.String).alias("trend_id"), regime_column(run))
    checked = observed.collect(engine="streaming")
    if checked.filter(pl.col("n").is_null() | (pl.col("c") > pl.col("n")) | (pl.col("independent_c") > pl.col("c"))).height:
        raise ValueError("Observed count exceeds its distinct BV exposure")
    # Denominator-only rows preserve observed zeros for every channel cell.
    # This compact layout avoids repeating the same exposure for every rule.
    base = exposures(run).with_columns(regime_column(run)).collect(engine="streaming")
    write_parquet(ROOT / run.runtime["permanent_propagation"], pl.concat(
        [checked, base], how="diagonal_relaxed"
    ))


def publish(run):
    if run.preset != "full":
        raise ValueError("Only a complete period can replace the official trend table")
    study = read_json(run.work / "decisions.json")
    expected_months = (run.bounds[1].year - run.bounds[0].year) * 12 + run.bounds[1].month - run.bounds[0].month + 1
    if len(study["months"]) != expected_months or study["months"] != run.months or not study["confirmed"]:
        raise ValueError("Refusing to publish incomplete or empty acceptance results")
    audit = run.work / "reference_results.json"
    if audit.exists():
        study["reference_evaluation"] = read_json(audit)
    evidence_path = ROOT / run.runtime["permanent_evidence"]
    previous = read_json(evidence_path) if evidence_path.exists() else {}
    method = "concrete_use_and_independent_spread"
    current_rules = previous.get("confirmed", []) if previous.get("generation_method") == method else []
    study["generation_method"] = method
    study["model_settings"] = {
        "semantic_revision": run.cfg["discovery"]["semantic"]["cuda_revision"],
        "review_revision": run.cfg["discovery"]["evidence"]["review_revision"],
        "review_batch": run.cfg["discovery"]["evidence"]["review_batch"],
        "association": run.cfg["discovery"]["evidence"]["association"],
        "cohorts": run.cfg["split"], "propagation": run.cfg["propagation"],
    }
    study["storage"] = {"propagation_denominators": "rows_with_null_trend_id",
                        "no_match_with_observation": "join_denominator_and_fill_c_zero",
                        "missing_exposure": "null_without_denominator"}
    study["published_at"] = datetime.now(ZoneInfo(run.study["timezone"])).isoformat(timespec="seconds")
    def identity(entry):
        rule = entry["rule"]
        return rule["name"], rule["definition"], tuple(sorted(tuple(item["terms"]) for item in entry["branches"]))

    identical = {identity(entry): entry for entry in current_rules}
    next_index = max((int(entry["trend_id"][2:]) for entry in current_rules), default=0) + 1
    rows, id_by_rule = [], {}
    for evidence in study["confirmed"]:
        rule, active = evidence["rule"], evidence["time"]
        prior = identical.get(identity(evidence))
        if prior is None:
            trend_id = f"TR{next_index:06d}"
            next_index += 1
        else:
            trend_id = prior["trend_id"]
        id_by_rule[rule["key"]] = trend_id
        evidence["trend_id"] = trend_id
        evidence["rule_first_available_at"] = prior["rule_first_available_at"] if prior else study["published_at"]
        branches = [entry["terms"] for entry in evidence["branches"]]
        channel_names = {"video": "视频文本", "comment": "评论", "danmaku": "弹幕"}
        witness_channels = "、".join(channel_names[channel] for channel in rule.get("channels", []))
        qualifiers = []
        for branch in branches:
            context = f"同语境含{' + '.join(branch[1:])}" if len(branch) > 1 else ""
            notes = "，".join(part for part in (context, witness_channels) if part)
            qualifiers.append(f"{branch[0]}〔{notes}〕" if notes else branch[0])
        aliases = observed_aliases(rule, evidence["branches"], evidence["ordinary_controls"],
                                   run.cfg["discovery"]["evidence"]["context_chars"])
        evidence["attested_aliases"] = aliases
        for alias in aliases:
            required = [word for word in alias["within_verified_branch"] if word not in alias["text"]]
            context = f"同语境含{' + '.join(required)}" if required else ""
            notes = "，".join(part for part in (context, witness_channels) if part)
            qualifiers.append(f"{alias['text']}〔{notes}〕" if notes else alias["text"])
        keywords = qualifiers
        rows.append({"trend_id": trend_id, "trend_name": rule["name"], "keywords": list(dict.fromkeys(keywords)),
                     "category": rule["category"],
                     "start_date": date.fromisoformat(active["start_date"]),
                     "end_date": date.fromisoformat(active["end_date"]) if active["end_date"] else None})
    for relation in study["relations"]:
        relation["left_id"] = id_by_rule[relation["left"]]
        relation["right_id"] = id_by_rule[relation["right"]]
    table = pl.DataFrame(rows, schema=run.table_schema()).sort("trend_id")
    if table["trend_id"].n_unique() != table.height or table["trend_name"].n_unique() != table.height or table.filter(
        (pl.col("keywords").list.len() < 1)
        | (pl.col("end_date").is_not_null() & (pl.col("start_date") > pl.col("end_date")))
    ).height:
        raise ValueError("Invalid names, keywords or dates")
    internal_counts(run, study["confirmed"])
    write_json(evidence_path, study)
    destination = ROOT / run.cfg["output"]
    write_parquet(destination, table)
    restored = pl.read_parquet(destination)
    if restored.schema != pl.Schema(run.table_schema()) or not restored.equals(table):
        raise RuntimeError("Failed to read back official parquet")
    print(f"Read back {restored.height:,} verified rows at {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("build", "verify-groups", "verify-named-groups", "describe-use-inputs", "adjudicate", "publish"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    {"build": build, "verify-groups": verification_groups, "verify-named-groups": lambda run: verification_groups(run, named_only=True), "describe-use-inputs": use_description_inputs, "adjudicate": adjudicate, "publish": publish}[args.stage](Run(args.preset))
