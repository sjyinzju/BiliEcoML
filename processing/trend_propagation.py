"""Fit discovery-only exposure baselines and validate independently timed spread."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, xlogy
from scipy.stats import beta, binom, false_discovery_control, nbinom, poisson

from processing.trend_corpus import DEPTH_STRATUM, ROOT, Run, exposures, read_json, write_json, write_parquet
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
    recent = (np.arange(len(phase)) > end_i - close_days) & (series["vn"] > 0)
    if active_n > 0 and post_n >= active_n and p < .05:
        status = "declined"
    elif terminal and series["vc"][recent].sum() >= 2:
        status = "active_at_study_end"
    elif terminal and recent.any():
        status = "study_boundary"
    else:
        status = "coverage_insufficient"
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
    observed_scopes = [denoms[(channel, region)] for channel, region in selected_regions.iter_rows()
                       if (channel, region) in denoms]
    if not observed_scopes:
        return {"key": key, "active_windows": [], "reason": "missing_observable_bv_denominator"}
    cells = pl.concat(observed_scopes).join(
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
        active = np.flatnonzero((trace["dc"][start:stop+1] > trace["dm"][start:stop+1])
                                & (trace["dc"][start:stop+1] > 0))
        if len(active) < settings["min_active_days"]:
            continue
        accepted[scope_key].append((start, stop))
        # Refine the boundaries using discovery alone.
        start, stop = start + int(active[0]), start + int(active[-1])
        measured = slice(start, stop + 1)
        values = {name: float(trace[name][measured].sum()) for name in SERIES}
        q = 1.
        if (values["dc"] + values["vc"] >= settings["min_adoption_families"]
                and values["vc"] >= settings["min_holdout_families"]
                and values["vn"] > 0 and values["vm"] > 0):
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
            "channels": sorted({row["channel"] for row in windows}), "raw_matches_less_first_adoptions": int(
                counts["c"].sum() - counts["independent_c"].sum()),
            "long_tail_from": last_date}




def break_diagnostics(run, counts=None):
    """Compare the same regional and depth mix across collection changes."""
    if counts is None:
        counts, _, _ = replay_counts(run)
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


def replay_counts(run):
    paths = [run.work / "matched" / f"{month}.parquet" for month in run.months]
    adopted_paths = [path.with_suffix(".adopted.parquet") for path in paths]
    raw = pl.scan_parquet(paths)
    events = pl.scan_parquet(adopted_paths)
    # One source family makes one new adoption across the entire study. Its
    # later activity is still observable. Tie-break by BV then channel.
    independent = (events.with_columns(pl.col("holdout").all().over("key", "source_group").alias("_heldout_only"))
                   .filter(~pl.col("holdout") | pl.col("_heldout_only")).drop("_heldout_only"))
    first = (independent.sort("date", "bvid", "channel")
             .unique(subset=["key", "source_group"], keep="first", maintain_order=True))
    keys = ["key", *DEPTH_STRATUM]
    first_cell = first.group_by(keys).agg(pl.len().cast(pl.UInt64).alias("independent_c"))
    activity = events.group_by(keys).agg(pl.col("source_group").n_unique().cast(pl.UInt64).alias("active_c"))
    data = (raw.join(first_cell, on=keys, how="left").join(activity, on=keys, how="left")
            .with_columns(pl.col("independent_c", "active_c").fill_null(0)))
    return data, events, first


def build(run):
    from processing.trend_evidence import freeze

    frozen = freeze(run)
    match_manifest = read_json(run.work / "matched" / "signature.json")
    stamp = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    if match_manifest["signature"] != stamp or sorted(match_manifest["months"]) != sorted(run.months):
        raise ValueError("Complete rule replay is required before estimating adoption windows")
    observed, _, _ = replay_counts(run)
    counts = observed.collect(engine="streaming")
    settings = run.cfg["propagation"]
    starts = np.datetime64(run.bounds[0])
    days = np.arange(starts, np.datetime64(run.bounds[1]) + np.timedelta64(1, "D"))
    denoms = grid(run).partition_by("channel", "region", as_dict=True)
    groups = counts.partition_by("key", as_dict=True, include_key=False)
    result = {}
    for candidate in frozen["rules"]:
        key = candidate["key"]
        frame = groups.get((key,), counts.drop("key").head(0))
        n = frame["independent_c"].sum()
        v = frame.filter(pl.col("holdout"))["independent_c"].sum()
        if n < settings["min_adoption_families"] or v < settings["min_holdout_families"]:
            result[key] = {"key": key, "active_windows": [], "reason": "too_few_new_adoption_families",
                           "independent_adoptions": n, "holdout_adoptions": v}
        else:
            result[key] = evaluate_one(run, key, frame, denoms, days, int(starts.astype(int)))
    item = {"replay_signature": stamp, "months": run.months, "candidates": result,
            "break_diagnostics": break_diagnostics(run, counts=observed)}
    write_json(run.work / "propagation.json", item)
    print(f"Adoption windows: {sum(bool(row['active_windows']) for row in result.values()):,} / {len(result):,}", flush=True)
    return item


def compact_episode(windows):
    episodes = []
    for window in sorted(windows, key=lambda item: (item["start"], item["last_active"])):
        if episodes and date.fromisoformat(window["start"]) <= (
            date.fromisoformat(episodes[-1]["last_active"]) + timedelta(days=7)
        ):
            episode = episodes[-1]
            episode["last_active"] = max(episode["last_active"], window["last_active"])
            episode["windows"].append(window)
        else:
            episodes.append({"start": window["start"], "last_active": window["last_active"], "windows": [window]})
    return episodes


def adjudicate(run):
    from processing.trend_evidence import freeze, review_inputs, term_key

    frozen = freeze(run)
    spread = read_json(run.work / "propagation.json")
    stamp = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    if spread["replay_signature"] != stamp or spread["months"] != run.months:
        raise ValueError("Rebuild the timeline for the current source judgments before adjudication")
    reviewed = review_inputs(run)
    by_windows = {row["key"]: row["active_windows"] for row in spread["candidates"].values()}
    proof = defaultdict(list)
    for month in run.months:
        for row in read_json(run.work / "matched" / f"{month}.json"):
            if any(window["start"] <= row["date"] <= window["last_active"]
                   for window in by_windows[row["key"]]):
                proof[row["key"]].append(row)
    _, _, first = replay_counts(run)
    events = first.collect(engine="streaming").partition_by("key", include_key=False, as_dict=True)
    audit_by_key = {row["key"]: row for row in [
        *reviewed["candidate_disposition"], *frozen.get("supplements", [])
    ]}
    family_paths = [run.work / "matched" / f"{month}.families.parquet" for month in run.months]
    families = pl.scan_parquet(family_paths) if all(path.exists() for path in family_paths) else None
    confirmed, excluded = [], frozen["excluded"].copy()
    explained = run.work / "release_witnesses.json"
    decisions = read_json(explained) if explained.exists() else {}
    for rule in frozen["rules"]:
        key = rule["key"]
        audit = audit_by_key[key]
        if rule["status"] == "attention_only":
            continue
        time = spread["candidates"][key]
        audit.update(status="pending", reason=time.get("reason", "matching_has_no_verified_episode"))
        rows = proof[key]
        valid = []
        branches = {number: [] for number in range(len(rule["branches"]))}
        for window in by_windows[key]:
            start, stop = date.fromisoformat(window["start"]), date.fromisoformat(window["last_active"])
            family = events[(key,)].filter(pl.col("date").is_between(start, stop)
                                           & pl.col("channel").eq(window["channel"])
                                           & pl.col("region").is_in(window["regions"]))
            heldout_family = set(family.filter(pl.col("holdout"))["source_group"])
            witnesses = [row for row in rows if row["active"] and row["cohort"] == "holdout"
                         and row["channel"] == window["channel"] and row["region"] in window["regions"]
                         and window["start"] <= row["date"] <= window["last_active"]
                         and row["source_group"] in heldout_family]
            if len({row["source_group"] for row in witnesses}) < run.cfg["propagation"]["min_holdout_families"]:
                continue
            for row in witnesses:
                branches[row["branch"]].append(row)
            attention = None
            if families is not None:
                observed = families.filter(
                    pl.col("key").eq(key) & pl.col("date").is_between(start, stop)
                    & pl.col("channel").eq(window["channel"]) & pl.col("region").is_in(window["regions"])
                )
                observed_sources = (observed.group_by("source_group").agg(pl.col("bvid").n_unique().alias("bvs"))
                                    .sort(["bvs", "source_group"], descending=[True, False]).collect(engine="streaming"))
                if not observed_sources.is_empty():
                    top = observed_sources.row(0, named=True)
                    observed_bvs = observed.select(pl.col("bvid").n_unique()).collect().item()
                    attention = {"matched_bvids": observed_bvs, "largest_source_group": top,
                                 "largest_source_share": top["bvs"] / observed_bvs,
                                 "new_adoptions_outside_largest_source": (
                                     family.filter(pl.col("source_group").ne(top["source_group"]))["source_group"].n_unique()
                                 )}
            valid.append({**window, "adoption_families": family["source_group"].n_unique(),
                          "holdout_families": len(heldout_family), "attention_spread": attention})
        if not valid:
            continue
        semantic = decisions.get(key, {})
        if not rule.get("definition"):
            # An automatically screened rule may acquire a description from
            # its discovery examples after replay without rescanning the raw archive.
            descriptions = semantic.get("discovery_witnesses", [])
            independent_proof = {
                row["source_group"] for row in rows
                if row["cohort"] == "discovery" and row["active"]
                and any(ref["bvid"] == row["bvid"] and ref["quote"] in row["text"]
                        for ref in descriptions)
            }
            if len(independent_proof) < 2 or not all(semantic.get(field) for field in ("name", "category", "definition")):
                audit["reason"] = "replicated_adoption_peak_without_grounded_common_use"
                continue
            rule = {**rule, "name": semantic["name"], "category": semantic["category"],
                    "definition": semantic["definition"], "origin": semantic.get("origin"),
                    "witnesses": descriptions, "status": "adoption"}
        if not all(len({row["source_group"] for row in items}) >= 2 for items in branches.values()):
            audit["reason"] = "branch_not_replicated_in_independent_contexts"
            continue
        if not semantic.get("validated"):
            audit["reason"] = "heldout_common_use_requires_original_text_review"
            continue
        selected = semantic.get("witnesses", [])
        witnessed_bvs = {ref["bvid"] for ref in selected}
        eligible = [row for items in branches.values() for row in items
                    if any(row["bvid"] == ref["bvid"] and ref["quote"] in row["text"]
                           for ref in selected)]
        if len({row["source_group"] for row in eligible}) < 2 or witnessed_bvs - {row["bvid"] for row in eligible}:
            audit["reason"] = "heldout_description_does_not_match_distinct_quoted_adoption"
            continue
        # A recognizable use in one episode cannot certify unrelated spikes
        # picked up by the same words in another period or channel.
        uncorroborated = []
        confirmed_windows = []
        for window in valid:
            corroboration = {row["source_group"] for row in eligible
                             if row["channel"] == window["channel"] and row["region"] in window["regions"]
                             and window["start"] <= row["date"] <= window["last_active"]}
            if len(corroboration) >= 2:
                confirmed_windows.append({**window, "manually_corroborated_holdout_families": len(corroboration)})
            else:
                uncorroborated.append(window)
        if not confirmed_windows:
            audit["reason"] = "no_window_has_two_corroborated_heldout_uses"
            continue
        valid = confirmed_windows
        def in_confirmed_window(row):
            return any(window["start"] <= row["date"] <= window["last_active"]
                       and row["channel"] == window["channel"] and row["region"] in window["regions"]
                       for window in valid)

        eligible = list({(row["bvid"], row["date"], row["channel"]): row for row in eligible
                         if in_confirmed_window(row)}.values())
        branches = {number: [row for row in examples if in_confirmed_window(row)]
                    for number, examples in branches.items()}
        end = max(item["last_active"] for item in valid)
        statuses = {item["followup"]["status"] for item in valid if item["last_active"] == end}
        status = next(label for label in ("active_at_study_end", "study_boundary", "coverage_insufficient", "declined")
                      if label in statuses)
        time = {**time, "active_windows": valid, "uncorroborated_windows": uncorroborated,
                "episodes": compact_episode(valid),
                "start_date": min(item["start"] for item in valid), "end_date": end if status == "declined" else None,
                "end_status": status, "channels": sorted({item["channel"] for item in valid}),
                "scopes": sorted({region for item in valid for region in item["regions"]})}
        records = [{"terms": rule["branches"][i], "branch_index": i,
                    "holdout_source_families": len({row["source_group"] for row in items}),
                    "examples": items[:12]} for i, items in branches.items()]
        variants = []
        for proposed in semantic.get("variant_terms", ()):
            term = normalized(proposed)
            base = next((branch for branch in rule["branches"] if branch[0] in term and branch[0] != term), None)
            if base is None:
                continue
            support = {cohort: {} for cohort in ("discovery", "holdout")}
            for row in rows:
                if row["active"] and row["cohort"] in support and term in normalized(row["text"]) and any(
                    window["start"] <= row["date"] <= window["last_active"]
                    and row["channel"] == window["channel"] and row["region"] in window["regions"]
                    for window in valid
                ):
                    support[row["cohort"]].setdefault(row["source_group"], row)
            if all(len(cohort) >= 2 for cohort in support.values()):
                variants.append({"text": proposed, "within_verified_branch": base,
                                 "examples": {cohort: [{"bvid": row["bvid"], "date": row["date"], "text": row["text"]}
                                                      for row in list(observed.values())[:4]]
                                              for cohort, observed in support.items()}})
        attention = [row for row in rows if not row["active"]]
        confirmed.append({"rule": rule, "time": time, "branches": records, "origin": rule.get("origin") or "unknown",
                          "adoption_examples": eligible, "attention_only_examples": attention[:20],
                          "attested_aliases": variants,
                          "relation_proposals": rule.get("aliases", []), "heldout_description": semantic})
        audit.update(status="confirmed", reason="concrete_use_independent_adoption_and_exposure_adjusted_replication")
    for decision in excluded:
        for key in decision["candidate_keys"]:
            audit_by_key[key].update(status="excluded", reason=decision["reason"])
    kept_keys = {row["rule"]["key"] for row in confirmed}
    for rule in frozen["rules"]:
        if rule["key"] in kept_keys:
            for alias_key in rule["candidate_keys"][1:]:
                audit_by_key[alias_key].update(status="merged", target=rule["key"], reason="direct_comparison_of_use")
    for record in confirmed:
        key = record["rule"]["key"]
        for variant in record["attested_aliases"]:
            alias = term_key(normalized(variant["text"]))
            if alias in audit_by_key and alias != key and alias not in kept_keys:
                audit_by_key[alias].update(status="merged", target=key, reason="same_use_attested_in_both_cohorts")
    confirmed.sort(key=lambda record: (record["time"]["start_date"], record["rule"]["name"]))
    book = {"months": run.months, "signature": run.signature, "replay_signature": spread["replay_signature"],
            "confirmed": confirmed, "candidate_disposition": list(audit_by_key.values()),
            "classifier": reviewed["classifier"], "break_diagnostics": spread["break_diagnostics"],
            "coverage": read_json(run.work / "coverage.json"), "relations": [],
            "context_decisions": [rule for rule in frozen["rules"] if rule.get("definition")] + excluded}
    write_json(run.work / "decisions.json", book, compact=True)
    statuses = defaultdict(int)
    for row in audit_by_key.values():
        statuses[row["reason"]] += 1
    print(dict(statuses), flush=True)
    return book


def formal_keywords(record):
    branches = [item["terms"] for item in record["branches"]]
    branches.extend([item["text"], *(term for term in item["within_verified_branch"][1:]
                                     if term not in normalized(item["text"]))]
                    for item in record.get("attested_aliases", []))
    return list(dict.fromkeys(f"{terms[0]}〔同语境含{' + '.join(terms[1:])}〕" if len(terms) > 1 else terms[0]
                              for terms in branches))


def publish(run):
    if run.preset != "full":
        raise ValueError("The pilot cannot replace the official table")
    study = read_json(run.work / "decisions.json")
    expected = (run.bounds[1].year - run.bounds[0].year) * 12 + run.bounds[1].month - run.bounds[0].month + 1
    if len(study["months"]) != expected or study["months"] != run.months or study["signature"] != run.signature:
        raise ValueError("Complete current-period decisions are required")
    audit = run.work / "reference_results.json"
    if not audit.exists():
        raise ValueError("Run the independent group audit before publication")
    reference = read_json(audit)
    if reference.get("signature") != run.signature or reference.get("replay_signature") != study["replay_signature"]:
        raise ValueError("The independent audit does not correspond to the current rule replay")
    study["reference_evaluation"] = reference
    study["generation_method"] = "contextual_adoption_with_source_family_holdout"
    study["published_at"] = datetime.now(ZoneInfo(run.study["timezone"])).isoformat(timespec="seconds")
    study["storage"] = {"propagation_denominators": "rows_with_null_trend_id",
                        "c": "raw_matching_observable_bvid_days",
                        "active_c": "daily_active_source_family_count",
                        "independent_c": "first_independent_adoption_by_source_family",
                        "missing_exposure": "null_without_denominator"}
    rows, mapping = [], {}
    for i, record in enumerate(study["confirmed"], 1):
        rule, time = record["rule"], record["time"]
        trend_id = f"TR{i:06d}"
        record["trend_id"] = trend_id
        record["rule_first_available_at"] = study["published_at"]
        mapping[rule["key"]] = trend_id
        keywords = formal_keywords(record)
        rows.append({"trend_id": trend_id, "trend_name": rule["name"], "keywords": keywords,
                     "category": rule["category"], "start_date": date.fromisoformat(time["start_date"]),
                     "end_date": date.fromisoformat(time["end_date"]) if time["end_date"] else None})
    table = pl.DataFrame(rows, schema=run.table_schema())
    if table["trend_name"].n_unique() != table.height or table.filter(
        (pl.col("keywords").list.len() == 0) | (pl.col("start_date") > pl.col("end_date")).fill_null(False)
    ).height:
        raise ValueError("Invalid published name, date, or keyword list")
    counts, _, _ = replay_counts(run)
    active = (counts.filter(pl.col("key").is_in(list(mapping)))
              .with_columns(pl.col("key").replace_strict(mapping, return_dtype=pl.String).alias("trend_id"))
              .join(exposures(run), on=DEPTH_STRATUM, how="left", validate="m:1")
              .with_columns(regime_column(run)).collect(engine="streaming"))
    if active.filter(pl.col("n").is_null() | (pl.col("independent_c") > pl.col("c")) | (pl.col("c") > pl.col("n"))).height:
        raise ValueError("Adoption or attention exceeds its observed BV population")
    base = exposures(run).with_columns(regime_column(run)).collect(engine="streaming")
    write_parquet(ROOT / run.runtime["permanent_propagation"], pl.concat([active, base], how="diagonal_relaxed"))
    official = ROOT / run.cfg["output"]
    write_parquet(official, table)
    readback = pl.read_parquet(official)
    if not readback.equals(table) or readback.schema != table.schema:
        raise ValueError("The official table readback differs from the publication result")
    study["formal_readback"] = {"rows": readback.height, "columns": readback.columns}
    write_json(ROOT / run.runtime["permanent_evidence"], study, compact=True)
    print(f"Published and read back {readback.height:,} rows and {readback.width} fields", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("build", "adjudicate", "publish"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    {"build": build, "adjudicate": adjudicate, "publish": publish}[args.stage](Run(args.preset))
