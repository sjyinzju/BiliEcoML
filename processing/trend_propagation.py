"""Fit discovery-only exposure baselines and validate independently timed spread."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, xlogy
from scipy.stats import beta, binom, false_discovery_control, nbinom, poisson

from processing.trend_corpus import (
    DEPTH_STRATUM, ROOT, Run, exposures, normalized_title, prepare, read_json, title_shingles, write_json,
    write_parquet,
)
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


def evaluate_one(run, key, counts, denoms, days, origin, *, activity=False):
    measure = "active_c" if activity else "independent_c"
    if counts.is_empty() or counts.filter(~pl.col("holdout"))[measure].sum() <= 1:
        return {"key": key, "active_windows": [], "reason": "no_independent_discovery_propagation"}
    stats = counts.group_by("date", "region", "channel", "depth").agg(
        pl.col(measure).filter(~pl.col("holdout")).sum().alias("dc"),
        pl.col(measure).filter(pl.col("holdout")).sum().alias("vc"),
        pl.col("c").sum().alias("raw_c"),
    )
    selected_regions = counts.filter(~pl.col("holdout")).group_by("channel", "region").agg(
        pl.col(measure).sum()
    ).filter(pl.col(measure) > 1).select("channel", "region")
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
            "measure": measure, "channel": channel, "scope": "pooled_regions" if region == "*" else "region",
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


def replay_families(run):
    paths = [run.work / "matched" / f"{month}.families.parquet" for month in run.months]
    rows = pl.scan_parquet(paths)
    links = dict(rows.filter(pl.col("bvid") != pl.col("source_group"))
                 .select("bvid", "source_group").unique().collect(engine="streaming").iter_rows())
    roots = {}
    for bvid in links:
        chain = []
        node = bvid
        visited = set()
        while node in links and node not in roots and node not in visited:
            chain.append(node)
            visited.add(node)
            node = links[node]
        representative = min(visited) if node in visited else roots.get(node, node)
        roots.update(dict.fromkeys(chain, representative))
    return rows, roots


def with_source_root(frame, roots):
    # A copy linking to another BV inherits that BV's source family.
    if not roots:
        return frame
    return frame.with_columns(pl.col("source_group").replace(roots))


def replay_counts(run, branches=None, source_families=None):
    paths = [run.work / "matched" / f"{month}.parquet" for month in run.months]
    adopted_paths = [path.with_suffix(".adopted.parquet") for path in paths]
    families, roots = source_families if source_families is not None else replay_families(run)
    families = with_source_root(families, roots)
    events = with_source_root(pl.scan_parquet(adopted_paths), roots)
    if branches is not None:
        allowed = pl.DataFrame(branches, schema={"key": pl.String, "branch": pl.Int64}, orient="row").lazy()
        families = families.join(allowed, on=["key", "branch"], how="semi")
        events = events.join(allowed, on=["key", "branch"], how="semi")
    raw = pl.scan_parquet(paths)
    if branches is not None:
        keys = ["key", *DEPTH_STRATUM]
        separate = pl.scan_parquet([path.with_suffix(".branches.parquet") for path in paths])
        multi_keys = separate.select("key").unique()
        eligible = separate.with_columns(pl.col("branch").cast(pl.Int64)).join(allowed, on=["key", "branch"], how="semi")
        raw = pl.concat([
            raw.join(allowed.select("key").unique(), on="key", how="semi").join(multi_keys, on="key", how="anti"),
            eligible.select(*keys, "bvid").unique().group_by(keys).agg(pl.len().cast(pl.UInt64).alias("c")),
        ])
    return replay_count_frames(raw, families, events)


def replay_count_frames(raw, families, events):
    discovery_groups = families.filter(~pl.col("holdout")).select("key", "source_group").unique()
    events = pl.concat([
        events.filter(~pl.col("holdout")),
        events.filter(pl.col("holdout")).join(discovery_groups, on=["key", "source_group"], how="anti"),
    ])
    # A branch with scarce independent discovery evidence cannot inflate the
    # group peak. Holdout documents remain untouched until replication.
    support = (events.filter(~pl.col("holdout")).group_by("key", "branch")
               .agg(pl.col("source_group").n_unique().alias("sources"))
               .filter(pl.col("sources") >= 2).select("key", "branch"))
    events = events.join(support, on=["key", "branch"], how="semi")
    first = (events.sort("date", "bvid", "channel")
             .unique(subset=["key", "source_group"], keep="first", maintain_order=True))
    keys = ["key", *DEPTH_STRATUM]
    first_cell = first.group_by(keys).agg(pl.len().cast(pl.UInt64).alias("independent_c"))
    daily = events.sort("bvid").unique(subset=["key", "date", "channel", "source_group"], keep="first")
    activity = daily.group_by(keys).agg(pl.len().cast(pl.UInt64).alias("active_c"))
    data = (raw.join(first_cell, on=keys, how="left").join(activity, on=keys, how="left")
            .with_columns(pl.col("independent_c", "active_c").fill_null(0)))
    return data, events, first


def estimate_windows(run, key, frame, denoms, days, day_offset):
    settings = run.cfg["propagation"]
    n = frame["independent_c"].sum()
    v = frame.filter(pl.col("holdout"))["independent_c"].sum()
    if n < settings["min_adoption_families"] or v < settings["min_holdout_families"]:
        return {"key": key, "active_windows": [], "reason": "too_few_new_adoption_families",
                "independent_adoptions": n, "holdout_adoptions": v}
    result = evaluate_one(run, key, frame, denoms, days, day_offset)
    if frame["active_c"].sum() > n and result["active_windows"]:
        recurring = evaluate_one(run, key, frame, denoms, days, day_offset, activity=True)
        result["activity_fits"] = recurring.get("fits", [])
        existing = result["active_windows"]
        result["active_windows"] = existing + [
            window for window in recurring["active_windows"]
            if window["start"] >= result["start_date"]
            and not any(prior["channel"] == window["channel"] and prior["regions"] == window["regions"]
                        and prior["start"] <= window["start"] and prior["last_active"] >= window["last_active"]
                        for prior in existing)
        ]
    return result


def build(run):
    from processing.trend_evidence import freeze, replay_revision

    frozen = freeze(run)
    match_manifest = read_json(run.work / "matched" / "signature.json")
    stamp = replay_revision(frozen, match_manifest["classifier"])
    if match_manifest["signature"] != stamp or sorted(match_manifest["months"]) != sorted(run.months):
        raise ValueError("Complete rule replay is required before estimating adoption windows")
    observed, _, first = replay_counts(run)
    support = (first.group_by("key").agg(pl.len().alias("families"), pl.col("holdout").sum().alias("holdout"))
               .collect(engine="streaming"))
    totals = {key: (n, v) for key, n, v in support.iter_rows()}
    settings = run.cfg["propagation"]
    viable = support.filter((pl.col("families") >= settings["min_adoption_families"])
                            & (pl.col("holdout") >= settings["min_holdout_families"]))["key"]
    counts = observed.filter(pl.col("key").is_in(viable.implode())).collect(engine="streaming")
    starts = np.datetime64(run.bounds[0])
    days = np.arange(starts, np.datetime64(run.bounds[1]) + np.timedelta64(1, "D"))
    denoms = grid(run).partition_by("channel", "region", as_dict=True)
    groups = counts.partition_by("key", as_dict=True, include_key=False)
    result = {}
    for candidate in frozen["rules"]:
        key = candidate["key"]
        frame = groups.get((key,))
        if frame is None:
            n, v = totals.get(key, (0, 0))
            result[key] = {"key": key, "active_windows": [], "reason": "too_few_new_adoption_families",
                           "independent_adoptions": n, "holdout_adoptions": v}
        else:
            result[key] = estimate_windows(run, key, frame, denoms, days, int(starts.astype(int)))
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


def in_window(row, window):
    return (window["start"] <= row["date"] <= window["last_active"]
            and row["channel"] == window["channel"] and row["region"] in window["regions"])


def independent_witnesses(rows):
    return list({row["source_group"]: row for row in reversed(rows)}.values())


ADMINISTRATION_CUE = re.compile(
    r"(?:线上|线下|官方|活动|赛事|比赛|海选|预选|复赛|半决赛|决赛|联动)?"
    r"(?:报名|征集|投稿|招募|公告|通知|赛程|抽奖)(?:须知|入口|规则|名单|页面|开始|结束|通道)?"
)
ROUTINE_PLATFORM_CUE = re.compile(
    r"(?:(?:请|求|记得|麻烦)(?:给|帮)?(?:我|我们|这个视频|这条视频)?(?:点赞|投币|收藏|关注|三连)"
    r"|(?:看见|看到)(?:就|肯定|一定)?(?:给|帮)(?:你|您)(?:的)?(?:视频)?(?:点赞|投币|收藏)"
    r"|(?:请)?(?:不|别|不要)(?:骂人|刷屏|吵架|引战|人身攻击))"
)
FIRST_PERSON_USE = re.compile(r"(?:我|我们|本人)(?:这次|亲手|亲自|自己)?.{0,8}(?:试喝|试吃|买了|做了|尝了|玩了|体验了|去了)")


TITLE_WRITING_REPLY = re.compile(
    r"^(?:好的[,，!！。 ]*)?(?:已根据您的要求|根据(?:您|你)提供的(?:原始)?标题|(?:作为|身为)(?:一名)?专业标题优化师)"
)
TITLE_WRITING_RULES = re.compile(
    r"(三段式|(?:数字|字母)结尾|保留(?:核心)?(?:主旨|关键词)|规避数字|不出现数字|重构句式|适配搜索|严格遵循)"
)
PRODUCTION_TAXONOMY = re.compile(
    r"场景代入|痛点共鸣|经典副本|热点形式套用|内录|商业化|团本机制|经典形式套用|测新"
    r"|(?:通用|横版|竖版|c竖)(?=[_\W]|$)|(?:^|[_-])\d+(?:套用|导|常规|[a-z]类玩法)"
)
PRODUCTION_SEPARATOR = re.compile(r"[_—-]")
PROMOTION_ACTION = re.compile(
    r"下单|买[一1](?:套|件)?送[一1]|加购|蹲链接|(?:赶紧|趁.{0,8})囤|囤货|到手价|点击领取|"
    r"进(?:店|直播间)|限时(?:特惠|优惠)"
)
PROMOTION_PRICE = re.compile(r"\d+(?:\.\d+)?\s*(?:元|块钱|[盒包件支瓶片抽])|优惠券|满减|买[一1](?:套|件)?送[一1]|到手价")
REVIEW_HEADING = re.compile(r"开箱评测|开箱实测|手机推荐|深度评测|(?:母婴家庭)?值得(?:入手|买)吗")
PRODUCT_DETAILS = re.compile(r"\d+gb|\d+g双卡|(?:双卡|嵌入|净味|一级能效|以旧换新|变温|系统样样顶)|[a-z]{2,}[-]?\d{3,}")
EPISODE_PROMOTION = re.compile(r"全\d+集|vol[.\s]*\d+|(?:纯?短剧|漫剧)[_-]|(?:重生后|未婚夫逃婚那天)[,，]")
DOSAGE_SCRIPT = re.compile(r"(?:来|吃)一粒(?:就|也).{0,30}(?:不用|不要).{0,20}(?:吃|多)")
CREATOR_LINK = re.compile(r"(?:主页|直播间)\s*[:：]?\s*https?://(?:space\.|live\.)bilibili\.com/(\d+)")
PROGRAM_HEADING = re.compile(r"(?:第[零一二三四五六七八九十百\d]+[届期]|\d{4}(?:拜年纪?|高考应援))")
CREDIT_HEADING = re.compile(r"^[【\[「]([^】\]」]+)[】\]」]\s*")
PERFORMER = re.compile(r"(?m)^\s*(?:翻唱|演唱|唱见)\s*:\s*@?([^/\n\r：:（(]{2,36})")
PERFORMER_SUFFIX = re.compile(r"(?:直播)?(?:翻唱|演唱|歌切|cover)|(?:cover|翻唱|演唱)by")
CREDIT_FORM = re.compile(r"作品类型.{0,24}(?:歌名|歌曲名)\s*[:：]")


def grounded_witness(row):
    from processing.trend_association import (
        CHANGE_TARGET, MENTION, OWN_PRODUCTION, PRODUCTION_CREDIT, ROLE_SLOT, SOURCE_CREDIT, WORK_TITLE,
        candidate_pattern, normal,
    )

    cue = normalized_title(row["candidate"])
    if ADMINISTRATION_CUE.fullmatch(cue) or ROUTINE_PLATFORM_CUE.fullmatch(cue):
        return False
    title = normal(row.get("title"))
    body = title if row["channel"] == "video" else MENTION.sub("", normal(row["text"]))
    if (TITLE_WRITING_REPLY.search(title) and len(set(TITLE_WRITING_RULES.findall(title))) >= 2
            or len(PRODUCTION_SEPARATOR.findall(title)) >= 4 and len(set(PRODUCTION_TAXONOMY.findall(title))) >= 2
            or "优秀广告片分享" in title and "场景演绎" in title):
        return False
    headline = normalized_title(title)
    if ("本来只是随手点开" in headline and "结果一口气看完" in headline
            or PROMOTION_ACTION.search(title) and PROMOTION_PRICE.search(title)
            or DOSAGE_SCRIPT.search(title) or EPISODE_PROMOTION.search(title)):
        return False
    pattern = candidate_pattern(row["candidate"])
    match = pattern.search(body) if pattern else None
    notes = normal(row.get("description"))
    if row["channel"] == "video":
        if (CREDIT_FORM.search(title) or REVIEW_HEADING.search(title) and PRODUCT_DETAILS.search(title)
                and not FIRST_PERSON_USE.search(title + " " + notes)):
            return False
        for credit in PERFORMER.findall(notes):
            performer = normalized_title(credit)
            suffix = cue.replace(performer, "", 1)
            if performer and performer in cue and (not suffix or PERFORMER_SUFFIX.fullmatch(suffix)):
                return False
        heading = CREDIT_HEADING.match(title)
        if heading and normalized_title(heading[1]) == cue and WORK_TITLE.search(title[heading.end():]):
            if not pattern.search(title[heading.end():]) and not any(
                pattern.search(credit) for credit in SOURCE_CREDIT.findall(notes)
            ):
                return False
        if match and PROGRAM_HEADING.match(cue):
            if not CHANGE_TARGET.search(title[match.end():] + " " + notes):
                return False
    if not match:
        return bool(row["channel"] == "video" and pattern and PRODUCTION_CREDIT.search(notes)
                    and any(pattern.search(credit) for credit in SOURCE_CREDIT.findall(notes)))
    if row["channel"] != "video" or row.get("use_evidence") != "原文把表达用于具体角色或新场景":
        return True
    if not ROLE_SLOT.search(title[:match.start()]):
        return True
    # A colon also introduces product features and chapter headings.
    for text in (title, *notes.splitlines()):
        use = pattern.search(text)
        if use:
            before = text[max(0, use.start() - 48):use.start()]
            after = text[use.end():use.end() + 48]
            if (FIRST_PERSON_USE.search(before) or CHANGE_TARGET.search(before + " " + after)
                    or OWN_PRODUCTION.search(before + " " + after)):
                return True
    return bool(pattern.search(notes) and PRODUCTION_CREDIT.search(notes))


def automatic_reuse(rows, minimum):
    from processing.trend_association import COMPACT, EXPRESSION, MENTION, ROLE_SLOT, WORK_TITLE, candidate_pattern, normal

    qualified = [
        row for row in rows if row.get("use_evidence")
        and row.get("source_relation") not in ("mechanical", "original")
        and (row.get("release_witness") or (
            row["channel"] == "video"
            and row["use_evidence"] == "注明原作并提供新创作署名或制作过程"
            and normalized_title(row["candidate"]) in {
                normalized_title(work) for work in WORK_TITLE.findall(normal(row.get("title")))
            }
        ))
        and grounded_witness(row)
    ]
    copied_quotes = defaultdict(set)
    for row in qualified:
        if row["channel"] != "video":
            quote = COMPACT.sub("", MENTION.sub("", normal(row["text"])))
            if len(quote) >= 10:
                copied_quotes[row["branch"], quote].add(row["source_group"])
    # Each branch needs observable new work contexts. Repeated words remain
    # eligible when the works supplying those words are different.
    witnesses = []
    scenes = defaultdict(dict)
    authors = defaultdict(set)
    for row in qualified:
        if row["channel"] != "video" and row["use_evidence"] == "原文把表达用于具体角色或新场景":
            body = MENTION.sub("", normal(row["text"]))
            pattern = candidate_pattern(row["candidate"])
            match = pattern.search(body)
            if (not ROLE_SLOT.search(body[:match.start()]) and not EXPRESSION.search(pattern.sub(" ", body))
                    and len(copied_quotes[row["branch"], COMPACT.sub("", body)]) < minimum):
                continue
        context = normalized_title(row.get("title") or "").replace(normalized_title(row["candidate"]), "")
        if len(context) < 3:
            context = normalized_title(row.get("description") or "")[:180]
        tokens = title_shingles(re.sub(r"\d+", "", context))
        branch = scenes[row["branch"]]
        family = row["source_group"]
        creator = CREATOR_LINK.search(normal(row.get("description"))) if row["channel"] == "video" else None
        if (family not in branch and tokens and (creator is None or creator[1] not in authors[row["branch"]])
                and not any(len(tokens & other) >= .85 * len(tokens | other) for other in branch.values())):
            branch[family] = tokens
            if creator:
                authors[row["branch"]].add(creator[1])
            witnesses.append(row)
    return [row for row in witnesses if len(scenes[row["branch"]]) >= minimum]


def witness_refs(rows):
    return [{"bvid": row["bvid"], "quote": row["text"], "use_evidence": row.get("use_evidence")}
            for row in rows[:8]]


ADOPTION_DOMAINS = {
    "音乐与表演": {"音乐综合", "音乐现场", "翻唱", "演奏", "MV", "音MAD", "舞蹈综合"},
    "游戏与动漫": {"手机游戏", "单机游戏", "网络游戏", "电子竞技", "同人·手书", "国产原创相关", "特摄"},
    "消费与美食": {"美食记录", "美食制作", "美食测评", "模玩·周边", "家居房产"},
    "旅行与出行": {"出行", "旅行", "汽车生活"},
    "审美与生活方式": {"穿搭", "美妆护肤", "绘画", "仿妆cos", "手工", "健身"},
    "影视与人物": {"影视剪辑", "影视杂谈", "综艺", "明星综合", "娱乐粉丝创作"},
}


def observed_category(rows, participation):
    regions = Counter(row["region"] for row in rows)
    domain, support = max(
        ((label, sum(regions[region] for region in members)) for label, members in ADOPTION_DOMAINS.items()),
        key=lambda value: value[1],
    )
    if support >= 2 and support > len(rows) / 2:
        return domain
    return "独立参与" if participation else "网络表达"


def corroborate_windows(run, rule, time, rows, active_branches, events, families, semantic):
    minimum = run.cfg["propagation"]["min_holdout_families"]
    min_adoptions = run.cfg["propagation"]["min_adoption_families"]
    manual = bool(semantic.get("validated"))
    manual_refs = semantic.get("witnesses", [])
    valid, uncorroborated, eligible, discovery_examples = [], [], [], []
    branches = defaultdict(list)
    for window in time["active_windows"]:
        start, stop = date.fromisoformat(window["start"]), date.fromisoformat(window["last_active"])
        predicate = (pl.col("date").is_between(start, stop) & pl.col("channel").eq(window["channel"])
                     & pl.col("region").is_in(window["regions"]))
        uses = active_branches.filter(predicate)
        family = uses if window["measure"] == "active_c" else events.filter(predicate)
        if family["source_group"].n_unique() < min_adoptions:
            uncorroborated.append(window)
            continue
        heldout_family = set(family.filter(pl.col("holdout"))["source_group"])
        discovery_family = set(family.filter(~pl.col("holdout"))["source_group"])
        allowed = {(branch, group, heldout) for branch, group, heldout in
                   uses.select("branch", "source_group", "holdout").iter_rows()}
        matches = [row for row in rows if row["active"] and in_window(row, window)
                   and (row["branch"], row["source_group"], row["cohort"] == "holdout") in allowed
                   and row["cohort"] != "reference"]
        holdout = [row for row in matches if row["cohort"] == "holdout"
                   and row["source_group"] in heldout_family]
        discoveries = [row for row in matches if row["cohort"] == "discovery"
                       and row["source_group"] in discovery_family]
        if manual:
            witnesses = [row for row in holdout if any(
                row["bvid"] == ref["bvid"] and ref["quote"] in row["text"] for ref in manual_refs
            )]
            discovered = independent_witnesses(discoveries)
        else:
            witnesses = automatic_reuse(holdout, minimum)
            discovered = automatic_reuse(discoveries, minimum)
        if len(independent_witnesses(witnesses)) < minimum or len(discovered) < minimum:
            uncorroborated.append(window)
            continue
        witnessed_branches = defaultdict(list)
        for row in witnesses:
            witnessed_branches[row["branch"]].append(row)
        replicated = {branch for branch, examples in witnessed_branches.items()
                      if len(independent_witnesses(examples)) >= minimum
                      and len({row["source_group"] for row in discovered if row["branch"] == branch}) >= minimum}
        if not replicated:
            uncorroborated.append(window)
            continue
        replayed_families = set(uses.filter(pl.col("branch").is_in(replicated))["source_group"])
        if family.filter(pl.col("source_group").is_in(replayed_families))["source_group"].n_unique() < min_adoptions:
            uncorroborated.append(window)
            continue
        observed = (families.filter(predicate).group_by("source_group")
                    .agg(pl.col("bvid").n_unique().alias("bvs")).sort("bvs", "source_group", descending=[True, False]))
        top = observed.row(0, named=True)
        observed_bvs = families.filter(predicate)["bvid"].n_unique()
        outside = family.filter(pl.col("source_group") != top["source_group"])["source_group"].n_unique()
        if outside < minimum:
            uncorroborated.append(window)
            continue
        corroboration = [row for row in witnesses if row["branch"] in replicated]
        for row in corroboration:
            branches[row["branch"]].append(row)
        valid.append({**window, "adoption_families": family["source_group"].n_unique(),
                      "holdout_families": len(heldout_family),
                      "corroborated_holdout_families": len(independent_witnesses(corroboration)),
                      "witness_method": "codex" if manual else "model",
                      "attention_spread": {"classified_bvids": observed_bvs, "largest_source_group": top,
                                           "largest_source_share": top["bvs"] / observed_bvs,
                                           "new_adoptions_outside_largest_source": outside}})
        eligible.extend(corroboration)
        discovery_examples.extend(row for row in discovered if row["branch"] in replicated)
    if not valid:
        return None
    eligible = independent_witnesses(eligible)
    if manual:
        rule = {**rule, **{field: semantic[field] for field in ("name", "category", "definition", "origin")
                           if semantic.get(field)}}
    if not rule.get("definition"):
        if 0 not in branches:
            # A narrow name cannot borrow its evidence from a broader alias.
            return None
        phrase = rule["branches"][0][0]
        participation = sum(row["label"] == "participation" for row in eligible) > len(eligible) / 2
        behavior = "参与" if participation else "跨场景引用"
        rule = {**rule, "name": rule.get("name") or phrase,
                "category": rule.get("category") or observed_category(eligible, participation),
                "definition": f"围绕「{phrase}」在独立作品中的{behavior}。"}
    rule = {**rule, "status": "adoption", "witnesses": witness_refs(discovery_examples)}
    semantic = {**semantic, "method": "codex" if manual else "model",
                "witnesses": witness_refs(eligible), "discovery_witnesses": witness_refs(discovery_examples)}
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
                "holdout_source_families": len(independent_witnesses(items)), "examples": items[:12]}
               for i, items in sorted(branches.items())]
    variants = []
    for proposed in semantic.get("variant_terms", ()):
        term = normalized(proposed)
        base = next((item["terms"] for item in records if item["terms"][0] in term
                     and item["terms"][0] != term), None)
        if base is None:
            continue
        support = {cohort: independent_witnesses([row for row in examples if term in normalized(row["text"])])
                   for cohort, examples in (("discovery", discovery_examples), ("holdout", eligible))}
        if all(len(cohort) >= minimum for cohort in support.values()):
            variants.append({"text": proposed, "within_verified_branch": base,
                             "examples": {cohort: witness_refs(examples) for cohort, examples in support.items()}})
    attention = [row for row in rows if not row["active"]]
    return {"rule": rule, "time": time, "branches": records, "origin": rule.get("origin") or "unknown",
                      "adoption_examples": eligible[:24], "attention_only_examples": attention[:20],
                      "attested_aliases": variants,
                      "relation_proposals": [alias for alias in rule.get("aliases", [])
                                             if normalized(alias["text"]) != rule["branches"][0][0]],
                      "heldout_description": semantic}


def refit_verified_branches(run, confirmed, source_families, decisions):
    """Re-estimate dates and support after excluding unverified match branches."""
    from processing.trend_evidence import matched_examples

    affected = {record["rule"]["key"]: record for record in confirmed
                if len(record["branches"]) < len(record["rule"]["branches"])}
    if not affected:
        return {}
    approved = [(key, branch["branch_index"]) for key, record in affected.items() for branch in record["branches"]]
    allowed = pl.DataFrame(approved, schema={"key": pl.String, "branch": pl.Int64}, orient="row").lazy()
    families, roots = source_families
    observed, active, first = replay_counts(run, approved, source_families)
    observed_families = with_source_root(families.join(allowed, on=["key", "branch"], how="semi"), roots)
    counts, active, first, observed_families = (
        frame.partition_by("key", include_key=False, as_dict=True)
        for frame in pl.collect_all([observed, active, first, observed_families], engine="streaming")
    )
    start = np.datetime64(run.bounds[0])
    days = np.arange(start, np.datetime64(run.bounds[1]) + np.timedelta64(1, "D"))
    denoms = grid(run).partition_by("channel", "region", as_dict=True)
    refitted = dict.fromkeys(affected)
    estimates = {}
    for key in affected:
        frame = counts.get((key,))
        if frame is not None:
            estimate = estimate_windows(run, key, frame, denoms, days, int(start.astype(int)))
            if estimate["active_windows"]:
                estimates[key] = estimate
    if not estimates:
        return refitted

    # A refit can shift the verified period. Re-read excerpts for all affected
    # windows together, retaining only the branches that entered the refit.
    approved_pairs = set(approved)
    proof = defaultdict(list)
    for month in run.months:
        for row in matched_examples(run, month):
            key = row["key"]
            if key in estimates and (key, row["branch"]) in approved_pairs and any(
                in_window(row, window) for window in estimates[key]["active_windows"]
            ):
                row["source_group"] = roots.get(row["source_group"], row["source_group"])
                proof[key].append(row)
    for key, time in estimates.items():
        prior = affected[key]
        time["refit_verified_branches"] = True
        record = corroborate_windows(run, prior["rule"], time, proof[key], active[(key,)], first[(key,)],
                                     observed_families[(key,)], decisions.get(key, {}))
        if record is not None:
            # Every retained branch already had independent supporting quotes.
            # Keep that list aligned with the branches used for the re-fit.
            record["branches"] = prior["branches"]
            refitted[key] = record
    return refitted


def merge_repeated_quotes(confirmed, audit):
    """Consolidate separately named pieces of the same corroborated quotation."""
    from processing.trend_association import COMPACT, MENTION, normal

    def quote_usage(record):
        return {(row["source_group"], COMPACT.sub("", MENTION.sub("", normal(row["text"]))))
                for row in record["adoption_examples"] if row["channel"] != "video"}

    uses = {record["rule"]["key"]: quote_usage(record) for record in confirmed}
    selected, inverted = {}, defaultdict(set)
    ranked = sorted(confirmed, key=lambda record: (
        len(uses[record["rule"]["key"]]), len(record["rule"]["name"])
    ), reverse=True)
    for record in ranked:
        rule = record["rule"]
        key, quotes = rule["key"], uses[rule["key"]]
        overlap = Counter(other for hit in quotes for other in inverted[hit])
        representative = max(overlap, key=lambda other: (overlap[other], other), default=None)
        if representative and (overlap[representative] < 2 or overlap[representative] * 5 < len(quotes) * 4):
            representative = None
        if representative is None:
            selected[key] = record
            for hit in quotes:
                inverted[hit].add(key)
            continue
        audit[key].update(status="merged", target=representative, reason="same_quotation_in_independent_scenes")
        retained = selected[representative]
        retained["relation_proposals"].append({"text": rule["name"], "role": "same_quotation",
                                               "examples": witness_refs(record["adoption_examples"])})
    return list(selected.values())


def retain_reviewed(run, confirmed, audit):
    """Carry forward the existing human-verified catalog for the same observation period."""
    evidence = ROOT / run.runtime["permanent_evidence"]
    if not evidence.exists():
        return []
    previous = read_json(evidence)
    if previous["months"] != run.months:
        return []
    names = {normalized(row["rule"]["name"]) for row in confirmed}
    keywords = {normalized(term) for row in confirmed for term in formal_keywords(row)}
    retained = []
    for row in previous["confirmed"]:
        rule = row["rule"]
        prior = row["heldout_description"]
        if not (prior.get("validated") and rule.get("witnesses") and prior.get("witnesses")):
            continue
        if normalized(rule["name"]) in names or keywords.intersection(map(normalized, formal_keywords(row))):
            continue
        retained.append({**row, "carried_forward_reviewed": True})
        audit.setdefault(rule["key"], {"key": rule["key"], "name": rule["name"], "sources": rule.get("sources", [])})
        audit[rule["key"]].update(status="confirmed", reason="retained_previously_reviewed_same_period")
    return retained


def refine_release_expressions(run, confirmed, decisions, roots):
    """Recheck a completed phrase against the original texts on the existing BV sample."""
    from processing.trend_evidence import (
        complete_discovery_branches, context_model, iter_narrow_recheck, replay_verdict,
    )

    focused, adjusted = {}, {}
    for record in confirmed:
        key = record["rule"]["key"]
        requested = decisions.get(key, {}).get("narrow_to")
        if requested:
            adjusted[key] = None
            proposal = next((item for item in complete_discovery_branches(record)
                             if item["branch_index"] == 0 and item["terms"][0] == normalized(requested)), None)
            if proposal is not None:
                focused[key] = (record, proposal["terms"])
    if not focused:
        return adjusted, {}
    model = context_model(run)
    originals = defaultdict(list)
    for _, rows in iter_narrow_recheck(run, {(key, 0): terms for key, (_, terms) in focused.items()}):
        for row, prediction in zip(rows, model.predict(rows), strict=True):
            row["source_group"] = roots.get(row["source_group"], row["source_group"])
            row.update(replay_verdict(row, {"status": "candidate"}, prediction))
            row["active"] = row["active"] and grounded_witness(row)
            originals[row["key"]].append(row)
    days = np.arange(np.datetime64(run.bounds[0]), np.datetime64(run.bounds[1]) + np.timedelta64(1, "D"))
    denoms = grid(run).partition_by("channel", "region", as_dict=True)
    sampled_counts = {}
    for key, (prior, terms) in focused.items():
        rows = originals[key]
        if not rows or not any(row["active"] for row in rows):
            continue
        dims = ["key", *DEPTH_STRATUM]
        fields = [*dims, "bvid", "source_group", "branch"]
        frame = (pl.DataFrame([{field: row[field] for field in [*fields, "active"]} for row in rows])
                 .select(*fields, "active"))
        events = frame.filter(pl.col("active")).select(fields).unique().lazy()
        frame = frame.select(fields).unique()
        raw = frame.select(*dims, "bvid").unique().group_by(dims).agg(pl.len().cast(pl.UInt64).alias("c")).lazy()
        counts, active, first = pl.collect_all(replay_count_frames(raw, frame.lazy(), events), engine="streaming")
        time = estimate_windows(run, key, counts, denoms, days, int(days[0].astype(int)))
        if not time["active_windows"]:
            continue
        rule = {**prior["rule"], "name": decisions[key]["narrow_to"], "branches": [terms],
                "definition": "", "witnesses": []}
        for row in rows:
            row["date"] = row["date"].isoformat()
        record = corroborate_windows(run, rule, time, rows, active.drop("key"), first.drop("key"), frame.drop("key"), {})
        if record is not None:
            record["attention_uses_classification_sample"] = True
            adjusted[key] = record
            sampled_counts[key] = counts.with_columns(pl.col("date").cast(pl.String)).to_dicts()
    return adjusted, sampled_counts


def adjudicate(run):
    from processing.trend_evidence import (
        freeze, matched_examples, replay_revision, review_inputs, semantic_candidates, term_key,
    )

    frozen = freeze(run)
    spread = read_json(run.work / "propagation.json")
    manifest = read_json(run.work / "matched" / "signature.json")
    stamp = replay_revision(frozen, manifest["classifier"])
    if spread["replay_signature"] != stamp or spread["months"] != run.months:
        raise ValueError("Rebuild propagation for the current replay before adjudication")
    reviewed = review_inputs(run)
    windows_by_key = {key: value["active_windows"] for key, value in spread["candidates"].items()
                      if value["active_windows"]}
    families, roots = replay_families(run)
    proof = defaultdict(list)
    for month in run.months:
        for row in matched_examples(run, month):
            if row["key"] in windows_by_key and any(in_window(row, w) for w in windows_by_key[row["key"]]):
                row["source_group"] = roots.get(row["source_group"], row["source_group"])
                proof[row["key"]].append(row)
    _, active, first = replay_counts(run, source_families=(families, roots))
    events = first.filter(pl.col("key").is_in(list(windows_by_key))).collect(engine="streaming").partition_by(
        "key", include_key=False, as_dict=True
    )
    # Load only statistical survivors. Each month's evidence is scanned once
    # for the whole catalog, independent of the number of surviving windows.
    active_branches = (active.filter(pl.col("key").is_in(list(windows_by_key)))
                       .select("key", "branch", "source_group", "holdout", "date", "channel", "region")
                       .unique().collect(engine="streaming").partition_by("key", include_key=False, as_dict=True))
    by_family = (with_source_root(families, roots).filter(pl.col("key").is_in(list(windows_by_key)))
                 .collect(engine="streaming").partition_by("key", include_key=False, as_dict=True))
    audit_by_key = {row["key"]: row for row in [
        *reviewed["candidate_disposition"], *frozen.get("supplements", [])
    ]}
    for item in frozen.get("unresolved_context", []):
        audit_by_key[item["key"]].update(item)
    confirmed, excluded = [], frozen["excluded"].copy()
    explained = run.work / "release_witnesses.json"
    decisions = read_json(explained) if explained.exists() else {}
    for rule in frozen["rules"]:
        key = rule["key"]
        audit = audit_by_key[key]
        if rule["status"] not in {"adoption", "candidate"}:
            audit.update(status="excluded", reason=rule.get("reason", "verified_attention_only"))
            continue
        time = spread["candidates"][key]
        audit.update(status="validated", reason=time.get("reason", "matching_has_no_verified_episode"))
        for variant in rule["candidate_keys"][1:]:
            if variant != key:
                audit_by_key[variant].update(status="validated", target=key, reason="replayed_with_phenomenon")
        if key not in windows_by_key or (key,) not in events:
            continue
        rows = proof[key]
        semantic = decisions.get(key, {})
        if semantic.get("exclude"):
            audit.update(status="excluded", reason=semantic["exclude"])
            continue
        record = corroborate_windows(run, rule, time, rows, active_branches[(key,)], events[(key,)],
                                     by_family[(key,)], semantic)
        if record is None:
            audit.update(status="insufficient_evidence", reason="replicated_peak_lacks_independent_common_use")
            continue
        confirmed.append(record)
        audit.update(status="confirmed", reason="concrete_use_independent_adoption_and_exposure_adjusted_replication")
    refitted = refit_verified_branches(run, confirmed, (families, roots), decisions)
    confirmed = [refitted.get(record["rule"]["key"], record) for record in confirmed]
    confirmed = [record for record in confirmed if record is not None]
    for key, record in refitted.items():
        if record is None:
            audit_by_key[key].update(status="insufficient_evidence",
                                     reason="verified_branches_did_not_reproduce_lifecycle")
    for decision in excluded:
        for key in decision["candidate_keys"]:
            audit_by_key[key].update(status="excluded", reason=decision["reason"])
    kept_keys = {row["rule"]["key"] for row in confirmed}
    for record in confirmed:
        rule = record["rule"]
        verified = {term_key(item["terms"][0]) for item in record["branches"]}
        overlap = {term_key(alias["text"]) for alias in rule.get("aliases", []) if alias["role"] == "overlapping_probe"}
        for alias_key in rule["candidate_keys"][1:]:
            if alias_key == rule["key"]:
                continue
            if alias_key in verified | overlap:
                audit_by_key[alias_key].update(status="merged", target=rule["key"], reason="direct_comparison_of_use")
            else:
                audit_by_key[alias_key].update(status="insufficient_evidence", reason="variant_not_replicated")
    for record in confirmed:
        key = record["rule"]["key"]
        for variant in record["attested_aliases"]:
            alias = term_key(normalized(variant["text"]))
            if alias in audit_by_key and alias != key and alias not in kept_keys:
                audit_by_key[alias].update(status="merged", target=key, reason="same_use_attested_in_both_cohorts")
    refined, sample_counts = refine_release_expressions(run, confirmed, decisions, roots)
    confirmed = [refined.get(record["rule"]["key"], record) for record in confirmed]
    confirmed = [record for record in confirmed if record is not None]
    for key, record in refined.items():
        if record is None:
            audit_by_key[key].update(status="insufficient_evidence", reason="complete_expression_did_not_replicate")
    confirmed = merge_repeated_quotes(confirmed, audit_by_key)
    carried = retain_reviewed(run, confirmed, audit_by_key) if run.preset == "full" else []
    confirmed.extend(carried)
    confirmed.sort(key=lambda record: (record["time"]["start_date"], record["rule"]["name"]))
    semantic = semantic_candidates(run)
    cited_topics = {topic for record in confirmed for topic in record["rule"].get("cluster_ids", [])}
    learned = {"encoder": semantic.get("encoder"), "word2vec": semantic.get("word2vec"),
               "quarters": semantic.get("quarters", []), "topics": len(semantic.get("topics", [])),
               "community_proposals": sum(map(len, semantic.get("term_links", {}).values()))}
    retained_topics = [topic for topic in semantic.get("topics", []) if topic["id"] in cited_topics]
    validated = len(spread["candidates"])
    replicated = sum(bool(candidate["active_windows"]) for candidate in spread["candidates"].values())
    book = {"months": run.months, "signature": run.signature, "replay_signature": spread["replay_signature"],
            "confirmed": confirmed, "candidate_disposition": list(audit_by_key.values()),
            "release_reviews": decisions, "sampled_refit_counts": sample_counts,
            "classifier": manifest["classifier"], "semantic_models": learned, "semantic_topics": retained_topics,
            "validation_summary": {"groups_replayed": validated, "groups_with_replicated_windows": replicated,
                                   "manual_release_judgments": len(decisions),
                                   "previously_reviewed_carried_forward": len(carried)},
            "break_diagnostics": spread["break_diagnostics"],
            "coverage": read_json(run.work / "coverage.json"),
            "relations": [{"key": record["rule"]["key"], "aliases": record["relation_proposals"]}
                          for record in confirmed if record["relation_proposals"]],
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


def write_propagation(run, active):
    base = exposures(run).with_columns(regime_column(run)).collect(engine="streaming")
    active = (active.join(base.lazy(), on=DEPTH_STRATUM, how="left", validate="m:1")
              .collect(engine="streaming"))
    if active.filter(pl.col("n").is_null() | (pl.col("independent_c") > pl.col("c")) | (pl.col("c") > pl.col("n"))).height:
        raise ValueError("Adoption or attention exceeds its observed BV population")
    write_parquet(ROOT / run.runtime["permanent_propagation"], pl.concat([active, base], how="diagonal_relaxed"))
    return base, active


def refresh_observation(run):
    """Replay existing approved definitions on the current observation population."""
    from processing.trend_association import fit_use_model
    from processing.trend_evidence import Rules, replay_months, replay_revision

    if run.preset != "full":
        raise ValueError("The pilot cannot replace the official observations")
    prepare(run)
    path = ROOT / run.runtime["permanent_evidence"]
    publication = read_json(path)
    if publication["months"] != run.months:
        raise ValueError("The published definitions must cover the current research months")
    mapping, rules = {}, []
    fields = ("key", "status", "witnesses", "channels", "classification_fraction", "cross_field",
              "original_attention_title")
    for item in publication["confirmed"]:
        rule = item["rule"]
        mapping[rule["key"]] = item["trend_id"]
        approved = item["branches"]
        selected = {field: rule[field] for field in fields if field in rule}
        selected["branches"] = [branch["terms"] for branch in approved]
        if "branch_channels" in rule:
            selected["branch_channels"] = [rule["branch_channels"][branch["branch_index"]] for branch in approved]
        rules.append(selected)
    del publication

    print(f"Fitting use classifier for {len(rules):,} published rules on the refreshed corpus", flush=True)
    # Historical replay uses sparse features in its monthly workers.
    model = fit_use_model(run, use_dense=False)
    stamp = replay_revision([run.signature, rules], model.audit)
    run.work /= "catalog_replay"
    marker = run.work / "matched" / "signature.json"
    previous = read_json(marker) if marker.is_file() else {}
    done = set(previous["months"]) if previous.get("signature") == stamp else set()
    matcher = Rules(rules, run.cfg["discovery"]["evidence"]["context_chars"])
    for month in replay_months(run, [month for month in run.months if month not in done], matcher, model):
        done.add(month)
        write_json(marker, {"signature": stamp, "months": sorted(done)})
    counts, _, _ = replay_counts(run)
    counts = counts.with_columns(
        pl.lit(False).alias("attention_sampled"),
        pl.col("key").replace_strict(mapping, return_dtype=pl.String).alias("trend_id"),
    )
    base, active = write_propagation(run, counts)
    publication = read_json(path)
    result = {
        "input_signature": run.signature, "replay_signature": stamp, "catalog_rules": len(rules),
        "classifier": model.audit, "active_rows": active.height, "denominator_rows": base.height,
        "observation_n": dict(base.group_by("channel").agg(pl.col("n").sum()).iter_rows()),
        "observation_n_by_year": base.group_by(pl.col("date").dt.year().alias("year"), "channel")
        .agg(pl.col("n").sum()).sort("year", "channel").to_dicts(),
        "refreshed_at": datetime.now(ZoneInfo(run.study["timezone"])).isoformat(timespec="seconds"),
    }
    publication["observation_refresh"] = result
    write_json(path, publication, compact=True)
    for item in marker.parent.iterdir():
        item.unlink()
    marker.parent.rmdir()
    run.work.rmdir()
    print(f"Refreshed {len(rules):,} existing rules, {active.height:,} activity rows and "
          f"{base.height:,} denominator rows: {result['observation_n']}", flush=True)


def publish(run):
    if run.preset != "full":
        raise ValueError("The pilot cannot replace the official table")
    decisions_path = run.work / "decisions.json"
    study = read_json(decisions_path)
    expected = (run.bounds[1].year - run.bounds[0].year) * 12 + run.bounds[1].month - run.bounds[0].month + 1
    if len(study["months"]) != expected or study["months"] != run.months or study["signature"] != run.signature:
        raise ValueError("Complete current-period decisions are required")
    audit = run.work / "reference_results.json"
    if not audit.exists() or audit.stat().st_mtime_ns < decisions_path.stat().st_mtime_ns:
        raise ValueError("Run the independent group audit after the current adjudication")
    reference = read_json(audit)
    if reference.get("signature") != run.signature or reference.get("replay_signature") != study["replay_signature"]:
        raise ValueError("The independent audit does not correspond to the current rule replay")
    study["reference_evaluation"] = reference
    study["generation_method"] = "contextual_adoption_with_source_family_holdout"
    study["published_at"] = datetime.now(ZoneInfo(run.study["timezone"])).isoformat(timespec="seconds")
    study["storage"] = {"propagation_denominators": "rows_with_null_trend_id",
                        "c": "matching_observable_bvid_days_sampled_only_when_attention_sampled_is_true",
                        "active_c": "daily_active_source_family_count_in_classified_sample",
                        "independent_c": "first_independent_adoption_by_source_family_in_classified_sample",
                        "classification": "fixed_independent_bvid_probability_per_rule_and_channel",
                        "missing_exposure": "null_without_denominator"}
    official = ROOT / run.cfg["output"]
    previous = pl.read_parquet(official) if official.exists() else pl.DataFrame(schema=run.table_schema())
    existing_ids = {normalized(name): key for key, name in previous.select("trend_id", "trend_name").iter_rows()}
    by_keyword = defaultdict(set)
    for trend_id, keywords in previous.select("trend_id", "keywords").iter_rows():
        for keyword in keywords:
            by_keyword[normalized(keyword)].add(trend_id)
    last_id = max((int(key[2:]) for key in existing_ids.values()), default=0)
    reserved = {existing_ids[normalized(record["rule"]["name"])] for record in study["confirmed"]
                if normalized(record["rule"]["name"]) in existing_ids}
    claimed = set()
    rows, mapping = [], {}
    for record in study["confirmed"]:
        rule, time = record["rule"], record["time"]
        keywords = formal_keywords(record)
        trend_id = existing_ids.get(normalized(rule["name"]))
        if trend_id is None:
            shared = {key for keyword in keywords for key in by_keyword[normalized(keyword)]} - (reserved | claimed)
            if len(shared) == 1:
                trend_id = shared.pop()
            else:
                last_id += 1
                trend_id = f"TR{last_id:06d}"
        claimed.add(trend_id)
        record["trend_id"] = trend_id
        record.setdefault("rule_first_available_at", study["published_at"])
        if not record.get("carried_forward_reviewed"):
            mapping[rule["key"]] = trend_id
        rows.append({"trend_id": trend_id, "trend_name": rule["name"], "keywords": keywords,
                     "category": rule["category"], "start_date": date.fromisoformat(time["start_date"]),
                     "end_date": date.fromisoformat(time["end_date"]) if time["end_date"] else None})
    table = pl.DataFrame(rows, schema=run.table_schema())
    if table["trend_name"].n_unique() != table.height or table.filter(
        (pl.col("keywords").list.len() == 0) | (pl.col("start_date") > pl.col("end_date")).fill_null(False)
    ).height:
        raise ValueError("Invalid published name, date, or keyword list")
    sampled = study.pop("sampled_refit_counts", {})
    approved_branches = [(record["rule"]["key"], branch["branch_index"])
                         for record in study["confirmed"]
                         if record["rule"]["key"] in mapping and record["rule"]["key"] not in sampled
                         for branch in record["branches"]]
    counts, _, _ = replay_counts(run, approved_branches)
    counts = counts.with_columns(pl.lit(False).alias("attention_sampled"))
    selected_sampled = [row for key, rows in sampled.items() if key in mapping for row in rows]
    if selected_sampled:
        aligned = pl.DataFrame(selected_sampled).with_columns(
            pl.col("date").str.to_date(), pl.lit(True).alias("attention_sampled")
        ).lazy()
        schema = counts.collect_schema()
        counts = pl.concat([counts, aligned.select(pl.col(name).cast(dtype) for name, dtype in schema.items())])
    active = (counts.filter(pl.col("key").is_in(list(mapping)))
              .with_columns(pl.col("key").replace_strict(mapping, return_dtype=pl.String).alias("trend_id")))
    carried_ids = [record["trend_id"] for record in study["confirmed"] if record.get("carried_forward_reviewed")]
    if carried_ids:
        prior_counts = pl.scan_parquet(ROOT / run.runtime["permanent_propagation"])
        if "attention_sampled" not in prior_counts.collect_schema():
            prior_counts = prior_counts.with_columns(pl.lit(False).alias("attention_sampled"))
        prior_counts = prior_counts.filter(pl.col("trend_id").is_in(carried_ids)).select(active.collect_schema().names())
        active = pl.concat([active, prior_counts], how="vertical_relaxed")
    write_propagation(run, active)
    write_parquet(official, table)
    readback = pl.read_parquet(official)
    if not readback.equals(table) or readback.schema != table.schema:
        raise ValueError("The official table readback differs from the publication result")
    study["formal_readback"] = {"rows": readback.height, "columns": readback.columns}
    write_json(ROOT / run.runtime["permanent_evidence"], study, compact=True)
    print(f"Published and read back {readback.height:,} rows and {readback.width} fields", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("build", "adjudicate", "publish", "refresh-observation"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    {"build": build, "adjudicate": adjudicate, "publish": publish,
     "refresh-observation": refresh_observation}[args.stage](Run(args.preset))
