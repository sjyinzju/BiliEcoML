"""Fit discovery-only exposure baselines and validate independently timed spread."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from datetime import date, datetime, timedelta
from pathlib import Path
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

def regime_column(run, *, pooled_carriers=False):
    phase = (pl.col("date") >= date.fromisoformat(run.cfg["observation"]["video_break"])).cast(pl.UInt8)
    applies = pl.lit(True) if pooled_carriers else pl.col("channel") != "video"
    for cutoff in run.cfg["observation"]["interaction_collection_boundaries"]:
        phase += ((pl.col("date") >= date.fromisoformat(cutoff)) & applies).cast(pl.UInt8)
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
    strata = ["week", "region", "regime", "depth"]
    weekly = frame.group_by(strata).agg(pl.col("dc", "dn").sum()).sort(strata)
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


def evaluate_one(run, key, counts, denoms, days, origin, *, activity=False, raw_total=None):
    measure = "active_c" if activity else "independent_c"
    if counts.is_empty() or counts.filter(~pl.col("holdout"))[measure].sum() <= 1:
        return {"key": key, "active_windows": [], "reason": "no_independent_discovery_propagation"}
    stats = counts.group_by("date", "region", "channel", "depth").agg(
        pl.col(measure).filter(~pl.col("holdout")).sum().alias("dc"),
        pl.col(measure).filter(pl.col("holdout")).sum().alias("vc"),
    )
    selected_regions = counts.filter(~pl.col("holdout")).group_by("channel", "region").agg(
        pl.col(measure).sum()
    ).filter(pl.col(measure) > 0).select("channel", "region")
    observed_scopes = [denoms[(channel, region)] for channel, region in selected_regions.iter_rows()
                       if (channel, region) in denoms]
    if not observed_scopes:
        return {"key": key, "active_windows": [], "reason": "missing_observable_bv_denominator"}
    cells = pl.concat(observed_scopes).join(
        stats, on=["date", "region", "channel", "depth"], how="left",
    ).with_columns(pl.col("dc", "vc").fill_null(0))
    settings = run.cfg["propagation"]
    lengths, false_rate = settings["time_windows"], settings["false_discovery_rate"]
    kits, suspects, fits = {}, [], []
    fitted_channels = []

    def propose(channel, region, fitted):
        trace, phase = calendar(fitted, days, origin)
        scope_key = channel, region
        kits[scope_key] = (trace, phase, fitted)
        suspects.extend(windows_for_scope(trace, phase, lengths, scope_key))

    for (channel,), scope in cells.group_by("channel"):
        if scope["dc"].sum() == 0 or scope["dn"].sum() == 0:
            continue
        fitted, info = fit_channel(scope, channel)
        fits.append(info)
        fitted_channels.append(fitted)
        regions = fitted.group_by("region").agg(pl.col("dc").sum()).filter(pl.col("dc") > 1)["region"]
        for region in regions:
            propose(channel, region, fitted.filter(pl.col("region") == region))
        if fitted["region"].n_unique() > 1:
            propose(channel, "*", fitted)

    # First adoption is counted once per source family across all carriers.
    # Pool these disjoint counts after learning carrier-specific exposure offsets.
    if not activity and len(fitted_channels) > 1:
        pooled = pl.concat(fitted_channels).with_columns(regime_column(run, pooled_carriers=True))
        propose("*", "*", pooled)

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
        trace, phase, fitted = kits[scope_key]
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
        observed = fitted.filter(
            pl.col("date").is_between(date.fromisoformat(str(days[start])), date.fromisoformat(str(days[stop])))
        ).group_by("channel", "region").agg(pl.col("dc", "vc").sum()).filter((pl.col("dc") + pl.col("vc")) > 0)
        strata = sorted(observed.select("channel", "region").iter_rows())
        scope = "pooled_carriers" if channel == "*" else ("pooled_regions" if region == "*" else "region")
        tested.append({
            "measure": measure, "channel": channel, "scope": scope,
            "strata": strata, "regions": sorted({region for _, region in strata}),
            "start": str(days[start]), "last_active": str(days[stop]),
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
            "channels": sorted({channel for row in windows for channel, _ in row["strata"]}),
            "raw_matches_less_first_adoptions": int(
                (counts["c"].sum() if raw_total is None else raw_total) - counts["independent_c"].sum()),
            "long_tail_from": last_date}




COLLECTION_BREAKS = (
    ("2025-01", "2025-02", ("video", "comment", "danmaku")),
    ("2025-10", "2025-11", ("comment", "danmaku")),
    ("2025-11", "2025-12", ("comment", "danmaku")),
    ("2025-12", "2026-01", ("comment", "danmaku")),
)


def break_diagnostics(run, counts=None, *, raw=None):
    """Compare the same regional and depth mix across collection changes."""
    if counts is None:
        counts, _, _ = replay_counts(run)
    strata = ["region", "channel", "depth"]
    month_expr = pl.col("date").dt.strftime("%Y-%m").alias("month")
    observed = exposures(run).filter(~pl.col("holdout")).with_columns(month_expr).group_by(
        "month", *strata
    ).agg(pl.col("n").sum())
    discovery = ~pl.col("holdout") & ~pl.col("key").str.contains("~", literal=True)
    month_keys = ["key", "month", *strata]
    observed_hits = (counts.filter(discovery).with_columns(month_expr)
                     .group_by(month_keys).agg(pl.col("independent_c").sum().alias("c")))
    if raw is not None:
        # A raw match without an adoption still participates in this comparison.
        present = raw.filter(discovery).with_columns(month_expr).select(month_keys).unique()
        observed_hits = (present.join(observed_hits, on=month_keys, how="left")
                         .with_columns(pl.col("c").fill_null(0)).collect(engine="streaming").lazy())
    results = []
    for before, after, channels in COLLECTION_BREAKS:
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


def replay_counts(run, branches=None, source_families=None, *, complete_keys=(), sparse=False,
                  adoption_events: pl.LazyFrame | None = None):
    """Count archived routes using cached adoptions or a LazyFrame of newly scored adoptions.

    Supplied events must identify matches on the existing sampled routes.
    Pass the selected branches and their complete keys to restrict the original attention series.
    """
    paths = [run.work / "matched" / f"{month}.parquet" for month in run.months]
    families, roots = source_families if source_families is not None else replay_families(run)
    families = with_source_root(families, roots)
    if adoption_events is None:
        adoption_events = pl.scan_parquet([path.with_suffix(".adopted.parquet") for path in paths])
    else:
        schema = adoption_events.collect_schema()
        if "reference" in schema:
            adoption_events = adoption_events.filter(~pl.col("reference"))
        event_date = pl.col("date")
        if schema["date"] == pl.String:
            event_date = event_date.str.to_date()
        adoption_events = adoption_events.select(
            "key", event_date.cast(pl.Date), "region", "channel", "holdout",
            pl.col("depth").cast(pl.UInt8), "bvid", "source_group", pl.col("branch").cast(pl.Int64),
        )
    events = with_source_root(adoption_events, roots)
    if branches is not None:
        selected = pl.DataFrame(branches, schema={"key": pl.String, "branch": pl.Int64}, orient="row")
        allowed = selected.lazy()
        families = families.join(allowed, on=["key", "branch"], how="semi")
        events = events.join(allowed, on=["key", "branch"], how="semi")
    raw = pl.scan_parquet(paths)
    if branches is not None and not sparse:
        complete = pl.Series("key", list(complete_keys), dtype=pl.String).implode()
        raw = raw.filter(pl.col("key").is_in(complete))
        trimmed = selected.filter(~pl.col("key").is_in(complete))
        if not trimmed.is_empty():
            keys = ["key", *DEPTH_STRATUM]
            trimmed_keys = trimmed["key"].unique().implode()
            branch_scope = trimmed.with_columns(pl.col("branch").cast(pl.Int32)).lazy()
            # Each monthly partition has disjoint dates in these count keys.
            sliced_counts = []
            for path in paths:
                monthly = (pl.scan_parquet(path.with_suffix(".branches.parquet"))
                           .filter(pl.col("key").is_in(trimmed_keys))
                           .join(branch_scope, on=["key", "branch"], how="semi")
                           .select(*keys, "bvid").unique().group_by(keys)
                           .agg(pl.len().cast(pl.UInt64).alias("c")).collect(engine="streaming"))
                sliced_counts.append(monthly)
            raw = pl.concat([raw, pl.concat(sliced_counts).lazy()])
    return replay_count_frames(raw, families, events, sparse=sparse)


def replay_count_frames(raw, families, events, *, sparse=False):
    source_keys = ["key", "source_group"]
    heldout = events.filter(pl.col("holdout"))
    heldout_groups = heldout.select(source_keys).unique()
    discovery_groups = (families.filter(~pl.col("holdout")).select(source_keys)
                        .join(heldout_groups, on=source_keys, how="semi").unique())
    events = pl.concat([
        events.filter(~pl.col("holdout")),
        heldout.join(discovery_groups, on=source_keys, how="anti"),
    ])
    first = (events.sort("date", "bvid", "channel")
             .unique(subset=["key", "source_group"], keep="first", maintain_order=True))
    keys = ["key", *DEPTH_STRATUM]
    first_cell = first.group_by(keys).agg(pl.len().cast(pl.UInt64).alias("independent_c"))
    daily = events.sort("bvid").unique(subset=["key", "date", "channel", "source_group"], keep="first")
    activity = daily.group_by(keys).agg(pl.len().cast(pl.UInt64).alias("active_c"))
    if sparse:
        # The replay writes raw attention before adoption in the same cell.
        # The exposure grid supplies the observed cells with zero adoptions.
        data = (pl.concat([first_cell, activity], how="diagonal")
                .group_by(keys).agg(pl.col("independent_c", "active_c").sum()))
    else:
        data = (raw.join(first_cell, on=keys, how="left").join(activity, on=keys, how="left")
                .with_columns(pl.col("independent_c", "active_c").fill_null(0)))
    return data, events, first


def estimate_windows(run, key, frame, denoms, days, day_offset, *, raw_total=None):
    settings = run.cfg["propagation"]
    n = frame["independent_c"].sum()
    v = frame.filter(pl.col("holdout"))["independent_c"].sum()
    if n < settings["min_adoption_families"] or v < settings["min_holdout_families"]:
        return {"key": key, "active_windows": [], "reason": "too_few_new_adoption_families",
                "independent_adoptions": n, "holdout_adoptions": v}
    result = evaluate_one(run, key, frame, denoms, days, day_offset, raw_total=raw_total)
    if frame["active_c"].sum() > n and result["active_windows"]:
        recurring = evaluate_one(run, key, frame, denoms, days, day_offset, activity=True, raw_total=raw_total)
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


def build(run, *, motif_input=None):
    if motif_input is not None:
        return build_motif(run, motif_input)

    from threadpoolctl import threadpool_limits

    from processing.trend_evidence import freeze, replay_revision

    frozen = freeze(run)
    match_manifest = read_json(run.work / "matched" / "signature.json")
    stamp = replay_revision(frozen, match_manifest["classifier"])
    if match_manifest["signature"] != stamp or sorted(match_manifest["months"]) != sorted(run.months):
        raise ValueError("Complete rule replay is required before estimating adoption windows")
    rule_keys = [rule["key"] for rule in frozen["rules"]]
    del frozen
    print(f"Preparing source-family support for {len(rule_keys):,} rules", flush=True)
    observed, _, first = replay_counts(run, sparse=True)
    support = (first.group_by("key").agg(pl.len().alias("families"), pl.col("holdout").sum().alias("holdout"))
               .collect(engine="streaming"))
    totals = {key: (n, v) for key, n, v in support.iter_rows()}
    settings = run.cfg["propagation"]
    viable = support.filter((pl.col("families") >= settings["min_adoption_families"])
                            & (pl.col("holdout") >= settings["min_holdout_families"]))["key"]
    del support
    print(f"Preparing propagation and exposure counts for {len(viable):,} supported rules", flush=True)
    counts = observed.collect(engine="streaming")
    raw = pl.scan_parquet([run.work / "matched" / f"{month}.parquet" for month in run.months])
    raw_totals = dict(raw.select("key", "c").filter(pl.col("key").is_in(viable.implode()))
                      .group_by("key").agg(pl.col("c").sum()).collect(engine="streaming").iter_rows())
    fitting = counts.filter(pl.col("key").is_in(viable.implode()))
    starts = np.datetime64(run.bounds[0])
    days = np.arange(starts, np.datetime64(run.bounds[1]) + np.timedelta64(1, "D"))
    denoms = grid(run).partition_by("channel", "region", as_dict=True)
    groups = fitting.partition_by("key", as_dict=True, include_key=False)
    del fitting
    print(f"Fitting adoption windows for {len(groups):,} rules", flush=True)
    result = {}
    fitted = 0
    batch_size = 512
    day_offset = int(starts.astype(int))
    workers = min(run.runtime["local"].get("replay_workers", 2), len(groups)) if run.preset == "full" else 1

    def fit(key):
        return estimate_windows(run, key, groups[key,], denoms, days, day_offset, raw_total=raw_totals[key])

    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(limits=1, user_api="blas"))
        fit_many = stack.enter_context(ThreadPoolExecutor(max_workers=workers)).map if workers > 1 else map
        for start in range(0, len(rule_keys), batch_size):
            batch = rule_keys[start:start + batch_size]
            fits = fit_many(fit, (key for key in batch if (key,) in groups))
            for key in batch:
                if (key,) not in groups:
                    n, v = totals.get(key, (0, 0))
                    result[key] = {"key": key, "active_windows": [], "reason": "too_few_new_adoption_families",
                                   "independent_adoptions": n, "holdout_adoptions": v}
                    continue
                result[key] = next(fits)
                fitted += 1
                if fitted % batch_size == 0:
                    print(f"Adoption window fits: {fitted:,} / {len(groups):,}", flush=True)
    del groups
    print("Checking propagation around archive collection changes", flush=True)
    diagnostic_months = sorted({month for before, after, _ in COLLECTION_BREAKS
                                if before in run.months and after in run.months for month in (before, after)})
    diagnostic_raw = (pl.scan_parquet([run.work / "matched" / f"{month}.parquet" for month in diagnostic_months])
                      if diagnostic_months else None)
    item = {"replay_signature": stamp, "months": run.months, "candidates": result,
            "break_diagnostics": break_diagnostics(run, counts=counts.lazy(), raw=diagnostic_raw)}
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


def window_strata(window):
    return {tuple(stratum) for stratum in window["strata"]} if "strata" in window else {
        (window["channel"], region) for region in window["regions"]
    }


def in_window(row, window):
    if not window["start"] <= row["date"] <= window["last_active"]:
        return False
    if "strata" in window:
        return any(row["channel"] == channel and row["region"] == region for channel, region in window["strata"])
    return row["channel"] == window["channel"] and row["region"] in window["regions"]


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
    if row.get("joint_use"):
        # Replay already matched the full branch in a usable original passage.
        return True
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


LONG_INTERACTION_MIN_CHARS = 32


def distinct_interaction_witnesses(rows):
    from processing.trend_association import COMPACT, MENTION, normal

    originals = {}
    for row in sorted(rows, key=lambda row: row["cohort"] != "discovery"):
        if row["active"] and row["channel"] != "video" and row["cohort"] != "reference":
            quote = COMPACT.sub("", MENTION.sub("", normal(row["text"])))
            if len(quote) >= LONG_INTERACTION_MIN_CHARS:
                origin = row["cohort"], row["source_group"]
                if originals.setdefault(quote, origin) != origin:
                    continue
        yield row


def automatic_reuse(rows, minimum):
    from processing.trend_association import COMPACT, EXPRESSION, MENTION, ROLE_SLOT, WORK_TITLE, candidate_pattern, normal

    qualified = [
        row for row in rows if row.get("use_evidence")
        and row.get("source_relation") not in ("mechanical", "original")
        and (row.get("release_witness") or row.get("joint_use") or (
            row["channel"] == "video"
            and row["use_evidence"] == "注明原作并提供新创作署名或制作过程"
            and normalized_title(row["candidate"]) in {
                normalized_title(work) for work in WORK_TITLE.findall(normal(row.get("title")))
            }
        ))
        and grounded_witness(row)
    ]
    repeated_lines = defaultdict(set)
    for row in qualified:
        if row["channel"] != "video":
            quote = COMPACT.sub("", MENTION.sub("", normal(row["text"])))
            if 10 <= len(quote) < LONG_INTERACTION_MIN_CHARS:
                repeated_lines[row["branch"], quote].add(row["source_group"])
    # Each branch needs observable new work contexts. Repeated words remain
    # eligible when the works supplying those words are different.
    witnesses = []
    scenes = defaultdict(dict)
    authors = defaultdict(set)
    for row in qualified:
        if (row["channel"] != "video" and not row.get("joint_use")
                and row["use_evidence"] == "原文把表达用于具体角色或新场景"):
            body = MENTION.sub("", normal(row["text"]))
            pattern = candidate_pattern(row["candidate"])
            match = pattern.search(body)
            if (not ROLE_SLOT.search(body[:match.start()]) and not EXPRESSION.search(pattern.sub(" ", body))
                    and len(repeated_lines[row["branch"], COMPACT.sub("", body)]) < minimum):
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
    return witnesses


def witness_refs(rows):
    return [{"bvid": row["bvid"], "quote": row.get("witness_quote", row["text"]),
             "use_evidence": row.get("use_evidence")}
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


def activity_summary(adopted, *, include_daily=False):
    daily = (adopted.group_by("date").agg(pl.col("source_group").n_unique().alias("families"))
             .sort("date"))
    result = {"first_adoption_date": str(daily["date"][0]),
              "peak_date": str(daily["date"][daily["families"].arg_max()]),
              "peak_daily_source_families": int(daily["families"].max()),
              "last_observed_adoption_date": str(daily["date"][-1]),
              "source_families": adopted["source_group"].n_unique()}
    if include_daily:
        result["daily_source_families"] = [[str(day), count] for day, count in daily.iter_rows()]
    return result


def motif_witness_rows(rows):
    for row in rows:
        use = row.get("motif_use") or {}
        quote = use.get("quote")
        fields = ("title", "text", "description") if row["channel"] == "video" else ("text",)
        active = bool(quote and any(quote in (row.get(field) or "") for field in fields))
        row = {**row, "date": str(row["date"]), "active": active}
        if active:
            row.update(label="participation" if row.get("label") == "participation" else "adoption",
                       witness_quote=quote, use_evidence=use.get("action"))
        yield row


def corroborate_windows(run, rule, time, rows, active_branches, events, families, semantic, *, motif=None):
    """Corroborate fitted windows with independently sourced original passages.

    When a frozen motif is supplied, each reviewed row can carry an exact
    motif_use quote and action. The fitted events must retain their original BV.
    """
    reviewed_motif = motif is not None
    if reviewed_motif and not motif:
        return None
    minimum = run.cfg["propagation"]["min_holdout_families"]
    min_adoptions = run.cfg["propagation"]["min_adoption_families"]
    manual = not reviewed_motif and bool(semantic.get("validated"))
    method = "motif_model" if reviewed_motif else ("codex" if manual else "model")
    manual_refs = semantic.get("witnesses", [])
    valid, uncorroborated, eligible, discovery_examples = [], [], [], []
    branches = defaultdict(list)
    branch_roles = rule.get("branch_roles", ["primary", *(["variant"] * (len(rule["branches"]) - 1))])
    rows = list(motif_witness_rows(rows) if reviewed_motif else distinct_interaction_witnesses(rows))
    for window in time["active_windows"]:
        start, stop = date.fromisoformat(window["start"]), date.fromisoformat(window["last_active"])
        strata = window_strata(window)
        scope = pl.any_horizontal([pl.col("channel").eq(channel) & pl.col("region").eq(region)
                                   for channel, region in sorted(strata)])
        predicate = pl.col("date").is_between(start, stop) & scope
        uses = active_branches.filter(predicate)
        family = uses if window["measure"] == "active_c" else events.filter(predicate)
        if family["source_group"].n_unique() < min_adoptions:
            uncorroborated.append(window)
            continue
        heldout_family = set(family.filter(pl.col("holdout"))["source_group"])
        discovery_family = set(family.filter(~pl.col("holdout"))["source_group"])
        matches = [row for row in rows if row["active"] and window["start"] <= row["date"] <= window["last_active"]
                   and (row["channel"], row["region"]) in strata and row["cohort"] != "reference"]
        if reviewed_motif:
            allowed = set(uses.select("branch", "source_group", "holdout", "bvid", pl.col("date").cast(pl.String),
                                      "channel", "region").iter_rows())
            matches = [row for row in matches if
                       (row["branch"], row["source_group"], row["cohort"] == "holdout", row["bvid"],
                        row["date"], row["channel"], row["region"]) in allowed]
        else:
            allowed = set(uses.select("branch", "source_group", "holdout").iter_rows())
            matches = [row for row in matches if
                       (row["branch"], row["source_group"], row["cohort"] == "holdout") in allowed]
        holdout = [row for row in matches if row["cohort"] == "holdout"
                   and row["source_group"] in heldout_family]
        discoveries = [row for row in matches if row["cohort"] == "discovery"
                       and row["source_group"] in discovery_family]
        if reviewed_motif:
            seen_bvids, seen_families = set(), set()
            confirmed_discovery, corroboration = [], []
            for cohort, verified in ((discoveries, confirmed_discovery), (holdout, corroboration)):
                for row in cohort:
                    bvid, group = row["bvid"], row["source_group"]
                    if bvid not in seen_bvids and group not in seen_families:
                        verified.append(row)
                        seen_bvids.add(bvid)
                        seen_families.add(group)
            proof = [*confirmed_discovery, *corroboration]
            replicated = {row["branch"] for row in proof}
        else:
            if manual:
                witnesses = [row for row in holdout if any(
                    row["bvid"] == ref["bvid"] and ref["quote"] in row["text"] for ref in manual_refs
                )]
                discovered = independent_witnesses(discoveries)
            else:
                witnesses = automatic_reuse(holdout, minimum)
                discovered = automatic_reuse(discoveries, minimum)
            replicated = {row["branch"] for row in witnesses} & {row["branch"] for row in discovered}
            corroboration = independent_witnesses([row for row in witnesses if row["branch"] in replicated])
            confirmed_discovery = independent_witnesses([row for row in discovered if row["branch"] in replicated])
            proof = [row for row in witnesses if row["branch"] in replicated]
        replayed_families = set(uses.filter(pl.col("branch").is_in(replicated))["source_group"])
        verified_family = family.filter(pl.col("source_group").is_in(replayed_families))
        if (len(corroboration) < minimum or len(confirmed_discovery) < minimum
                or verified_family["source_group"].n_unique() < min_adoptions):
            uncorroborated.append(window)
            continue
        observed = (families.filter(predicate).group_by("source_group")
                    .agg(pl.col("bvid").n_unique().alias("bvs")).sort("bvs", "source_group", descending=[True, False]))
        top = observed.row(0, named=True)
        observed_bvs = families.filter(predicate)["bvid"].n_unique()
        outside = verified_family.filter(pl.col("source_group") != top["source_group"])["source_group"].n_unique()
        for row in proof:
            branches[row["branch"]].append(row)
        valid.append({**window, "adoption_families": verified_family["source_group"].n_unique(),
                      "holdout_families": verified_family.filter(pl.col("holdout"))["source_group"].n_unique(),
                      "corroborated_holdout_families": len(corroboration),
                      "witness_method": method,
                      "attention_spread": {"classified_bvids": observed_bvs, "largest_source_group": top,
                                           "largest_source_share": top["bvs"] / observed_bvs,
                                           "new_adoptions_outside_largest_source": outside}})
        eligible.extend(corroboration)
        discovery_examples.extend(confirmed_discovery)
    if not valid:
        return None
    eligible = independent_witnesses(eligible)
    if manual:
        rule = {**rule, **{field: semantic[field] for field in ("name", "category", "definition", "origin")
                           if semantic.get(field)}}
    participation = sum(row["label"] == "participation" for row in eligible) > len(eligible) / 2
    if not rule.get("definition"):
        primary = 0 if 0 in branches else max(branches, key=lambda i: len(independent_witnesses(branches[i])))
        phrase = rule["branches"][primary][0]
        behavior = "参与" if participation else "跨场景引用"
        name = (rule.get("name") or phrase) if primary == 0 else "＋".join(rule["branches"][primary])
        rule = {**rule, "name": name,
                "definition": motif if reviewed_motif else f"围绕「{phrase}」在独立作品中的{behavior}。"}
    if not rule.get("category"):
        rule = {**rule, "category": observed_category(eligible, participation)}
    rule = {**rule, "status": "adoption", "witnesses": witness_refs(discovery_examples)}
    semantic = {**semantic, "method": method,
                "witnesses": witness_refs(eligible), "discovery_witnesses": witness_refs(discovery_examples)}
    end = max(item["last_active"] for item in valid)
    statuses = {item["followup"]["status"] for item in valid if item["last_active"] == end}
    status = next(label for label in ("active_at_study_end", "study_boundary", "coverage_insufficient", "declined")
                  if label in statuses)
    time = {**time, "active_windows": valid, "uncorroborated_windows": uncorroborated,
            "episodes": compact_episode(valid),
            "start_date": min(item["start"] for item in valid), "end_date": end if status == "declined" else None,
             "end_status": status, "channels": sorted({channel for item in valid for channel, _ in window_strata(item)}),
             "scopes": sorted({region for item in valid for region in item["regions"]}),
            "activity": activity_summary(active_branches.filter(pl.col("branch").is_in(list(branches))))}
    if reviewed_motif:
        branch_roles = list(branch_roles)
        form_roles = {"core": "primary", "variant": "variant", "derivative": "derivative"}
        for index, items in branches.items():
            votes = Counter(form_roles[kind] for row in independent_witnesses(items)
                            if (kind := (row.get("motif_use") or {}).get("form_kind")) in form_roles)
            if votes:
                branch_roles[index] = votes.most_common(1)[0][0]
        rule["branch_roles"] = branch_roles
    records = [{"terms": rule["branches"][i], "branch_index": i, "role": branch_roles[i],
                "holdout_source_families": len(independent_witnesses([row for row in items if row["cohort"] == "holdout"])),
                "examples": items[:12]}
               for i, items in sorted(branches.items())]
    if len(records) > 1:
        for record in records:
            adopted = active_branches.filter(pl.col("branch") == record["branch_index"])
            record["activity"] = activity_summary(adopted, include_daily=True)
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
        for row in matched_examples(run, month, keys=estimates):
            key = row["key"]
            if (key, row["branch"]) in approved_pairs and any(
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


def fit_motif_propagation(run, rules, witnesses, *, branches=None):
    """Fit and corroborate a frozen model scope against a completed occurrence review.

    The rule definition is frozen from discovery. Reviewed passages identify sampled
    archived occurrences. Optional branch pairs retain their original replay indices.
    """
    rules_by_key = {rule["key"]: rule for rule in rules}
    selected = ({(key, index) for key, rule in rules_by_key.items() for index in range(len(rule["branches"]))}
                if branches is None else set(branches))
    family_frame, roots = replay_families(run)
    scope_schema = {"key": pl.String, "branch": pl.Int64}
    event_schema = {"key": pl.String, "date": pl.String, "region": pl.String, "channel": pl.String,
                    "holdout": pl.Boolean, "depth": pl.UInt8, "bvid": pl.String,
                    "source_group": pl.String, "branch": pl.Int64}
    event_fields = list(event_schema)
    scope = pl.DataFrame(sorted(selected), schema=scope_schema, orient="row")
    sampled = (family_frame.filter(pl.col("key").is_in(scope["key"].unique().implode()))
               .join(scope.lazy(), on=["key", "branch"], how="semi").unique().collect(engine="streaming"))
    source_roots = {group: roots[group] for group in sampled["source_group"].unique() if group in roots}
    del roots

    originals = defaultdict(list)
    rows = []
    for witness in motif_witness_rows(witnesses):
        if (witness["key"], witness["branch"]) in selected and witness["active"] and not witness.get("reference"):
            originals[witness["key"]].append(witness)
            rows.append({field: witness[field] for field in event_fields})
    adoption = pl.DataFrame(rows, schema=event_schema).with_columns(pl.col("date").str.to_date())
    adoption = adoption.join(sampled.select(event_fields).unique(), on=event_fields, how="semi").unique()
    dates = np.arange(np.datetime64(run.bounds[0]), np.datetime64(run.bounds[1]) + np.timedelta64(1, "D"))
    offset = int(dates[0].astype(int))
    denoms = grid(run).partition_by("channel", "region", as_dict=True)
    candidates, confirmed = {}, {}
    pending = selected
    while pending:
        by_key = defaultdict(set)
        for key, index in pending:
            by_key[key].add(index)
        complete = [key for key, indexes in by_key.items() if len(indexes) == len(rules_by_key[key]["branches"])]
        scope = pl.DataFrame(sorted(pending), schema=scope_schema, orient="row")
        observed_families = sampled.join(scope, on=["key", "branch"], how="semi")
        counts, active, first = replay_counts(run, sorted(pending), (observed_families.lazy(), source_roots),
                                              complete_keys=complete, adoption_events=adoption.lazy())
        frames = pl.collect_all([counts, active, first, with_source_root(observed_families.lazy(), source_roots)],
                               engine="streaming")
        partitions = [frame.partition_by("key", include_key=False, as_dict=True) for frame in frames]
        pending = set()
        for key, proposed in sorted(by_key.items()):
            frame = partitions[0].get((key,), frames[0].clear().drop("key"))
            time = estimate_windows(run, key, frame, denoms, dates, offset)
            candidates[key] = time
            if not time["active_windows"]:
                continue
            rule = rules_by_key[key]
            proof = [{**row, "source_group": source_roots.get(row["source_group"], row["source_group"])}
                     for row in originals[key]]
            record = corroborate_windows(run, rule, time, proof, *(p[(key,)] for p in partitions[1:]),
                                         {}, motif=rule["definition"])
            if record is None:
                continue
            verified = {branch["branch_index"] for branch in record["branches"]}
            if verified != proposed:
                pending.update((key, index) for index in verified)
                continue
            confirmed[key] = record
    return candidates, list(confirmed.values()), adoption.lazy()


def motif_archive(run, motif_input):
    folder = Path(motif_input).resolve()
    if folder == run.work.resolve():
        raise ValueError("Use a separate directory for motif input and fitted results")
    manifest = read_json(folder / "manifest.json")
    archive = copy(run)
    archive.work = (folder / manifest.get("replay_work", ".")).resolve()
    checkpoint = read_json(archive.work / "matched" / "signature.json")
    if (manifest["months"] != run.months or sorted(checkpoint["months"]) != run.months
            or manifest["replay_signature"] != checkpoint["signature"]):
        raise ValueError("The motif inputs and attention replay must cover the same observation period")
    return folder, manifest, archive


def motif_records(folder, rows):
    if isinstance(rows, str):
        with (folder / rows).open(encoding="utf-8") as stream:
            yield from map(json.loads, stream)
    else:
        yield from rows


def build_motif(run, motif_input):
    folder, manifest, archive = motif_archive(run, motif_input)
    families = {row["id"]: row for row in motif_records(folder, manifest["families"])}
    rules = list(motif_records(folder, manifest["rules"]))
    if len(rules) != len({rule["key"] for rule in rules}):
        raise ValueError("Each motif family must have exactly one replay rule")
    complete = set(manifest["completed_keys"])
    frozen = [{**rule, "definition": families[rule["key"]]["motif"],
               "candidate_keys": families[rule["key"]]["members"],
               "discovery_examples": families[rule["key"]]["discovery_passages"]}
              for rule in rules if rule["key"] in complete]
    branches = manifest.get("branches")
    if branches is not None:
        branches = [(key, index) for key, index in branches if key in complete]
    witnesses = motif_records(folder, manifest["witnesses"])
    if frozen:
        candidates, confirmed, adoption = fit_motif_propagation(archive, frozen, witnesses, branches=branches)
    else:
        raise ValueError("No motif has a complete occurrence assignment")

    counts_path = folder / "adopted.parquet"
    write_parquet(counts_path, adoption.collect(engine="streaming"))
    established = {record["rule"]["key"] for record in confirmed}
    by_key = {rule["key"]: rule for rule in rules}
    disposition = []
    for key, family in families.items():
        rule = by_key.get(key, {})
        time = candidates.get(key, {})
        if key in established:
            status, reason = "confirmed", "motif_use_and_independent_propagation"
        elif not rule:
            status, reason = "insufficient_evidence", "motif_has_no_replay_routes"
        elif key not in complete:
            status, reason = "pending", "occurrence_assignment_incomplete"
        else:
            status = "insufficient_evidence"
            reason = time.get("reason", "replicated_peak_lacks_independent_common_use")
        disposition.append({"key": key, "name": rule.get("name", family["motif"]),
                            "terms": rule.get("branches", ()), "status": status, "reason": reason})
        if key in established:
            disposition.extend({"key": member, "name": family["motif"], "target": key,
                                "status": "merged", "reason": "direct_comparison_of_model_confirmed_use"}
                               for member in family["members"] if member != key)
    result = {"months": run.months, "signature": run.signature, "replay_signature": manifest["replay_signature"],
              "candidates": candidates, "confirmed": sorted(
                  confirmed, key=lambda record: (record["time"]["start_date"], record["rule"]["name"])),
              "candidate_disposition": disposition,
              "validation_summary": {"groups_replayed": len(complete),
                                     "groups_with_replicated_windows": sum(
                                         bool(row["active_windows"]) for row in candidates.values()),
                                     "model_confirmed": len(confirmed),
                                     "incomplete_occurrence_assignments": len(set(by_key) - complete)}}
    write_json(folder / "propagation.json", result, compact=True)
    print(f"Motif propagation: {len(confirmed):,} confirmed / {len(candidates):,} fully scored families", flush=True)
    return result


def adjudicate(run, *, motif_input=None, review_workbook=None):
    if review_workbook is not None:
        from processing.trend_review import APPROVED, read_candidate_review, resolve_candidate_merges

        decisions = read_candidate_review(review_workbook)
        accepted = [key for key, decision in decisions.items() if decision["verdict"] in APPROVED]
        merged = resolve_candidate_merges(decisions)
        receipt = {"months": run.months, "signature": run.signature, "workbook": review_workbook.name,
                   "accepted": accepted, "merged": merged, "decisions": decisions}
        target = run.work / "candidate_review.json"
        if decisions or target.exists():
            write_json(target, receipt, compact=True)
        print(f"工作簿确认 {len(accepted):,} 项，归并 {len(merged):,} 项，共填写 {len(decisions):,} 项", flush=True)
        return receipt
    if motif_input is not None:
        folder, manifest, _ = motif_archive(run, motif_input)
        path = folder / "propagation.json"
        spread = read_json(path)
        if (spread["signature"] != run.signature or spread["replay_signature"] != manifest["replay_signature"]
                or path.stat().st_mtime_ns < (folder / "adopted.parquet").stat().st_mtime_ns):
            raise ValueError("Rebuild propagation for the current motif replay before adjudication")
        book = {key: value for key, value in spread.items() if key != "candidates"}
        book["classifier"] = manifest.get("classifier", {"method": "motif_model"})
        write_json(folder / "decisions.json", book, compact=True)
        print(f"Motif adjudication: {len(book['confirmed']):,} families ready for independent audit", flush=True)
        return book

    from processing.trend_evidence import (
        CONTEXT_JOIN, freeze, json_array_records, matched_examples, replay_revision, semantic_candidates,
        share_proof_fields, term_key,
    )

    frozen = freeze(run)
    spread = read_json(run.work / "propagation.json")
    manifest = read_json(run.work / "matched" / "signature.json")
    stamp = replay_revision(frozen, manifest["classifier"])
    if spread["replay_signature"] != stamp or spread["months"] != run.months:
        raise ValueError("Rebuild propagation for the current replay before adjudication")
    windows_by_key = {key: value["active_windows"] for key, value in spread["candidates"].items()
                      if value["active_windows"]}
    print(f"Collecting original passages for {len(windows_by_key):,} replicated rules", flush=True)
    families, roots = replay_families(run)
    proof = defaultdict(list)
    for month in run.months:
        for row in matched_examples(run, month, keys=windows_by_key):
            if any(in_window(row, w) for w in windows_by_key[row["key"]]):
                row["source_group"] = roots.get(row["source_group"], row["source_group"])
                proof[row["key"]].append(row)
    bounds = pl.DataFrame(
        [(key, date.fromisoformat(min(w["start"] for w in windows)),
          date.fromisoformat(max(w["last_active"] for w in windows))) for key, windows in windows_by_key.items()],
        schema={"key": pl.String, "_start": pl.Date, "_stop": pl.Date}, orient="row",
    ).lazy()

    def window_rows(frame):
        return (frame.join(bounds, on="key", how="inner")
                .filter(pl.col("date").is_between(pl.col("_start"), pl.col("_stop")))
                .drop("_start", "_stop").collect(engine="streaming"))

    _, active, first = replay_counts(run, source_families=(families, roots))
    events = window_rows(first)
    empty_events = events.clear().drop("key")
    events = events.partition_by("key", include_key=False, as_dict=True)
    # Load only statistical survivors. Each month's evidence is scanned once
    # for the whole catalog, independent of the number of surviving windows.
    active_branches = (active.filter(pl.col("key").is_in(list(windows_by_key)))
                       .select("key", "branch", "source_group", "holdout", "date", "channel", "region")
                       .unique().collect(engine="streaming").partition_by("key", include_key=False, as_dict=True))
    by_family = window_rows(with_source_root(families, roots)).partition_by("key", include_key=False, as_dict=True)
    print("Updating candidate dispositions from the review ledger", flush=True)
    audit_by_key = {row["key"]: row for row in json_array_records(
        run.work / "review_inputs.json", "candidate_disposition", object_pairs_hook=share_proof_fields,
    )}
    audit_by_key.update((row["key"], row) for row in frozen.get("supplements", ()))
    for item in frozen.get("unresolved_context", []):
        audit_by_key[item["key"]].update(item)
    confirmed, excluded = [], frozen["excluded"].copy()
    explained = run.work / "release_witnesses.json"
    stored_reviews = read_json(explained) if explained.exists() else {}
    decisions = stored_reviews.get("decisions", {}) if stored_reviews.get("replay_signature") == stamp else {}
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
        if (key,) not in active_branches or (key,) not in by_family:
            continue
        rows = proof[key]
        semantic = decisions.get(key, {})
        if semantic.get("exclude"):
            audit.update(status="excluded", reason=semantic["exclude"])
            continue
        record = corroborate_windows(run, rule, time, rows, active_branches[(key,)],
                                     events.get((key,), empty_events), by_family[(key,)], semantic)
        if record is None:
            audit.update(status="insufficient_evidence", reason="replicated_peak_lacks_independent_common_use")
            continue
        confirmed.append(record)
        audit.update(status="confirmed", reason="concrete_use_independent_adoption_and_exposure_adjusted_replication")
    del proof, events, active_branches, by_family
    print(f"Checking verified branches for {len(confirmed):,} initially confirmed rules", flush=True)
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
        verified_terms = {frozenset(item["terms"]) for item in record["branches"]}
        verified.update(term_key(CONTEXT_JOIN.join(sorted(alias["terms"]))) for alias in rule.get("aliases", [])
                        if alias.get("terms") and frozenset(alias["terms"]) in verified_terms)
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


def keyword_identity(value):
    anchor, marker, qualifiers = value.partition("〔同语境含")
    terms = [anchor, *qualifiers.rstrip("〕").split(" + ")] if marker else [anchor]
    return tuple(sorted(normalized(term) for term in terms))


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


def publish(run, *, review_workbook):
    from tempfile import TemporaryDirectory

    from processing.trend_review import reviewed_catalog

    if run.preset != "full":
        raise ValueError("The pilot cannot replace the official table")
    with TemporaryDirectory(dir=run.work, prefix=".review-publication-") as temp:
        prepared = reviewed_catalog(run, review_workbook, Path(temp))
        if prepared is None:
            print("工作簿尚无已确认的热梗或潮流", flush=True)
            return
        study, counts = prepared
        return write_catalogue(run, study, counts)


def write_catalogue(run, study, counts):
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
            by_keyword[keyword_identity(keyword)].add(trend_id)
    last_id = max((int(key[2:]) for key in existing_ids.values()), default=0)
    direct_ids = [record.get("prior_trend_id") or existing_ids.get(normalized(record["rule"]["name"]))
                  for record in study["confirmed"]]
    reserved = set(direct_ids)
    claimed = set()
    rows, mapping = [], {}
    for record, trend_id in zip(study["confirmed"], direct_ids, strict=True):
        rule, time = record["rule"], record["time"]
        keywords = formal_keywords(record)
        if trend_id is None:
            shared = {key for keyword in keywords for key in by_keyword[keyword_identity(keyword)]} - (reserved | claimed)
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
    if table["trend_id"].n_unique() != table.height or table["trend_name"].n_unique() != table.height or table.filter(
        (pl.col("keywords").list.len() == 0) | (pl.col("start_date") > pl.col("end_date")).fill_null(False)
    ).height:
        raise ValueError("Invalid published name, date, or keyword list")
    counts = counts.with_columns(pl.lit(False).alias("attention_sampled"))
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
    parser.add_argument("--motif-input", type=Path)
    parser.add_argument("--review-workbook", type=Path, help="从已填写的候选表读入用户判断")
    args = parser.parse_args()
    if args.review_workbook is not None and (args.stage not in {"adjudicate", "publish"} or args.motif_input is not None):
        parser.error("--review-workbook supports adjudicate and publish for the complete candidate workbook")
    if args.stage == "publish" and args.review_workbook is None:
        parser.error("发布需要 --review-workbook 指定已填写的候选表")
    run = Run(args.preset)
    if args.review_workbook is not None:
        {"adjudicate": adjudicate, "publish": publish}[args.stage](run, review_workbook=args.review_workbook)
    elif args.stage == "refresh-observation":
        if args.motif_input is not None:
            parser.error("--motif-input is available for build, adjudicate, and publish")
        refresh_observation(run)
    else:
        {"build": build, "adjudicate": adjudicate}[args.stage](run, motif_input=args.motif_input)
