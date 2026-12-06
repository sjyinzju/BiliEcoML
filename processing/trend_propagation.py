"""Fit exposure-adjusted negative binomial baselines and propagation states."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, xlogy

from processing.trend_corpus import ROOT, Run, exposures, read_json, write_json, write_parquet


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


def fit_channel(run, cells, channel):
    shift = date.fromisoformat(run.cfg["observation"]["video_break"])
    period = (pl.col("date") >= shift).cast(pl.UInt8)
    if channel != "video":
        for boundary in run.cfg["observation"]["interaction_collection_boundaries"]:
            period += (pl.col("date") >= date.fromisoformat(boundary)).cast(pl.UInt8)
    cells = cells.with_columns(period.alias("regime"))
    y, n = (cells[column].to_numpy().astype(float) for column in ("c", "n"))
    base = cells.select(pl.struct("region", "regime").rank(method="dense").cast(pl.UInt32) - 1).to_series().to_numpy()
    mean, alpha, bic = nb_fit(y, n, base)
    bic_with_depth = None
    selected_depth = False
    if channel != "video" and cells["depth"].n_unique() > 1:
        by_depth = cells.select(
            pl.struct("region", "regime", "depth").rank(method="dense").cast(pl.UInt32) - 1
        ).to_series().to_numpy()
        extra_mean, extra_alpha, bic_with_depth = nb_fit(y, n, by_depth)
        if bic_with_depth < bic:
            mean, alpha, selected_depth = extra_mean, extra_alpha, True
    cells = cells.with_columns(pl.Series("expected_c", mean)).with_columns(
        (pl.col("expected_c") * pl.col("discovery_n") / pl.col("n")).alias("discovery_expected"),
        (pl.col("expected_c") * (1. - pl.col("discovery_n") / pl.col("n"))).alias("holdout_expected"),
    ).with_columns(
        (pl.col("holdout_expected") + alpha * pl.col("holdout_expected").pow(2)).alias("holdout_variance")
    )
    facts = {"channel": channel, "overdispersion": alpha, "bic": float(bic),
             "bic_with_interaction_depth": None if bic_with_depth is None else float(bic_with_depth),
             "used_interaction_depth": selected_depth}
    return cells, facts


def state_model(frame, seed):
    from hmmlearn.hmm import GaussianHMM
    from scipy.stats import nbinom, poisson
    from statsmodels.stats.multitest import multipletests

    dates = frame["date"].to_numpy().astype("datetime64[D]")
    scores = frame["discovery_value"].to_numpy().reshape(-1, 1)
    if len(scores) < 5 or np.var(scores) < 1e-8:
        return {"states": 1, "observations": len(scores), "windows": []}
    regimes = frame["regime"].to_numpy()
    discontinuity = np.flatnonzero((np.diff(dates).astype(int) != 1) | (np.diff(regimes) != 0)) + 1
    lengths = np.diff(np.r_[0, discontinuity, len(scores)])
    models = []
    for states in (1, 2):
        model = GaussianHMM(
            n_components=states, covariance_type="tied", random_state=seed,
            min_covar=1e-3, n_iter=60, implementation="log",
        )
        model.fit(scores, lengths)
        if np.isfinite(model.bic(scores, lengths)):
            models.append((model.bic(scores, lengths), model))
    bic, model = min(models, key=lambda pair: pair[0])
    windows = []
    if model.n_components > 1:
        active = np.argmax(model.means_.ravel())
        path = model.predict(scores, lengths)
        support = frame["holdout_c"].to_numpy()
        starts = (path == active)
        for i in range(len(starts)):
            if not starts[i] or (
                i and dates[i] - dates[i-1] == np.timedelta64(1, "D") and starts[i-1] and regimes[i] == regimes[i-1]
            ):
                continue
            j = i
            while (
                j + 1 < len(starts) and starts[j+1] and dates[j+1] - dates[j] == np.timedelta64(1, "D")
                and regimes[j] == regimes[j+1]
            ):
                j += 1
            # Replication uses independent BVs within the window, including at
            # least one day with a positive departure from expected propagation.
            actual = int(support[i:j+1].sum())
            if scores[i:j+1].mean() > 0:
                mu = float(frame["holdout_expected"][i:j+1].sum())
                variance = float(frame["holdout_variance"][i:j+1].sum())
                if mu <= 0:
                    continue
                if variance > mu + 1e-9:
                    size = mu**2 / (variance - mu)
                    probability = nbinom.sf(actual-1, size, size/(size+mu))
                else:
                    probability = poisson.sf(actual-1, mu)
                windows.append({
                    "start": str(dates[i]), "last_observed_active": str(dates[j]),
                    "end": None if j + 1 == len(starts) or dates[j+1] - dates[j] != np.timedelta64(1, "D")
                    or regimes[j] != regimes[j+1]
                    else str(dates[j]),
                    "holdout_bv_days": actual, "holdout_expected_bv_days": mu,
                    "holdout_p": float(probability),
                })
    proposed = len(windows)
    if windows:
        accepted, adjusted, _, _ = multipletests([item["holdout_p"] for item in windows], alpha=.05, method="fdr_bh")
        windows = [{**item, "holdout_q": float(q)} for item, q, keep in zip(windows, adjusted, accepted) if keep]
    return {
        "states": model.n_components, "observations": len(scores), "bic": float(bic),
        "means": model.means_.ravel().tolist(), "proposed_windows": proposed, "windows": windows,
    }


def weighted_trace(daily, regions):
    scoped = daily.filter(pl.col("region").is_in(regions) & (pl.col("discovery_n") > 0))
    return (
        scoped.group_by("date").agg(
            pl.len().alias("regions"), pl.col("regime").first(), pl.col("value", "discovery_value").mean(),
            pl.col("holdout_c", "holdout_expected", "holdout_variance").sum(),
        )
        .filter(pl.col("regions") == len(regions)).drop("regions").sort("date")
    )


def calendar_result(run, key, counts, n):
    traces, cubes, break_summary = [], [], []
    all_windows = []
    first_use = counts["date"].min()

    observed_regions = counts.select("region", "channel").unique()
    joined = (
        n.join(observed_regions, on=["region", "channel"], how="semi").join(counts.drop("key"), on=["date", "region", "channel", "holdout", "depth"], how="left")
        .with_columns(pl.col("c").fill_null(0))
    )
    if joined.select((pl.col("c") > pl.col("n")).any()).item():
        raise ValueError(f"Mixed observation units for {key}: C exceeds N")
    for (channel,), grouped in joined.partition_by(["channel"], as_dict=True).items():
        hit_regions = grouped.filter(pl.col("c") > 0)["region"].unique().to_list()
        if not hit_regions:
            continue
        pooled = (
            grouped.filter(pl.col("region").is_in(hit_regions))
            .group_by("date", "region", "depth").agg(
                pl.col("n", "c", "texts").sum(),
                pl.col("c").filter(pl.col("holdout")).sum().alias("holdout_c"),
                pl.col("c").filter(~pl.col("holdout")).sum().alias("discovery_c"),
                pl.col("n").filter(~pl.col("holdout")).sum().alias("discovery_n"),
            )
            .with_columns(pl.lit(channel).alias("channel"))
        )
        fit, facts = fit_channel(run, pooled, channel)
        daily = (
            fit.group_by("date", "region", "channel", "regime").agg(
                pl.col("c", "n", "texts", "expected_c", "holdout_c", "discovery_c", "discovery_n",
                       "holdout_expected", "holdout_variance", "discovery_expected").sum(),
            )
            .with_columns(
                (pl.col("c").log1p() - pl.col("expected_c").log1p()).alias("value"),
                (pl.col("discovery_c").log1p() - pl.col("discovery_expected").log1p()).alias("discovery_value"),
            )
            .sort("date", "region")
        )
        cubes.append(daily.with_columns(pl.lit(key).alias("key")))
        region_coverage = (
            daily.filter(pl.col("region") != run.cfg["observation"]["unknown_region"])
            .group_by("region").agg(pl.col("date").n_unique().alias("days"), pl.col("regime").n_unique().alias("regimes"))
        )
        # Fix the same equal weights for every date of the comparable-channel curve.
        comparable = region_coverage.filter(
            (pl.col("days") == daily["date"].n_unique()) & (pl.col("regimes") == daily["regime"].n_unique())
        )["region"].to_list()
        views = []
        if comparable:
            views.append(("comparable_regions", sorted(comparable), weighted_trace(daily, comparable)))
        # Select the local view using discovery data only, balancing concentration
        # and the uncertainty of a high rate from a very small denominator.
        local = daily.group_by("region").agg(pl.col("discovery_c", "discovery_n", "holdout_c").sum())
        local = local.filter(pl.col("discovery_c") > 0)
        if local.height:
            best = local.with_columns(
                (pl.col("discovery_c") * (pl.col("discovery_c") + 1).log() /
                 pl.col("discovery_n").sqrt()).alias("concentration")
            ).sort(["concentration", "region"], descending=[True, False])["region"][0]
            if [best] != comparable:
                views.append(("community", [best], weighted_trace(daily, [best])))
        for scope, regions, frame in views:
            result = state_model(frame, run.cfg["split"]["seed"])
            traces.append({**facts, "scope": scope, "regions": regions, **result})
            all_windows.extend({**window, "channel": channel, "scope": scope, "regions": regions}
                               for window in result["windows"])
            if scope == "comparable_regions":
                for month, label in [("2025-01", "before"), ("2025-02", "after")]:
                    subset = frame.filter(pl.col("date").dt.strftime("%Y-%m") == month)
                    raw = daily.filter(
                        pl.col("region").is_in(regions) & (pl.col("date").dt.strftime("%Y-%m") == month)
                    )
                    if subset.height:
                        break_summary.append({
                            "key": key, "channel": channel, "month": month, "side": label,
                            "raw_c": int(raw["c"].sum()), "observed_n": int(raw["n"].sum()),
                            "mean_adjusted_log_ratio": float(subset["value"].mean()),
                            "share_above_positive_top_decile": float(
                                (subset["value"] > max(0., frame["value"].quantile(.90))).mean()
                            ),
                        })
    all_windows.sort(key=lambda window: (window["start"], window["last_observed_active"]))
    replicated_months = (
        counts.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
        .group_by("month").agg(pl.col("holdout").n_unique().alias("cohorts"), pl.col("date").min())
        .filter(pl.col("cohorts") == 2).sort("month")
    )
    ongoing = replicated_months.height > 0 and replicated_months["month"][-1] == run.months[-1]
    first_replicated = replicated_months["date"].min()
    if all_windows:
        start = min(date.fromisoformat(item["start"]) for item in all_windows)
        latest = max(item["last_observed_active"] for item in all_windows)
        recent = [item for item in all_windows if item["last_observed_active"] == latest]
        end = date.fromisoformat(latest) if all(item["end"] for item in recent) else None
        basis = "replicated_active_window"
    else:
        start = first_replicated or first_use
        end = None
        basis = "replicated_usage_observation" if first_replicated else "continuous_usage_observation"
    if ongoing:
        start, end = min(start, first_replicated), None
        basis = "ongoing_usage_with_replicated_month"
    result = {
        "key": key, "first_observed_use": first_use, "start_date": start,
        "end_date": end, "views": traces, "active_windows": all_windows,
        "date_basis": basis, "first_replicated_month_onset": first_replicated,
    }
    return result, cubes, break_summary


def select_examples(run, keys):
    kept = {key: defaultdict(list) for key in keys}
    for month in run.months:
        review = read_json(run.work / "matched" / f"{month}.json")
        for item in review["examples"]:
            if item["key"] not in kept:
                continue
            for row in item["rows"]:
                group = (row["holdout"], row["accepted_by_rule"], row["channel"])
                kept[item["key"]][group].append(row)
    size = run.cfg["discovery"]["evidence"]["examples_per_query"]
    result = {}
    for key, records in kept.items():
        result[key] = []
        for group, rows in sorted(records.items()):
            unique = {}
            for row in sorted(rows, key=lambda item: (item["date"], item["bvid"])):
                unique.setdefault(row["bvid"], row)
            values = list(unique.values())
            take = np.linspace(0, len(values) - 1, min(size, len(values)), dtype=int)
            result[key].extend(values[i] for i in take)
    return result


def build(run):
    payload = read_json(run.work / "frozen_rules.json")
    decisions = read_json(run.work / "decisions.json")
    approved = {row["key"]: row for row in decisions["confirmed"]}
    rules = {row["key"]: row for row in payload["rules"]}
    counts = pl.scan_parquet([
        run.work / "matched" / f"{month}.parquet" for month in run.months
    ]).collect(engine="streaming")
    n = exposures(run).collect(engine="streaming")
    result, diagnostic, cubes = {}, [], []
    part_dir = run.work / "propagation_parts"

    def fit(key):
        marker = part_dir / f"{key}.json"
        cube = marker.with_suffix(".parquet")
        if marker.exists():
            previous = read_json(marker)
            return key, previous["result"], previous["diagnostics"], cube
        selected = counts.filter(pl.col("key") == key)
        if selected.is_empty() or selected["holdout"].n_unique() != 2:
            raise ValueError(f"Rule {key} has no direct replication in both BV cohorts")
        one, data, breaks = calendar_result(run, key, selected, n)
        write_parquet(cube, pl.concat(data))
        write_json(marker, {"result": one, "diagnostics": breaks})
        print(f"Propagation {key}: {len(one['active_windows'])} replicated windows, "
              f"{one['start_date']} to {one['end_date']}", flush=True)
        return key, one, breaks, cube

    with ThreadPoolExecutor(max_workers=run.runtime["local"]["propagation_workers"]) as pool:
        for key, one, breaks, cube in pool.map(fit, approved):
            result[key] = one
            diagnostic.extend(breaks)
            cubes.append(cube)
    examples = select_examples(run, approved)
    study = {
        "months": run.months, "coverage": read_json(run.work / "coverage.json"),
        "rule_frozen_at": payload["frozen_at"],
        "confirmed": [{"rule": rules[key], "decision": row, "time": result[key], "examples": examples[key]}
                      for key, row in approved.items()],
        "pending": decisions["pending"], "relations": decisions.get("relations", []),
        "break_diagnostics": diagnostic,
    }
    if cubes:
        path = run.work / "propagation.parquet"
        temp = path.with_suffix(".tmp")
        pl.scan_parquet(cubes).sink_parquet(temp, compression="zstd")
        temp.replace(path)
    write_json(run.work / "propagation.json", study)
    return study


def publish(run):
    if run.preset != "full":
        raise ValueError("Only a complete study-period run can publish the public catalog")
    study = read_json(run.work / "propagation.json")
    assert study["months"] == run.months
    assert len(study["confirmed"]) > 0
    if (run.work / "run_evidence.json").exists():
        study.update(read_json(run.work / "run_evidence.json"))
    counts = pl.scan_parquet([
        run.work / "matched" / f"{month}.parquet" for month in run.months
    ]).select("key", "date", "holdout").unique().collect(engine="streaming")
    evidence = ROOT / run.runtime["permanent_evidence"]
    previous = read_json(evidence) if evidence.exists() else {}
    existing_records = {row["rule"]["key"]: row for row in previous.get("confirmed", []) if "trend_id" in row}
    existing_ids = {key: row["trend_id"] for key, row in existing_records.items()}
    destination = ROOT / run.cfg["output"]
    existing = pl.read_parquet(destination) if destination.exists() else pl.DataFrame(schema=run.table_schema())
    next_id = 1 + max((int(code.removeprefix("TR")) for code in
                       [*existing["trend_id"].to_list(), *existing_ids.values()]), default=0)
    existing_names = dict(zip(existing["trend_name"], existing["trend_id"]))
    published_at = datetime.now(ZoneInfo(run.study["timezone"])).isoformat(timespec="seconds")
    study["published_at"] = published_at
    finalized, old = [], {}
    for row in study["confirmed"]:
        rule, timeline = row["rule"], row["time"]
        first_replicated = timeline.get("first_replicated_month_onset")
        if first_replicated and first_replicated < timeline["start_date"]:
            timeline["start_date"] = first_replicated
            timeline["date_basis"] = "first_replicated_usage_and_calibrated_windows"
        if timeline["end_date"]:
            end = date.fromisoformat(timeline["end_date"])
            later = counts.filter((pl.col("key") == rule["key"]) & (pl.col("date") > end))
            corroborated_later = (
                later.group_by(pl.col("date").dt.strftime("%Y-%m")).agg(pl.col("holdout").n_unique().alias("cohorts"))
                .filter(pl.col("cohorts") == 2).height
            )
            if corroborated_later:
                timeline["end_date"] = None
                timeline["end_censored_reason"] = "independent_usage_after_last_detected_active_window"
        for field, size in (("discovery_examples", 8), ("conditional_examples", 6), ("control_examples", 6)):
            rule[field] = rule.get(field, [])[:size]
    for row in sorted(study["confirmed"], key=lambda item: (item["time"]["start_date"], item["rule"]["name"])):
        rule, timeline = row["rule"], row["time"]
        trend_id = existing_ids.get(rule["key"]) or existing_names.get(rule["name"])
        if trend_id is None:
            trend_id, next_id = f"TR{next_id:06d}", next_id + 1
        row["trend_id"] = trend_id
        prior = existing_records.get(rule["key"], {})
        signature = ("branches", "channels", "cross_field")
        same_rule = all(prior.get("rule", {}).get(field) == rule.get(field) for field in signature)
        row["rule_first_available_at"] = prior.get("rule_first_available_at", published_at) if same_rule else published_at
        old[trend_id] = row
        finalized.append({
            "trend_id": trend_id, "trend_name": rule["name"], "category": rule["category"],
            "keywords": list(dict.fromkeys(
                branch[0] if len(branch) == 1 else f"{branch[0]}〔同语境含{' + '.join(branch[1:])}〕"
                for branch in rule["branches"]
            )),
            "start_date": date.fromisoformat(timeline["start_date"]),
            "end_date": date.fromisoformat(timeline["end_date"]) if timeline["end_date"] else None,
        })
    frame = pl.concat([
        existing.filter(~pl.col("trend_id").is_in(list(old))),
        pl.DataFrame(finalized, schema=run.table_schema()),
    ]).sort("trend_id")
    if frame["trend_id"].n_unique() != frame.height or frame["trend_name"].n_unique() != frame.height:
        raise ValueError("Duplicate trend ID or name in public catalog")
    study["confirmed"].extend(row for row in previous.get("confirmed", []) if row.get("trend_id") not in old)
    current_ids = {row["rule"]["key"]: row["trend_id"] for row in study["confirmed"]}
    for relation in study["relations"]:
        relation["left_id"] = current_ids[relation["left"]]
        relation["right_id"] = current_ids[relation["right"]]
    write_json(evidence, study)
    write_parquet(destination, frame)
    checked = pl.read_parquet(destination)
    if checked.schema != pl.Schema(run.table_schema()) or not checked.equals(frame):
        raise RuntimeError("Public catalog read-back failed")
    print(f"Verified {checked.height} public trends in {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("build", "publish"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    args = parser.parse_args()
    run = Run(args.preset)
    if args.stage == "build":
        build(run)
    else:
        publish(run)
