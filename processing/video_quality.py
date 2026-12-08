"""Clean and repack the configured video months without changing their schema."""

import argparse
from collections import defaultdict
import json
from datetime import date
from pathlib import Path
from shutil import copy2, disk_usage, rmtree
from tempfile import TemporaryDirectory

import duckdb
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from filelock import FileLock

from processing.trend_audit import load_cases
from processing.trend_corpus import Run, group_sources, source_info
from processing.video_ads import ad_metrics, compact_ads
from scripts.database import EMPTY_TEXT, ROOT, VIDEO_EMPTY_TEXT, ParquetStore
from scripts.finalize_raw import BV, bucket_video_ids, literal


CONFIG = ROOT / "configs" / "video_quality.yaml"
JUNK = VIDEO_EMPTY_TEXT.removesuffix("]*$") + "\ufffd]*$"
KEYBOARD_SYMBOLS = r"[\p{Z}\p{Cc}\p{Cf}._\-…—–·。@#$%^&*]*"
KEYBOARD_MASH = rf"^{KEYBOARD_SYMBOLS}(?:@#\$%\^|#\$%\^&|\$%\^&\*){KEYBOARD_SYMBOLS}$"
REFERENCE_TYPES = ("comment", "danmaku", "stats", "video_semantics", "trend_links")
TEXT_FIELDS = ("title", "description", "tags", "topic")
PROMOTION = (
    r"(?i)(?:京东自营旗舰店|满[0-9]+减[0-9]+|新服开启|购买链接|下单立减|领优惠券|"
    r"(?:(?:QQ|VX|微信)\s*[:：＋+]\s*[a-z0-9_]{5,}))"
)


def file_versions(paths):
    return {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}


def check_keys(store, cfg, work):
    paths = store._partition_paths("videos")
    parts = work / "bv_buckets"
    with duckdb.connect(config={
        "threads": "5", "memory_limit": "3GB", "temp_directory": str(work / "spill"),
        "max_temp_directory_size": "3GB", "preserve_insertion_order": "false",
        "partitioned_write_max_open_files": "64",
    }) as db:
        bucket_video_ids(db, paths, parts)
        period = f"month BETWEEN {literal(cfg['start'])} AND {literal(cfg['end'])}"
        scanned = invalid = duplicate_keys = excess = 0
        for part in parts.glob("bucket=*"):
            projection = f"read_parquet({literal(part / '*.parquet')}, hive_partitioning=false)"
            n, bad, dup, extra = db.execute(f"""
                SELECT sum(n), sum(bad), count(*) FILTER (WHERE recent > 0 AND n > 1),
                       sum(CASE WHEN recent > 0 THEN least(n - 1, recent) ELSE 0 END)
                FROM (
                    SELECT count(*) AS n, count(*) FILTER (WHERE {period}) AS recent,
                           count(*) FILTER (
                               WHERE {period} AND (NOT {BV}
                                   OR strftime(publish_date, '%Y-%m') IS DISTINCT FROM month)
                           ) AS bad
                    FROM {projection} GROUP BY bvid
                )
            """).fetchall()[0]
            scanned += n
            invalid += bad
            duplicate_keys += dup
            excess += extra
            for shard in part.glob("*.parquet"):
                shard.unlink()
            part.rmdir()
        parts.rmdir()
    result = dict(global_rows=scanned, invalid_rows=invalid, duplicate_bvids=duplicate_keys,
                  duplicate_excess_rows=excess)
    if invalid or duplicate_keys:
        raise ValueError(f"视频主键或日期需要先按现有归并流程校正：{result}")
    return result


def references(store):
    links = store.root / "TrendData" / "trend_links.parquet"
    sources = [
        store.scan("interactions").select("bvid", pl.col("content_type").alias("relation")),
        *(store.scan(table).select("bvid", pl.lit(table).alias("relation"))
          for table in ("stats", "video_semantics")),
    ]
    if links.is_file():
        sources.append(pl.scan_parquet(links).filter(pl.col("entity_type") == "video")
                       .select(pl.col("entity_id").alias("bvid"), pl.lit("trend_links").alias("relation")))
    return (pl.concat(sources).filter(pl.col("bvid").is_not_null()).group_by("bvid")
            .agg((pl.col("relation") == kind).sum().alias(kind) for kind in REFERENCE_TYPES)
            .collect(engine="streaming"))


def classify(frame, cfg, reference_ids, evidence_ids):
    title = pl.col("title").str.strip_chars()
    description = pl.col("description").str.strip_chars()
    defaults = cfg["default_titles"]
    description_template = "|".join(f"(?:{pattern})" for pattern in cfg["description_templates"])
    cleaned_description = description.str.replace_all(description_template, "").str.strip_chars()
    tags = pl.col("tags")
    tag = pl.element()
    cleaned_tags = tags.list.eval(tag.filter(~tag.fill_null("").str.contains(EMPTY_TEXT))).list.unique(maintain_order=True)
    topic = pl.col("topic")
    exporter = "|".join(f"(?:{pattern.removeprefix('(?i)')})" for pattern in cfg["export_labels"])
    opaque = title.str.contains(f"(?i)^(?:{exporter})$") & title.str.contains(r"[0-9]")
    # A 32-digit value can itself carry meaning. A hexadecimal export label
    # includes letters, as do the named recorders.
    opaque &= title.str.contains(r"(?i)[a-z]")
    split = title.str.split_exact("】", 1)
    prefix = split.struct.field("field_0")
    suffix = split.struct.field("field_1").str.strip_chars()
    bracketed_default = prefix.str.starts_with("【") & (prefix.str.len_chars() > 1) & suffix.is_in(defaults)
    frame = frame.with_columns(
        title.is_in(defaults).fill_null(False).alias("default_title"),
        opaque.fill_null(False).alias("export_title"),
        title.str.contains(f"(?:{JUNK})|(?:{KEYBOARD_MASH})").fill_null(False).alias("empty_title"),
        description.str.contains(f"(?:{JUNK})|(?:{KEYBOARD_MASH})").fill_null(False).alias("empty_description"),
        description.is_in(defaults).fill_null(False).alias("default_description"),
        (title.eq(description) & ~description.str.contains(JUNK)).fill_null(False).alias("repeated_description"),
        bracketed_default.fill_null(False).alias("default_suffix"),
        description.is_in(cfg["boilerplate_descriptions"]).fill_null(False).alias("commercial_boilerplate"),
        description.ne_missing(cleaned_description).alias("automatic_description"),
        cleaned_tags.alias("_tags"),
        pl.when(topic.str.contains(EMPTY_TEXT)).then(None).otherwise(topic).alias("_topic"),
    ).with_columns(
        pl.when(pl.any_horizontal("default_title", "export_title", "empty_title")).then(None)
        .when(pl.col("default_suffix")).then(prefix + "】").otherwise(pl.col("title")).alias("_title"),
        pl.when(pl.any_horizontal("empty_description", "default_description", "repeated_description",
                                  "commercial_boilerplate")).then(None)
        .when(pl.col("automatic_description")).then(cleaned_description.replace("", None))
        .otherwise(pl.col("description")).alias("_description"),
    ).with_columns(
        pl.any_horizontal(
            pl.col("_title", "_description").is_not_null(),
            pl.col("_tags").list.len().fill_null(0) > 0,
            pl.col("_topic").is_not_null(),
        ).alias("usable_context"),
    )
    weak = frame.filter(~pl.col("usable_context"))["bvid"]
    protected = [bvid for bvid in weak if bvid in reference_ids]
    return frame.with_columns(
        pl.col("bvid").is_in([*protected, *evidence_ids]).alias("protected"),
    ).with_columns(
        (~pl.col("usable_context") & ~pl.col("protected")).alias("removed"),
        *(pl.when(pl.col("protected")).then(pl.col(field)).otherwise(pl.col(f"_{field}")).alias(f"_{field}")
          for field in TEXT_FIELDS),
    )


def partition_metrics(frame):
    retained = ~pl.col("removed")
    changed = pl.any_horizontal([pl.col(field).ne_missing(pl.col(f"_{field}")) for field in TEXT_FIELDS]) & retained
    def size(*columns):
        return pl.sum_horizontal(pl.col(*columns).str.len_bytes().cast(pl.UInt64).fill_null(0)).sum()

    return frame.group_by("publish_date", "category").agg(
        pl.len().alias("rows_before"), retained.sum().alias("rows_after"),
        pl.col("usable_context").sum().alias("usable_context"),
        pl.col("protected").sum(),
        (pl.col("removed") & pl.col("default_title")).sum().alias("removed_default"),
        (pl.col("removed") & pl.col("export_title")).sum().alias("removed_export"),
        (pl.col("removed") & ~pl.col("default_title") & ~pl.col("export_title")).sum().alias("removed_empty"),
        changed.sum().alias("text_changed"),
        *((pl.col(name) & retained & ~pl.col("protected")).sum().alias(name)
          for name in ("default_title", "export_title", "empty_title", "empty_description",
                       "default_description", "repeated_description", "default_suffix", "commercial_boilerplate",
                       "automatic_description")),
        *((pl.col(field).ne_missing(pl.col(f"_{field}")) & retained).sum().alias(f"cleaned_{field}")
          for field in ("tags", "topic")),
        size("title", "description").alias("text_bytes_before"),
        size("_title", "_description").alias("text_bytes_after"),
    )


def pack_text(frame, cfg):
    # Move frequent templates together for the native Parquet dictionary and
    # ZSTD. All dates, codes, punctuation and remaining text are stored verbatim.
    title = pl.col("title").str.head(cfg["title_chars"]).str.replace_all(r"[0-9０-９]+", "0")
    description = pl.col("description").str.head(cfg["description_chars"])
    dkey = pl.when(description.str.len_bytes() >= 24).then(description)
    keys = frame.select(title.alias("_t"), dkey.alias("_d"))
    for name in ("_t", "_d"):
        common = (keys[name].drop_nulls().value_counts(name=name + "n")
                  .filter(pl.col(name + "n") >= cfg["min_occurrences"]))
        keys = keys.join(common, on=name, how="left", maintain_order="left")
    by_description = pl.col("_dn").fill_null(0) >= pl.col("_tn").fill_null(0)
    packing = keys.select(
        pl.when(by_description).then(pl.col("_d")).otherwise(pl.col("_t")).alias("_key"),
        pl.when(pl.col("_tn").is_null() & pl.col("_dn").is_null()).then(None)
        .when(by_description).then(pl.lit("description")).otherwise(pl.lit("title")).alias("_pack"),
    )
    packed = frame.with_columns(packing.get_columns())
    clustered = packed.filter(pl.col("_pack").is_not_null())
    counts = clustered.select(
        (pl.col("_pack") == "title").sum().alias("packed_title"),
        (pl.col("_pack") == "description").sum().alias("packed_description"),
        pl.any_horizontal(pl.col("title", "description").str.contains(PROMOTION)).sum().alias("packed_with_offer"),
    ).row(0, named=True)
    return pl.concat([
        packed.filter(pl.col("_pack").is_null()), clustered.sort("_pack", "_key", maintain_order=True),
    ]).select(frame.columns), counts


def source_copies(frame):
    marker = pl.any_horizontal(pl.col("title", "description").str.contains_any(["转载", "搬运", "切片", "原片", "录屏"]))
    link = pl.any_horizontal(pl.col("title", "description").str.contains(r"(?i)(?:bv[0-9a-z]{10}|youtu\.?be)"))
    rows = frame.filter(marker & link).select("bvid", "publish_date", *TEXT_FIELDS)
    for row in rows.iter_rows(named=True):
        source = source_info(row)
        origin = source["source_reference"]
        if source["source_basis"] == "copy_with_origin_link" and (
                origin.startswith("BV") or origin.startswith("url:youtube.com/watch?v=")):
            yield {**row, "origin": origin}


def source_mapping(rows):
    schema = {
        "bvid": pl.String, "publish_date": pl.Date,
        "origin": pl.String, "representative_bvid": pl.String, "occurrences": pl.UInt32,
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    keys = ["origin", *TEXT_FIELDS]
    row_schema = {
        "bvid": pl.String, "publish_date": pl.Date, "origin": pl.String,
        "title": pl.String, "description": pl.String, "tags": pl.List(pl.String), "topic": pl.String,
    }
    return (pl.DataFrame(rows, schema=row_schema).with_columns(
        pl.len().over(keys).alias("occurrences"),
        pl.col("bvid").sort_by("publish_date", "bvid").first().over(keys).alias("representative_bvid"),
    ).filter(pl.col("occurrences") > 1).select(*schema).sort("origin", "representative_bvid", "publish_date", "bvid"))


def process_month(path, store, cfg, reference_ids, evidence_ids, work):
    original = pq.ParquetFile(path)
    schema = store.schema("videos")
    measures, removed, copies = [], [], []
    packed = defaultdict(int)
    packing = cfg["packing"]
    output = work / path.name
    row_group_size = 262_144
    arrow_schema = pl.DataFrame(schema=schema).to_arrow().schema
    with pq.ParquetWriter(output, arrow_schema, compression=store.storage["compression"], compression_level=6) as writer:
        for batch in original.iter_batches(batch_size=packing["batch_rows"]):
            flagged = classify(pl.from_arrow(batch), cfg, reference_ids, evidence_ids)
            measures.append(partition_metrics(flagged))
            dropped = flagged.filter(pl.col("removed")).select(
                *schema.names(), pl.when(pl.col("default_title")).then(pl.lit("platform_default"))
                .when(pl.col("export_title")).then(pl.lit("export_label")).otherwise(pl.lit("empty")).alias("reason"),
            )
            # Filtered string views can keep the full input batch alive.
            removed.append(pl.DataFrame(dropped.rows(), schema=dropped.schema, orient="row"))
            kept = flagged.filter(~pl.col("removed"))
            copies.extend(source_copies(kept))
            clean = kept.with_columns(pl.col(f"_{field}").alias(field) for field in TEXT_FIELDS).select(schema.names())
            compact, stats = pack_text(clean, packing)
            table = compact.to_arrow()
            tags = table["tags"]
            if tags.null_count:
                # Compact the child offsets that Polars can leave inside null lists.
                tags = pc.filter(tags, pa.repeat(pa.scalar(True), len(tags)))
                table = table.set_column(table.schema.get_field_index("tags"), "tags", tags)
            writer.write_table(table, row_group_size=row_group_size)
            for key, value in stats.items():
                packed[key] += value
            del batch, flagged, dropped, kept, clean, compact, table, tags
    daily = pl.concat(measures).group_by("publish_date", "category").agg(pl.exclude("publish_date", "category").sum())
    categories = daily.group_by("category").agg(pl.exclude("publish_date", "category").sum()).sort("category")
    metrics = {**categories.select(pl.exclude("category").sum()).row(0, named=True), **packed,
               "date_category_cells_before": daily.height,
               "date_category_cells_after": daily.filter(pl.col("rows_after") > 0).height,
               "usable_date_category_cells": daily.filter(pl.col("usable_context") > 0).height,
               "month": path.stem, "bytes_before": path.stat().st_size}
    if (pq.read_metadata(output).num_rows != metrics["rows_after"]
            or pl.scan_parquet(output).collect_schema() != schema):
        raise ValueError(f"{path.name} 重写后的行或字段与预期不符")
    metrics["bytes_after"] = output.stat().st_size
    ad_output = work / (path.stem + ".ads.parquet")
    ads, ad_rows = compact_ads(output, ad_output, store, cfg["ads"],
                               reference_ids.union(evidence_ids, (copy["bvid"] for copy in copies)))
    if ad_rows.height:
        ad_output.replace(output)
    categories = ad_metrics(metrics, categories, ad_rows, output)
    return metrics, categories, pl.concat([*removed, ad_rows]), copies, ads


def evidence_panel(cfg):
    run = Run()
    assignment = defaultdict(set)
    summaries = []
    panels = (load_cases(run), load_cases(run, regression=True))
    for panel in panels:
        for case in panel["cases"]:
            witnesses = case["witnesses"]
            by_bvid = group_sources(witnesses)
            families = [by_bvid[doc["bvid"]]["source_group"] for doc in witnesses]
            target = [doc for doc in witnesses if cfg["start"] <= doc["date"][:7] <= cfg["end"]]
            summaries.append({
                "case": case["candidate"], "witnesses": len(witnesses), "target_witnesses": len(target),
                "source_groups": [families.index(group) for group in families],
                "uses": [(doc["bvid"], doc["date"], doc["channel"], doc["region"], doc["quote"],
                          doc["expected_use"], by_bvid[doc["bvid"]]["source_relation"]) for doc in witnesses],
            })
            if cfg["start"] <= case["month"] <= cfg["end"]:
                assignment[case["month"]].update(term.lower() for term in case["terms"])
    waves = {}
    for month, terms in assignment.items():
        title = pl.col("title").str.to_lowercase()
        columns = [(title.str.contains(term, literal=True).sum().alias(term)) for term in sorted(terms)]
        cells = run.store.scan("videos", month=month).group_by("publish_date", "category").agg(columns)
        cells = cells.filter(pl.any_horizontal(pl.exclude("publish_date", "category") > 0))
        waves[month] = cells.sort("publish_date", "category").collect(engine="streaming")
    return summaries, waves


def verify_evidence(cfg, witnesses, waves):
    after, after_waves = evidence_panel(cfg)
    if witnesses != after or any(not frame.equals(after_waves[month]) for month, frame in waves.items()):
        raise ValueError("独立例证或变体的逐日分区覆盖发生变化")


def finish(store, cfg, work, *, identity, years, target, others, reference_paths, unchanged,
           refs, witnesses, waves, months, distribution, removals, sources, ads):
    verify_evidence(cfg, witnesses, waves)
    history_updates = sum(unchanged[path] != version for path, version in file_versions(others).items())
    if any(unchanged[path] != version for path, version in file_versions(reference_paths).items()):
        refs = references(store)
    removed = pl.concat(removals)
    if removed.select(pl.col("bvid").is_in(refs["bvid"].implode()).any()).item():
        raise ValueError("待移除 BV 有关联记录")
    active = pl.scan_parquet(target).select("bvid").join(refs.lazy(), on="bvid", how="inner")
    counts = active.select(pl.col(*REFERENCE_TYPES).sum()).collect(engine="streaming").row(0, named=True)
    mapping = source_mapping(sources)
    ad_ledger = pl.concat(ads)
    out = store.data_root / "processed" / "video_quality"
    out.mkdir(parents=True, exist_ok=True)
    pl.concat(distribution).write_csv(work / "month_category.csv")
    mapping.write_parquet(work / "source_repetitions.parquet", compression="zstd")
    ad_path = out / "ad_repetitions.parquet"
    if ad_path.is_file():
        ad_ledger = pl.concat([ad_ledger, pl.read_parquet(ad_path)]).unique("bvid", keep="last")
    ad_ledger.write_parquet(work / ad_path.name, compression="zstd")
    removal_path = out / "removed_videos.parquet"
    if removal_path.is_file():
        removed = pl.concat([pl.read_parquet(removal_path), removed]).unique("bvid", keep="last")
    removed.write_parquet(work / removal_path.name, compression="zstd")
    result = {
        "identity": identity, "years_before": dict(sorted(years.items())), "months": months,
        "history_partitions_checked": len(others), "external_history_partitions_updated": history_updates,
        "history_rows_at_acceptance": {
            year: sum(pq.read_metadata(path).num_rows for path in others if path.stem.startswith(year))
            for year in sorted({path.stem[:4] for path in others})
        },
        "references": counts,
        "related_partitions_checked": len(reference_paths),
        "source_bvids": mapping.height, "source_groups": mapping["representative_bvid"].n_unique(),
        "ads_removed_by_type": dict(pl.concat(ads).filter(pl.col("removed")).group_by("ad_type").len().rows()),
        "panel": [{k: v for k, v in case.items() if k != "uses"} for case in witnesses],
        "variant_title_counts": {month: frame.select(pl.exclude("publish_date", "category").sum())
                                 .row(0, named=True) for month, frame in waves.items()},
    }
    (work / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name in ("month_category.csv", "source_repetitions.parquet", ad_path.name, removal_path.name, "summary.json"):
        (work / name).replace(out / name)
    return result


def write_receipt(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    partial.replace(path)


def stage_month(path, store, cfg, reference_ids, evidence_ids, work):
    receipt = work / f"{path.stem}.receipt.json"
    sidecars = [work / f"{path.stem}.{kind}.parquet" for kind in ("categories", "removed", "ads")]
    if receipt.is_file() and (work / path.name).is_file() and all(file.is_file() for file in sidecars):
        saved = json.loads(receipt.read_text(encoding="utf-8"))
    else:
        metrics, categories, removed, copies, ads = process_month(path, store, cfg, reference_ids, evidence_ids, work)
        for data, file in zip((categories, removed, ads), sidecars):
            data.write_parquet(file, compression="zstd")
        saved = {"metrics": metrics, "copies": copies}
        write_receipt(receipt, saved)
        pa.default_memory_pool().release_unused()
    for copy in saved["copies"]:
        if isinstance(copy["publish_date"], str):
            copy["publish_date"] = date.fromisoformat(copy["publish_date"])
    return saved["metrics"], sidecars, saved["copies"]


def execute(store, cfg, *, preview=None):
    paths = store._partition_paths("videos")
    target = [p for p in paths if cfg["start"] <= p.stem <= cfg["end"]]
    if preview and preview not in {p.stem for p in target}:
        raise ValueError(f"{preview} 不在视频清理区间内")
    others = list(set(paths) - set(target))
    reference_paths = [p for table in ("interactions", "stats", "video_semantics")
                       for p in store._partition_paths(table)]
    links = store.root / "TrendData" / "trend_links.parquet"
    if links.is_file():
        reference_paths.append(links)
    unchanged = file_versions([*others, *reference_paths])
    years = defaultdict(int)
    for path in paths:
        years[path.stem[:4]] += pq.read_metadata(path).num_rows
    versions = file_versions(target)
    refs = references(store)
    reference_ids = set(refs["bvid"])
    if preview:
        with TemporaryDirectory(prefix=".video-quality-", dir=store.data_root) as temporary:
            path = next(p for p in target if p.stem == preview)
            outcome, _, _, _, _ = process_month(path, store, cfg, reference_ids, set(), Path(temporary))
            return outcome

    work = store.data_root / ".state" / "video-quality-work"
    if not work.resolve().is_relative_to(store.data_root.resolve()):
        raise ValueError("视频处理的临时目录越出数据目录")
    run_receipt = work / "run.json"
    confirmed = store.data_root / ".state" / "trend_discovery" / "protected_confirmed_bvids.parquet"
    module = Path(__file__).resolve()
    inputs = [module, module.with_name("video_ads.py"), *paths, *reference_paths]
    if confirmed.is_file():
        inputs.append(confirmed)
    run_inputs = {"config": cfg, "files": {str(path): list(version) for path, version in file_versions(inputs).items()}}
    saved_run = json.loads(run_receipt.read_text(encoding="utf-8")) if run_receipt.is_file() else {}
    if run_inputs != saved_run.get("inputs"):
        if work.exists():
            rmtree(work)
        work.mkdir(parents=True)
        with TemporaryDirectory(prefix="keys-", dir=work) as scratch:
            identity = check_keys(store, cfg, Path(scratch))
        write_receipt(run_receipt, {"inputs": run_inputs, "identity": identity})
    else:
        identity = saved_run["identity"]
    print(json.dumps({"identity": identity}, ensure_ascii=False), flush=True)
    witnesses, waves = evidence_panel(cfg)
    evidence_ids = {item[0] for case in witnesses for item in case["uses"]}
    if confirmed.is_file():
        evidence_ids.update(pl.read_parquet(confirmed, columns=["bvid"])["bvid"])
    months, distribution, removal_files, sources, ad_files, backups = [], [], [], [], [], []
    for path in target:
        metrics, (categories, removed_rows, ad_ledger), copies = stage_month(
            path, store, cfg, reference_ids, evidence_ids, work,
        )
        print(json.dumps(metrics, ensure_ascii=False), flush=True)
        months.append(metrics)
        category_data = pl.read_parquet(categories)
        distribution.append(category_data.with_columns(pl.lit(path.stem).alias("month"))
                            .select("month", *category_data.columns))
        removal_files.append(removed_rows)
        sources.extend(copies)
        ad_files.append(ad_ledger)
    try:
        if file_versions(target) != versions:
            raise RuntimeError("待替换的月分区在处理期间被更新")
        for path in target:
            backup = work / (path.stem + ".original.parquet")
            copy2(path, backup)
            (work / path.name).replace(path)
            backups.append((backup, path))
        result = finish(store, cfg, work, identity=identity, years=years, target=target, others=others,
                        reference_paths=reference_paths, unchanged=unchanged, refs=refs, witnesses=witnesses,
                        waves=waves, months=months, distribution=distribution, removals=map(pl.read_parquet, removal_files),
                        sources=sources, ads=[pl.read_parquet(file) for file in ad_files])
    except BaseException:
        for backup, path in reversed(backups):
            (path).replace(work / path.name)
            backup.replace(path)
        raise
    rmtree(work)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", metavar="YYYY-MM", help="在临时文件中验证单个视频月分区")
    args = parser.parse_args()
    store = ParquetStore()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    with FileLock(store.data_root / ".state" / "videos.lock"):
        required = sum(p.stat().st_size for p in store._partition_paths("videos")
                       if cfg["start"] <= p.stem <= cfg["end"] and (not args.preview or p.stem == args.preview))
        if disk_usage(store.data_root).free < required + 4 * 1024**3:
            raise RuntimeError("D 盘可用空间不足以在验收前保留视频旧分区")
        result = execute(store, cfg, preview=args.preview)
    print(json.dumps(result if args.preview else {"completed_months": len(result["months"])},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
