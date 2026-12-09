"""Read archived partitions and maintain small exact-exposure and discovery summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import numpy as np
import polars as pl
import yaml

from scripts.database import COLUMN_TYPES, EMPTY_TEXT, ROOT, VIDEO_EMPTY_TEXT, ParquetStore

CONFIG = ROOT / "TrendData" / "trend_discovery.yaml"
STRATUM = ["date", "region", "channel", "holdout"]
DEPTH_STRATUM = [*STRATUM, "depth"]
DOC = ["bvid", *STRATUM, "text"]
CORPUS_FORMAT = 4
DELIMITERS = r"""[\r\n，,。！？!?；;：:、/|\[\]【】《》「」『』〈〉（）()“”"<>]+"""
REPLY_PREFIX = r"^\s*回复\s*@[^:\n]{1,80}\s*[:：]\s*"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8") as stream:
        if compact:
            json.dump(data, stream, ensure_ascii=False, separators=(",", ":"), default=str)
        else:
            json.dump(data, stream, ensure_ascii=False, indent=2, default=str)
    partial.replace(path)


def write_parquet(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    frame.write_parquet(partial, compression="zstd")
    partial.replace(path)


class Run:
    def __init__(self, preset="full", config=CONFIG, *, samples_only=False):
        config = Path(config)
        self.cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        self.study = yaml.safe_load((ROOT / self.cfg["study"]).read_text(encoding="utf-8"))
        self.store = ParquetStore(ROOT)
        self.runtime = self.cfg["runtime"]
        self.base = ROOT / self.runtime["work_dir"]
        self.work = self.base / preset
        self.corpus = self.base / "corpus"
        self.work.mkdir(parents=True, exist_ok=True)
        self.corpus.mkdir(parents=True, exist_ok=True)
        relevant = {key: self.cfg[key] for key in ("inputs", "observation", "split", "discovery", "propagation")}
        self.bounds = [self.store.start, self.store.end]
        lexical = self.cfg["discovery"]["lexical"]
        semantic = self.cfg["discovery"]["semantic"]
        tables = {self.cfg["inputs"][kind]["table"] for kind in ("videos", "interactions")}
        self.partitions = {}
        for table in sorted(tables):
            self.partitions[table] = {}
            for path in self.store._partition_paths(table):
                info = path.stat()
                self.partitions[table][path.stem] = (info.st_size, info.st_mtime_ns)
        identity = {
            "format": CORPUS_FORMAT,
            "partitions": self.partitions,
            "region": self.cfg["inputs"]["videos"]["region"],
            "unknown_region": self.cfg["observation"]["unknown_region"],
        }
        self.input_signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        revision = [relevant, self.input_signature]
        self.signature = hashlib.sha256(json.dumps(revision, sort_keys=True).encode()).hexdigest()
        sampling_fields = ("sample_seed", "sample_per_week_stratum")
        corpus_settings = {
            "format": CORPUS_FORMAT,
            "bounds": [day.isoformat() for day in self.bounds],
            "inputs": {key: self.cfg["inputs"][key] for key in ("videos", "interactions")},
            "unknown_region": self.cfg["observation"]["unknown_region"],
            "split": {key: value for key, value in self.cfg["split"].items() if key != "method"},
            "lexical": {key: lexical[key] for key in (*sampling_fields, "clause_lengths", "sketch_width")},
            "semantic": {key: semantic[key] for key in sampling_fields},
            "sample_text_chars": self.runtime["working_text_chars"],
        }
        self.corpus_signature = hashlib.sha256(json.dumps(corpus_settings, sort_keys=True).encode()).hexdigest()
        self.preset = preset
        if samples_only:
            self.months = sorted(p.name.split(".")[0] for p in self.corpus.glob("*.embedding.parquet"))
        elif preset == "pilot":
            self.months = self.runtime["pilot_months"]
        else:
            self.months = sorted(
                path.stem for path in self.store._partition_paths(self.cfg["inputs"]["videos"]["table"])
                if self.store.start.strftime("%Y-%m") <= path.stem <= self.store.end.strftime("%Y-%m")
            )

    def bucket(self, identity="bvid"):
        split = self.cfg["split"]
        value = pl.col(identity) if isinstance(identity, str) else identity
        return value.hash(seed=split["seed"]) % split["total_buckets"]

    def reference(self, identity="bvid"):
        return (self.bucket(identity) < self.cfg["split"]["reference_buckets"]).alias("reference")

    def split(self, identity="bvid"):
        split = self.cfg["split"]
        return (self.bucket(identity) < split["holdout_buckets"] + split["reference_buckets"]).alias("holdout")

    def unique_video_context(self, month):
        start = self.cfg["observation"].get("deduplicate_video_context_from")
        return start is not None and month >= start

    def region(self):
        value = pl.col(self.cfg["inputs"]["videos"]["region"]).str.strip_chars()
        return value.replace("", None).fill_null(self.cfg["observation"]["unknown_region"]).alias("region")

    def videos(self, month, *, context=False):
        spec = self.cfg["inputs"]["videos"]
        fields = [
            pl.col(name).list.join("\n") if self.store.schema(spec["table"])[name] == pl.List(pl.String)
            else pl.col(name)
            for name in spec["text"]
        ]
        host_fields = ["title", "description", "tags", "topic"] if context else ["title"]
        return (
            self.store.scan(spec["table"], month=month).select(
                "bvid", pl.col(spec["date"]).alias("date"), self.region(),
                pl.lit("video").alias("channel"), *host_fields,
                pl.concat_str(fields, separator="\n", ignore_nulls=True).alias("text"),
            ).filter(pl.col("date").is_between(*self.bounds))
        )

    def lookup(self):
        path = self.base / "interaction_video_lookup.parquet"
        marker = path.with_suffix(".json")
        if (not path.is_file() or not marker.is_file() or
                read_json(marker).get("input_signature") != self.input_signature or
                "title" not in pl.scan_parquet(path).collect_schema()):
            spec = self.cfg["inputs"]
            interaction_bv = (self.store.scan(spec["interactions"]["table"]).select("bvid").unique()
                              .collect(engine="streaming").get_column("bvid").implode())
            video_index = self.store.scan(spec["videos"]["table"]).filter(pl.col("bvid").is_in(interaction_bv)).select(
                "bvid", self.region(), pl.col(spec["videos"]["date"]).alias("published"),
                "title", "description", "tags", "topic",
            )
            print("Indexing one host metadata record per interaction BV", flush=True)
            partial = path.with_suffix(".tmp")
            video_index.sink_parquet(
                partial, compression="zstd", maintain_order=False, engine="streaming",
            )
            partial.replace(path)
            write_json(marker, {"input_signature": self.input_signature})
        return pl.scan_parquet(path)

    def month_signature(self, month):
        video = self.cfg["inputs"]["videos"]["table"]
        interaction = self.cfg["inputs"]["interactions"]["table"]
        files = [self.partitions[table].get(month) for table in (video, interaction)]
        hosts = None
        if files[1] is not None:
            # A video from another month can supply the date and region of a current interaction.
            interaction_ids = self.store.scan(interaction, month=month).select("bvid").unique()
            hosts = (
                self.lookup().select("bvid", "region", "published")
                .join(interaction_ids, on="bvid", how="semi")
                .select(pl.len(), pl.struct("bvid", "region", "published").hash(seed=617).sum().alias("digest"))
                .collect(engine="streaming").row(0)
            )
        inputs = [files, hosts]
        if self.unique_video_context(month):
            inputs.append("unique_video_context")
        return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()

    def interactions(self, month):
        spec = self.cfg["inputs"]["interactions"]
        return (
            self.store.scan(spec["table"], month=month)
            .select("bvid", pl.col(spec["date"]).alias("date"), pl.col(spec["type"]).alias("channel"),
                    pl.col(spec["text"]).alias("text"))
            .filter(pl.col("date").is_between(*self.bounds) & pl.col("channel").is_in(spec["channels"]))
            .join(self.lookup().select("bvid", "region", "published"), on="bvid", how="left")
        )

    def video_batches(self, month, *, context=False):
        return self.videos(month, context=context).collect_batches(
            chunk_size=self.runtime["batch_rows"], maintain_order=False, engine="streaming",
        )

    def interaction_month(self, month):
        raw = self.interactions(month).collect(engine="streaming")
        missing, early = raw.select(
            pl.col("published").is_null().sum(),
            (pl.col("date") < pl.col("published")).sum(),
        ).row(0)
        rows = usable(raw.filter(pl.col("date") >= pl.col("published"))).select(
            "bvid", "date", "region", "channel", "text"
        ).with_columns(self.split(), self.reference())
        return rows, {"raw": raw.height, "missing_bv": missing, "before_publish": early, "usable": rows.height}

    def table_schema(self):
        fields = self.study["trend_data"]["tables"]["trends"]
        return {column: COLUMN_TYPES[dtype][0] for column, dtype in fields.items()}


def host_context(run, bvids):
    """Enrich selected interaction witnesses without expanding the interaction corpus."""
    ids = set(bvids)
    if not ids:
        return {}
    frame = run.lookup().filter(pl.col("bvid").is_in(list(ids))).collect(engine="streaming")
    return {row.pop("bvid"): row for row in frame.iter_rows(named=True)}


COPY_PREFIX = re.compile(
    r"^[\W_]*(?:外网|跨站|授权|获授权|油管|抖音|tiktok|youtube|twitter|ins|短剧|官方|直播)?\s*"
    r"(?:转载|搬运(?=[\W_]|自|$)|切片(?=[\W_]|熟|$)|原片(?=[\W_]|直出|放送|$))(?:\s*自)?"
    r"|^[\W_]*(?:外网|跨站|授权|获授权|油管|抖音|tiktok|youtube|twitter|ins)\s*搬运", re.IGNORECASE,
)
COPY_TITLE = re.compile(
    r"[【\[（(][^】\]）)\n]{0,18}(?:转载|搬运(?=[\W_]|自)|仅切片|直播切片|原片(?=[\W_])|直播录屏)"
    r"[^】\]）)\n]{0,10}[】\]）)]"
    r"|(?:转载自|搬运自)\s*\S|(?:全程录屏|原片直出|官方原片|直播原片|直播切片|纯搬运)(?:[\W_]|$)",
    re.IGNORECASE,
)
COPY_DESCRIPTION = re.compile(
    r"(?:^|\n)\s*[-—]*\s*(?:本视频为搬运|本视频为转载|转载自|搬运自|转载来源|未经授权转载|"
    r"已获.{0,12}授权转载|纯搬运|同源切片)\s*[:：]?", re.IGNORECASE,
)
ORIGINAL_TITLE = re.compile(r"^[\W_]*(?:首发原片|官方原版|官方首发|原片首发|原作完整放送)(?:[\W_]|$)")
FIRST_PART = re.compile(r"第\s*[1-9一二三四五六七八九十百零两][0-9一二三四五六七八九十百零两]{0,3}\s*[集话章回]|(?:[\W_]|^)(?:ep|part|p)\s*[.\- ]?\d{1,3}\b", re.IGNORECASE)
ATTRIBUTION = re.compile(
    r"(?:^|\n|[。；;])\s*(?:转载自|搬运自|转载来源|原视频(?:链接|地址)?|原稿件|原片链接|视频来源|"
    r"原链接|来源|出处|本家|原曲链接|原曲出处|灵感来源)\s*[:：]?\s*([^\n。；;]{1,260})", re.IGNORECASE,
)
ORIGINAL_HEADING = re.compile(r"(?:^|\n)\s*原标题\s*[:：]\s*([^\n]{5,180})")
BV_LINK = re.compile(r"(?<![A-Za-z0-9])[Bb][Vv][A-Za-z0-9]{10}(?![A-Za-z0-9])")
SOURCE_URL = re.compile(r"https?://[^\s<>'\"，。；;【】]+", re.IGNORECASE)


def normalized_title(title):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", title).casefold())


def work_fields(row):
    title, description = row.get("title"), row.get("description")
    if not title and row.get("channel") == "video":
        title, _, fallback = (row.get("text") or "").partition("\n")
        description = description or fallback
    return title or "", description or ""


def copied_title(title, description):
    original = ORIGINAL_HEADING.search(description)
    if original:
        return normalized_title(original[1])
    trimmed = COPY_TITLE.sub("", COPY_PREFIX.sub("", title))
    trimmed = re.sub(r"[（(【\[ ]*(?:高清|高画质|完整版|纯享|修复版)[）)】\] ]*$", "", trimmed)
    return normalized_title(trimmed)


def linked_source(text, current_bvid):
    for match in BV_LINK.finditer(text):
        bvid = "BV" + match[0][2:]
        if bvid != current_bvid:
            return bvid
    for match in SOURCE_URL.finditer(text):
        try:
            url = urlsplit(match[0].rstrip(").，。；;"))
        except ValueError:
            continue
        host = re.sub(r"^(?:www|m)\.", "", url.hostname or "")
        path = url.path.rstrip("/")
        if host == "youtu.be" and path:
            return f"url:youtube.com/watch?v={path.lstrip('/')}"
        if host == "youtube.com":
            video = parse_qs(url.query).get("v", [""])[0]
            if not video and path.startswith(("/shorts/", "/live/", "/embed/")):
                video = path.rsplit("/", 1)[-1]
            if re.fullmatch(r"[A-Za-z0-9_-]{11}", video):
                return f"url:youtube.com/watch?v={video}"
            continue
        if host.endswith("bilibili.com") and not path.startswith("/video/"):
            continue
        if host and ".." not in host and path and not path.startswith(("/@", "/c/", "/channel/", "/user/")):
            query = parse_qs(url.query)
            identities = {key: query[key] for key in ("id", "vid", "video", "video_id", "item_id") if key in query}
            if identities:
                return f"url:{host}{path}?{urlencode(identities, doseq=True)}"
            if path.count("/") >= 2 or host in {"b23.tv", "v.douyin.com", "vm.tiktok.com"}:
                return f"url:{host}{path}"
    return None


def production_fingerprint(title, description):
    heading = normalized_title(title)
    details = description.strip()
    if len(heading) < 12 or len(details) < 45 or normalized_title(details) == heading:
        return None
    # Use the complete description so a shared introductory credit or template
    # does not erase distinct details later in another independent production.
    record = heading.encode() + b"\0" + details.encode()
    return "production:" + hashlib.blake2s(record, digest_size=16).hexdigest()


def source_info(row):
    """Describe a host's observable production source using its own metadata."""
    bvid = row["bvid"]
    title, description = work_fields(row)
    title = unicodedata.normalize("NFKC", title)
    own_source = ORIGINAL_TITLE.search(title)
    copy = bool(not own_source and (COPY_PREFIX.search(title) or COPY_TITLE.search(title)
                                   or COPY_DESCRIPTION.search(description)))
    attribution = [match[1] for match in ATTRIBUTION.finditer(description)]
    if copy:
        attribution.extend((title, description[:400]))
    reference = next((link for value in attribution if (link := linked_source(value, bvid))), None)
    part = FIRST_PART.search(title)
    if copy and reference:
        group, basis = reference, "copy_with_origin_link"
    elif part and len(series := normalized_title(title[:part.start()])) >= 5:
        group, basis = "series:" + series, "numbered_parts_of_named_series"
    elif copy and len(signature := copied_title(title, description)) >= 8:
        group, basis = "title:" + signature, "copy_with_normalized_title"
    elif not copy and (fingerprint := production_fingerprint(title, description)):
        group, basis = fingerprint, "title_and_detailed_description_fingerprint"
    else:
        group, basis = bvid, "copy_marker" if copy else "original_marker" if own_source else "separate_bv"
    return {"source_group": group, "source_relation": "mechanical" if copy else "original" if own_source else "unknown",
            "source_basis": basis, "source_reference": reference}


def title_shingles(value):
    return {value[i:i + 3] for i in range(len(value) - 2)}


def group_sources(rows):
    """Connect copy evidence to a matching original without merging peer remakes."""
    docs = {row["bvid"]: row for row in rows}
    sources = {bvid: source_info(row) for bvid, row in docs.items()}
    titles = {}
    copied_by = defaultdict(list)
    copied_signatures = {info["source_group"][6:] for info in sources.values()
                         if info["source_group"].startswith("title:")}
    copy_prefixes = {title[:10] for title in copied_signatures}
    for bvid, row in docs.items():
        title, description = work_fields(row)
        heading = copied_title(title, description)
        titles[bvid] = heading
        if heading[:10] in copy_prefixes and sources[bvid]["source_relation"] != "mechanical":
            copied_by[heading[:10]].append(bvid)

    for bvid, info in sources.items():
        if info["source_basis"] != "copy_with_normalized_title":
            continue
        heading = titles[bvid]
        options = copied_by.get(heading[:10], ())
        choices = [other for other in options if titles[other] == heading]
        if not choices and len(heading) >= 18:
            left = title_shingles(heading)
            for other in options:
                if abs(len(titles[other]) - len(heading)) <= 6:
                    right = title_shingles(titles[other])
                    if len(left & right) >= .88 * len(left | right):
                        choices.append(other)
        if choices:
            parent = min(choices, key=lambda other: (sources[other]["source_relation"] != "original", other))
            info.update(source_group=parent, source_basis="copy_matching_source_title")

    def root(bvid):
        seen = set()
        group = sources[bvid]["source_group"]
        while group in sources and sources[group]["source_group"] != group:
            if group in seen:
                return min(seen)
            seen.add(group)
            group = sources[group]["source_group"]
        return group

    resolved = {bvid: root(bvid) for bvid in sources}
    for bvid, info in sources.items():
        info["source_group"] = resolved[bvid]
    return sources


def usable(frame, *, video=False):
    empty = VIDEO_EMPTY_TEXT if video else EMPTY_TEXT
    return frame.filter(pl.col("text").is_not_null() & ~pl.col("text").str.contains(empty))


def normalize(expr):
    value = expr.str.normalize("NFKC").str.to_lowercase().str.replace_all(r"[\t\u200b\ufeff]+", "")
    return value.str.replace(REPLY_PREFIX, "")


def interaction_depth(rows):
    key = ["bvid", *STRATUM]
    return (
        rows.select(*key, normalize(pl.col("text")).str.strip_chars().alias("normalized"))
        .group_by(key).agg(pl.col("normalized").n_unique().alias("messages"))
        .with_columns(pl.col("messages").log(2).floor().cast(pl.UInt8).alias("depth"))
    )


def clipped(expr, size):
    return pl.when(expr.str.len_chars() <= size).then(expr).otherwise(
        pl.concat_str(expr.str.slice(0, size - 88), expr.str.slice(-80), separator="\n…\n")
    )


def reservoir_key():
    return ["region", "channel", "week"]


def sample_week():
    return (((pl.col("date").dt.day() - 1) // 7).cast(pl.UInt8)).alias("week")


def sample_batch(rows, size, seed, chars, *, unique_bv=False, unique_text=False):
    if rows.is_empty():
        return None
    keys = reservoir_key()
    document_fields = ["bvid", "date"] if unique_bv else ["bvid", "date", "text"]
    rows = rows.select("bvid", "date", "region", "channel", sample_week(), "text").with_columns(
        pl.col("bvid").hash(seed=seed).alias("order"), pl.struct(document_fields).hash(seed=seed).alias("doc_order")
    )
    fields = ["bvid", "date", "text", "order", "doc_order"]
    if unique_text:
        # Deduplicate complete context before clipping, independently of the BV
        # split. Exposure and all evidence queries still use the original BV.
        rows = (rows.with_columns(pl.col("text").hash(seed=seed).alias("context_key"))
                .sort("order", "doc_order").unique([*keys, "context_key"], keep="first"))
        fields.append("context_key")
    return (
        rows
        .group_by(keys).agg(
            pl.struct(fields).bottom_k_by(
                ["order", "doc_order"], k=size
            ).alias("record")
        ).explode("record").unnest("record").with_columns(clipped(pl.col("text"), chars).alias("text"))
    )


def combine_sample(parts, size, *, adaptive):
    data = pl.concat(parts, how="diagonal")
    keys = reservoir_key()
    data = data.sort("order", "doc_order").unique(subset=[*keys, "bvid"], keep="first")
    if "context_key" in data.columns:
        data = (data.with_columns(pl.coalesce("context_key", "order").alias("context_key"))
                .sort("order", "doc_order").unique([*keys, "context_key"], keep="first"))
    # An observed week is represented even in a rare stratum. More usable
    # videos buy a wider draw, with logarithmic growth and a per-cell memory cap.
    keys_and_counts = data.group_by(keys).agg(pl.len().alias("available"))
    ranked = data.join(keys_and_counts, on=keys).sort("order", "doc_order").with_columns(
        pl.int_range(pl.len()).over(keys).alias("within")
    )
    limit = pl.min_horizontal(pl.lit(size), (1 + pl.col("available").log(2) * .75).ceil()) if adaptive else size
    return ranked.filter(pl.col("within") < limit).select("bvid", "date", "region", "channel", "text", "week")


def interaction_sample(rows, size, seed, chars):
    if rows.is_empty():
        return None
    # A BV is selected regardless of how many comments it contributes.
    one = (rows.with_columns(sample_week(), pl.struct("date", "text").hash(seed=seed).alias("document"))
           .group_by("bvid", "channel", "week")
           .agg(pl.struct("date", "region", "text").bottom_k_by("document", k=1).first().alias("record"))
           .unnest("record"))
    return sample_batch(one, size, seed, chars)


def semantic_holdout_sample(run, month):
    """Draw independent held-out originals and count eligible BVs per reservoir stratum."""
    semantic = run.cfg["discovery"]["semantic"]
    cap, seed = semantic["sample_per_week_stratum"], semantic["sample_seed"]
    chars = run.runtime["working_text_chars"]
    unique_text = run.unique_video_context(month)
    scope = run.split() & ~run.reference()
    keys = reservoir_key()
    parts, counts = [], []
    for batch in run.video_batches(month):
        originals = usable(batch.filter(scope), video=True)
        # Video partitions are canonical by BVID. A BV can have many interactions.
        counts.append(originals.with_columns(sample_week()).group_by(keys).len(name="eligible_bvids"))
        parts.append(sample_batch(originals, cap, seed, chars, unique_bv=True, unique_text=unique_text))

    interactions = usable(run.interactions(month).filter(scope & (pl.col("date") >= pl.col("published")))
                          .select("bvid", "date", "region", "channel", "text")).collect(engine="streaming")
    counts.append(interactions.with_columns(sample_week()).group_by(keys)
                  .agg(pl.col("bvid").n_unique().alias("eligible_bvids")))
    parts.append(interaction_sample(interactions, cap, seed, chars))
    parts = [part for part in parts if part is not None]
    empty = interactions.head(0).with_columns(sample_week())
    sample = combine_sample(parts, cap, adaptive=True) if parts else empty
    eligible = pl.concat(counts).group_by(keys).agg(pl.col("eligible_bvids").cast(pl.UInt64).sum())
    return sample, eligible


def clauses(rows, low, high, *, interaction=False):
    values = rows.select(
        "bvid", "date", "channel",
        normalize(pl.col("text")).str.replace_all(DELIMITERS, "\n")
        .str.split("\n").list.eval(pl.element().str.strip_chars()).list.unique().alias("term"),
    ).explode("term").filter(
        pl.col("term").str.len_chars().is_between(low, high)
        & pl.col("term").str.contains(r"[\p{Han}\p{L}]{2}|[a-z0-9]{3,}|[\p{So}]{2}")
        & ~pl.col("term").str.contains(r"^(https?|www\.|bv[0-9a-z]{7,}|av[0-9]+)")
    )
    if interaction:
        return values.unique(subset=["bvid", "channel", "term", "date"]).select("date", "channel", "term")
    return values.drop("bvid")


class ClauseCounts:
    """Nominate repeated clauses without a per-batch support cutoff.

    A deterministic count-min first pass nominates keys as soon as they recur
    anywhere in a month. A second pass over the monthly clause spool counts
    those keys exactly, so hash collisions cannot inflate the result.
    """

    def __init__(self, run, month):
        import pyarrow.parquet as pq

        spec = run.cfg["discovery"]["lexical"]
        self.width = int(spec["sketch_width"])
        self.tables = np.zeros((3, self.width), dtype=np.uint32)
        self.min_length, self.max_length = spec["clause_lengths"]
        self.path = run.corpus / f"{month}.clauses.tmp"
        self.writer = None
        self.pq = pq

    def add(self, rows, *, interaction=False):
        values = clauses(rows, self.min_length, self.max_length, interaction=interaction)
        if values.is_empty():
            return
        # Use hashes of distinct terms per input row. Video BVs are globally
        # unique; interaction rows are deduplicated per BV, date and channel.
        table = values.select(pl.col("term").hash(seed=1301).alias("h"))
        counts = table.group_by("h").len()
        h = counts["h"].to_numpy()
        n = counts["len"].to_numpy()
        for i, shift in enumerate((0, 21, 42)):
            ix = ((h >> shift) % self.width).astype(np.intp)
            np.add.at(self.tables[i], ix, n)
        arrow = values.to_arrow()
        if self.writer is None:
            self.writer = self.pq.ParquetWriter(self.path, arrow.schema, compression="zstd",
                                                use_dictionary=["channel", "term"])
        self.writer.write_table(arrow)

    def finish(self, minimum):
        schema = {"term": pl.String, "channel": pl.String, "n": pl.UInt32, "days": pl.UInt32,
                  "start": pl.Date, "last": pl.Date, "peak_day": pl.Date, "peak_n": pl.UInt32}
        if self.writer is None:
            return pl.DataFrame(schema=schema)
        self.writer.close()
        # The first pass is a memory-efficient filter. Independent hash segments
        # bound the exact merge even on months containing millions of singletons.
        mask = self.tables[0] >= minimum
        second = (self.tables[1] >= minimum)
        third = (self.tables[2] >= minimum)
        kept = []
        for source in self.pq.ParquetFile(self.path).iter_batches(batch_size=262144):
            frame = pl.from_arrow(source)
            h = frame.select(pl.col("term").hash(seed=1301)).to_series().to_numpy()
            selected = mask[h % self.width] & second[(h >> 21) % self.width] & third[(h >> 42) % self.width]
            if selected.any():
                kept.append(frame.filter(pl.Series(selected)).group_by("term", "channel", "date").len())
        self.path.unlink()
        exact = pl.concat(kept).group_by("term", "channel", "date").agg(pl.col("len").sum()) if kept else None
        if exact is None:
            return pl.DataFrame(schema=schema)
        return (
            exact.group_by("term", "channel").agg(
                pl.col("len").sum().alias("n"), pl.len().alias("days"),
                pl.col("date").min().alias("start"), pl.col("date").max().alias("last"),
                pl.col("date").sort_by(pl.col("len"), descending=True).first().alias("peak_day"),
                pl.col("len").max().alias("peak_n"),
            ).filter(pl.col("n") >= minimum).cast(schema)
        )


def prepare_month(run, month):
    started = time.perf_counter()
    marker = run.corpus / f"{month}.json"
    month_signature = run.month_signature(month)
    if marker.exists():
        old = read_json(marker)
        if (old.get("corpus_signature") == run.corpus_signature and
                old.get("month_signature") == month_signature):
            return old
    lex = run.cfg["discovery"]["lexical"]
    sem = run.cfg["discovery"]["semantic"]
    chars = run.runtime["working_text_chars"]
    unique_text = run.unique_video_context(month)
    counters = ClauseCounts(run, month)
    measures, lex_parts, sem_parts, ref_parts = [], [], [], []
    raw_videos = usable_videos = 0
    for batch in run.video_batches(month):
        raw_videos += batch.height
        observed = usable(batch, video=True).with_columns(run.split(), run.reference())
        usable_videos += observed.height
        active = observed.filter(~pl.col("reference"))
        measures.append(active.group_by(STRATUM).len(name="n").with_columns(
            pl.lit(0, dtype=pl.UInt8).alias("depth"), pl.col("n").cast(pl.UInt64),
            pl.col("n").cast(pl.UInt64).alias("texts"),
        ).select(*DEPTH_STRATUM, "n", "texts"))
        train = active.filter(~pl.col("holdout"))
        # Descriptions/tags provide context later. Repeated boilerplate there is not a title nomination.
        counters.add(train.with_columns(pl.col("title").alias("text")))
        lex_parts.append(sample_batch(train, lex["sample_per_week_stratum"], lex["sample_seed"], chars,
                                      unique_bv=True, unique_text=unique_text))
        sem_parts.append(sample_batch(train, sem["sample_per_week_stratum"], sem["sample_seed"], chars,
                                      unique_bv=True, unique_text=unique_text))
        ref_parts.append(sample_batch(observed.filter(pl.col("reference")), 2, 923, chars, unique_bv=True))

    interactions, interaction_info = run.interaction_month(month)
    active = interactions.filter(~pl.col("reference"))
    depth = interaction_depth(active)
    measures.append(depth.group_by(DEPTH_STRATUM).agg(
        pl.len().cast(pl.UInt64).alias("n"), pl.col("messages").cast(pl.UInt64).sum().alias("texts"),
    ))
    train = active.filter(~pl.col("holdout"))
    counters.add(train, interaction=True)
    lex_parts.append(interaction_sample(train, lex["sample_per_week_stratum"], lex["sample_seed"], chars))
    sem_parts.append(interaction_sample(train, sem["sample_per_week_stratum"], sem["sample_seed"], chars))
    ref_parts.append(interaction_sample(interactions.filter(pl.col("reference")), 2, 923, chars))

    # This is a monthly search-resolution bound, not a publication threshold.
    # It grows as the chance of coincidental repeated strings grows.
    month_floor = max(2, int(np.log10(max(10, raw_videos + interactions.height))) - 1)
    recurrent = counters.finish(month_floor)
    exposure = pl.concat(measures).group_by(DEPTH_STRATUM).agg(pl.col("n", "texts").sum()).sort(DEPTH_STRATUM)
    write_parquet(run.corpus / f"{month}.exposure.parquet", exposure)
    write_parquet(run.corpus / f"{month}.clauses.parquet", recurrent)
    counts = {}
    for label, parts, cap, adaptive in (
        ("lexical", lex_parts, lex["sample_per_week_stratum"], False),
        ("semantic", sem_parts, sem["sample_per_week_stratum"], True),
        ("reference", ref_parts, 2, False),
    ):
        sample = combine_sample([part for part in parts if part is not None], cap, adaptive=adaptive)
        write_parquet(run.corpus / f"{month}.{label}.parquet", sample)
        counts[label + "_sample"] = sample.height
    coverage = {
        "corpus_signature": run.corpus_signature, "month_signature": month_signature,
        "month": month, "video_rows": raw_videos,
        "usable_video_rows": usable_videos, "interactions": interaction_info, **counts,
        "clause_keys": recurrent.height, "clause_search_resolution": month_floor,
        "observed_strata": exposure.height, "seconds": round(time.perf_counter() - started, 2),
    }
    write_json(marker, coverage)
    print(json.dumps(coverage, ensure_ascii=False), flush=True)
    return coverage


def samples(run, kind):
    return pl.concat([
        pl.read_parquet(run.corpus / f"{month}.{kind}.parquet").with_columns(pl.lit(month).alias("month"))
        for month in run.months
    ])


def exposures(run):
    return pl.scan_parquet([run.corpus / f"{month}.exposure.parquet" for month in run.months])


def prepare(run, months=None):
    run.lookup()
    selected = run.months if months is None else months
    stat = [prepare_month(run, month) for month in selected]
    if months is None:
        write_json(run.work / "coverage.json", stat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    parser.add_argument("--months", nargs="+", metavar="YYYY-MM", help="仅处理指定月分区")
    args = parser.parse_args()
    run = Run(args.preset)
    months = sorted(set(args.months)) if args.months else None
    if months is not None and not set(months).issubset(run.months):
        parser.error("指定月份必须为当前配置下已有的月分区")
    prepare(run, months=months)
