"""Independent BGE-M3 embeddings and period-wise density clustering."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np

URL = re.compile(r"https?://[^\s　]+", re.I)
HAN = re.compile(r"[\u3400-\u9fff]")
SEPARATORS = re.compile(r"[\s，,。！？!?；;：:、/|\[\]【】《》「」]+")


def normalized(text):
    return unicodedata.normalize("NFKC", text).lower().translate({9: None, 0x200b: None, 0xfeff: None})


def word_tokens(text):
    import jieba

    return [
        token for token in jieba.lcut(URL.sub(" ", normalized(text)), HMM=True)
        if any(ch.isalnum() or unicodedata.category(ch) == "So" for ch in token)
    ]


def configure_text_cache(run):
    import jieba

    jieba.setLogLevel(logging.WARN)
    jieba.dt.tmp_dir = str(run.base)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(run.base / "numba"))


def unit(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-12)


class OnnxBge:
    def __init__(self, run):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        settings = run.cfg["discovery"]["semantic"]
        from huggingface_hub import hf_hub_download

        cache = run.base / "model"
        stamp = cache / "cpu-revision.txt"
        current = stamp.exists() and stamp.read_text(encoding="ascii") == settings["cpu_revision"]
        files = {
            name: hf_hub_download(
                settings["cpu_onnx"], name, revision=settings["cpu_revision"], local_dir=cache,
                local_files_only=current and (cache / name).exists(),
            )
            for name in ("tokenizer.json", settings["cpu_weights"])
        }
        stamp.write_text(settings["cpu_revision"], encoding="ascii")
        options = ort.SessionOptions()
        options.intra_op_num_threads = run.runtime["local"]["onnx_threads"]
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            files[settings["cpu_weights"]], options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(files["tokenizer.json"])
        self.tokenizer.enable_truncation(max_length=settings["max_tokens"])
        self.input_names = {tensor.name for tensor in self.session.get_inputs()}
        self.output_name = self.session.get_outputs()[0].name
        self.batch = run.runtime["local"]["embedding_batch"]

    def encode(self, texts):
        ids = [item.ids for item in self.tokenizer.encode_batch(texts)]
        order = np.argsort([len(item) for item in ids], kind="stable")
        dense = np.empty((len(ids), 1024), dtype=np.float32)
        for start in range(0, len(order), self.batch):
            indices = order[start:start + self.batch]
            length = max(len(ids[i]) for i in indices)
            token_ids = np.full((len(indices), length), 1, dtype=np.int64)
            attention = np.zeros_like(token_ids)
            for row, i in enumerate(indices):
                token_ids[row, :len(ids[i])] = ids[i]
                attention[row, :len(ids[i])] = 1
            inputs = {"input_ids": token_ids, "attention_mask": attention, "token_type_ids": np.zeros_like(token_ids)}
            values, = self.session.run([self.output_name], {
                name: value for name, value in inputs.items() if name in self.input_names
            })
            dense[indices] = values[:, 0, :] if values.ndim == 3 else values
        return unit(dense)


def burst_terms(run, month, limit):
    import polars as pl

    rows = (
        pl.scan_parquet(run.corpus / f"{month}.clauses.parquet")
        .filter((pl.col("n") >= 4) & (pl.col("days") >= 2))
        .with_columns((pl.col("peak_n") / (pl.col("n") / 30 + 1).sqrt()
                      * (1 + pl.col("n")).log().sqrt()).alias("support"))
        .sort("support", descending=True).group_by("channel", maintain_order=True).head(limit)
        .sort("support", descending=True).select("term").collect()
    )
    return rows["term"].unique(maintain_order=True).to_list()


def stratified_embedding_sample(frame, runtime, backend):
    import polars as pl

    frame = frame.with_columns(pl.lit("stratified").alias("draw"))
    cap = runtime.get("semantic_sample_per_month_stratum")
    keys = ["region", "channel"]
    if backend == "cuda":
        cap = runtime.get("semantic_sample_per_week_stratum")
        keys.append("week")
    if cap is not None:
        frame = (frame.with_columns(pl.struct("bvid", "date", "text").hash(seed=293).alias("_order"))
                 .sort("_order").group_by(keys, maintain_order=True).head(cap).drop("_order"))
    return frame


def embedding_sample(run, month, backend):
    import polars as pl

    from processing.trend_corpus import normalize

    runtime = run.runtime["gb10" if backend == "cuda" else "local"]
    independent = stratified_embedding_sample(pl.read_parquet(run.corpus / f"{month}.semantic.parquet"),
                                               runtime, backend)
    terms = burst_terms(run, month, max(64, independent.height // 5))
    if not terms:
        return independent
    lexical = pl.read_parquet(run.corpus / f"{month}.lexical.parquet").join(
        independent.select("bvid", "channel").unique(), on=["bvid", "channel"], how="anti",
    ).with_columns(
        normalize(pl.col("text")).str.extract_many(terms, overlapping=True).list.n_unique().alias("_hits"),
        pl.struct("bvid", "date", "text").hash(seed=2377).alias("_order"),
    )
    keys = ["week", "region", "channel"]
    extra = runtime.get("semantic_supplement_per_month", max(48, independent.height // 4))
    burst = (lexical.filter(pl.col("_hits") > 0).sort("_hits", "_order", descending=[True, False])
             .group_by(keys, maintain_order=True).head(2))
    burst = (burst.group_by("channel", maintain_order=True).head(max(1, extra // 3)).select(burst.columns)
             .vstack(burst).unique(subset=["bvid", "channel"], maintain_order=True).head(extra))
    coverage = (lexical.filter(pl.col("_hits") == 0).sort("_order").group_by(keys, maintain_order=True)
                .head(1).head(max(12, independent.height // 12)))
    return pl.concat([
        independent,
        burst.select(independent.columns[:-1]).with_columns(pl.lit("burst").alias("draw")),
        coverage.select(independent.columns[:-1]).with_columns(pl.lit("coverage").alias("draw")),
    ])


def sample_signature(run, kinds):
    inputs = []
    for month in run.months:
        for kind in kinds:
            path = run.corpus / f"{month}.{kind}.parquet"
            stat = path.stat()
            inputs.append((path.name, stat.st_size, stat.st_mtime_ns))
    return hashlib.blake2s(repr((run.signature, inputs)).encode()).hexdigest()


def embedding_context(frame, host):
    import polars as pl

    from processing.trend_corpus import BV_LINK, REPLY_PREFIX

    metadata_schema = {"title": pl.String, "description": pl.String,
                       "tags": pl.List(pl.String), "topic": pl.String, "context_text": pl.String}
    rows = []
    for row in frame.iter_rows(named=True):
        interaction = row["channel"] != "video"
        metadata = host.get(row["bvid"], {}) if interaction else {}
        title = metadata.get("title") or ("" if interaction else row["text"].partition("\n")[0])
        text = row["text"].strip()
        if metadata:
            text = "\n".join(filter(None, (
                text[:56], title[:48], (metadata.get("topic") or "")[:24],
                " ".join(metadata.get("tags") or ())[:48], (metadata.get("description") or "")[:38], row["region"],
            )))
        elif not interaction:
            text = f"{text}\n{row['region']}"
        text = BV_LINK.sub("", URL.sub("", re.sub(REPLY_PREFIX, "", text))).strip()
        rows.append({**row, "title": title, "description": metadata.get("description"),
                     "tags": metadata.get("tags"), "topic": metadata.get("topic"), "context_text": text})
    return pl.from_dicts(rows, schema={**frame.schema, **metadata_schema})


def prepare_samples(run, backend):
    import polars as pl

    from processing.trend_corpus import host_context, read_json, write_json, write_parquet

    folder = run.work / "semantic_samples"
    manifest = folder / "manifest.json"
    runtime = run.runtime["gb10" if backend == "cuda" else "local"]
    base = sample_signature(run, ("semantic", "lexical", "clauses"))
    sample_config = {key: value for key, value in runtime.items() if key.startswith("semantic_")}
    revision = hashlib.blake2s(repr((4, base, backend, sample_config)).encode()).hexdigest()
    if manifest.exists() and read_json(manifest)["revision"] == revision:
        return
    parts = {month: embedding_sample(run, month, backend) for month in run.months}
    host_ids = {bv for frame in parts.values()
                for bv in frame.filter(pl.col("channel") != "video")["bvid"].unique()}
    host = host_context(run, host_ids)
    for month, frame in parts.items():
        write_parquet(folder / f"{month}.parquet", embedding_context(frame, host))
    write_json(manifest, {"revision": revision, "backend": backend}, compact=True)


def prepare_holdout_samples(run, backend, *, months):
    """Prepare requested holdout samples in an independent BGE input directory."""
    import polars as pl

    from processing.trend_corpus import (host_context, read_json, reservoir_key, semantic_holdout_sample,
                                         write_json, write_parquet)

    folder = run.work / "semantic_holdout" / "semantic_samples"
    runtime = run.runtime["gb10" if backend == "cuda" else "local"]
    keys = reservoir_key()
    limits = {key: value for key, value in runtime.items() if key.startswith("semantic_sample_")}
    revision = hashlib.blake2s(repr((1, run.input_signature, run.corpus_signature, backend,
                                     run.runtime["batch_rows"], limits)).encode()).hexdigest()
    reports = {}
    for month in months:
        if month not in run.months:
            raise ValueError(f"Month {month} is outside the {run.preset} run")
        path = folder / f"{month}.parquet"
        marker = path.with_suffix(".json")
        if path.exists() and marker.exists():
            previous = read_json(marker)
            if previous["revision"] == revision:
                reports[month] = previous
                continue
        started = time.perf_counter()
        reservoir, eligible = semantic_holdout_sample(run, month)
        sample = stratified_embedding_sample(reservoir, runtime, backend).with_columns(pl.lit(True).alias("holdout"))
        strata = (eligible.join(sample.group_by(keys).len(name="sampled_bvids"), on=keys, how="left")
                  .with_columns(pl.col("sampled_bvids").fill_null(0)).sort(keys))
        host = host_context(run, sample.filter(pl.col("channel") != "video")["bvid"].unique())
        write_parquet(path, embedding_context(sample, host))
        report = {"revision": revision, "month": month, "backend": backend, "holdout": True,
                  "eligible_bvids": strata["eligible_bvids"].sum(), "reservoir_rows": reservoir.height,
                  "sampled_bvids": sample.height, "strata": strata.to_dicts(),
                  "seconds": round(time.perf_counter() - started, 2)}
        write_json(marker, report, compact=True)
        reports[month] = report
        print(f"Semantic holdout {month}: {sample.height:,} rows in {strata.height:,} strata, "
              f"{report['seconds']:.1f}s", flush=True)
    return reports


def cuda_encoder(config, source, local):
    import torch
    from transformers import AutoModel, AutoTokenizer

    settings = config["discovery"]["semantic"]
    runtime = config["runtime"]["gb10"]
    device = runtime["device"]
    if local:
        folder = Path(source)
        pin = folder / "revision.txt"
        if folder.name != settings["cuda_revision"] and (
            not pin.is_file() or pin.read_text(encoding="ascii").strip() != settings["cuda_revision"]
        ):
            raise ValueError(f"BGE-M3 model folder lacks revision {settings['cuda_revision']}: {folder}")
    arguments = {} if local else {"revision": settings["cuda_revision"]}
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}", flush=True)
    model = AutoModel.from_pretrained(source, use_safetensors=True, **arguments,
                                      torch_dtype=getattr(torch, runtime["dtype"])).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(source, **arguments)

    def encode(texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        dense = np.empty((len(texts), 1024), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(texts), runtime["embedding_batch"]):
                indices = order[start:start+runtime["embedding_batch"]]
                tokens = tokenizer(
                    [texts[i] for i in indices], padding=True, truncation=True,
                    max_length=settings["max_tokens"], return_tensors="pt",
                ).to(device)
                dense[indices] = model(**tokens).last_hidden_state[:, 0].float().cpu().numpy()
        return unit(dense)

    return encode


def load_encoder(run, backend=None, model_path=None):
    backend = backend or run.runtime.get("semantic_backend", "onnx")
    if backend == "onnx":
        return OnnxBge(run)
    source = str(model_path) if model_path else run.cfg["discovery"]["semantic"]["model"]
    return SimpleNamespace(encode=cuda_encoder(run.cfg, source, bool(model_path)))


def text_signature(texts):
    digest = hashlib.blake2b(digest_size=16)
    for text in texts:
        value = text.encode("utf-8")
        digest.update(len(value).to_bytes(4, "little"))
        digest.update(value)
    return digest.hexdigest()


def embed_files(directory, files, config, backend, make_encoder):
    if backend == "cuda":
        import pyarrow.parquet as pq

        def read_text(path):
            return pq.read_table(path, columns=["context_text"])["context_text"].to_pylist()
    else:
        import polars as pl

        def read_text(path):
            return pl.read_parquet(path, columns=["context_text"])["context_text"].to_list()

    directory.mkdir(parents=True, exist_ok=True)
    settings = config["discovery"]["semantic"]
    revision = settings["cuda_revision"] if backend == "cuda" else settings["cpu_revision"]
    encode = None
    for path in files:
        started = time.perf_counter()
        texts = read_text(path)
        stamp = {"text": text_signature(texts), "revision": revision, "max_tokens": settings["max_tokens"]}
        destination = directory / (path.stem + ".npz")
        if destination.exists():
            with np.load(destination, allow_pickle=False) as data:
                if json.loads(str(data["stamp"])) == stamp:
                    continue
        if encode is None:
            encode = make_encoder()
        index = {text: i for i, text in enumerate(dict.fromkeys(texts))}
        vectors = encode(list(index))[[index[text] for text in texts]].astype(np.float16)
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, vectors=vectors, stamp=json.dumps(stamp))
        temporary.replace(destination)
        print(f"BGE-M3 {path.stem}: {len(texts):,} rows, {len(index):,} texts, "
              f"{time.perf_counter() - started:.1f}s", flush=True)


def embed(run, backend, model_path=None):
    prepare_samples(run, backend)
    directory = run.work / "semantic_samples"
    embed_files(run.work / "embeddings", [directory / f"{month}.parquet" for month in run.months],
                run.cfg, backend, lambda: load_encoder(run, backend, model_path).encode)


def embed_samples(path, config, model_path):
    files = sorted(path.glob("????-??.parquet"))
    if not files:
        raise FileNotFoundError(f"No embedding samples in {path}")
    settings = config["discovery"]["semantic"]
    source = str(model_path) if model_path else settings["model"]
    embed_files(path.parent / "embeddings", files, config, "cuda",
                lambda: cuda_encoder(config, source, bool(model_path)))


def load_community(run):
    from gensim.models import KeyedVectors

    return KeyedVectors.load(str(run.work / "skipgram.kv"))


def train_community(run):
    from gensim.models import Word2Vec
    from gensim.models.word2vec import LineSentence
    import polars as pl

    from processing.trend_corpus import normalize, read_json, write_json

    configure_text_cache(run)
    cfg = run.cfg["discovery"]["lexical"]
    source = sample_signature(run, ("lexical", "semantic", "clauses"))
    params = {key: cfg[key] for key in ("vector_size", "context_radius_words", "word2vec_epochs")}
    stats = run.work / "skipgram.json"
    model_path = run.work / "skipgram.kv"
    if stats.exists() and model_path.exists():
        old = read_json(stats)
        if old["source"] == source and old["parameters"] == params:
            return old
    tokenized = run.work / "skipgram_corpus.tmp"
    model_tmp = run.work / "skipgram_model.tmp"
    started = time.perf_counter()
    total, per_year, per_channel = 0, Counter(), Counter()
    try:
        with tokenized.open("w", encoding="utf-8", newline="\n") as stream:
            for month in run.months:
                frame = pl.concat([
                    pl.read_parquet(run.corpus / f"{month}.{kind}.parquet")
                    for kind in ("lexical", "semantic")
                ]).unique(subset=["bvid", "channel", "text"]).sort("week", "region", "channel", "bvid", "text")
                terms = burst_terms(run, month, 1200)
                frame = frame.with_columns(
                    normalize(pl.col("text")).str.extract_many(terms, overlapping=True)
                    .list.unique(maintain_order=True).alias("phrases"),
                ) if terms else frame.with_columns(pl.lit([], dtype=pl.List(pl.String)).alias("phrases"))
                for text, channel, phrases in frame.select("text", "channel", "phrases").iter_rows():
                    norm = normalized(text)
                    tokens = word_tokens(norm)
                    phrase_contexts = []
                    for phrase in phrases[:12]:
                        i = norm.find(phrase)
                        if i >= 0 and phrase not in tokens and not any(ch.isspace() for ch in phrase):
                            context = [*word_tokens(norm[max(0, i - 10):i]), phrase,
                                       *word_tokens(norm[i + len(phrase):i + len(phrase) + 10])]
                            if len(context) >= 2:
                                phrase_contexts.append(" ".join(context))
                    sentences = ([" ".join(tokens)] if len(tokens) >= 2 else []) + phrase_contexts
                    if not sentences:
                        continue
                    stream.write("\n".join(sentences) + "\n")
                    total += 1
                    per_year[month[:4]] += 1
                    per_channel[channel] += 1
                print(f"Skip-gram {month}: {total:,} usable texts to date", flush=True)
        model = Word2Vec(
            sentences=LineSentence(tokenized), sg=1, min_count=4, vector_size=params["vector_size"],
            window=params["context_radius_words"], epochs=params["word2vec_epochs"],
            workers=run.runtime["local"]["word2vec_workers"], seed=run.cfg["split"]["seed"], sorted_vocab=1,
        )
        model.wv.save(str(model_tmp), separately=[])
        model_tmp.replace(model_path)
    finally:
        tokenized.unlink(missing_ok=True)
        model_tmp.unlink(missing_ok=True)
    result = {
        "source": source, "parameters": params, "algorithm": "skipgram", "documents": total,
        "vocabulary": len(model.wv), "by_year": dict(per_year), "by_channel": dict(per_channel),
        "seconds": round(time.perf_counter() - started, 1),
    }
    write_json(stats, result, compact=True)
    print(f"Skip-gram: {total:,} contexts, {len(model.wv):,} tokens", flush=True)
    return result


def sample_examples(frame, indices, confidence, similarity, count):
    """Mix the most central and nearby differently worded contexts."""
    ranked = indices[np.argsort(-confidence, kind="stable")]
    evidence = dict(zip(indices, similarity))
    locations = list(dict.fromkeys([
        *ranked[np.linspace(0, len(ranked) - 1, min(count, len(ranked)), dtype=int)], *ranked,
    ]))
    selected, bvids, forms = [], set(), set()
    for i in locations:
        record = frame.row(int(i), named=True)
        form = SEPARATORS.sub("", normalized(record["text"]))[:70]
        if record["bvid"] in bvids or not form or form in forms:
            continue
        bvids.add(record["bvid"])
        forms.add(form)
        record["cosine"] = round(float(evidence[i]), 4)
        selected.append(record)
        if len(selected) == count:
            break
    return selected


def cosine_neighbors(vectors, limit, *, candidates=None):
    from threadpoolctl import threadpool_limits

    vectors = np.asarray(vectors, dtype=np.float32)
    same_sample = candidates is None
    targets = vectors if same_sample else np.asarray(candidates, dtype=np.float32)
    limit = min(limit, len(targets) - int(same_sample))
    if limit < 1:
        return
    with threadpool_limits(limits=4):
        for start in range(0, len(vectors), 256):
            similarities = vectors[start:start + 256] @ targets.T
            for offset, scores in enumerate(similarities):
                index = start + offset
                if same_sample:
                    scores[index] = -np.inf
                nearest = np.argpartition(scores, -limit)[-limit:]
                yield index, [(j, float(scores[j])) for j in sorted(nearest, key=lambda j: (-scores[j], j))]


def semantic_holdout_neighbors(run, month, prototypes, limit):
    """Retrieve independent-month originals against frozen discovery prototypes."""
    import polars as pl

    folder = run.work / "semantic_holdout"
    originals = pl.read_parquet(folder / "semantic_samples" / f"{month}.parquet")
    with np.load(folder / "embeddings" / f"{month}.npz", allow_pickle=False) as archive:
        vectors = unit(archive["vectors"].astype(np.float32))
    for index, hits in cosine_neighbors(unit(np.asarray(prototypes, dtype=np.float32)), limit, candidates=vectors):
        yield index, [{**originals.row(int(row), named=True), "similarity": score} for row, score in hits]


def community_links(run, topics):
    """Use Skip-gram for proposals and sampled independent BVs for co-use evidence."""
    import polars as pl

    from processing.trend_corpus import normalize

    model = load_community(run)
    by_month = defaultdict(set)
    for topic in topics:
        for month in {stratum["month"] for stratum in topic["strata"]}:
            by_month[month].update(topic["terms"])
    use, examples = defaultdict(Counter), defaultdict(dict)
    opportunities, co_use, form_months = Counter(), Counter(), defaultdict(set)
    for month in run.months:
        terms = set(burst_terms(run, month, 600)) | by_month[month]
        terms = sorted(term for term in terms if len(term) >= 2 and term in model)
        if not terms:
            continue
        frame = pl.read_parquet(run.corpus / f"{month}.lexical.parquet").select(
            "bvid", "date", "channel", "region", "text",
            normalize(pl.col("text")).str.extract_many(terms, overlapping=True).list.unique()
            .list.sort().list.head(9).alias("terms"),
        )
        seen = set()
        for row in frame.iter_rows(named=True):
            bv = row["bvid"]
            stratum = month, row["region"], row["channel"]
            identity = bv, stratum
            if identity in seen:
                continue
            seen.add(identity)
            opportunities[stratum] += 1
            hits = row.pop("terms")
            for term in hits:
                use[term][stratum] += 1
                form_months[term].add(month)
            for a, b in combinations(hits, 2):
                if a in b or b in a:
                    continue
                co_use[a, b] += 1
                evidence = examples[a, b]
                if len(evidence) < 3:
                    evidence.setdefault(bv, row)
    links = defaultdict(list)
    for (a, b), n in co_use.items():
        evidence = examples[a, b]
        if len(evidence) < 2:
            continue
        similarity = round(float(model.similarity(a, b)), 4)
        if similarity < .35:
            continue
        bg = 0.0
        for group in use[a].keys() & use[b].keys():
            bg += use[a][group] * use[b][group] / opportunities[group]
            if n < 3 * bg:
                break
        if n < 3 * bg:
            continue
        for left, right in ((a, b), (b, a)):
            links[left].append({"term": right, "skipgram": similarity, "observed": n, "expected": round(bg, 3),
                                "examples": list(evidence.values())[:3]})
    vocab = sorted(form_months)
    if len(vocab) >= 10:
        vectors = np.asarray([model.get_vector(term, norm=True) for term in vocab])
        for i, neighbors in cosine_neighbors(vectors, 9):
            term = vocab[i]
            used = {edge["term"] for edge in links[term]}
            for j, similarity in neighbors:
                if similarity < .65:
                    continue
                other = vocab[j]
                if other in used or term in other or other in term or not form_months[term] & form_months[other]:
                    continue
                links[term].append({"term": other, "skipgram": round(similarity, 4),
                                    "observed": 0, "expected": 0.0, "examples": []})
    return {term: sorted(edges, key=lambda edge: (
        edge["observed"] > 0, edge["observed"] / (1 + edge["expected"]), edge["skipgram"],
    ), reverse=True)[:8] for term, edges in links.items() if edges}



def semantic_context_groups(semantic):
    """Keep original group members and corroborated relations between groups."""
    from processing.trend_corpus import source_info

    groups = {}
    for topic in semantic.get("topics", ()):
        forms, works = set(), set()
        members = []
        for doc in sorted(topic["examples"], key=lambda row: -row.get("cosine", 0.0)):
            source = source_info(doc)
            form = SEPARATORS.sub("", normalized(doc["text"]))
            if len(form) < 2 or form in forms or source["source_group"] in works:
                continue
            forms.add(form)
            works.add(source["source_group"])
            members.append({**doc, **source})
        independent = [doc for doc in members if doc["source_relation"] != "mechanical"]
        if len(independent) < 2:
            continue
        dates = {str(doc["date"]) for doc in independent}
        if len(dates) < 2:
            continue
        group_id = topic["id"]
        group = {"id": group_id, "members": members, "size": topic["size"],
                 "strata": topic["strata"], "edges": [], "terms": topic["terms"]}
        origins = {doc["source_reference"] for doc in independent if doc["source_reference"]}
        months = {int(date[:4]) * 12 + int(date[5:7]) for date in dates}
        groups[group_id] = (group, works, origins, months, {row["id"]: row["cosine"] for row in topic.get("neighbors", ())})
    for key, (group, works, origins, months, neighbors) in groups.items():
        for neighbor, similarity in neighbors.items():
            if neighbor not in groups:
                continue
            other, other_works, other_origins, other_months, reverse = groups[neighbor]
            reciprocal = reverse.get(key)
            if reciprocal is None:
                continue
            shared_origin = sorted(origins & other_origins)
            separated = works - other_works and other_works - works
            close = any(abs(left - right) <= 1 for left in months for right in other_months)
            affinity = min(similarity, reciprocal)
            if separated and close and (shared_origin or affinity >= .8):
                group["edges"].append({"id": neighbor, "cosine": affinity, "shared_origin": shared_origin})
        yield group


def cluster(run, backend=None, *, wait_for_word2vec=False):
    import polars as pl
    from hdbscan import HDBSCAN
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import TfidfVectorizer
    from threadpoolctl import threadpool_limits

    from processing.trend_corpus import read_json, write_json

    configure_text_cache(run)
    output = run.work / "semantic_candidates.json"
    samples, embeddings = run.work / "semantic_samples", run.work / "embeddings"
    settings = run.cfg["discovery"]["semantic"]
    seed = run.cfg["split"]["seed"]
    manifest = read_json(samples / "manifest.json")
    backend = backend or manifest["backend"]
    prepare_samples(run, backend)
    revision = settings["cuda_revision"] if backend == "cuda" else settings["cpu_revision"]
    community_source = sample_signature(run, ("lexical", "semantic", "clauses"))
    method = "bge_m3_angular_hdbscan_skipgram"
    inputs = {"method": method, "sample": read_json(samples / "manifest.json")["revision"], "skipgram": community_source,
              "vectors": {month: (embeddings / f"{month}.npz").stat().st_mtime_ns for month in run.months}}
    if output.exists():
        old = read_json(output)
        if old.get("signature") == run.signature and old.get("input_state") == inputs:
            return old
    by_quarter = defaultdict(list)
    for month in run.months:
        by_quarter[(month[:4], (int(month[5:]) - 1) // 3 + 1)].append(month)
    topics, stats, centers = [], [], []
    cache = run.work / "semantic_quarters"
    cache.mkdir(exist_ok=True)
    checkpoints = []
    for (year, quarter), months in sorted(by_quarter.items()):
        started = time.perf_counter()
        tag = f"{year}Q{quarter}"
        checkpoint = cache / f"{tag}.json"
        center_file = cache / f"{tag}.npy"
        checkpoints.extend((checkpoint, center_file))
        quarter_input = {"method": method, "sample": inputs["sample"], "revision": revision,
                         "signature": run.signature, "vectors": {month: inputs["vectors"][month] for month in months}}
        if checkpoint.is_file() and center_file.is_file():
            old = read_json(checkpoint)
            if old["input"] == quarter_input:
                topics.extend(old["topics"])
                centers.extend(np.load(center_file, allow_pickle=False))
                stats.append(old["stats"])
                print(f"BGE-M3/HDBSCAN {tag}: reused {old['stats']['clusters']:,} completed groups", flush=True)
                continue
        frames, vectors = [], []
        for month in months:
            frame = pl.read_parquet(samples / f"{month}.parquet").with_columns(pl.lit(month).alias("month"))
            with np.load(embeddings / f"{month}.npz", allow_pickle=False) as blob:
                stamp = json.loads(str(blob["stamp"]))
                matrix = blob["vectors"]
                if (stamp["revision"] != revision
                        or stamp["max_tokens"] != settings["max_tokens"]
                        or stamp["text"] != text_signature(frame["context_text"].to_list())
                        or len(matrix) != frame.height):
                    raise ValueError(f"BGE-M3 embedding cache no longer corresponds to {month}")
                vectors.append(matrix)
            frames.append(frame)
        frame = pl.concat(frames).with_row_index("_i").unique(
            subset=["channel", "context_text"], maintain_order=True,
        )
        X = np.concatenate(vectors)[frame["_i"].to_numpy()].astype("float32")
        raw_size = sum(len(matrix) for matrix in vectors)
        frame = frame.drop("_i", "context_text")
        if len(X) < max(8, settings["min_cluster_size"]):
            stats.append({"quarter": tag, "encoded": raw_size, "deduplicated": len(X),
                          "outliers": len(X), "clusters": 0})
            continue
        with threadpool_limits(limits=4):
            pca = PCA(n_components=min(settings["dimensions"], len(X) - 1), svd_solver="randomized", random_state=seed)
            # Unit vectors preserve angular similarity under Euclidean distance.
            features = unit(pca.fit_transform(X))
        model = HDBSCAN(min_cluster_size=settings["min_cluster_size"], min_samples=4,
                        cluster_selection_method="leaf", core_dist_n_jobs=2)
        labels = model.fit_predict(features)
        vectorizer = TfidfVectorizer(tokenizer=word_tokens, token_pattern=None, ngram_range=(1, 3),
                                     min_df=2, sublinear_tf=True, max_features=45000, dtype=np.float32)
        text_features = vectorizer.fit_transform(frame["text"].to_list())
        names = vectorizer.get_feature_names_out()
        before = len(topics)
        for category in sorted(set(labels) - {-1}):
            rows = np.flatnonzero(labels == category)
            center = unit(X[rows].mean(axis=0))
            similarity = X[rows] @ center
            strength = similarity + model.probabilities_[rows]
            examples = sample_examples(frame, rows, strength, similarity, settings["distinct_bv_examples"])
            if len(examples) < 2:
                continue
            importance = np.asarray(text_features[rows].mean(axis=0)).ravel()
            best = (re.sub(r"(?<=[\u3400-\u9fff]) | (?=[\u3400-\u9fff])", "", names[i])
                    for i in np.argsort(-importance)[:48] if importance[i] > 0)
            terms = list(dict.fromkeys(term for term in best if 2 <= len(term) <= 60))[:16]
            counts = frame[rows].group_by("month", "region", "channel").len().sort("len", descending=True)
            topics.append({
                "id": f"S{tag}-{category:03d}", "size": len(rows), "terms": terms,
                "strata": counts.to_dicts(), "examples": examples,
                "samples": dict(Counter(frame[rows]["draw"].to_list())),
            })
            centers.append(center)
        row = {"quarter": tag, "encoded": raw_size, "deduplicated": len(X),
               "outliers": int((labels == -1).sum()), "clusters": len(topics) - before,
               "pca_variance": float(pca.explained_variance_ratio_.sum()),
               "draws": frame["draw"].value_counts().to_dicts(), "seconds": round(time.perf_counter() - started, 1)}
        stats.append(row)
        temporary = center_file.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, np.asarray(centers[before:], dtype=np.float32), allow_pickle=False)
        temporary.replace(center_file)
        write_json(checkpoint, {"input": quarter_input, "stats": row, "topics": topics[before:]}, compact=True)
        print(f"BGE-M3/HDBSCAN {tag}: {raw_size:,} encoded, {row['clusters']:,} groups, {row['seconds']:.1f}s", flush=True)
    for index, neighbors in cosine_neighbors(centers, settings["neighbors"]):
        topics[index]["neighbors"] = [{"id": topics[j]["id"], "cosine": round(similarity, 4)}
                                     for j, similarity in neighbors]
    if wait_for_word2vec:
        deadline = time.monotonic() + 2400
        while not (run.work / "skipgram.json").is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("Concurrent Word2Vec training has not published its result")
            time.sleep(15)
    word2vec = train_community(run)
    result = {"signature": run.signature, "input_state": inputs, "method": method,
              "encoder": {"backend": backend, "revision": revision},
              "topics": topics, "quarters": stats, "word2vec": word2vec, "term_links": community_links(run, topics)}
    write_json(output, result, compact=True)
    for checkpoint in checkpoints:
        checkpoint.unlink(missing_ok=True)
    if not any(cache.iterdir()):
        cache.rmdir()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("sample", "holdout-sample", "embed", "word2vec", "cluster"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    parser.add_argument("--backend", choices=("onnx", "cuda"))
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--samples-dir", type=Path)
    parser.add_argument("--wait-for-word2vec", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("TrendData/trend_discovery.yaml"))
    args = parser.parse_args()
    if (args.stage == "holdout-sample") != bool(args.months):
        parser.error("Specify --months for holdout-sample")
    if args.samples_dir:
        import yaml

        if args.stage != "embed":
            parser.error("--samples-dir requires the embed stage")
        embed_samples(args.samples_dir, yaml.safe_load(args.config.read_text(encoding="utf-8")), args.model_dir)
        raise SystemExit
    from processing.trend_corpus import Run

    run = Run(args.preset, args.config)
    if args.stage == "embed":
        embed(run, args.backend or "onnx", args.model_dir)
    elif args.stage == "sample":
        prepare_samples(run, args.backend or "onnx")
    elif args.stage == "holdout-sample":
        prepare_holdout_samples(run, args.backend or "onnx", months=args.months)
    elif args.stage == "word2vec":
        train_community(run)
    else:
        cluster(run, args.backend, wait_for_word2vec=args.wait_for_word2vec)
