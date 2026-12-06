"""Independent BGE-M3 embeddings and period-wise density clustering."""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
import unicodedata
from pathlib import Path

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

        from processing.trend_corpus import ROOT

        settings = run.cfg["discovery"]["semantic"]
        cache = ROOT / run.runtime["model_dir"]
        revision_file = cache / "revision.txt"
        if not revision_file.is_file() or revision_file.read_text(encoding="ascii").strip() != settings["cpu_revision"]:
            from huggingface_hub import hf_hub_download

            cache.mkdir(parents=True, exist_ok=True)
            for name in ("tokenizer.json", settings["cpu_weights"]):
                download = Path(hf_hub_download(
                    settings["cpu_onnx"], name, revision=settings["cpu_revision"], local_dir=cache
                ))
                if download != cache / download.name:
                    download.replace(cache / download.name)
            revision_file.write_text(settings["cpu_revision"], encoding="ascii")
        options = ort.SessionOptions()
        options.intra_op_num_threads = run.runtime["local"]["onnx_threads"]
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(cache / Path(settings["cpu_weights"]).name), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(cache / "tokenizer.json"))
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


def embedding_sample(run, month):
    import polars as pl

    from processing.trend_corpus import normalize, write_parquet

    path = run.corpus / f"{month}.embedding.parquet"
    if path.exists():
        return pl.read_parquet(path)
    independent = pl.read_parquet(run.corpus / f"{month}.semantic.parquet").with_columns(
        pl.lit("independent").alias("draw")
    )
    # An independent weekly sample always enters. Short, corroborated bursts
    # and corridors underserved by the independent draw supply extra contexts.
    clauses = pl.scan_parquet(run.corpus / f"{month}.clauses.parquet").filter(
        (pl.col("n") >= 5) & (pl.col("term").str.len_chars() >= 3)
    ).with_columns(
        (pl.col("peak_n") / (pl.col("n") / 30 + 1).sqrt()).alias("surprise")
    ).group_by("channel").agg(
        pl.col("term").top_k_by("surprise", k=max(64, independent.height // 6)).alias("term")
    ).explode("term").collect()
    terms = clauses["term"].unique().to_list()
    lexical = pl.read_parquet(run.corpus / f"{month}.lexical.parquet").join(
        independent.select("bvid", "channel").unique(), on=["bvid", "channel"], how="anti",
    )
    lexical = lexical.with_columns(
        normalize(pl.col("text")).str.extract_many(terms, overlapping=True).list.unique().list.len().alias("hits"),
        pl.struct("bvid", "text").hash(seed=2377).alias("_order"),
    ).sort("hits", "_order", descending=[True, False])
    per_cell = lexical.group_by("week", "region", "channel", maintain_order=True).head(2)
    more = per_cell.filter(pl.col("hits") > 0).head(max(48, independent.height // 4))
    extra = per_cell.filter(pl.col("hits") == 0).sort("_order").head(max(24, independent.height // 12))
    data = pl.concat([
        independent, more.select(independent.columns[:-1]).with_columns(pl.lit("burst").alias("draw")),
        extra.select(independent.columns[:-1]).with_columns(pl.lit("coverage").alias("draw")),
    ])
    write_parquet(path, data)
    return data


def cuda_encoder(config, source, local):
    import torch
    from transformers import AutoModel, AutoTokenizer

    settings = config["discovery"]["semantic"]
    runtime = config["runtime"]["gb10"]
    device = runtime["device"]
    arguments = {} if local else {"revision": settings["cuda_revision"]}
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}", flush=True)
    model = AutoModel.from_pretrained(source, use_safetensors=True, **arguments,
                                      dtype=getattr(torch, runtime["dtype"])).to(device).eval()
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


def embed_files(directory, months, load_texts, make_encoder):
    directory.mkdir(parents=True, exist_ok=True)
    remaining = [month for month in months if not (directory / f"{month}.npy").exists()]
    if not remaining:
        return
    encode = make_encoder()
    for month in remaining:
        started = time.perf_counter()
        texts = load_texts(month)
        index = {text: i for i, text in enumerate(dict.fromkeys(texts))}
        vectors = encode(list(index))
        destination = directory / f"{month}.npy"
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, vectors[[index[text] for text in texts]].astype(np.float16), allow_pickle=False)
        temporary.replace(destination)
        print(f"BGE-M3 {month}: {len(texts):,} rows, {len(index):,} texts, {time.perf_counter()-started:.1f}s", flush=True)


def embed(run, backend, model_path=None):
    def encoder():
        if backend == "onnx":
            return OnnxBge(run).encode
        source = str(model_path) if model_path else run.cfg["discovery"]["semantic"]["model"]
        return cuda_encoder(run.cfg, source, bool(model_path))

    embed_files(run.base / "embeddings", run.months,
                lambda month: embedding_sample(run, month)["text"].to_list(), encoder)


def embed_samples(path, config, model_path):
    import pyarrow.parquet as pq

    files = sorted(path.glob("*.embedding.parquet"))
    if not files:
        raise FileNotFoundError(f"No embedding samples in {path}")
    months = [item.name.split(".")[0] for item in files]
    directory = path.parent / "embeddings"
    embed_files(directory, months, lambda month: pq.read_table(
        path / f"{month}.embedding.parquet", columns=["text"]
    )["text"].to_pylist(), lambda: cuda_encoder(config, str(model_path), True))
    project(directory, months, config["discovery"]["semantic"]["umap_input_dimensions"])



def project(folder, months, dims):
    """Compress the per-quarter dense arrays at the compute host."""
    from collections import defaultdict

    by_quarter = defaultdict(list)
    for month in months:
        by_quarter[(int(month[:4]), (int(month[5:]) - 1) // 3)].append(month)
    for months in by_quarter.values():
        matrices = [np.load(folder / f"{month}.npy", allow_pickle=False).astype("float32") for month in months]
        sample = np.concatenate(matrices)
        mean = sample.mean(0)
        sample -= mean
        values, vectors = np.linalg.eigh(sample.T @ sample)
        retained = float(values[-dims:].sum() / values.sum())
        basis = vectors[:, -dims:][:, ::-1].copy()
        for month, matrix in zip(months, matrices):
            reduced = (matrix - mean) @ basis
            filename = folder / f"{month}.projected.npy"
            with filename.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, reduced.astype("float16"), allow_pickle=False)
            filename.with_suffix(".tmp").replace(filename)
        print(f"Projection {months[0]}–{months[-1]}: {dims} dimensions, {retained:.1%} variance", flush=True)


def sample_examples(frame, indices, confidence, count):
    """Mix the most central and nearby differently worded contexts."""
    ranked = indices[np.argsort(-confidence, kind="stable")]
    locations = [*ranked[:count * 2], *ranked[::max(1, len(ranked) // count)]]
    selected, bvids, forms = [], set(), set()
    for i in locations:
        record = frame.row(int(i), named=True)
        form = SEPARATORS.sub("", normalized(record["text"]))[:70]
        if record["bvid"] in bvids or not form or form in forms:
            continue
        bvids.add(record["bvid"])
        forms.add(form)
        selected.append(record)
        if len(selected) == count:
            break
    return selected


def cluster(run, ready_only=False):
    import polars as pl

    from processing.trend_corpus import read_json, write_json

    configure_text_cache(run)
    from collections import Counter, defaultdict

    from hdbscan import HDBSCAN
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import TfidfVectorizer
    from umap import UMAP

    output = run.work / "semantic_candidates.json"
    if output.exists():
        return read_json(output)
    settings = run.cfg["discovery"]["semantic"]
    seed = run.cfg["split"]["seed"]
    by_quarter = defaultdict(list)
    for month in run.months:
        by_quarter[(int(month[:4]), (int(month[5:]) - 1) // 3 + 1)].append(month)
    topics, stats = [], []
    skipped = 0
    for (year, quarter), months in sorted(by_quarter.items()):
        started = time.perf_counter()
        label = f"{year}Q{quarter}"
        part = run.work / "semantic" / (label + ".json")
        if part.exists():
            payload = read_json(part)
            topics.extend(payload["topics"])
            stats.append(payload["stats"])
            continue
        directory = run.base / "embeddings"
        projected = [(directory / f"{month}.projected.npy") for month in months]
        use_projected = all(path.exists() for path in projected)
        vector_paths = projected if use_projected else [directory / f"{month}.npy" for month in months]
        if ready_only and any(not path.exists() for path in vector_paths):
            skipped += 1
            continue
        frame = pl.concat([
            embedding_sample(run, month).with_columns(pl.lit(month).alias("month"))
            for month in months
        ]).with_row_index("_i").unique(subset=["channel", "text"], maintain_order=True)
        X = np.concatenate([np.load(path, allow_pickle=False) for path in vector_paths])
        raw_size = len(X)
        X = X[frame["_i"].to_numpy()].astype("float32")
        frame = frame.drop("_i")
        variance = None
        if use_projected:
            features = X
        else:
            pca = PCA(n_components=min(settings["umap_input_dimensions"], len(X) - 1),
                      svd_solver="randomized", random_state=seed)
            features = pca.fit_transform(X)
            variance = float(pca.explained_variance_ratio_.sum())
        reduced = UMAP(n_neighbors=settings["umap_neighbors"], n_components=7,
                       min_dist=.04, metric="cosine", low_memory=True,
                       random_state=seed, n_jobs=1).fit_transform(features)
        model = HDBSCAN(min_cluster_size=settings["min_cluster_size"], min_samples=4,
                        cluster_selection_method="leaf", core_dist_n_jobs=2)
        labels = model.fit_predict(reduced)
        vectorizer = TfidfVectorizer(tokenizer=word_tokens, token_pattern=None, ngram_range=(1, 3),
                                     min_df=2, sublinear_tf=True, max_features=70000)
        text_features = vectorizer.fit_transform(frame["text"].to_list())
        names = vectorizer.get_feature_names_out()
        quarter_topics = []
        for category in sorted(set(labels) - {-1}):
            rows = np.flatnonzero(labels == category)
            center = unit(X[rows].mean(axis=0))
            strength = (X[rows] @ center) + model.probabilities_[rows]
            examples = sample_examples(frame, rows, strength, settings["distinct_bv_examples"])
            if len(examples) < 2:
                continue
            importance = np.asarray(text_features[rows].mean(axis=0)).ravel()
            most = np.argsort(-importance)[:20]
            terms = list(dict.fromkeys(re.sub(r"(?<=[\u3400-\u9fff]) | (?=[\u3400-\u9fff])", "", names[i])
                                       for i in most if importance[i] > 0))
            counts = frame[rows].group_by("month", "region", "channel").len().sort("len", descending=True)
            quarter_topics.append({
                "id": f"S{label}-{category:03d}", "size": len(rows), "terms": terms,
                "strata": counts.to_dicts(), "examples": examples,
                "samples": dict(Counter(frame[rows]["draw"].to_list())),
            })
        row = {"quarter": label, "encoded": raw_size, "deduplicated": len(X),
               "outliers": int((labels == -1).sum()), "clusters": len(quarter_topics),
               "pca_variance": variance, "draws": frame["draw"].value_counts().to_dicts(),
               "seconds": round(time.perf_counter() - started, 1)}
        write_json(part, {"topics": quarter_topics, "stats": row})
        topics.extend(quarter_topics)
        stats.append(row)
        print(f"BGE-M3/HDBSCAN {label}: {raw_size:,} encoded, {len(quarter_topics):,} groups, "
              f"{row['seconds']:.1f}s", flush=True)
    result = {"topics": topics, "quarters": stats, "min_cluster_size": settings["min_cluster_size"]}
    if not skipped:
        write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("sample", "embed", "project", "cluster"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    parser.add_argument("--backend", choices=("onnx", "cuda"), default="onnx")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--ready-only", action="store_true")
    parser.add_argument("--samples-dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("TrendData/trend_discovery.yaml"))
    args = parser.parse_args()
    if args.samples_dir:
        import yaml

        embed_samples(args.samples_dir, yaml.safe_load(args.config.read_text(encoding="utf-8")), args.model_dir)
        raise SystemExit
    from processing.trend_corpus import Run

    run = Run(args.preset, args.config)
    if args.stage == "embed":
        embed(run, args.backend, args.model_dir)
    elif args.stage == "project":
        project(run.base / "embeddings", run.months, run.cfg["discovery"]["semantic"]["umap_input_dimensions"])
    elif args.stage == "sample":
        for month in run.months:
            embedding_sample(run, month)
    else:
        cluster(run, ready_only=args.ready_only)
