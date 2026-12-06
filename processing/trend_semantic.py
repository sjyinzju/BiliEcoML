"""Independent dense embedding and BERTopic candidate discovery."""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import polars as pl

from processing.trend_corpus import ROOT, Run, read_json, samples, write_json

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


def embed(run, backend):
    directory = run.work / "embeddings"
    directory.mkdir(parents=True, exist_ok=True)
    remaining = [month for month in run.months if not (directory / f"{month}.npy").exists()]
    if not remaining:
        return
    if backend == "onnx":
        model = OnnxBge(run)
        encode = model.encode
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer

        settings = run.cfg["discovery"]["semantic"]
        runtime = run.runtime["gb10"]
        device = runtime["device"]
        print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}", flush=True)
        model = AutoModel.from_pretrained(
            settings["model"], revision=settings["cuda_revision"], use_safetensors=True,
            torch_dtype=getattr(torch, runtime["dtype"]),
        ).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=settings["cuda_revision"])

        def encode(texts):
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            dense = np.empty((len(texts), 1024), dtype=np.float32)
            with torch.inference_mode():
                for start in range(0, len(texts), runtime["embedding_batch"]):
                    indices = order[start:start + runtime["embedding_batch"]]
                    tokens = tokenizer(
                        [texts[i] for i in indices], padding=True, truncation=True,
                        max_length=settings["max_tokens"], return_tensors="pt",
                    ).to(device)
                    dense[indices] = model(**tokens).last_hidden_state[:, 0].float().cpu().numpy()
            return unit(dense)

    for month in remaining:
        started = time.perf_counter()
        frame = pl.read_parquet(run.work / "corpus" / f"{month}.semantic.parquet")
        texts = frame["text"].to_list()
        unique = list(dict.fromkeys(texts))
        vectors = encode(unique)
        index = {text: i for i, text in enumerate(unique)}
        destination = directory / f"{month}.npy"
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, vectors[[index[text] for text in texts]].astype(np.float16), allow_pickle=False)
        temporary.replace(destination)
        print(f"BGE-M3 {month}: {len(texts):,} rows, {len(unique):,} texts, {time.perf_counter()-started:.1f}s", flush=True)


def sample_examples(frame, indices, confidence, count):
    """Show different phrasings from different videos throughout the cluster."""
    selected, bvids, texts = [], set(), set()
    for index in indices[np.argsort(-confidence, kind="stable")]:
        record = frame.row(int(index), named=True)
        text = normalized(record["text"])
        if record["bvid"] in bvids or text in texts:
            continue
        bvids.add(record["bvid"])
        texts.add(text)
        selected.append(record)
        if len(selected) == count:
            break
    return selected


def cluster(run):
    configure_text_cache(run)
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from hdbscan import HDBSCAN
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics import adjusted_mutual_info_score
    from umap import UMAP

    output = run.work / "semantic_candidates.json"
    if output.exists():
        return read_json(output)
    settings = run.cfg["discovery"]["semantic"]
    seed = run.cfg["split"]["seed"]
    frame = samples(run, "semantic")
    X = np.concatenate([
        np.load(run.work / "embeddings" / f"{month}.npy", allow_pickle=False)
        for month in run.months
    ]).astype("float32")
    rows_encoded = frame.height
    frame = frame.with_row_index("_i").unique(subset=["channel", "text"], maintain_order=True)
    removed_duplicates = rows_encoded - frame.height
    X = X[frame["_i"].to_numpy()]
    frame = frame.drop("_i")
    docs = frame["text"].to_list()
    started = time.perf_counter()

    if run.preset == "full" and len(X) > 20_000:
        pca = PCA(n_components=settings["umap_input_dimensions"], svd_solver="randomized", random_state=seed)
        input_vectors = pca.fit_transform(X)
        print(f"PCA retains {pca.explained_variance_ratio_.sum():.1%} of dense variation", flush=True)
    else:
        input_vectors = X

    def reduce(random_seed):
        knn = (None, None, None)
        if run.preset == "full" and len(X) > 20_000:
            from pynndescent import NNDescent

            graph = NNDescent(
                input_vectors, n_neighbors=settings["umap_neighbors"], metric="cosine",
                random_state=random_seed, n_jobs=4, low_memory=True,
            )
            knn = (*graph.neighbor_graph, graph)
        return UMAP(
            n_neighbors=settings["umap_neighbors"], n_components=8, min_dist=0.05, metric="cosine",
            low_memory=True, random_state=random_seed, n_jobs=1, precomputed_knn=knn,
        ).fit_transform(input_vectors)

    reduced = reduce(seed)
    print(f"UMAP: {len(docs):,} texts in {time.perf_counter()-started:.1f}s", flush=True)

    def density(size):
        return HDBSCAN(
            min_cluster_size=size, min_samples=settings["hdbscan_min_samples"],
            cluster_selection_method="eom", prediction_data=False,
        )

    report = []
    if run.preset == "pilot":
        other = reduce(seed + 1)
        for size in settings["hdbscan_sizes_to_compare_in_pilot"]:
            left, right = density(size).fit_predict(reduced), density(size).fit_predict(other)
            common = (left >= 0) & (right >= 0)
            retention = float(common.mean())
            ami = float(adjusted_mutual_info_score(left[common], right[common])) if common.any() else 0.
            report.append({
                "min_cluster_size": size, "joint_clustered_share": retention,
                "adjusted_mutual_information": ami, "retention_weighted_agreement": retention * ami,
            })
        picked = max(report, key=lambda row: row["retention_weighted_agreement"])["min_cluster_size"]
        write_json(run.work / "topic_granularity.json", {"size": picked, "comparison": report})
    else:
        picked = read_json(run.base / "pilot" / "topic_granularity.json")["size"]
    model = BERTopic(
        language="multilingual", umap_model=BaseDimensionalityReduction(), hdbscan_model=density(picked),
        vectorizer_model=CountVectorizer(tokenizer=word_tokens, token_pattern=None, ngram_range=(1, 3), min_df=2),
        calculate_probabilities=False,
    )
    labels, membership = model.fit_transform(docs, reduced)
    labels = np.asarray(labels)
    candidates, centers = [], []
    for label in sorted(set(labels) - {-1}):
        indices = np.flatnonzero(labels == label)
        center = unit(X[indices].mean(axis=0))
        centers.append(center)
        # Core documents plus those near the center in the original, not projected, space.
        ranking = (X[indices] @ center) + np.asarray(membership)[indices]
        examples = sample_examples(frame, indices, ranking, settings["distinct_bv_examples"])
        terms = [re.sub(r"(?<=[\u3400-\u9fff]) | (?=[\u3400-\u9fff])", "", term)
                 for term, score in model.get_topic(int(label)) if term and score > 0]
        counts = frame[indices].group_by("month", "region", "channel").len().sort("len", descending=True)
        candidates.append({
            "id": f"S{label:04d}", "size": len(indices), "terms": list(dict.fromkeys(terms)),
            "strata": counts.to_dicts(), "examples": examples,
        })
    if centers:
        similarity = np.vstack(centers) @ np.vstack(centers).T
        for i, candidate in enumerate(candidates):
            candidate["neighbors"] = [
                {"id": candidates[j]["id"], "cosine": round(float(similarity[i, j]), 4)}
                for j in np.argsort(-similarity[i]) if j != i
            ][:5]
    result = {
        "sample": len(X), "sample_before_exact_text_dedup": len(docs) + removed_duplicates,
        "outliers": int((labels == -1).sum()), "min_cluster_size": picked, "topics": candidates,
    }
    write_json(output, result)
    print(f"BERTopic: {len(candidates):,} clusters, {result['outliers']:,} outliers, min_cluster_size={picked}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("embed", "cluster"))
    parser.add_argument("--preset", choices=("pilot", "full"), default="full")
    parser.add_argument("--backend", choices=("onnx", "cuda"), default="onnx")
    parser.add_argument("--samples-only", action="store_true")
    args = parser.parse_args()
    run = Run(args.preset, samples_only=args.samples_only)
    if args.stage == "embed":
        embed(run, args.backend)
    else:
        cluster(run)
