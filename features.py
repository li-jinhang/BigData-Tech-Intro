"""Encode fixed candidate repositories and build sparse, missing-aware neighbor graphs."""

import argparse
import sys
from storage import DATA, check_disk, load_json, save_json

sys.path.insert(0, str(DATA / "feature_runtime"))
import numpy as np
import torch
from scipy.sparse import csr_matrix, diags, save_npz
from torch.nn.functional import normalize

TEXT_ENCODER = "BAAI/bge-small-en-v1.5"
TEXT_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


@torch.inference_mode()
def encode(texts, model, tokenizer):
    inputs = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=512
    ).to("cuda")
    return normalize(model(**inputs).last_hidden_state[:, 0].float(), dim=1).cpu().numpy()


def neighbors(values, available, k):
    import faiss

    ids = np.flatnonzero(available)
    shape = (len(values), len(values))
    if len(ids) < 2:
        return csr_matrix(shape, dtype=np.float32)
    valid = np.ascontiguousarray(values[ids], dtype=np.float32)
    if len(ids) <= 10000:
        index = faiss.IndexFlatIP(valid.shape[1])
    else:
        index = faiss.IndexHNSWFlat(valid.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 100
        index.hnsw.efSearch = max(64, 2 * k)
    faiss.omp_set_num_threads(1)
    index.add(valid)
    faiss.omp_set_num_threads(4)
    rows, cols, weights = [], [], []
    take = min(k, len(ids) - 1)
    for start in range(0, len(ids), 1024):
        distances, indices = index.search(valid[start : start + 1024], take + 1)
        for j, (similarity, candidates) in enumerate(zip(distances, indices)):
            keep = (candidates >= 0) & (candidates != start + j) & (similarity > 0)
            chosen = candidates[keep][:take]
            rows.extend([ids[start + j]] * len(chosen))
            cols.extend(ids[chosen])
            weights.extend(similarity[keep][:take])
    graph = csr_matrix((weights, (rows, cols)), shape=shape, dtype=np.float32)
    graph.eliminate_zeros()
    return renormalize(graph)


def renormalize(graph):
    totals = np.asarray(graph.sum(1)).ravel()
    return (
        diags(np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)) @ graph
    ).tocsr()


def features(name, k):
    if "_temporal_" in name:
        raise ValueError("Current repository snapshots are only enabled for the random protocol")
    dest = DATA / "datasets" / name
    items = np.load(dest / "graph.npz")["items"]
    from transformers import AutoModel, AutoTokenizer

    check_disk(4 * 2**30)
    records = load_json(dest / "archive_text_records.json")
    pool = np.load(dest / "content_pool.npy")
    if [row["repo_id"] for row in records] != pool.tolist():
        raise ValueError("Archive corpus and selected repository IDs disagree")
    rows = [r for r in records if r["text"].strip()]
    indexes = np.searchsorted(items, [r["repo_id"] for r in rows])
    if len(indexes) and not np.array_equal(items[indexes], [r["repo_id"] for r in rows]):
        raise ValueError("Corpus IDs are outside the candidate catalog")
    cache = DATA / "encoders"
    model = (
        AutoModel.from_pretrained(
            TEXT_ENCODER, revision=TEXT_REVISION, cache_dir=cache, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    tokenizer = AutoTokenizer.from_pretrained(
        TEXT_ENCODER, revision=TEXT_REVISION, cache_dir=cache, local_files_only=True
    )
    dim = model.config.hidden_size
    values = np.lib.format.open_memmap(
        dest / "text_features.npy", mode="w+", shape=(len(items), dim), dtype="float32"
    )
    for j in range(0, len(rows), 16):
        values[indexes[j : j + 16]] = encode(
            [r["text"] for r in rows[j : j + 16]], model, tokenizer
        )
    values.flush()
    mask = np.zeros(len(items), dtype=bool)
    mask[indexes] = True
    save_npz(dest / "knn_text.npz", neighbors(values, mask, k))
    np.save(dest / "feature_repo_ids.npy", items)
    np.save(dest / "modality_mask.npy", mask[:, None])
    save_json(
        dest / "features.json",
        {
            "source": "GH Archive",
            "top_k": k,
            "repositories": len(items),
            "collection_budget": len(pool),
            "views": {
                "text": {
                    "encoder": TEXT_ENCODER,
                    "revision": TEXT_REVISION,
                    "dimension": dim,
                    "available": len(rows),
                }
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--k", type=int, default=10)
    a = p.parse_args()
    features(a.dataset, a.k)
