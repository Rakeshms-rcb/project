"""ANN benchmark (paper Sec III-Q, Table IV).

Compares exhaustive search (``flat`` = exact inner product) with HNSW, IVF and
IVF-PQ at growing index sizes. Reports build time, query time, **recall@k
against the exact result**, index size (serialised bytes) and speed-up — v8's
scalability script only timed ``IndexFlatIP``, i.e. it measured exhaustive
search against itself.

Synthetic data is a Gaussian mixture (real embeddings are clustered; uniform
random vectors make IVF/HNSW look unrealistically bad). Pass ``mat=`` to
benchmark real embeddings instead.
"""
from __future__ import annotations

import time
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .config import ANN_KINDS, SCALABILITY_SIZES
from .retrieval import build_index


def synthetic_embeddings(n: int, dim: int, seed: int = 0, clusters: int = 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(clusters, dim)).astype("float32")
    X = centers[rng.integers(0, clusters, n)] + 0.55 * rng.normal(size=(n, dim)).astype("float32")
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype("float32")


def _nbytes(index) -> int:
    import faiss
    return int(faiss.serialize_index(index).nbytes)


def benchmark(sizes: Iterable[int] = SCALABILITY_SIZES, dim: int = 512,
              kinds: Iterable[str] = ANN_KINDS, n_queries: int = 1000, k: int = 10,
              seed: int = 0, mat: Optional[np.ndarray] = None) -> pd.DataFrame:
    rows = []
    for n in sizes:
        X = (mat[:n] if mat is not None else synthetic_embeddings(n + n_queries, dim, seed)[:n])
        Q = (mat[n:n + n_queries] if mat is not None and len(mat) >= n + n_queries
             else synthetic_embeddings(n + n_queries, dim, seed)[n:])
        truth, t_exact = None, None
        for kind in ["flat"] + [x for x in kinds if x != "flat"]:
            t0 = time.perf_counter(); idx = build_index(X, kind); build = time.perf_counter() - t0
            t0 = time.perf_counter(); _, I = idx.search(Q, k); search = time.perf_counter() - t0
            if kind == "flat":
                truth, t_exact = I, search
            recall = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(I, truth)]))
            rows.append(dict(images=n, index=kind, build_s=build, search_s=search,
                             ms_per_query=1000 * search / len(Q), recall_at_k=recall,
                             size_mb=_nbytes(idx) / 1e6, speedup=t_exact / search if search else np.nan))
    return pd.DataFrame(rows)
