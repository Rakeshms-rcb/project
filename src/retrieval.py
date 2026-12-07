"""Cross-split retrieval with FAISS (paper Eq 7-10) — v9.

What changed from v8
--------------------
* Real ANN index kinds: ``flat`` (exact), ``hnsw``, ``ivf``, ``ivfpq``;
  ``auto`` picks flat below ``ANN_AUTO_THRESHOLD`` vectors, HNSW above.
* **Cross-scoring.** v8 left a pair's similarity NaN in every space that did not
  put it in its top-K, then averaged over whichever spaces remained — so the
  same pair scored differently depending on who retrieved it. v9 computes the
  exact cosine of every union pair in *every* space and keeps "who retrieved
  it" separately as ``retrieved_<m>`` (this is what Eq 11's support counts).
* **Flip TTA.** The query is also embedded flipped; similarity is the max.
* **CSLS** hubness correction  csls = 2*cos - r_q - r_t  (r = mean similarity
  to the k nearest neighbours). Hubs — items near everything — inflate raw
  cosine; CSLS discounts them.
* Optional val<->test comparison (both are evaluation splits, and leakage
  between them inflates model selection).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import ANN_AUTO_THRESHOLD, ANN_PARAMS, CSLS_K, TOP_K
from .representations import FeatureStore


# ---------------------------------------------------------------------- index
def _pq_m(d: int, want: int = 64) -> int:
    for m in (want, 48, 32, 24, 16, 12, 8, 4, 2, 1):
        if m <= d and d % m == 0:
            return m
    return 1


def build_index(mat: np.ndarray, kind: str = "auto", params: Optional[dict] = None):
    import faiss
    p = {**ANN_PARAMS, **(params or {})}
    n, d = mat.shape
    mat = np.ascontiguousarray(mat, dtype="float32")
    if kind == "auto":
        kind = "flat" if n < ANN_AUTO_THRESHOLD else "hnsw"
    if kind == "flat":
        idx = faiss.IndexFlatIP(d)
    elif kind == "hnsw":
        idx = faiss.IndexHNSWFlat(d, p["hnsw_m"], faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = p["hnsw_ef_construction"]
        idx.hnsw.efSearch = p["hnsw_ef_search"]
    elif kind in ("ivf", "ivfpq"):
        nlist = p["ivf_nlist"] or max(1, int(4 * np.sqrt(n)))
        nlist = min(nlist, max(1, n // (256 if kind == "ivfpq" else 39)))
        q = faiss.IndexFlatIP(d)
        if kind == "ivf":
            idx = faiss.IndexIVFFlat(q, d, nlist, faiss.METRIC_INNER_PRODUCT)
        else:
            # k-means for each PQ sub-quantiser needs >= 2**bits training vectors; with fewer,
            # faiss aborts. Shrink the code book for very small indexes instead of crashing.
            bits = int(p["pq_bits"])
            while bits > 1 and n < 2 ** bits:
                bits -= 1
            idx = faiss.IndexIVFPQ(q, d, nlist, p["pq_m"] or _pq_m(d, min(32, max(4, d // 8))), bits,
                                   faiss.METRIC_INNER_PRODUCT)
        idx.train(mat)
        idx.nprobe = min(p["ivf_nprobe"], nlist)
    else:
        raise ValueError(f"unknown index kind {kind!r}")
    idx.add(mat)
    return idx


def _search(index, q: np.ndarray, k: int, chunk: int = 4096):
    S, I = [], []
    for s in range(0, len(q), chunk):
        a, b = index.search(np.ascontiguousarray(q[s:s + chunk], dtype="float32"), k)
        S.append(a); I.append(b)
    return np.vstack(S), np.vstack(I)


def pair_cosine(Q: np.ndarray, T: np.ndarray, Qf: Optional[np.ndarray] = None,
                chunk: int = 20000) -> np.ndarray:
    """Row-wise cosine of aligned matrices, max over orig/flipped query."""
    out = np.empty(len(Q), dtype=np.float32)
    for s in range(0, len(Q), chunk):
        sl = slice(s, s + chunk)
        v = np.einsum("ij,ij->i", Q[sl], T[sl])
        if Qf is not None:
            v = np.maximum(v, np.einsum("ij,ij->i", Qf[sl], T[sl]))
        out[sl] = v
    return out


# ------------------------------------------------------------- per-model stage
def retrieve_model(store: FeatureStore, index_ids: List[str], query_ids: List[str],
                   k: int = TOP_K, kind: str = "auto", flip_tta: bool = True,
                   csls: bool = True, index=None) -> Tuple[pd.DataFrame, dict]:
    T = store.rows(index_ids)
    Q = store.rows(query_ids)
    Qf = store.rows(query_ids, flipped=True) if (flip_tta and store.flip is not None) else None
    index = index if index is not None else build_index(T, kind)
    kk = min(k, len(index_ids))
    _, I1 = _search(index, Q, kk)
    cand = [I1] if Qf is None else [I1, _search(index, Qf, kk)[1]]
    I = np.concatenate(cand, axis=1)

    qi = np.repeat(np.arange(len(query_ids)), I.shape[1])
    ti = I.ravel()
    ok = ti >= 0
    qi, ti = qi[ok], ti[ok]
    key = qi.astype(np.int64) * len(index_ids) + ti
    _, first = np.unique(key, return_index=True)           # de-dup union
    qi, ti = qi[first], ti[first]
    sim = pair_cosine(Q[qi], T[ti], None if Qf is None else Qf[qi])

    df = pd.DataFrame({"qi": qi, "ti": ti, "sim": sim})
    df = df.sort_values(["qi", "sim"], ascending=[True, False])
    df["rank"] = df.groupby("qi").cumcount() + 1
    df = df[df["rank"] <= kk]
    rq = df.groupby("qi")["sim"].mean()

    aux = {"rq": pd.Series(rq.to_numpy(), index=np.array(query_ids)[rq.index.to_numpy()])}
    if csls:
        kt = min(CSLS_K + 1, len(index_ids))
        St, _ = _search(index, T, kt)
        aux["rt"] = pd.Series(St[:, 1:].mean(axis=1), index=np.array(index_ids))   # drop self
    out = pd.DataFrame({"query_id": np.array(query_ids)[df["qi"]],
                        "neighbor_id": np.array(index_ids)[df["ti"]],
                        "rank": df["rank"].to_numpy(), "sim": df["sim"].to_numpy()})
    return out, aux


# ---------------------------------------------------------------- multi-model
def build_candidates(manifest: pd.DataFrame, stores: Dict[str, FeatureStore],
                     k: int = TOP_K, kind: str = "auto", flip_tta: bool = True,
                     csls: bool = True, val_vs_test: bool = False) -> pd.DataFrame:
    """Union candidate table over all models, cross-scored in every space.

    Columns: query_id, neighbor_id, query_split, neighbor_split, and for each
    model m: similarity_m, rank_m (k+1 if not retrieved), retrieved_m, csls_m.
    """
    split = dict(zip(manifest["image_id"], manifest["split"]))
    jobs = [("train", [i for i, s in split.items() if s == "train"],
             [i for i, s in split.items() if s != "train"])]
    if val_vs_test:
        jobs.append(("val", [i for i, s in split.items() if s == "val"],
                     [i for i, s in split.items() if s == "test"]))

    frames = []
    for name, idx_ids, q_ids in jobs:
        if not idx_ids or not q_ids:
            continue
        per, aux = {}, {}
        for m, st in stores.items():
            per[m], aux[m] = retrieve_model(st, idx_ids, q_ids, k, kind, flip_tta, csls)
        keys = pd.concat([f[["query_id", "neighbor_id"]] for f in per.values()]).drop_duplicates()
        keys = keys.reset_index(drop=True)
        for m, st in stores.items():
            f = per[m].rename(columns={"rank": f"rank_{m}", "sim": "_s"}).drop(columns="_s")
            keys = keys.merge(f, on=["query_id", "neighbor_id"], how="left")
            keys[f"retrieved_{m}"] = keys[f"rank_{m}"].notna()
            keys[f"rank_{m}"] = keys[f"rank_{m}"].fillna(k + 1).astype(int)
            Q = st.rows(keys["query_id"]); T = st.rows(keys["neighbor_id"])
            Qf = st.rows(keys["query_id"], flipped=True) if (flip_tta and st.flip is not None) else None
            keys[f"similarity_{m}"] = pair_cosine(Q, T, Qf)
            if csls:
                rq = keys["query_id"].map(aux[m]["rq"]).to_numpy()
                rt = keys["neighbor_id"].map(aux[m]["rt"]).to_numpy()
                keys[f"csls_{m}"] = 2 * keys[f"similarity_{m}"] - rq - rt
        keys["query_split"] = keys["query_id"].map(split)
        keys["neighbor_split"] = name
        frames.append(keys)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ----------------------------------------------------------------- v8 compat
def retrieve_cross_split(manifest, features, model_name, k=TOP_K):
    return build_candidates(manifest, {model_name: features}, k=k)


def merge_multi_model_candidates(frames):  # pragma: no cover - v8 API shim
    raise NotImplementedError("use retrieval.build_candidates(manifest, stores, ...)")
