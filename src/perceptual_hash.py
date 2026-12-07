"""Perceptual near-duplicate detection (paper Eq 2), vectorised.

pHash/dHash/aHash are 64-bit; a cross-split pair is a candidate when at least
``MIN_HASH_AGREEMENT`` of the three are within ``HAMMING_THRESHOLD`` bits.

v8 compared hashes in a pure-Python double loop (~2.5e9 iterations on CIFAR-10).
v9 packs each hash into a uint64 and computes Hamming distance for whole blocks
of queries at once with a popcount, which is orders of magnitude faster and
returns identical results (see tests/test_hashing.py).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Tuple

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .config import HAMMING_THRESHOLD, MIN_HASH_AGREEMENT

HASH_KEYS = ("phash", "dhash", "ahash")
_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x: np.ndarray) -> np.ndarray:
    """Per-element population count of a uint64 array."""
    if hasattr(np, "bitwise_count"):                       # numpy >= 2.0
        return np.bitwise_count(x).astype(np.uint8)
    flat = np.ascontiguousarray(x).view(np.uint8).reshape(-1, 8)
    return _LUT[flat].sum(axis=1, dtype=np.uint8).reshape(x.shape)


def _hash_one(path: str) -> Tuple[str, str, str]:
    img = Image.open(path).convert("RGB")
    return (str(imagehash.phash(img)), str(imagehash.dhash(img)),
            str(imagehash.average_hash(img)))


def compute_perceptual_hashes(manifest: pd.DataFrame, image_root: Path,
                              workers: int = 0) -> pd.DataFrame:
    paths = [str(Path(image_root) / p) for p in manifest["file_path"]]
    if workers and len(paths) > 2000:
        with ProcessPoolExecutor(workers) as ex:
            res = list(tqdm(ex.map(_hash_one, paths, chunksize=256), total=len(paths),
                            desc="Perceptual hashing"))
    else:
        res = [_hash_one(p) for p in tqdm(paths, desc="Perceptual hashing")]
    out = manifest.copy()
    for i, k in enumerate(HASH_KEYS):
        out[k] = [r[i] for r in res]
    return out


def hash_arrays(hashed: pd.DataFrame) -> Dict[str, np.ndarray]:
    return {k: np.array([int(h, 16) for h in hashed[k]], dtype=np.uint64) for k in HASH_KEYS}


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return popcount64(np.bitwise_xor(a, b))


def find_perceptual_candidates(hashed: pd.DataFrame,
                               hamming_threshold: int = HAMMING_THRESHOLD,
                               min_agreement: int = MIN_HASH_AGREEMENT,
                               block: int = 256) -> Tuple[pd.DataFrame, int]:
    arrs = hash_arrays(hashed)
    split = hashed["split"].to_numpy()
    ids = hashed["image_id"].to_numpy()
    tr = np.flatnonzero(split == "train")
    qs = np.flatnonzero(split != "train")
    rows = []
    for s in tqdm(range(0, len(qs), block), desc="Perceptual candidate search"):
        q = qs[s:s + block]
        d = {k: hamming(arrs[k][q][:, None], arrs[k][tr][None, :]) for k in HASH_KEYS}
        votes = sum((d[k] <= hamming_threshold).astype(np.uint8) for k in HASH_KEYS)
        qi, ti = np.nonzero(votes >= min_agreement)
        for a, b in zip(qi, ti):
            rows.append(dict(image_id_a=ids[q[a]], image_id_b=ids[tr[b]],
                             split_a=split[q[a]], split_b="train",
                             phash_dist=int(d["phash"][a, b]), dhash_dist=int(d["dhash"][a, b]),
                             ahash_dist=int(d["ahash"][a, b]), hash_votes=int(votes[a, b]),
                             relation="perceptual_near_duplicate"))
    return pd.DataFrame(rows), len(qs) * len(tr)


def pair_hash_features(hashed: pd.DataFrame, a_ids, b_ids) -> pd.DataFrame:
    """Hamming distances for arbitrary pairs (used as fusion features)."""
    arrs = hash_arrays(hashed)
    pos = {i: n for n, i in enumerate(hashed["image_id"])}
    ia = np.array([pos[i] for i in a_ids]); ib = np.array([pos[i] for i in b_ids])
    out = {f"{k}_dist": hamming(arrs[k][ia], arrs[k][ib]).astype(np.int16) for k in HASH_KEYS}
    f = pd.DataFrame(out)
    f["hash_min"] = f.min(axis=1)
    f["hash_votes"] = sum((f[f"{k}_dist"] <= HAMMING_THRESHOLD).astype(int) for k in HASH_KEYS)
    return f


def run(manifest: pd.DataFrame, image_root: Path, workers: int = 0) -> Dict[str, object]:
    hashed = compute_perceptual_hashes(manifest, image_root, workers)
    cands, exhaustive = find_perceptual_candidates(hashed)
    return dict(hashed=hashed, candidates=cands, exhaustive_count=exhaustive,
                candidate_count=len(cands),
                reduction=1 - len(cands) / exhaustive if exhaustive else 0.0)
