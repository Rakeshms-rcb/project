"""Exact duplicate detection (paper Eq 1).

Two levels:
  * ``sha256``       — hash of the file bytes: byte-identical files.
  * ``pixel_sha256`` — hash of the *decoded* RGB array. Catches the same
    picture stored with a different container/encoder (PNG vs BMP, different
    metadata), which file hashing misses (v9).
Only cross-split relations are reported.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm


def sha256_of_file(path: Path, chunk_size: int = 1 << 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_sha256(path: Path) -> str:
    arr = Image.open(path).convert("RGB")
    return hashlib.sha256(arr.size.__repr__().encode() + arr.tobytes()).hexdigest()


def _both(path: str):
    p = Path(path)
    return sha256_of_file(p), pixel_sha256(p)


def compute_hashes(manifest: pd.DataFrame, image_root: Path, workers: int = 0) -> pd.DataFrame:
    paths = [str(Path(image_root) / p) for p in manifest["file_path"]]
    if workers and len(paths) > 2000:
        with ProcessPoolExecutor(workers) as ex:
            res = list(tqdm(ex.map(_both, paths, chunksize=256), total=len(paths), desc="Exact hashing"))
    else:
        res = [_both(p) for p in tqdm(paths, desc="Exact hashing")]
    out = manifest.copy()
    out["sha256"] = [r[0] for r in res]
    out["pixel_sha256"] = [r[1] for r in res]
    return out


def find_exact_cross_split_duplicates(hashed: pd.DataFrame) -> pd.DataFrame:
    """One row per cross-split exact pair, with ``relation`` = exact_file / exact_pixel."""
    pairs, seen = [], set()
    for col, rel in (("sha256", "exact_duplicate"), ("pixel_sha256", "exact_pixel_duplicate")):
        for digest, g in hashed.groupby(col):
            if len(g) < 2 or g["split"].nunique() < 2:
                continue
            rows = g.to_dict("records")
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    a, b = rows[i], rows[j]
                    if a["split"] == b["split"]:
                        continue
                    key = tuple(sorted((a["image_id"], b["image_id"])))
                    if key in seen:
                        continue
                    seen.add(key)
                    pairs.append(dict(image_id_a=a["image_id"], image_id_b=b["image_id"],
                                      split_a=a["split"], split_b=b["split"],
                                      sha256=digest, relation=rel))
    cols = ["image_id_a", "image_id_b", "split_a", "split_b", "sha256", "relation"]
    return pd.DataFrame(pairs, columns=cols)


def run(manifest: pd.DataFrame, image_root: Path, workers: int = 0):
    hashed = compute_hashes(manifest, image_root, workers)
    return hashed, find_exact_cross_split_duplicates(hashed)
