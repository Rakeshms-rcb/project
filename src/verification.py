"""Pixel-level verification of candidate pairs (paper Sec III-M / IV-J).

Embedding similarity only *nominates* a pair. This module looks at the pixels
and issues the paper's five verdicts:

    confirmed_duplicate | confirmed_near_duplicate | semantic_similarity |
    unrelated | unresolved

Evidence per pair
  sha_equal / pixel_equal   byte- or pixel-identical
  ncc    best normalised cross-correlation over flip x zoom {1,.9,.8} (both
         directions) x translation (OpenCV matchTemplate on a 3/4 template)
  ssim   structural similarity at thumbnail size (max over flip)
  orb_inliers  ORB + RANSAC homography inliers (only when images are large
         enough, ``ORB_MIN_SIDE``; meaningless on 32x32 CIFAR)
  label_match  same class label? (near-duplicates with different labels are
         annotation issues, paper Sec III-I)

Thresholds default to config values but ``calibrate_thresholds`` derives them
from planted positives / observed negatives, mirroring the embedding-threshold
calibration, and the uncertain band in between is returned as ``unresolved``
for human review rather than forced into a class.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity
from tqdm import tqdm

from .config import (VERIFY_THUMB, VERIFY_NCC_DUP, VERIFY_NCC_SEMANTIC, VERIFY_SSIM_DUP,
                     ORB_MIN_INLIERS, ORB_MIN_SIDE)

LABELS = ("confirmed_duplicate", "confirmed_near_duplicate", "semantic_similarity",
          "unrelated", "unresolved")


class _Loader:
    def __init__(self, manifest: pd.DataFrame, root: Path, thumb: int):
        self.paths = dict(zip(manifest["image_id"], manifest["file_path"]))
        self.root, self.thumb, self.cache = Path(root), thumb, {}

    def get(self, iid):
        if iid not in self.cache:
            im = Image.open(self.root / self.paths[iid]).convert("RGB")
            g = np.asarray(im.convert("L").resize((self.thumb, self.thumb), Image.BICUBIC), np.float32)
            self.cache[iid] = (g, np.asarray(im), im.size)
        return self.cache[iid]


def _zoom(g: np.ndarray, f: float) -> np.ndarray:
    if f >= 0.999:
        return g
    n = g.shape[0]; c = int(round(n * f)); o = (n - c) // 2
    return cv2.resize(g[o:o + c, o:o + c], (n, n), interpolation=cv2.INTER_CUBIC)


def _ncc_one(search: np.ndarray, templ_src: np.ndarray) -> float:
    n = templ_src.shape[0]; t = int(n * 0.75); o = (n - t) // 2
    templ = np.ascontiguousarray(templ_src[o:o + t, o:o + t])
    if templ.std() < 1e-3 or search.std() < 1e-3:
        return 0.0
    return float(cv2.matchTemplate(search, templ, cv2.TM_CCOEFF_NORMED).max())


def best_ncc(a: np.ndarray, b: np.ndarray) -> float:
    best = -1.0
    for fl in (False, True):
        bb = b[:, ::-1] if fl else b
        bb = np.ascontiguousarray(bb)
        for f in (1.0, 0.9, 0.8):
            best = max(best, _ncc_one(_zoom(bb, f), a), _ncc_one(_zoom(a, f), bb))
    return best


def _ssim(a, b) -> float:
    rng = 255.0
    return max(structural_similarity(a, b, data_range=rng, win_size=7),
               structural_similarity(a, np.ascontiguousarray(b[:, ::-1]), data_range=rng, win_size=7))


def _orb_inliers(ra: np.ndarray, rb: np.ndarray) -> float:
    if min(ra.shape[:2] + rb.shape[:2]) < ORB_MIN_SIDE:
        return float("nan")
    orb = cv2.ORB_create(500)
    ga, gb = cv2.cvtColor(ra, cv2.COLOR_RGB2GRAY), cv2.cvtColor(rb, cv2.COLOR_RGB2GRAY)
    ka, da = orb.detectAndCompute(ga, None); kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0.0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 8:
        return 0.0
    src = np.float32([ka[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
    dst = np.float32([kb[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return float(mask.sum()) if mask is not None else 0.0


def verify_pairs(pairs: pd.DataFrame, manifest: pd.DataFrame, image_root: Path,
                 a_col: str = "query_id", b_col: str = "neighbor_id",
                 thumb: int = VERIFY_THUMB, show_progress: bool = True) -> pd.DataFrame:
    """Add pixel evidence columns to ``pairs``."""
    L = _Loader(manifest, image_root, thumb)
    lab = dict(zip(manifest["image_id"], manifest["class_id"]))
    sha = dict(zip(manifest["image_id"], manifest["sha256"])) if "sha256" in manifest else {}
    out = {k: [] for k in ("ncc", "ssim", "orb_inliers", "pixel_equal", "sha_equal", "label_match")}
    it = zip(pairs[a_col], pairs[b_col])
    for a, b in (tqdm(it, total=len(pairs), desc="Verifying pairs") if show_progress else it):
        ga, ra, _ = L.get(a); gb, rb, _ = L.get(b)
        peq = ra.shape == rb.shape and bool(np.array_equal(ra, rb))
        out["pixel_equal"].append(peq)
        out["sha_equal"].append(bool(sha) and sha.get(a) == sha.get(b))
        out["ncc"].append(1.0 if peq else best_ncc(ga, gb))
        out["ssim"].append(1.0 if peq else _ssim(ga, gb))
        out["orb_inliers"].append(_orb_inliers(ra, rb))
        out["label_match"].append(lab[a] == lab[b])
    res = pairs.reset_index(drop=True).copy()
    for k, v in out.items():
        res[k] = v
    return res


def calibrate_thresholds(positives_ncc, negatives_ncc, margin: float = 0.03) -> Dict[str, float]:
    """t_dup = 5th pct of planted-positive NCC; t_sem = 95th pct of negative NCC
    (never above t_dup - margin). Pairs in between stay ``unresolved``."""
    pos, neg = np.asarray(positives_ncc, float), np.asarray(negatives_ncc, float)
    t_dup = float(np.clip(np.percentile(pos, 5), 0.5, 0.97)) if len(pos) else VERIFY_NCC_DUP
    t_sem = float(np.percentile(neg, 95)) if len(neg) else VERIFY_NCC_SEMANTIC
    return dict(ncc_dup=t_dup, ncc_semantic=min(t_sem, t_dup - margin))


def classify_pairs(v: pd.DataFrame, score_col: Optional[str] = None, tau: float = 0.5,
                   thr: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    thr = {"ncc_dup": VERIFY_NCC_DUP, "ncc_semantic": VERIFY_NCC_SEMANTIC, **(thr or {})}
    out = v.copy()
    orb_ok = out["orb_inliers"].fillna(0) >= ORB_MIN_INLIERS
    exact = out["pixel_equal"] | out["sha_equal"]
    near = (out["ncc"] >= thr["ncc_dup"]) | orb_ok
    low = (out["ncc"] < thr["ncc_semantic"]) & ~orb_ok
    similar = (out[score_col] >= tau / 2) if score_col else pd.Series(True, index=out.index)
    out["verdict"] = np.select(
        [exact, near, low & similar, low],
        ["confirmed_duplicate", "confirmed_near_duplicate", "semantic_similarity", "unrelated"],
        default="unresolved")
    near_like = out["verdict"].isin(["confirmed_duplicate", "confirmed_near_duplicate"])
    out["annotation_conflict"] = near_like & ~out["label_match"].astype(bool)
    return out
