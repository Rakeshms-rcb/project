"""Image explorer: browse the *real* images of a dataset and find the ones that look alike.

The audit console used to draw synthetic placeholders. This module serves the files that are
actually on disk and answers two questions without running the full audit:

    * which images does the dataset contain?                (``images``)
    * which images look like this one / like each other?    (``similar`` / ``pairs``)

Similarity here is the weight-free 544-d *handcrafted* descriptor (thumbnail + colour + gradient +
DCT, flip-aware) from :mod:`src.representations`. It needs no torch and no downloads, is strong on
copies / re-encodes / small rescales / brightness changes, and is only a *visual* signal: it does
not know that two different dogs are "both dogs". The calibrated, pixel-verified verdicts come from
the full pipeline (``scripts/run_pipeline.py`` or the Run button); the server merges them in when
they exist (see ``web/server.py``).

Dataset keys
    manual_<id>                 uploaded ZIP         ``<data>/uploads/<key>/{train,val,test}/<class>/*``
    cifar10 | cifar100 | coco | imagenet | medical | demo   prepared by pipeline ``<data>/<key>/manifest.csv`` + ``images/``
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from . import dataset as D
from . import representations as R
from . import retrieval as RT

# similarity bands on the handcrafted descriptor (measured on planted copies vs. unrelated pairs:
# unrelated images topped out at ~0.87, copies / re-encodes / small edits are >= 0.95)
SIM_NEAR_IDENTICAL = 0.985
SIM_LIKELY_DUPLICATE = 0.90
PAIR_NEIGHBOURS = 8                  # neighbours kept per image when listing all similar pairs
THUMB_SIZES = (64, 96, 128, 160, 256, 384, 512)


def band(sim: float) -> str:
    if sim >= SIM_NEAR_IDENTICAL:
        return "near_identical"
    if sim >= SIM_LIKELY_DUPLICATE:
        return "likely_duplicate"
    return "similar"


# ----------------------------------------------------------------- locating data
def dataset_location(key: str, data_dir: Path) -> Tuple[Path, str]:
    """(image_root, kind) for a dataset key, or ``FileNotFoundError``."""
    data_dir = Path(data_dir)
    if not key or not all(c.isalnum() or c in "_-" for c in key):
        raise FileNotFoundError(f"invalid dataset key {key!r}")
    if key.startswith("manual_"):
        root = data_dir / "uploads" / key
        kind = "folder"
    elif key in ("cifar10", "cifar100", "coco", "imagenet", "medical", "demo"):
        root, kind = data_dir / key / "images", "manifest"
        if not (data_dir / key / "manifest.csv").exists():
            raise FileNotFoundError(f"{key} has not been prepared on this server yet "
                                    f"(run the pipeline once to create it)")
    else:
        raise FileNotFoundError(f"unknown dataset {key!r}")
    if not root.is_dir():
        raise FileNotFoundError(f"{key}: {root} does not exist")
    if kind == "folder" and not ((root / "train").is_dir() and (root / "test").is_dir()):
        raise FileNotFoundError(f"{key}: needs train/ and test/ folders under {root}")
    return root, kind


def load_dataset(key: str, data_dir: Path, seed: int = 42) -> Tuple[Path, pd.DataFrame]:
    """(image_root, manifest of the *natural* images). Ids are identical to the ones the pipeline
    uses for the same dataset (same ``prepare_folder`` / saved ``manifest.csv``)."""
    root, kind = dataset_location(key, data_dir)
    if kind == "manifest":
        man = D.load_manifest(Path(data_dir) / key / "manifest.csv")
    else:
        man = D.prepare_folder(root, seed=seed)
    if "injected" in man:
        man = man[~man["injected"].astype(bool)]
    return root, man.reset_index(drop=True)


# ------------------------------------------------------------------ thumbnails
def make_thumbnail(src: Path, dst: Path, size: int) -> Path:
    """Write a ``size``-px thumbnail of ``src`` to ``dst`` (cached by the caller)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        tiny = max(w, h) <= 64
        if max(w, h) < size:                        # CIFAR-style 32px images: crisp integer upscale
            f = max(1, size // max(w, h))
            im = im.resize((w * f, h * f), Image.NEAREST)
        else:
            im.thumbnail((size, size), Image.LANCZOS)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        if tiny:
            im.save(tmp, format="PNG")
        else:
            im.save(tmp, format="JPEG", quality=88)
        tmp.replace(dst)
    return dst


def thumb_ext(src: Path) -> str:
    try:
        with Image.open(src) as im:
            return "png" if max(im.size) <= 64 else "jpg"
    except Exception:
        return "jpg"


# ----------------------------------------------------------------------- index
class DatasetIndex:
    """Manifest + handcrafted features + all-pairs neighbour table for one dataset."""

    def __init__(self, key: str, root: Path, manifest: pd.DataFrame, cache_dir: Path):
        self.key, self.root, self.manifest = key, Path(root), manifest.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.ids = self.manifest["image_id"].astype(str).to_numpy()
        self.pos = {i: n for n, i in enumerate(self.ids)}
        self.split = self.manifest["split"].astype(str).to_numpy()
        self.state = "idle"          # idle | indexing | ready | error
        self.progress = 0.0
        self.message = ""
        self.error: Optional[str] = None
        self.bad: List[str] = []     # unreadable files (shown in the browser, excluded from similarity)
        self.store: Optional[R.FeatureStore] = None
        self._ok: Optional[np.ndarray] = None
        self._pairs: Optional[pd.DataFrame] = None     # a, b (positions), sim, cross
        self._max_cross: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        return dict(key=self.key, state=self.state, progress=round(self.progress, 4), message=self.message,
                    error=self.error, n_images=len(self.ids), n_unreadable=len(self.bad),
                    n_pairs=0 if self._pairs is None else int(len(self._pairs)))

    # ------------------------------------------------------------ build
    def start(self) -> None:
        """Begin indexing in the background (no-op if already running / done)."""
        with self._lock:
            if self.state in ("indexing", "ready"):
                return
            self.state, self.progress, self.error, self.message = "indexing", 0.0, None, "starting"
        threading.Thread(target=self._build_safe, daemon=True).start()

    def build(self) -> "DatasetIndex":
        """Synchronous build (used by tests and scripts)."""
        with self._lock:
            if self.state == "ready":
                return self
            self.state, self.progress, self.error = "indexing", 0.0, None
        self._build_safe()
        if self.state == "error":
            raise RuntimeError(self.error)
        return self

    def _build_safe(self) -> None:
        try:
            self._build()
            self.state, self.progress, self.message = "ready", 1.0, "ready"
        except Exception as exc:                                     # noqa: BLE001
            self.state, self.error, self.message = "error", f"{type(exc).__name__}: {exc}", "failed"

    def _descriptor(self, rel: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        try:
            with Image.open(self.root / rel) as im:
                im = im.convert("RGB")
                # very large photos: decode cost dominates, and the descriptor works at <= 32px
                if max(im.size) > 512:
                    im.thumbnail((512, 512), Image.BILINEAR)
                return (R.handcrafted_descriptor(im),
                        R.handcrafted_descriptor(im.transpose(Image.FLIP_LEFT_RIGHT)))
        except Exception:                                            # noqa: BLE001
            return None

    def _features(self) -> R.FeatureStore:
        path = self.cache_dir / "handcrafted.npz"
        sig = R._file_signatures(self.manifest, self.root)
        have = R.FeatureStore.load(path) if path.exists() else None
        if have is not None and have.sig is None:
            have = None
        known = {} if have is None else dict(zip(have.ids, have.sig))
        stale = np.array([known.get(i) != s for i, s in zip(self.ids, sig)])
        self.message = "reading images"
        if stale.any():
            todo = np.flatnonzero(stale)
            paths = self.manifest["file_path"].to_numpy()
            A = np.zeros((len(todo), 544), np.float32); F = np.zeros_like(A)
            good = np.zeros(len(todo), bool)
            done = 0
            with ThreadPoolExecutor(max_workers=4) as ex:
                for s in range(0, len(todo), 400):
                    chunk = todo[s:s + 400]
                    for j, out in enumerate(ex.map(self._descriptor, [paths[i] for i in chunk])):
                        if out is not None:
                            A[s + j], F[s + j], good[s + j] = out[0], out[1], True
                    done += len(chunk)
                    self.progress = 0.85 * done / len(todo)
            new = R.FeatureStore(self.ids[todo][good], R.l2_normalize(A[good]), R.l2_normalize(F[good]),
                                 sig[todo][good])
            have = new if have is None else have.extend(new)
            have.save(path)
        return have

    def _build(self) -> None:
        t0 = time.perf_counter()
        store = self._features()
        ok_ids = set(store.ids)
        self._ok = np.array([i in ok_ids for i in self.ids])
        self.bad = [i for i, o in zip(self.ids, self._ok) if not o]
        self.store = store.subset([i for i in self.ids if i in ok_ids])
        self.message, self.progress = "finding similar pairs", 0.88
        good_ids = list(self.store.ids)
        if len(good_ids) >= 2:
            k = min(PAIR_NEIGHBOURS + 1, len(good_ids))
            out, _ = RT.retrieve_model(self.store, good_ids, good_ids, k=k, kind="auto",
                                       flip_tta=True, csls=False)
            out = out[out["query_id"] != out["neighbor_id"]]
            a = out["query_id"].map(self.pos).to_numpy(); b = out["neighbor_id"].map(self.pos).to_numpy()
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            pairs = pd.DataFrame({"a": lo, "b": hi, "sim": out["sim"].to_numpy()})
            pairs = (pairs.sort_values("sim", ascending=False).drop_duplicates(["a", "b"])
                     .reset_index(drop=True))
            pairs["cross"] = self.split[pairs["a"].to_numpy()] != self.split[pairs["b"].to_numpy()]
        else:
            pairs = pd.DataFrame(columns=["a", "b", "sim", "cross"])
        self._pairs = pairs
        mc = np.full(len(self.ids), -1.0, np.float32)
        cr = pairs[pairs["cross"]]
        if len(cr):
            np.maximum.at(mc, cr["a"].to_numpy(), cr["sim"].to_numpy(np.float32))
            np.maximum.at(mc, cr["b"].to_numpy(), cr["sim"].to_numpy(np.float32))
        self._max_cross = mc
        self.message = f"indexed {len(good_ids)} images in {time.perf_counter() - t0:.1f}s"

    # ------------------------------------------------------------ queries
    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def row(self, image_id: str) -> Optional[dict]:
        i = self.pos.get(image_id)
        if i is None:
            return None
        r = self.manifest.iloc[i]
        return dict(id=str(r["image_id"]), file_path=str(r["file_path"]), split=str(r["split"]),
                    class_name=str(r["class_name"]), class_id=int(r["class_id"]),
                    readable=bool(self._ok[i]) if self._ok is not None else None)

    def path_of(self, image_id: str) -> Optional[Path]:
        i = self.pos.get(image_id)
        return None if i is None else self.root / str(self.manifest.iloc[i]["file_path"])

    def counts(self) -> dict:
        vc = self.manifest["split"].value_counts().to_dict()
        return {s: int(vc.get(s, 0)) for s in ("train", "val", "test")}

    def classes(self) -> List[str]:
        return sorted(self.manifest["class_name"].astype(str).unique().tolist())

    def images(self, split: str = "all", klass: str = "all", q: str = "", offset: int = 0,
               limit: int = 120, similar_only: bool = False, min_sim: float = SIM_LIKELY_DUPLICATE) -> dict:
        m = self.manifest
        mask = np.ones(len(m), bool)
        if split and split != "all":
            mask &= m["split"].to_numpy() == split
        if klass and klass != "all":
            mask &= m["class_name"].astype(str).to_numpy() == klass
        if q:
            ql = q.lower()
            mask &= (m["image_id"].astype(str).str.lower().str.contains(ql, regex=False)
                     | m["file_path"].astype(str).str.lower().str.contains(ql, regex=False)).to_numpy()
        if similar_only:
            mask &= (self._max_cross >= min_sim) if self._max_cross is not None else False
        idx = np.flatnonzero(mask)
        page = idx[offset:offset + limit]
        rows = []
        for i in page:
            r = m.iloc[i]
            mc = None if self._max_cross is None else float(self._max_cross[i])
            rows.append(dict(id=str(r["image_id"]), file_path=str(r["file_path"]), split=str(r["split"]),
                             class_name=str(r["class_name"]), class_id=int(r["class_id"]),
                             max_cross_sim=None if mc is None or mc < 0 else round(mc, 4),
                             has_similar=None if mc is None else bool(mc >= min_sim)))
        return dict(total=int(len(idx)), offset=offset, rows=rows)

    def similar(self, image_id: str, k: int = 24, min_sim: float = SIM_LIKELY_DUPLICATE) -> dict:
        """Nearest images to ``image_id`` across *all* splits (same-split ones are labelled as such)."""
        i = self.pos.get(image_id)
        if i is None:
            raise KeyError(image_id)
        if not self.ready:
            raise RuntimeError("index not ready")
        if not self._ok[i]:
            return dict(rows=[], n_above=0, reason="this file could not be decoded as an image")
        st = self.store
        p = st.pos()
        qi = p[image_id]
        s = np.maximum(st.mat @ st.mat[qi], st.mat @ st.flip[qi])
        s[qi] = -np.inf
        k = int(max(1, min(k, len(s) - 1)))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        n_above = int((s >= min_sim).sum())
        me = self.manifest.iloc[i]
        rows = []
        for t in top:
            nid = str(st.ids[t]); r = self.manifest.iloc[self.pos[nid]]
            sim = float(s[t])
            rows.append(dict(id=nid, file_path=str(r["file_path"]), split=str(r["split"]),
                             class_name=str(r["class_name"]), sim=round(sim, 4), band=band(sim),
                             same_split=bool(r["split"] == me["split"]),
                             same_class=bool(r["class_id"] == me["class_id"])))
        return dict(rows=rows, n_above=n_above)

    def pairs(self, min_sim: float = SIM_LIKELY_DUPLICATE, cross_only: bool = True, offset: int = 0,
              limit: int = 60, extra: Optional[List[Tuple[str, str]]] = None) -> dict:
        """All similar pairs (most similar first). ``extra``: pairs to include regardless of score
        (e.g. pairs the full audit confirmed), given as (id_a, id_b)."""
        if not self.ready:
            raise RuntimeError("index not ready")
        P = self._pairs
        sel = P[(P["sim"] >= min_sim) & (P["cross"] if cross_only else True)]
        a, b, sim = sel["a"].to_numpy(), sel["b"].to_numpy(), sel["sim"].to_numpy()
        have = set(zip(a.tolist(), b.tolist()))
        ex_a, ex_b, ex_s = [], [], []
        st = self.store
        for x, y in (extra or []):
            if x not in self.pos or y not in self.pos or not (self._ok[self.pos[x]] and self._ok[self.pos[y]]):
                continue
            lo, hi = sorted((self.pos[x], self.pos[y]))
            if (lo, hi) in have:
                continue
            if cross_only and self.split[lo] == self.split[hi]:
                continue
            have.add((lo, hi))
            pa, pb = st.pos()[self.ids[lo]], st.pos()[self.ids[hi]]
            ex_a.append(lo); ex_b.append(hi)
            ex_s.append(float(max(st.mat[pa] @ st.mat[pb], st.flip[pa] @ st.mat[pb])))
        if ex_a:
            a, b, sim = np.r_[a, ex_a], np.r_[b, ex_b], np.r_[sim, ex_s]
            order = np.argsort(-sim, kind="stable"); a, b, sim = a[order], b[order], sim[order]
        total = len(a)
        rows = []
        for x, y, v in zip(a[offset:offset + limit], b[offset:offset + limit], sim[offset:offset + limit]):
            ra, rb = self.manifest.iloc[int(x)], self.manifest.iloc[int(y)]
            rows.append(dict(
                a=dict(id=str(ra["image_id"]), split=str(ra["split"]), class_name=str(ra["class_name"]),
                       file_path=str(ra["file_path"])),
                b=dict(id=str(rb["image_id"]), split=str(rb["split"]), class_name=str(rb["class_name"]),
                       file_path=str(rb["file_path"])),
                sim=round(float(v), 4), band=band(float(v)),
                cross_split=bool(ra["split"] != rb["split"]),
                same_class=bool(ra["class_id"] == rb["class_id"])))
        return dict(total=int(total), offset=offset, rows=rows)


# ------------------------------------------------------------------- registry
def dataset_fingerprint(key: str, data_dir: Path) -> str:
    """Cheap change detector (a few hundred ``stat`` calls, never a full image scan): the mtimes of the
    split/class directories (adding or removing a file changes its directory's mtime) or of the
    saved manifest. Requests such as thumbnails call this on every hit, so it must stay fast."""
    root, kind = dataset_location(key, data_dir)
    if kind == "manifest":
        st = (Path(data_dir) / key / "manifest.csv").stat()
        return f"m:{st.st_mtime_ns}:{st.st_size}"
    parts = []
    for split in ("train", "val", "test"):
        sd = root / split
        if not sd.is_dir():
            continue
        parts.append(f"{split}:{sd.stat().st_mtime_ns}")
        with __import__("os").scandir(sd) as it:
            for e in sorted(it, key=lambda e: e.name):
                if e.is_dir():
                    parts.append(f"{e.name}:{e.stat().st_mtime_ns}")
    return "|".join(parts)


class Registry:
    """Process-wide cache of dataset indexes (one per key)."""

    def __init__(self, data_dir: Path, cache_root: Path):
        self.data_dir, self.cache_root = Path(data_dir), Path(cache_root)
        self._idx: Dict[str, Tuple[str, DatasetIndex]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> DatasetIndex:
        """Index for ``key`` (created lazily). Rebuilt only if the dataset changed on disk."""
        fp = dataset_fingerprint(key, self.data_dir)
        with self._lock:
            cur = self._idx.get(key)
            if cur is not None and cur[0] == fp:
                return cur[1]
            root, man = load_dataset(key, self.data_dir)
            ix = DatasetIndex(key, root, man, self.cache_root / key)
            self._idx[key] = (fp, ix)
            return ix

    def peek(self, key: str) -> Optional[DatasetIndex]:
        """The cached index, if any, without touching the disk."""
        cur = self._idx.get(key)
        return cur[1] if cur else None
