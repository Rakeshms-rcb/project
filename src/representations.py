"""Visual representations (paper Eq 3-6) behind one registry.

Backends
--------
resnet / vit / clip       the paper's three extractors
dinov2 / convnext / siglip  v9 additions (DINOv2 is the paper's "optional" model)
handcrafted               544-d descriptor (thumbnail + colour + gradient + DCT);
                          needs no weights, runs anywhere, robust to
                          brightness/contrast, JPEG, small rescale/rotation
demo=True                 *surrogate* backbones: fixed random projections of
                          different slices of the handcrafted descriptor. They
                          see real pixels, so near-duplicates are genuinely
                          detectable offline, and the three spaces genuinely
                          differ so fusion has something to fuse. They are NOT
                          a substitute for the pretrained models.

Every extractor also returns the embedding of the horizontally flipped image,
used for flip test-time augmentation in retrieval (flip is the most common
near-duplicate transform and is invisible to most cosine similarities).
Vectors are L2-normalised (Eq 6) so cosine == inner product.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .config import EMBED_DIMS

log = logging.getLogger(__name__)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


# ------------------------------------------------------------------- storage
@dataclass
class FeatureStore:
    ids: np.ndarray                 # (n,) str
    mat: np.ndarray                 # (n, d) float32, L2-normalised
    flip: Optional[np.ndarray] = None
    sig: Optional[np.ndarray] = None   # (n,) str: fingerprint of the file each row came from

    def __post_init__(self):
        self.ids = np.asarray(self.ids).astype(str)
        if self.sig is not None:
            self.sig = np.asarray(self.sig).astype(str)
        self._pos = None

    @property
    def dim(self) -> int:
        return self.mat.shape[1]

    def pos(self) -> Dict[str, int]:
        if self._pos is None:
            self._pos = {i: n for n, i in enumerate(self.ids)}
        return self._pos

    def rows(self, ids, flipped: bool = False) -> np.ndarray:
        p = self.pos()
        src = self.flip if (flipped and self.flip is not None) else self.mat
        return src[np.fromiter((p[i] for i in ids), dtype=np.int64, count=len(ids))]

    def subset(self, ids) -> "FeatureStore":
        p = self.pos(); ix = np.array([p[i] for i in ids])
        return FeatureStore(self.ids[ix], self.mat[ix], None if self.flip is None else self.flip[ix],
                            None if self.sig is None else self.sig[ix])

    def extend(self, other: "FeatureStore") -> "FeatureStore":
        """Union of two stores. Rows of ``other`` *replace* rows of ``self`` with the same id
        (previously they were silently discarded, which kept stale features)."""
        keep_self = ~np.isin(self.ids, other.ids)
        flip = None
        if self.flip is not None and other.flip is not None:
            flip = np.vstack([self.flip[keep_self], other.flip])
        sig = None
        if self.sig is not None and other.sig is not None:
            sig = np.concatenate([self.sig[keep_self], other.sig])
        return FeatureStore(np.concatenate([self.ids[keep_self], other.ids]),
                            np.vstack([self.mat[keep_self], other.mat]), flip, sig)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        kw = dict(ids=self.ids, features=self.mat)
        if self.flip is not None:
            kw["flip"] = self.flip
        if self.sig is not None:
            kw["sig"] = self.sig
        np.savez(path, **kw)          # uncompressed: zlib on GB-sized float matrices took minutes

    @classmethod
    def load(cls, path: Path) -> "FeatureStore":
        d = np.load(path, allow_pickle=False)
        return cls(d["ids"], d["features"], d["flip"] if "flip" in d.files else None,
                   d["sig"] if "sig" in d.files else None)


def save_features(fs: FeatureStore, path: Path) -> None:
    fs.save(path)


def load_features(path: Path) -> FeatureStore:
    return FeatureStore.load(path)


# -------------------------------------------------------- handcrafted backbone
_SEG = {"thumb": 256, "color": 96, "grad": 128, "dct": 64}


def _zs(v):
    v = v - v.mean()
    s = v.std()
    return v / s if s > 1e-6 else v * 0


def handcrafted_descriptor(img: Image.Image) -> np.ndarray:
    """544-d descriptor as four L2-normalised segments (see _SEG)."""
    from scipy.fft import dctn
    rgb = img.convert("RGB")
    g16 = np.asarray(rgb.convert("L").resize((16, 16), Image.BOX), np.float32)
    thumb = _zs(g16.ravel())

    a32 = np.asarray(rgb.resize((32, 32), Image.BOX), np.float32)
    # 2x2 cells x 3 channels x 8 bins, one vectorised bincount (was 12 np.histogram calls; identical output)
    bins = np.minimum((a32 // 32).astype(np.intp), 7).reshape(2, 16, 2, 16, 3)
    slot = (np.arange(2)[:, None] * 2 + np.arange(2)[None, :])[:, None, :, None, None] * 3 \
        + np.arange(3)[None, None, None, None, :]
    color = (np.bincount((slot * 8 + bins).ravel(), minlength=96) / 256.0).astype(np.float32)

    g32 = np.asarray(rgb.convert("L").resize((32, 32), Image.BOX), np.float32)
    gy_, gx_ = np.gradient(g32)
    mag, ang = np.hypot(gx_, gy_), (np.arctan2(gy_, gx_) % np.pi)
    b = np.minimum((ang / np.pi * 8).astype(int), 7)
    cell_id = (np.arange(4)[:, None, None, None] * 4 + np.arange(4)[None, None, :, None])   # (4,1,4,1)
    flat = (cell_id * 8 + b.reshape(4, 8, 4, 8)).ravel()
    grad = np.bincount(flat, weights=mag.reshape(4, 8, 4, 8).ravel(), minlength=128).astype(np.float32)

    d = dctn(_zs(g32.ravel()).reshape(32, 32), norm="ortho")[:8, :8].ravel()
    d[0] = 0.0
    segs = [thumb, color, grad, d]
    segs = [s / (np.linalg.norm(s) or 1.0) for s in segs]
    return np.concatenate(segs).astype(np.float32)


def _seg_slice(name):
    o = 0
    for k, n in _SEG.items():
        if k == name:
            return slice(o, o + n)
        o += n


# surrogate backbones: (segments used, output nonlinearity)
_SURROGATE = {"resnet": (("grad", "thumb"), "relu"), "vit": (("thumb", "dct"), "none"),
              "clip": (("color", "thumb"), "tanh"), "dinov2": (("grad", "dct"), "none"),
              "convnext": (("grad", "color"), "relu"), "siglip": (("thumb", "color", "dct"), "tanh"),
              "handcrafted": (tuple(_SEG), "none")}


def _projection(name: str, d_in: int, d_out: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    return np.random.default_rng(seed).normal(size=(d_in, d_out)).astype(np.float32) / np.sqrt(d_in)


def _surrogate(name: str, desc: np.ndarray) -> np.ndarray:
    segs, act = _SURROGATE[name]
    x = np.concatenate([desc[:, _seg_slice(s)] for s in segs], axis=1)
    if name == "handcrafted":
        return x
    y = x @ _projection(name, x.shape[1], EMBED_DIMS[name])
    return np.maximum(y, 0) if act == "relu" else np.tanh(y * 3) if act == "tanh" else y


def _extract_pixels(manifest, image_root: Path, model_name: str, workers: int = 0) -> FeatureStore:
    ids, A, F = [], [], []
    for r in tqdm(manifest.itertuples(index=False), total=len(manifest), desc=f"{model_name} (pixels)"):
        im = Image.open(Path(image_root) / r.file_path).convert("RGB")
        A.append(handcrafted_descriptor(im))
        F.append(handcrafted_descriptor(im.transpose(Image.FLIP_LEFT_RIGHT)))
        ids.append(r.image_id)
    A, F = np.stack(A), np.stack(F)
    return FeatureStore(np.array(ids), l2_normalize(_surrogate(model_name, A)),
                        l2_normalize(_surrogate(model_name, F)))


# --------------------------------------------------------------- real backends
def _vit_res() -> int:
    import os
    return 224 if os.environ.get("LEAKGUARD_VIT_RES", "").strip() == "224" else 384


def _use_flip() -> bool:
    """Flip-TTA doubles the extraction time. LEAKGUARD_FLIP=0 skips it (mirrored copies are then not matched by this model)."""
    import os
    return os.environ.get("LEAKGUARD_FLIP", "1").strip().lower() not in ("0", "false", "no", "off")


def _cache_name(model_name: str) -> str:
    """Different weights must not share a cache file."""
    return f"{model_name}_224" if model_name == "vit" and _vit_res() == 224 else model_name


def _load_backend(name: str):
    """Return (model, preprocess, encode_fn). Imports are lazy: torch is only
    needed for real (non-demo, non-handcrafted) extraction."""
    import torch
    if name == "resnet":
        import torchvision.models as tvm
        from torchvision.models import ResNet50_Weights as W
        m = tvm.resnet50(weights=W.IMAGENET1K_V2); m.fc = torch.nn.Identity()
        return m, W.IMAGENET1K_V2.transforms(), lambda m, x: m(x)
    if name == "vit":
        import torchvision.models as tvm
        from torchvision.models import ViT_B_16_Weights as W
        # default = the SWAG weights (384 px). LEAKGUARD_VIT_RES=224 -> standard 224 px weights: ~3x less compute.
        w = W.IMAGENET1K_V1 if _vit_res() == 224 else W.IMAGENET1K_SWAG_E2E_V1
        m = tvm.vit_b_16(weights=w); m.heads = torch.nn.Identity()
        return m, w.transforms(), lambda m, x: m(x)
    if name in ("clip", "siglip"):
        import open_clip
        arch, pre = (("ViT-B-32", "openai") if name == "clip" else ("ViT-B-16-SigLIP", "webli"))
        m, _, tf = open_clip.create_model_and_transforms(arch, pretrained=pre)
        return m, tf, lambda m, x: m.encode_image(x)
    if name in ("dinov2", "convnext"):
        import timm
        tag = {"dinov2": "vit_small_patch14_dinov2.lvd142m",
               "convnext": "convnext_tiny.fb_in22k_ft_in1k"}[name]
        m = timm.create_model(tag, pretrained=True, num_classes=0)
        tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
        return m, tf, lambda m, x: m(x)
    raise ValueError(f"Unknown model_name: {name}")


class _ImageDataset:
    """Module-level (picklable) dataset. A class defined inside ``_extract_torch`` cannot be
    pickled, so ``DataLoader(num_workers>0)`` crashed on macOS/Windows (spawn start method)."""
    def __init__(self, paths, pre):
        self.paths, self.pre = paths, pre

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.pre(Image.open(self.paths[i]).convert("RGB"))


def _input_side(pre) -> int:
    """Side length (px) the model's preprocessing produces: 224 for ResNet/CLIP, 384 for the SWAG ViT-B/16."""
    for attr in ("crop_size", "resize_size"):
        v = getattr(pre, attr, None)
        if v:
            return int(v[0] if isinstance(v, (list, tuple)) else v)
    return 224


def _safe_loader_settings(dev: str, side: int, batch_size, workers):
    """Pick a batch size / worker count that fits in RAM.

    The old fixed ``batch_size=128, workers=4`` is fine for ResNet at 224 px on a GPU but needs several GB
    on a CPU for ViT-B/16 at 384 px (577 tokens, so attention memory grows ~quadratically), and the OS
    out-of-memory killer then ends the whole process (often the editor too) part-way through ViT.
    Override with LEAKGUARD_BATCH / LEAKGUARD_WORKERS if you have more (or less) memory.
    """
    import os
    env_b, env_w = os.environ.get("LEAKGUARD_BATCH"), os.environ.get("LEAKGUARD_WORKERS")
    if batch_size is None:
        base = 128 if dev == "cuda" else 32               # images per batch at 224 px
        batch_size = max(2, int(base * (224 / side) ** 2))   # 384 px -> 10 on CPU, 43 on GPU
    if workers is None:
        workers = max(0, min(2, (os.cpu_count() or 1) - 1))
    return int(env_b or batch_size), int(env_w or workers)


def _extract_torch(manifest, image_root: Path, name: str, batch_size=None, workers=None) -> FeatureStore:
    import gc
    import torch
    from torch.utils.data import DataLoader
    model, pre, enc = _load_backend(name)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    paths = [Path(image_root) / p for p in manifest["file_path"]]
    batch_size, workers = _safe_loader_settings(dev, _input_side(pre), batch_size, workers)
    log.info("%s: device=%s, input=%dpx, batch=%d, workers=%d", name, dev, _input_side(pre), batch_size, workers)

    A, F = [], []
    use_flip = _use_flip()
    kw = dict(prefetch_factor=2) if workers > 0 else {}
    with torch.inference_mode():
        for i, x in enumerate(tqdm(DataLoader(_ImageDataset(paths, pre), batch_size=batch_size,
                                              num_workers=workers, **kw), desc=f"{name} features")):
            x = x.to(dev)
            A.append(enc(model, x).float().cpu().numpy())
            if use_flip:
                F.append(enc(model, x.flip(-1)).float().cpu().numpy())  # flip TTA, same pass
            del x
            if i % 50 == 49:
                gc.collect()
    del model
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return FeatureStore(manifest["image_id"].to_numpy(), l2_normalize(np.vstack(A)),
                        l2_normalize(np.vstack(F)) if use_flip else None)


def extract(manifest: pd.DataFrame, image_root: Path, model_name: str,
            demo: bool = False, seed: int = 42, **kw) -> FeatureStore:
    if model_name not in EMBED_DIMS:
        raise ValueError(f"Unknown model_name: {model_name}")
    if demo or model_name == "handcrafted":
        return _extract_pixels(manifest, image_root, model_name)
    return _extract_torch(manifest, image_root, model_name, **kw)


def _file_signatures(manifest: pd.DataFrame, image_root: Path) -> np.ndarray:
    """Fingerprint of the file behind each row (relative path + size + mtime). Image ids such as
    ``train_0000001`` or ``cal_val_000000`` are reused across datasets and seeds, so the id alone
    is NOT a safe cache key: it used to return features of a different image."""
    out = []
    for rel in manifest["file_path"]:
        p = Path(image_root) / rel
        try:
            st = p.stat()
            out.append(f"{rel}|{st.st_size}|{st.st_mtime_ns}")
        except OSError:
            out.append(f"{rel}|missing")
    return np.asarray(out, dtype=str)


def extract_cached(manifest, image_root, model_name, cache_dir: Path, demo=False, **kw) -> FeatureStore:
    """Extract only the images that are not in ``cache_dir/<model>.npz`` *or whose file changed*.
    Returns a store restricted to (and ordered like) ``manifest``."""
    path = cache_dir / f"{_cache_name(model_name)}.npz"
    have = FeatureStore.load(path) if path.exists() else None
    sig = _file_signatures(manifest, image_root)
    ids = manifest["image_id"].astype(str).to_numpy()
    if have is None or have.sig is None:
        stale = np.ones(len(ids), bool)                 # no (trustworthy) cache: recompute
        have = None
    else:
        known = dict(zip(have.ids, have.sig))
        stale = np.array([known.get(i) != s for i, s in zip(ids, sig)])
    if stale.any():
        todo, todo_sig = manifest[stale], sig[stale]
        # Real (torch) extraction can take hours: checkpoint every ``chunk`` images so a crash / Ctrl-C
        # resumes from the last chunk instead of restarting the model from zero.
        import os
        pixel_only = demo or model_name == "handcrafted"
        chunk = len(todo) if pixel_only else max(500, int(os.environ.get("LEAKGUARD_CHUNK", "10000") or 10000))
        for lo in range(0, len(todo), chunk):
            part = todo.iloc[lo:lo + chunk]
            new = extract(part, image_root, model_name, demo=demo, **kw)
            new.sig = todo_sig[lo:lo + chunk]
            have = new if have is None else have.extend(new)
            have.save(path)
            if len(todo) > chunk:
                log.info("%s: %d / %d images cached", model_name, min(lo + chunk, len(todo)), len(todo))
    return have.subset(ids)
