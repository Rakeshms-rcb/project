"""Raw (original) images - **display only**.

LeakGuard audits the *processed* dataset: the images that already sit in their
train / val / test folders (``<data>/<name>/images/...``, or a user's own ImageFolder tree).
Hashing, feature extraction, retrieval, pixel verification, the explorer's similarity index and
the downstream classifiers all read those files and nothing else.

The raw originals (the COCO / ImageNet source file before it was downscaled, the CIFAR / MedMNIST
array before it was written out as a PNG, the user's own ``raw/`` folder) are only ever *shown*,
next to their processed counterpart, so a person looking at a candidate pair can see what the
dataset looked like before preprocessing.  Nothing in this module is imported by the pipeline's
compute path (``tests/test_raw_display.py`` enforces that by making every raw source unreadable
and checking that the audit is unchanged).

Every manifest row carries a ``raw_ref`` string:

==========================  =====================================================================
``""``                      no raw original recorded (injected rows, legacy manifests)
``"self"``                  the dataset file *is* the original (nothing was preprocessed)
``"file:<relpath>"``        a file under the raw root recorded in ``<data>/raw_source.json``
``"cifar10:<split>:<i>"``   row ``i`` of the official CIFAR-10 train / test batches
``"cifar100:<split>:<i>"``  same for CIFAR-100
``"medmnist:<flag>:<size>:<split>:<i>"``   row ``i`` of a MedMNIST ``.npz`` split
==========================  =====================================================================
"""
from __future__ import annotations

import json
import pickle
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

SIDECAR = "raw_source.json"
SELF = "self"

_CIFAR_FILES = {
    "cifar10": ("cifar-10-batches-py", {"train": [f"data_batch_{i}" for i in range(1, 6)], "test": ["test_batch"]}),
    "cifar100": ("cifar-100-python", {"train": ["train"], "test": ["test"]}),
}


# ------------------------------------------------------------------ sidecar
def write_sidecar(data_dir: Path, **info) -> None:
    """Remember where the raw originals live (``root`` for ``file:`` refs, ``torchvision_root`` for CIFAR ...)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    p = data_dir / SIDECAR
    cur = {}
    if p.exists():
        try:
            cur = json.loads(p.read_text())
        except Exception:                                   # noqa: BLE001
            cur = {}
    cur.update({k: str(v) for k, v in info.items() if v is not None})
    p.write_text(json.dumps(cur, indent=2))


def read_sidecar(data_dir: Path) -> dict:
    p = Path(data_dir) / SIDECAR
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except Exception:                                       # noqa: BLE001
        return {}


# --------------------------------------------------------------- ref helpers
def cifar_ref(name: str, split: str, index: int) -> str:
    return f"{name}:{'test' if split == 'test' else 'train'}:{int(index)}"


def medmnist_ref(flag: str, size: int, split: str, index: int) -> str:
    return f"medmnist:{flag}:{int(size)}:{split}:{int(index)}"


def kind_of(ref: str) -> str:
    ref = (ref or "").strip()
    if not ref:
        return "none"
    if ref == SELF:
        return "self"
    return ref.split(":", 1)[0] if ":" in ref else "none"


def derive_legacy_cifar_refs(manifest, dataset: str):
    """Manifests written before v9.5 have no ``raw_ref``. CIFAR ids encode the original index
    (``train_012345`` / ``val_012345`` come from the official train set, ``test_012345`` from test)."""
    refs = []
    for iid, inj in zip(manifest["image_id"], manifest.get("injected", [False] * len(manifest))):
        if bool(inj):
            refs.append("")
            continue
        try:
            split, num = str(iid).split("_", 1)
            refs.append(cifar_ref(dataset, "test" if split == "test" else "train", int(num)))
        except Exception:                                   # noqa: BLE001
            refs.append("")
    return refs


# ----------------------------------------------------------------- resolver
class RawResolver:
    """Open / describe the raw original behind a ``raw_ref``. Read-only; never writes to the data."""

    _lock = threading.Lock()
    _cache: Dict[str, object] = {}                          # parsed CIFAR batches / npz arrays, shared

    def __init__(self, data_dir: Path, image_root: Optional[Path] = None):
        self.data_dir = Path(data_dir)
        self.image_root = Path(image_root) if image_root is not None else None
        self.side = read_sidecar(self.data_dir)
        if "root" not in self.side and (self.data_dir / "raw").is_dir():
            self.side["root"] = str((self.data_dir / "raw").resolve())    # user folder with a raw/ mirror

    # ---- file based
    def _file_path(self, ref: str) -> Optional[Path]:
        root = self.side.get("root")
        if not root:
            return None
        root = Path(root).resolve()
        p = (root / ref.split(":", 1)[1]).resolve()
        if root != p and root not in p.parents:             # never leave the recorded raw root
            return None
        return p if p.is_file() else None

    # ---- array based
    def _cifar_array(self, name: str, split: str):
        key = f"{name}:{split}:{self.side.get('torchvision_root', '')}"
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                return hit
        sub, files = _CIFAR_FILES[name]
        tv = Path(self.side.get("torchvision_root") or self.data_dir.parent)
        chunks = []
        for fn in files[split]:
            p = tv / sub / fn
            if not p.is_file():
                return None
            with open(p, "rb") as f:
                d = pickle.load(f, encoding="latin1")       # noqa: S301 (the official CIFAR files)
            chunks.append(np.asarray(d["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        arr = np.concatenate(chunks)
        with self._lock:
            self._cache[key] = arr
        return arr

    def _medmnist_array(self, flag: str, size: int, split: str):
        key = f"med:{flag}:{size}:{split}:{self.data_dir}"
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                return hit
        raw = self.data_dir / "raw"
        for fn in (f"{flag}_{size}.npz", f"{flag}.npz"):
            p = raw / fn
            if p.is_file():
                with np.load(p) as z:
                    if f"{split}_images" not in z:
                        continue
                    arr = np.asarray(z[f"{split}_images"])
                if arr.shape[1] == size or fn.endswith(f"_{size}.npz"):
                    with self._lock:
                        self._cache[key] = arr
                    return arr
        return None

    # ---- public
    def available(self, ref: str) -> bool:
        k = kind_of(ref)
        if k == "self":
            return True
        if k == "file":
            return self._file_path(ref) is not None
        if k in _CIFAR_FILES:
            _, split, _ = ref.split(":")
            return self._cifar_array(k, split) is not None
        if k == "medmnist":
            _, flag, size, split, _ = ref.split(":")
            return self._medmnist_array(flag, int(size), split) is not None
        return False

    def open(self, ref: str, processed_path: Optional[Path] = None) -> Optional[Image.Image]:
        """The raw original as an RGB PIL image, or ``None`` if it is not available."""
        k = kind_of(ref)
        try:
            if k == "self":
                return Image.open(processed_path).convert("RGB") if processed_path else None
            if k == "file":
                p = self._file_path(ref)
                return Image.open(p).convert("RGB") if p else None
            if k in _CIFAR_FILES:
                _, split, i = ref.split(":")
                arr = self._cifar_array(k, split)
                return Image.fromarray(arr[int(i)]) if arr is not None else None
            if k == "medmnist":
                _, flag, size, split, i = ref.split(":")
                arr = self._medmnist_array(flag, int(size), split)
                return Image.fromarray(np.asarray(arr[int(i)])).convert("RGB") if arr is not None else None
        except Exception:                                   # noqa: BLE001  (corrupt / unreadable raw file)
            return None
        return None

    def label(self, ref: str) -> str:
        """Short human-readable description of where the raw image comes from."""
        k = kind_of(ref)
        if k == "self":
            return "dataset file (not preprocessed)"
        if k == "file":
            return ref.split(":", 1)[1]
        if k in _CIFAR_FILES:
            _, split, i = ref.split(":")
            return f"{k} {split} set, row {i}"
        if k == "medmnist":
            _, flag, size, split, i = ref.split(":")
            return f"MedMNIST {flag} @ {size}px, {split} set, row {i}"
        return ""

    def describe(self, ref: str, processed_path: Optional[Path] = None) -> dict:
        """Everything the inspector shows about one image's raw/processed relationship (opens both files)."""
        out = dict(kind=kind_of(ref), label=self.label(ref), available=False, raw_size=None,
                   processed_size=None, relation="")
        proc = None
        if processed_path is not None:
            try:
                with Image.open(processed_path) as im:
                    out["processed_size"] = list(im.size)
                    proc = im.convert("RGB")
            except Exception:                               # noqa: BLE001
                proc = None
        if out["kind"] == "none":
            out["relation"] = "No raw original was recorded for this image."
            return out
        if out["kind"] == "self":
            out.update(available=True, raw_size=out["processed_size"],
                       relation="The dataset file is the original: no preprocessing was applied.")
            return out
        raw = self.open(ref, processed_path)
        if raw is None:
            out["relation"] = "The raw original is not on this server (moved, deleted or never downloaded)."
            return out
        out.update(available=True, raw_size=list(raw.size))
        out["relation"] = relation_text(raw, proc)
        return out


def relation_text(raw: Image.Image, proc: Optional[Image.Image]) -> str:
    """Plain-language comparison (display only; never used for scoring)."""
    if proc is None:
        return ""
    if raw.size == proc.size:
        a, b = np.asarray(raw, dtype=np.int16), np.asarray(proc, dtype=np.int16)
        if np.array_equal(a, b):
            return "Identical pixels: the processed image is a lossless copy of the raw one."
        return f"Same size ({raw.size[0]}x{raw.size[1]}), re-encoded: mean pixel difference {float(np.abs(a - b).mean()):.2f}."
    return (f"Resized from {raw.size[0]}x{raw.size[1]} to {proc.size[0]}x{proc.size[1]} "
            f"(and converted to RGB) when the dataset was prepared.")


def resolver_for(data_dir: Path, image_root: Optional[Path] = None) -> RawResolver:
    return RawResolver(data_dir, image_root)


def thumb_bytes(img: Image.Image, size: Optional[int]) -> Tuple[bytes, str]:
    """PNG/JPEG bytes of ``img`` (``size`` = longest side, ``None`` = original size). Tiny images are
    upscaled with nearest-neighbour so 32px CIFAR originals stay crisp, like the processed thumbnails."""
    import io
    im = img.convert("RGB")
    tiny = max(im.size) <= 64
    if size:
        w, h = im.size
        if max(w, h) < size:
            f = max(1, size // max(w, h))
            im = im.resize((w * f, h * f), Image.NEAREST)
        else:
            im.thumbnail((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    if tiny or not size:
        im.save(buf, format="PNG")
        return buf.getvalue(), "image/png"
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue(), "image/jpeg"
