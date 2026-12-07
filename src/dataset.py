"""Dataset preparation and manifest construction (paper Sec III-A).

Manifest schema (one row per image):
    image_id, file_path, split, class_id, class_name, injected, source_id

``injected``/``source_id`` are only ever True/non-empty for rows appended by
:mod:`src.contamination`; every natural image has ``injected=False``.

Supported sources: CIFAR-10, CIFAR-100, COCO 2017, ImageNet (ILSVRC-2012), a medical
benchmark (MedMNIST, default PathMNIST), any folder laid out as
``root/{train,val,test}/<class>/*.{png,jpg,...}`` (``prepare_folder``), and a
procedural ``demo`` dataset used for offline testing.

COCO / ImageNet / medical follow the same procedure as CIFAR: they are prepared once into
``<root>/<key>/images/{train,val,test}/<class>/*`` plus ``<root>/<key>/manifest.csv``. COCO and
ImageNet are far too large to audit whole, so they are written as a class-balanced, downscaled
subset (see ``SUBSET_DEFAULTS``); every cap is a parameter.
"""
from __future__ import annotations

import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from . import rawimages as RI

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _write_image(img, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _finish(rows: List[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["injected"] = False
    df["source_id"] = ""
    if "raw_ref" not in df:                 # display-only pointer to the raw original (see src/rawimages.py)
        df["raw_ref"] = ""
    return df


# --------------------------------------------------------------------- CIFAR
def _cap_per_class(labels, indices, cap, rng):
    """Class-balanced, seeded cap: keep at most ``cap`` indices per class (all if cap is falsy)."""
    if not cap:
        return set(indices)
    by = {}
    for i in indices:
        by.setdefault(int(labels[i]), []).append(i)
    keep = set()
    for c in sorted(by):
        keep.update(rng.sample(by[c], min(int(cap), len(by[c]))))
    return keep


def _prepare_cifar(cls, root: Path, out_dir: Path, val_size: int, seed: int,
                   train_per_class: Optional[int] = None, test_per_class: Optional[int] = None) -> pd.DataFrame:
    """``train_per_class`` caps the train split; ``test_per_class`` caps both val and test (class-balanced,
    seeded). Both None = the full dataset, exactly as before. Image ids keep their original indices."""
    root.mkdir(parents=True, exist_ok=True)
    cname = cls.__name__.lower()                      # "cifar10" / "cifar100"
    train_full = cls(root=str(root), train=True, download=True)
    test_set = cls(root=str(root), train=False, download=True)
    names = train_full.classes
    rng = random.Random(seed)
    idx = list(range(len(train_full)))
    rng.shuffle(idx)
    val_idx = set(idx[:val_size])
    labels_tr = list(train_full.targets)
    labels_te = list(test_set.targets)
    keep_tr = _cap_per_class(labels_tr, [i for i in range(len(train_full)) if i not in val_idx],
                             train_per_class, random.Random(seed + 1))
    keep_va = _cap_per_class(labels_tr, sorted(val_idx), test_per_class, random.Random(seed + 2))
    keep_te = _cap_per_class(labels_te, range(len(test_set)), test_per_class, random.Random(seed + 3))
    rows = []
    for i, (img, label) in enumerate(train_full):
        split = "val" if i in val_idx else "train"
        if i not in (keep_va if split == "val" else keep_tr):
            continue
        iid = f"{split}_{i:06d}"
        rel = Path(split) / names[label] / f"{iid}.png"
        _write_image(img, out_dir / "images" / rel)
        rows.append(dict(image_id=iid, file_path=str(rel), split=split,
                         class_id=label, class_name=names[label], raw_ref=RI.cifar_ref(cname, "train", i)))
    for i, (img, label) in enumerate(test_set):
        if i not in keep_te:
            continue
        iid = f"test_{i:06d}"
        rel = Path("test") / names[label] / f"{iid}.png"
        _write_image(img, out_dir / "images" / rel)
        rows.append(dict(image_id=iid, file_path=str(rel), split="test",
                         class_id=label, class_name=names[label], raw_ref=RI.cifar_ref(cname, "test", i)))
    RI.write_sidecar(out_dir, torchvision_root=Path(root).resolve())
    return _finish(rows)


def prepare_cifar10(root: Path, out_dir: Path, val_size: int = 5000, seed: int = 42, **caps):
    from torchvision.datasets import CIFAR10
    return _prepare_cifar(CIFAR10, root, out_dir, val_size, seed, **caps)


def prepare_cifar100(root: Path, out_dir: Path, val_size: int = 5000, seed: int = 42, **caps):
    from torchvision.datasets import CIFAR100
    return _prepare_cifar(CIFAR100, root, out_dir, val_size, seed, **caps)


# -------------------------------------------------------------------- folder
RAW_DIRNAME = "raw"


def _folder_raw_ref(src_root: Path, rel: Path) -> str:
    """Optional ``<root>/raw/<same relative path>`` mirror (any image extension) holding the originals of an
    already-processed ImageFolder dataset. Without it the dataset file itself is the original."""
    rawroot = src_root / RAW_DIRNAME
    if not rawroot.is_dir():
        return RI.SELF
    base = rawroot / rel
    for cand in [base] + [base.with_suffix(e) for e in sorted(IMG_EXT)] + [base.with_suffix(e.upper()) for e in sorted(IMG_EXT)]:
        if cand.is_file():
            return "file:" + str(cand.relative_to(rawroot))
    return ""


def prepare_folder(src_root: Path, out_dir: Optional[Path] = None, seed: int = 42,
                   val_fraction: float = 0.1) -> pd.DataFrame:
    """Index an existing ImageFolder-style dataset *in place* (no copying).

    Expects ``src_root/train/<class>/..`` and ``src_root/test/<class>/..``;
    ``val`` is used if present, otherwise ``val_fraction`` of train is held out.
    ``file_path`` is stored relative to ``src_root`` so pass ``src_root`` as the
    image root when running the pipeline.
    """
    src_root = Path(src_root)
    rows = []
    splits = [s for s in ("train", "val", "test") if (src_root / s).is_dir()]
    if "train" not in splits or "test" not in splits:
        raise ValueError("folder dataset needs at least train/ and test/ subdirectories")
    classes = sorted({d.name for s in splits for d in (src_root / s).iterdir() if d.is_dir()})
    cid = {c: i for i, c in enumerate(classes)}
    for s in splits:
        for c in classes:
            d = src_root / s / c
            if not d.is_dir():
                continue
            for p in sorted(d.rglob("*")):
                # skip hidden files / dirs and macOS metadata (``._photo.jpg``, ``__MACOSX/``): they carry
                # an image extension but are not images and crash feature extraction
                if any(part.startswith(".") or part == "__MACOSX" for part in p.relative_to(d).parts):
                    continue
                if p.suffix.lower() in IMG_EXT:
                    rel = p.relative_to(src_root)
                    rows.append(dict(image_id=f"{s}_{len(rows):07d}", file_path=str(rel),
                                     split=s, class_id=cid[c], class_name=c,
                                     raw_ref=_folder_raw_ref(src_root, rel)))
    df = _finish(rows)
    if "val" not in splits:
        rng = np.random.default_rng(seed)
        tr = df.index[df.split == "train"].to_numpy()
        take = rng.choice(tr, size=int(len(tr) * val_fraction), replace=False)
        df.loc[take, "split"] = "val"
        df["image_id"] = [f"{s}_{i:07d}" for i, s in enumerate(df["split"])]
    return df


# ---------------------------------------------------------------------- demo
_PALETTES = [((200, 60, 50), (240, 200, 90)), ((40, 90, 190), (120, 200, 230)),
             ((50, 140, 70), (190, 220, 100)), ((130, 60, 160), (230, 150, 200)),
             ((90, 90, 90), (210, 210, 210)), ((180, 110, 40), (90, 60, 30))]


def _procedural_image(rng: np.random.Generator, cls: int, size: int = 32) -> Image.Image:
    """A structured image: gradient + class-palette blobs (+ stripes for some
    classes). Same-class images share a palette but differ in layout, so they
    are *semantically similar but not duplicates* — the hard-negative case."""
    c1, c2 = (np.array(c, float) for c in _PALETTES[cls % len(_PALETTES)])
    yy, xx = np.mgrid[0:size, 0:size].astype(float) / (size - 1)
    ang = rng.uniform(0, 2 * np.pi)
    t = np.clip(0.5 + 0.5 * (np.cos(ang) * (xx - .5) + np.sin(ang) * (yy - .5)) * 2, 0, 1)
    img = c1[None, None] * (1 - t[..., None]) + c2[None, None] * t[..., None]
    for _ in range(rng.integers(2, 5)):
        cx, cy = rng.uniform(0.15, 0.85, 2)
        r = rng.uniform(0.08, 0.28)
        col = (c2 if rng.random() < .5 else c1) * rng.uniform(.5, 1.1)
        m = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2)))
        img = img * (1 - m[..., None]) + col[None, None] * m[..., None]
    if cls % 3 == 0:
        f, ph = rng.uniform(3, 9), rng.uniform(0, 6.28)
        img = img * (0.85 + 0.15 * np.sin(f * 6.28 * (xx * np.cos(ang) + yy * np.sin(ang)) + ph))[..., None]
    # per-image low-frequency texture so same-palette images are not near-identical
    low = rng.normal(0, 1, (6, 6, 3)).astype(np.float32)
    up = np.stack([np.asarray(Image.fromarray(low[..., c]).resize((size, size), Image.BICUBIC))
                   for c in range(3)], axis=-1)
    img = img + 28.0 * up
    img += rng.normal(0, 2.0, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype("uint8"))


def prepare_demo(out_dir: Path, n_train: int = 1200, n_val: int = 200,
                 n_test: int = 400, seed: int = 42, n_classes: int = 6,
                 natural_leaks: int = 12) -> pd.DataFrame:
    """Procedural dataset for offline use.

    ``natural_leaks`` train images are copied (4 exact, rest transformed) into
    the test split as *natural* rows (``injected=False``). They play the role
    of CIFAR's real near-duplicates: the audit has to find them without being
    told. The hidden truth is written to ``out_dir/demo_natural_leaks.csv``.
    """
    from . import contamination as C
    rng = np.random.default_rng(seed)
    py = random.Random(seed)
    classes = [f"class_{i}" for i in range(n_classes)]
    rows, cache, counters = [], {}, {"train": 0, "val": 0, "test": 0}
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for _ in range(n):
            c = int(rng.integers(0, n_classes))
            iid = f"{split}_{counters[split]:06d}"
            rel = Path(split) / classes[c] / f"{iid}.png"
            # 30% of images are drawn in another class's style: irreducible class
            # confusion, so clean accuracy is ~75% and memorised leaks can inflate it
            style = c if rng.random() > 0.30 else int(rng.integers(0, n_classes))
            img = _procedural_image(rng, style)
            _write_image(img, out_dir / "images" / rel)
            rows.append(dict(image_id=iid, file_path=str(rel), split=split,
                             class_id=c, class_name=classes[c], raw_ref=RI.SELF))
            if split == "train":
                cache[iid] = (img, c)
            counters[split] += 1

    truth = []
    transforms = ["jpeg", "brightness", "resize", "rotate", "flip", "crop", "noise", "composite"]
    for k, sid in enumerate(py.sample(sorted(cache), min(natural_leaks, len(cache)))):
        img, c = cache[sid]
        name = "exact" if k < 4 else transforms[(k - 4) % len(transforms)]
        out, label = C.apply_transform(img, name, py)
        iid = f"test_{counters['test']:06d}"
        rel = Path("test") / classes[c] / f"{iid}.png"
        _write_image(out, out_dir / "images" / rel)
        rows.append(dict(image_id=iid, file_path=str(rel), split="test",
                         class_id=c, class_name=classes[c], raw_ref=RI.SELF))
        truth.append(dict(train_id=sid, test_id=iid, transforms=label))
        counters["test"] += 1
    pd.DataFrame(truth).to_csv(out_dir / "demo_natural_leaks.csv", index=False)
    return _finish(rows)


# =============================================================== large datasets
# Defaults for the subsets written for COCO / ImageNet / medical. ``None`` = no cap.
SUBSET_DEFAULTS = {
    "coco":     dict(max_classes=None, train_per_class=200, test_per_class=50, max_side=256),
    "imagenet": dict(max_classes=100,  train_per_class=100, test_per_class=50, max_side=256),
    "medical":  dict(max_classes=None, train_per_class=None, test_per_class=None, max_side=None,
                     flag="pathmnist", size=64),
}
COCO_URLS = {
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
    "train2017": "http://images.cocodataset.org/zips/train2017.zip",   # 18 GB, never fetched automatically
}


def _opts(name: str, given: Optional[dict]) -> dict:
    o = dict(SUBSET_DEFAULTS[name])
    o.update({k: v for k, v in (given or {}).items() if k in o and v is not None})
    return o


def _write_resized(src: Path, dst: Path, max_side: Optional[int]) -> None:
    """Copy ``src`` to ``dst`` as an RGB image whose longer side is at most ``max_side``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        im.save(dst, quality=95) if dst.suffix.lower() in (".jpg", ".jpeg") else im.save(dst)


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:       # noqa: S310 (fixed https/http URLs above)
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dst)


def _split_pools(samples: Dict[str, List[Tuple[Path, str]]], seed: int, val_size: int,
                 train_per_class: Optional[int], test_per_class: Optional[int],
                 max_classes: Optional[int]) -> Dict[str, List[Tuple[Path, str]]]:
    """``samples`` = {"train": [(file, class)], "test": [...]} -> capped, class-balanced train/val/test.
    Validation is held out of train (it must never overlap it); at most 10 % of the capped train."""
    rng = random.Random(seed)
    classes = sorted({c for v in samples.values() for _, c in v})
    if max_classes and len(classes) > max_classes:
        classes = sorted(rng.sample(classes, max_classes))
    keep = set(classes)
    out: Dict[str, List[Tuple[Path, str]]] = {}
    for split, cap in (("train", train_per_class), ("test", test_per_class)):
        by: Dict[str, list] = {}
        for item in samples.get(split, []):
            if item[1] in keep:
                by.setdefault(item[1], []).append(item)
        rows = []
        for c in classes:
            items = sorted(by.get(c, []), key=lambda t: str(t[0]))
            rng.shuffle(items)
            rows.extend(items[:cap] if cap else items)
        out[split] = rows
    tr = out["train"][:]
    rng.shuffle(tr)
    n_val = min(int(val_size), int(round(0.10 * len(tr))))
    out["val"], out["train"] = tr[:n_val], tr[n_val:]
    return out


def _materialise(pools: Dict[str, List[Tuple[Path, str]]], out_dir: Path, max_side: Optional[int],
                 raw_root: Optional[Path] = None) -> pd.DataFrame:
    classes = sorted({c for v in pools.values() for _, c in v})
    cid = {c: i for i, c in enumerate(classes)}
    rows, n = [], {"train": 0, "val": 0, "test": 0}
    for split in ("train", "val", "test"):
        for src, c in pools.get(split, []):
            iid = f"{split}_{n[split]:06d}"
            n[split] += 1
            rel = Path(split) / c / f"{iid}.jpg"
            _write_resized(src, out_dir / "images" / rel, max_side)
            ref = ""
            if raw_root is not None:
                try:
                    ref = "file:" + Path(src).resolve().relative_to(Path(raw_root).resolve()).as_posix()
                except ValueError:
                    ref = ""
            rows.append(dict(image_id=iid, file_path=str(rel), split=split, class_id=cid[c], class_name=c, raw_ref=ref))
    if not rows:
        raise ValueError("no images were selected - check the dataset location and the subset options")
    if raw_root is not None:
        RI.write_sidecar(out_dir, root=Path(raw_root).resolve())
    return _finish(rows)


def _clean_name(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s.strip().lower()).strip("_") or "unknown"


# ---------------------------------------------------------------------- COCO
def _coco_dominant_classes(ann_json: Path) -> Dict[str, Tuple[str, str]]:
    """image file name -> (file name, class): the category covering the most annotated area
    (crowd regions ignored). Images without any annotation have no label and are skipped."""
    with open(ann_json) as f:
        d = json.load(f)
    names = {c["id"]: _clean_name(c["name"]) for c in d["categories"]}
    area: Dict[int, Dict[int, float]] = {}
    for a in d["annotations"]:
        if a.get("iscrowd"):
            continue
        area.setdefault(a["image_id"], {}).setdefault(a["category_id"], 0.0)
        area[a["image_id"]][a["category_id"]] += float(a.get("area", 0.0))
    files = {im["id"]: im["file_name"] for im in d["images"]}
    return {files[i]: (files[i], names[max(c, key=c.get)]) for i, c in area.items() if i in files}


def prepare_coco(root: Path, out_dir: Path, val_size: int = 5000, seed: int = 42,
                 source: Optional[Path] = None, download: bool = True, **opts) -> pd.DataFrame:
    """COCO 2017 as a single-label classification benchmark (label = dominant object category).

    Expected raw layout (``source``, default ``<root>/coco/raw``), as distributed by cocodataset.org::

        annotations/instances_train2017.json   train2017/*.jpg      (optional, 18 GB)
        annotations/instances_val2017.json     val2017/*.jpg

    If ``val2017`` / the annotations are missing they are downloaded (~1.2 GB). ``train2017`` is never
    downloaded automatically: put it in place for the official protocol (train <- train2017,
    test <- val2017). Without it, the 5,000 val2017 images are split 70/30 into train/test instead (the
    choice is recorded in ``split_source.txt``).
    """
    o = _opts("coco", opts)
    raw = Path(source) if source else Path(root) / "coco" / "raw"
    ann_dir = raw / "annotations"
    if not (ann_dir / "instances_val2017.json").exists() or not (raw / "val2017").is_dir():
        if not download:
            raise FileNotFoundError(f"COCO 2017 not found under {raw} (need annotations/ and val2017/)")
        raw.mkdir(parents=True, exist_ok=True)
        for part in ("annotations", "val2017"):
            z = raw / f"{part}.zip"
            _download(COCO_URLS[part], z)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(raw)
            z.unlink(missing_ok=True)
    samples: Dict[str, List[Tuple[Path, str]]] = {"train": [], "test": []}
    val_map = _coco_dominant_classes(ann_dir / "instances_val2017.json")
    val_items = [(raw / "val2017" / fn, c) for fn, c in val_map.values() if (raw / "val2017" / fn).exists()]
    have_train = (ann_dir / "instances_train2017.json").exists() and (raw / "train2017").is_dir()
    if have_train:
        tr_map = _coco_dominant_classes(ann_dir / "instances_train2017.json")
        samples["train"] = [(raw / "train2017" / fn, c) for fn, c in tr_map.values() if (raw / "train2017" / fn).exists()]
        samples["test"] = val_items
        note = "official: train <- train2017, test <- val2017"
    else:
        rng = random.Random(seed)
        items = sorted(val_items, key=lambda t: str(t[0]))
        rng.shuffle(items)
        cut = int(0.7 * len(items))
        samples["train"], samples["test"] = items[:cut], items[cut:]
        note = "fallback (train2017 absent): val2017 split 70/30 into train/test"
    pools = _split_pools(samples, seed, val_size, o["train_per_class"], o["test_per_class"], o["max_classes"])
    df = _materialise(pools, Path(out_dir), o["max_side"], raw_root=raw)
    (Path(out_dir) / "split_source.txt").write_text(note + "\n")
    return df


# ------------------------------------------------------------------ ImageNet
def _imagenet_samples(raw: Path, split: str) -> List[Tuple[Path, str]]:
    """ImageNet files for ``split`` as (path, wnid). Accepts ImageFolder layout (``raw/<split>/<wnid>/``)
    or the official ILSVRC-2012 release (tars + devkit) via torchvision, which also reorganises val."""
    sd = raw / split
    if sd.is_dir() and any(p.is_dir() for p in sd.iterdir()):
        out = []
        for cd in sorted(p for p in sd.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for f in sorted(cd.rglob("*")):
                if f.suffix.lower() in IMG_EXT and not f.name.startswith("."):
                    out.append((f, cd.name))
        return out
    try:
        from torchvision.datasets import ImageNet
        ds = ImageNet(str(raw), split=split)
    except Exception as exc:                                            # noqa: BLE001
        raise FileNotFoundError(
            f"ImageNet {split} not found under {raw}. ImageNet cannot be downloaded automatically (licence "
            f"login). Put it there either as {raw}/train/<wnid>/*.JPEG and {raw}/val/<wnid>/*.JPEG, or as the "
            f"official ILSVRC2012 archives + devkit. ({type(exc).__name__}: {exc})") from exc
    return [(Path(p), ds.wnids[t]) for p, t in ds.samples]


def _imagenet_readable(wnids: List[str]) -> Dict[str, str]:
    """wnid -> English name, available when all 1000 classes are present (torchvision's category list is
    in sorted-wnid order). Otherwise the wnid itself is the class name."""
    try:
        from torchvision.models import ResNet50_Weights
        cats = ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
        w = sorted(wnids)
        if len(w) == len(cats) == 1000:
            return {k: f"{k}_{_clean_name(v.split(',')[0])}" for k, v in zip(w, cats)}
    except Exception:                                                   # noqa: BLE001
        pass
    return {}


def prepare_imagenet(root: Path, out_dir: Path, val_size: int = 5000, seed: int = 42,
                     source: Optional[Path] = None, **opts) -> pd.DataFrame:
    """ImageNet-1k (ILSVRC-2012): a class-balanced subset (default 100 classes x 100 train + 50 test).

    Raw data must be supplied by the user in ``source`` (default ``<root>/imagenet/raw``); train <- the
    official train set, test <- the official validation set (the usual convention, since ImageNet's test
    labels are not public). A held-out val split is carved out of train.
    """
    o = _opts("imagenet", opts)
    raw = Path(source) if source else Path(root) / "imagenet" / "raw"
    samples = {"train": _imagenet_samples(raw, "train"), "test": _imagenet_samples(raw, "val")}
    pools = _split_pools(samples, seed, val_size, o["train_per_class"], o["test_per_class"], o["max_classes"])
    names = _imagenet_readable(sorted({c for v in samples.values() for _, c in v}))
    pools = {k: [(p, names.get(c, c)) for p, c in v] for k, v in pools.items()}
    return _materialise(pools, Path(out_dir), o["max_side"], raw_root=raw)


# ------------------------------------------------------------------- medical
MEDICAL_FLAGS = ("pathmnist", "dermamnist", "bloodmnist", "octmnist", "pneumoniamnist",
                 "retinamnist", "breastmnist", "tissuemnist", "organamnist")


def prepare_medical(root: Path, out_dir: Path, val_size: int = 5000, seed: int = 42,
                    flag: Optional[str] = None, size: Optional[int] = None, **opts) -> pd.DataFrame:
    """A medical-imaging benchmark from MedMNIST v2 (downloads automatically, like CIFAR).

    Default ``pathmnist``: 9-class colon-pathology tiles (89,996 train / 10,004 val / 7,180 test, official
    splits; test tiles come from a different clinical centre). Other single-label sets via ``flag``
    (see ``MEDICAL_FLAGS``); ``size`` is 28, 64, 128 or 224 px. The official val split is used as given
    (``val_size`` is ignored); optional ``train_per_class`` / ``test_per_class`` caps are applied.
    """
    o = _opts("medical", dict(opts, flag=flag, size=size))
    flag, size = str(o["flag"]).lower(), int(o["size"])
    try:
        import medmnist
        from medmnist import INFO
    except ImportError as exc:
        raise ImportError("the medical dataset needs the 'medmnist' package: pip install medmnist") from exc
    if flag not in INFO:
        raise ValueError(f"unknown medical dataset {flag!r}; choose one of {', '.join(MEDICAL_FLAGS)}")
    info = INFO[flag]
    if "multi-label" in str(info.get("task", "")):
        raise ValueError(f"{flag} is multi-label; pick a single-label dataset: {', '.join(MEDICAL_FLAGS)}")
    cls = getattr(medmnist, info["python_class"])
    labels = {int(k): _clean_name(v) for k, v in info["label"].items()}
    raw = Path(root) / "medical" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows, n = [], {"train": 0, "val": 0, "test": 0}
    for split, cap in (("train", o["train_per_class"]), ("val", None), ("test", o["test_per_class"])):
        ds = cls(split=split, download=True, root=str(raw), size=size)
        y = np.asarray(ds.labels).reshape(len(ds.imgs), -1)[:, 0].astype(int)
        order = np.arange(len(y))
        if cap:                                            # class-balanced cap, seeded
            order = np.array([i for c in sorted(set(y.tolist()))
                              for i in rng.sample(np.flatnonzero(y == c).tolist(),
                                                  min(cap, int((y == c).sum())))])
        for i in sorted(order.tolist()):
            lab = int(y[i])
            iid = f"{split}_{n[split]:06d}"
            n[split] += 1
            rel = Path(split) / labels[lab] / f"{iid}.png"
            _write_image(Image.fromarray(np.asarray(ds.imgs[i])).convert("RGB"), Path(out_dir) / "images" / rel)
            rows.append(dict(image_id=iid, file_path=str(rel), split=split, class_id=lab, class_name=labels[lab],
                             raw_ref=RI.medmnist_ref(flag, size, split, i)))
    (Path(out_dir) / "medical_source.txt").write_text(f"MedMNIST {flag} @ {size}px\n")
    return _finish(rows)


# ----------------------------------------------------------------- dispatcher
BUILTIN = ("cifar10", "cifar100", "coco", "imagenet", "medical")


def prepare_builtin(name: str, root: Path, out_dir: Path, val_size: int = 5000, seed: int = 42,
                    options: Optional[dict] = None) -> pd.DataFrame:
    """Prepare one of the built-in benchmarks (``BUILTIN``). ``options`` carries the subset/source
    settings (``max_classes``, ``train_per_class``, ``test_per_class``, ``max_side``, ``source``,
    ``flag``, ``size``)."""
    options = {k: v for k, v in (options or {}).items() if v is not None}
    caps = {k: options[k] for k in ("train_per_class", "test_per_class") if k in options}
    if name == "cifar10":
        return prepare_cifar10(root, out_dir, val_size, seed, **caps)
    if name == "cifar100":
        return prepare_cifar100(root, out_dir, val_size, seed, **caps)
    if name == "coco":
        return prepare_coco(root, out_dir, val_size, seed, **options)
    if name == "imagenet":
        return prepare_imagenet(root, out_dir, val_size, seed, **options)
    if name == "medical":
        return prepare_medical(root, out_dir, val_size, seed, **options)
    raise ValueError(f"unknown built-in dataset {name!r}")


# ---------------------------------------------------------------- validation
def validate_manifest(manifest: pd.DataFrame) -> None:
    required = {"image_id", "file_path", "split", "class_id", "class_name"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")
    if manifest["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values found in manifest.")
    bad = set(manifest["split"]) - {"train", "val", "test"}
    if bad:
        raise ValueError(f"Unexpected split values: {bad}")


def save_manifest(manifest: pd.DataFrame, path: Path) -> None:
    validate_manifest(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)


def load_manifest(path: Path) -> pd.DataFrame:
    m = pd.read_csv(path, keep_default_na=False, dtype={"source_id": str})
    if "injected" not in m:
        m["injected"], m["source_id"] = False, ""
    m["injected"] = m["injected"].astype(str).str.lower().isin(["true", "1"])
    if "raw_ref" not in m:                       # manifests written before v9.5
        m["raw_ref"] = ""
    m["raw_ref"] = m["raw_ref"].fillna("").astype(str)
    validate_manifest(m)
    return m
