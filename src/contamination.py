"""Controlled synthetic contamination (paper Sec III-N).

v9 changes relative to v8
-------------------------
* **Non-destructive.** v8 overwrote test images on disk, so the dataset was
  corrupted and repeated sweeps stacked on each other. Injected images are now
  *appended* to the manifest as new rows under ``images/injected/``; natural
  images are never touched.
* **Label-consistent.** A leaked image is the same picture as its training
  source, so it inherits the source's label. v8 kept the overwritten test row's
  own label, which made injected leaks label-noisy.
* **Graded difficulty.** Transforms are bucketed easy / medium / hard so
  recall can be reported per transform, and a ``composite`` mode stacks several.
* Source images are drawn without replacement and can be excluded, so the
  calibration pool (val) and the evaluation pool (test) never share a source.
"""
from __future__ import annotations

import io
import random
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

from .config import TRANSFORMS_EASY, TRANSFORMS_MEDIUM, TRANSFORMS_HARD

DIFFICULTY = {"exact": "exact"}
DIFFICULTY.update({t: "easy" for t in TRANSFORMS_EASY if t != "exact"})
DIFFICULTY.update({t: "medium" for t in TRANSFORMS_MEDIUM})
DIFFICULTY.update({t: "hard" for t in TRANSFORMS_HARD})

DEFAULT_MIX = {"exact": 0.10, "easy": 0.30, "medium": 0.30, "hard": 0.30}


# ---------------------------------------------------------------- transforms
def _jpeg(img, rng):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=rng.randint(45, 90))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _resize(img, rng):
    w, h = img.size
    s = rng.uniform(0.75, 1.3)
    out = img.resize((max(2, int(w * s)), max(2, int(h * s))), Image.BICUBIC)
    return out.resize((w, h), Image.BICUBIC)


def _brightness(img, rng):
    out = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
    return ImageEnhance.Contrast(out).enhance(rng.uniform(0.8, 1.2))


def _rotate(img, rng):
    return img.rotate(rng.uniform(-10, 10), resample=Image.BICUBIC)


def _flip(img, rng):
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def _noise(img, rng):
    arr = np.asarray(img, dtype=np.float32)
    nrng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    arr = arr + nrng.normal(0, rng.uniform(4, 10), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


def _blur(img, rng):
    return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.0)))


def _color(img, rng):
    out = ImageEnhance.Color(img).enhance(rng.uniform(0.4, 1.6))
    gains = [rng.uniform(0.9, 1.1) for _ in range(3)]
    arr = np.asarray(out, dtype=np.float32) * np.array(gains, dtype=np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


def _crop(img, rng):
    w, h = img.size
    frac = rng.uniform(0.06, 0.16)
    dx, dy = int(w * frac), int(h * frac)
    box = (rng.randint(0, dx), rng.randint(0, dy),
           w - rng.randint(0, dx), h - rng.randint(0, dy))
    return img.crop(box).resize((w, h), Image.BICUBIC)


_FUNCS = {"jpeg": _jpeg, "resize": _resize, "brightness": _brightness,
          "rotate": _rotate, "flip": _flip, "noise": _noise, "blur": _blur,
          "color": _color, "crop": _crop}


def apply_transform(img: Image.Image, name: str, rng: random.Random) -> Tuple[Image.Image, str]:
    """Apply one named transform; ``composite`` chains 2-3. Returns (image, label)."""
    img = img.convert("RGB")
    if name == "exact":
        return img.copy(), "exact"
    if name == "composite":
        pool = [t for t in _FUNCS if t not in ("flip",)] + ["flip"]
        picks = rng.sample(pool, rng.choice([2, 3]))
        for p in picks:
            img = _FUNCS[p](img, rng)
        return img, "+".join(picks)
    return _FUNCS[name](img, rng), name


def _draw_transform_name(mix: Dict[str, float], rng: random.Random) -> str:
    bucket = rng.choices(list(mix), weights=list(mix.values()))[0]
    if bucket == "exact":
        return "exact"
    pool = {"easy": [t for t in TRANSFORMS_EASY if t != "exact"],
            "medium": list(TRANSFORMS_MEDIUM), "hard": list(TRANSFORMS_HARD)}[bucket]
    return rng.choice(pool)


# ----------------------------------------------------------------- injection
def inject(manifest: pd.DataFrame, image_root: Path, n: int, eval_split: str,
           seed: int = 42, mix: Optional[Dict[str, float]] = None,
           exclude_sources: Optional[Set[str]] = None,
           tag: str = "inj", dest_root: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Append ``n`` leaked images to ``eval_split``.

    Returns ``(new_rows, ground_truth)``. ``new_rows`` has the manifest schema
    plus ``injected=True`` and ``source_id``; the caller concatenates it.
    Natural files are never modified.

    ``dest_root``: write the injected images there instead of under ``image_root`` and store
    *absolute* ``file_path`` values (``root / absolute`` resolves to the absolute path). Used for
    user-supplied folders, which must not be written into (they may be read-only, and polluting
    someone's dataset directory with synthetic images is not acceptable).
    """
    assert eval_split in ("val", "test")
    mix = mix or DEFAULT_MIX
    rng = random.Random(seed)
    train = manifest[(manifest.split == "train")
                     & (~manifest.get("injected", pd.Series(False, index=manifest.index)).astype(bool))]
    pool = [i for i in train["image_id"] if not exclude_sources or i not in exclude_sources]
    n = min(n, len(pool))
    sources = rng.sample(pool, n)
    by_id = train.set_index("image_id")

    rows, truth = [], []
    for k, sid in enumerate(sources):
        src = by_id.loc[sid]
        new_id = f"{tag}_{eval_split}_{k:06d}"
        rel = Path("injected") / eval_split / str(src["class_name"]) / f"{new_id}.png"
        dst = (Path(dest_root) / rel) if dest_root is not None else (image_root / rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_path = image_root / str(src["file_path"])
        name = _draw_transform_name(mix, rng)
        if name == "exact":
            shutil.copyfile(src_path, dst)                 # byte-identical
            label = "exact"
        else:
            out, label = apply_transform(Image.open(src_path), name, rng)
            out.save(dst)
        diff = DIFFICULTY.get(name, "hard")
        rows.append(dict(image_id=new_id, file_path=str(dst.resolve() if dest_root is not None else rel),
                         split=eval_split,
                         class_id=int(src["class_id"]), class_name=src["class_name"],
                         injected=True, source_id=sid))
        truth.append(dict(train_id=sid, test_id=new_id, eval_split=eval_split,
                          contamination_type="exact" if label == "exact" else "near_duplicate",
                          transforms=label, difficulty=diff))
    return pd.DataFrame(rows), pd.DataFrame(truth)


def inject_contamination(manifest: pd.DataFrame, image_root: Path, mode: str,
                         n: int, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """v8-compatible wrapper: returns (manifest + injected rows, ground truth)."""
    mix = {"exact": {"exact": 1.0}, "near": {"easy": .3, "medium": .4, "hard": .3}}.get(mode)
    if mix is None:
        raise ValueError(f"Unknown contamination mode: {mode}")
    mix = {**{"exact": 0, "easy": 0, "medium": 0, "hard": 0}, **mix}
    rows, gt = inject(manifest, image_root, n, "test", seed=seed, mix=mix)
    base = manifest.copy()
    if "injected" not in base:
        base["injected"], base["source_id"] = False, ""
    return pd.concat([base, rows], ignore_index=True), gt


def save_ground_truth(pairs: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(path, index=False)


def subsample_pool(gt: pd.DataFrame, fraction_of_max: float, seed: int = 0) -> pd.DataFrame:
    """Nested prefix of a ground-truth pool, for detection-vs-prevalence curves."""
    n = int(round(len(gt) * fraction_of_max))
    return gt.sample(n=n, random_state=seed) if n < len(gt) else gt
