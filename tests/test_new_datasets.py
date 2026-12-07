"""COCO / ImageNet / medical preparation, using tiny fake source data (no network, no torch)."""
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import dataset as D, explorer


def _jpg(path: Path, seed: int, size=(120, 90)):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path)


def _fake_coco(raw: Path, with_train: bool):
    cats = [dict(id=i + 1, name=n) for i, n in enumerate(["cat", "dog", "traffic light"])]

    def build(split, n):
        images, anns = [], []
        for i in range(n):
            fn = f"{split}_{i:04d}.jpg"
            _jpg(raw / f"{split}2017" / fn, hash((split, i)) % 10_000)
            images.append(dict(id=i + 1, file_name=fn))
            c = i % 3 + 1
            anns.append(dict(image_id=i + 1, category_id=c, area=500.0, iscrowd=0))
            anns.append(dict(image_id=i + 1, category_id=(c % 3) + 1, area=50.0, iscrowd=0))   # smaller: not dominant
        images.append(dict(id=999, file_name="unlabelled.jpg"))                               # no annotation: skipped
        _jpg(raw / f"{split}2017" / "unlabelled.jpg", 1)
        (raw / "annotations").mkdir(parents=True, exist_ok=True)
        (raw / "annotations" / f"instances_{split}2017.json").write_text(
            json.dumps(dict(images=images, annotations=anns, categories=cats)))
    build("val", 60)
    if with_train:
        build("train", 150)


def test_coco_fallback_splits_val2017_and_uses_dominant_category():
    root, out = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    _fake_coco(root / "coco" / "raw", with_train=False)
    m = D.prepare_coco(root, out, val_size=100, seed=1, download=False)
    D.validate_manifest(m)
    assert set(m.split) == {"train", "val", "test"} and set(m.class_name) == {"cat", "dog", "traffic_light"}
    assert (out / "split_source.txt").read_text().startswith("fallback")
    assert len(m) == 60                                    # the unlabelled image was skipped
    assert not m.injected.any() and (out / "images" / m.file_path[0]).exists()
    i = int(Path(m.file_path[0]).stem.split("_")[1])       # deterministic ids per split
    assert m.image_id.is_unique


def test_coco_official_split_and_caps():
    root, out = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    _fake_coco(root / "coco" / "raw", with_train=True)
    m = D.prepare_coco(root, out, val_size=100, seed=1, download=False, train_per_class=20,
                       test_per_class=5, max_side=64)
    assert (out / "split_source.txt").read_text().startswith("official")
    c = m.groupby(["split", "class_name"]).size()
    assert c["test"].max() <= 5
    assert (m.split.eq("train") | m.split.eq("val")).sum() <= 60            # 3 classes x 20
    assert m[m.split == "val"].shape[0] <= round(0.1 * 60)                  # val held out of train, <= 10 %
    with Image.open(out / "images" / m.file_path[0]) as im:
        assert max(im.size) <= 64


def test_coco_missing_without_download_is_a_clear_error():
    with pytest.raises(FileNotFoundError, match="COCO 2017 not found"):
        D.prepare_coco(Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()), download=False)


def _fake_imagenet(raw: Path):
    wnids = [f"n0000{i:04d}" for i in range(8)]
    for w in wnids:
        for i in range(12):
            _jpg(raw / "train" / w / f"{w}_{i}.JPEG", i + hash(w) % 1000)
        for i in range(4):
            _jpg(raw / "val" / w / f"val_{w}_{i}.JPEG", 500 + i + hash(w) % 1000)
    (raw / "train" / ".hidden").mkdir()
    (raw / "train" / ".hidden" / "x.JPEG").write_bytes(b"junk")


def test_imagenet_folder_layout_subset_is_balanced_and_deterministic():
    root = Path(tempfile.mkdtemp())
    _fake_imagenet(root / "imagenet" / "raw")
    kw = dict(val_size=100, seed=3, max_classes=5, train_per_class=10, test_per_class=3)
    o1, o2 = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    m1 = D.prepare_imagenet(root, o1, **kw)
    m2 = D.prepare_imagenet(root, o2, **kw)
    assert m1.class_name.nunique() == 5 and not m1.class_name.str.startswith(".").any()
    assert m1[["file_path", "class_name"]].equals(m2[["file_path", "class_name"]])
    assert (m1[m1.split == "test"].groupby("class_name").size() == 3).all()
    assert len(m1[m1.split != "test"]) == 50 and (m1.split == "val").sum() == 5
    assert (o1 / "images" / m1.file_path[0]).exists()


def test_imagenet_missing_gives_manual_download_instructions():
    with pytest.raises(FileNotFoundError, match="cannot be downloaded automatically"):
        D.prepare_imagenet(Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()))


def _fake_medmnist(monkeypatch, multilabel=False):
    class _Ds:
        def __init__(self, split, download, root, size):
            assert download and size == 28
            rng = np.random.default_rng({"train": 1, "val": 2, "test": 3}[split])
            n = {"train": 40, "val": 12, "test": 16}[split]
            self.imgs = rng.integers(0, 255, (n, 28, 28), dtype=np.uint8)          # grayscale
            self.labels = (np.arange(n) % 3).reshape(-1, 1)
    mod = types.ModuleType("medmnist")
    mod.FakeMNIST = _Ds
    mod.INFO = {"fakemnist": dict(python_class="FakeMNIST", task="multi-label, binary-class" if multilabel else "multi-class",
                                  label={"0": "benign", "1": "malignant tumour", "2": "normal"})}
    monkeypatch.setitem(sys.modules, "medmnist", mod)


def test_medical_uses_official_splits_and_converts_to_rgb(monkeypatch):
    _fake_medmnist(monkeypatch)
    root, out = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    m = D.prepare_medical(root, out, flag="fakemnist", size=28)
    assert m.split.value_counts().to_dict() == {"train": 40, "val": 12, "test": 16}
    assert set(m.class_name) == {"benign", "malignant_tumour", "normal"}
    with Image.open(out / "images" / m.file_path[0]) as im:
        assert im.mode == "RGB" and im.size == (28, 28)
    c = D.prepare_medical(root, Path(tempfile.mkdtemp()), flag="fakemnist", size=28, train_per_class=4, test_per_class=2)
    assert c[c.split == "train"].groupby("class_name").size().max() == 4
    assert c[c.split == "test"].groupby("class_name").size().max() == 2


def test_medical_rejects_unknown_and_multilabel(monkeypatch):
    _fake_medmnist(monkeypatch, multilabel=True)
    with pytest.raises(ValueError, match="multi-label"):
        D.prepare_medical(Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()), flag="fakemnist", size=28)
    with pytest.raises(ValueError, match="unknown medical dataset"):
        D.prepare_medical(Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()), flag="nope", size=28)


def test_builtin_dispatch_and_explorer_keys(monkeypatch):
    assert set(D.BUILTIN) == {"cifar10", "cifar100", "coco", "imagenet", "medical"}
    with pytest.raises(ValueError):
        D.prepare_builtin("nope", Path("."), Path("."))
    _fake_medmnist(monkeypatch)
    data = Path(tempfile.mkdtemp())
    m = D.prepare_builtin("medical", data, data / "medical", options=dict(flag="fakemnist", size=28))
    D.save_manifest(m, data / "medical" / "manifest.csv")
    ix = explorer.Registry(data, Path(tempfile.mkdtemp())).get("medical")      # browsable like CIFAR
    assert ix.counts() == {"train": 40, "val": 12, "test": 16}
    with pytest.raises(FileNotFoundError):
        explorer.Registry(data, Path(tempfile.mkdtemp())).get("coco")            # not prepared yet
