"""Regression tests for bugs fixed after v9 shipped."""
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import pipeline, representations as R
from src import contamination as C
from src.config import RunConfig


def _png(path: Path, value: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(value)
    Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(path)


def test_feature_cache_is_not_reused_for_a_different_image_with_the_same_id():
    """Ids like 'train_0000001' repeat across datasets/seeds; the cache must key on the file."""
    d = Path(tempfile.mkdtemp())
    man = pd.DataFrame(dict(image_id=["a", "b"], file_path=["a.png", "b.png"], split="train",
                            class_id=0, class_name="c"))
    _png(d / "a.png", 1); _png(d / "b.png", 2)
    f1 = R.extract_cached(man, d, "handcrafted", d / "cache")
    _png(d / "a.png", 99)                      # same id, different picture
    f2 = R.extract_cached(man, d, "handcrafted", d / "cache")
    assert not np.allclose(f1.rows(["a"]), f2.rows(["a"]))      # re-extracted
    assert np.allclose(f1.rows(["b"]), f2.rows(["b"]))          # untouched row served from cache
    assert list(f2.ids) == ["a", "b"]                           # restricted to / ordered like manifest


def test_feature_store_extend_replaces_existing_ids():
    a = R.FeatureStore(np.array(["x", "y"]), np.eye(2, dtype=np.float32))
    b = R.FeatureStore(np.array(["y"]), np.array([[0.6, 0.8]], np.float32))
    e = a.extend(b)
    assert np.allclose(e.rows(["y"]), [[0.6, 0.8]]) and set(e.ids) == {"x", "y"}


def test_demo_dataset_regenerated_when_size_changes():
    d = Path(tempfile.mkdtemp())
    sizes = []
    for n in (120, 200):
        cfg = RunConfig(demo=True, root=d, output_dir=d / f"out{n}", models=("handcrafted",),
                        inject=False, downstream=False,
                        extra=dict(demo_sizes=dict(n_train=n, n_val=30, n_test=40, natural_leaks=4)))
        sizes.append(pipeline.run(cfg, say=lambda s: None)["dataset_sizes"]["train"])
    assert sizes == [120, 200]                 # previously both runs audited the first dataset


def test_injection_into_dest_root_leaves_source_folder_untouched():
    from src import dataset
    src = Path(tempfile.mkdtemp()); dst = Path(tempfile.mkdtemp())
    m = dataset.prepare_demo(src, n_train=40, n_val=10, n_test=10, natural_leaks=2)
    before = sorted(p.relative_to(src) for p in (src / "images").rglob("*") if p.is_file())
    rows, gt = C.inject(m, src / "images", 5, "test", seed=1, dest_root=dst)
    after = sorted(p.relative_to(src) for p in (src / "images").rglob("*") if p.is_file())
    assert before == after and len(rows) == 5
    assert all(Path(p).is_absolute() and Path(p).exists() for p in rows.file_path)


def test_small_ivfpq_index_does_not_crash():
    from src.retrieval import build_index
    X = np.random.default_rng(0).normal(size=(60, 64)).astype("float32")
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    for kind in ("ivf", "ivfpq", "hnsw", "flat"):
        assert build_index(X, kind).search(X[:2], 3)[1].shape == (2, 3)


def test_server_json_sanitiser_and_manual_dataset_resolution():
    spec = importlib.util.spec_from_file_location("srv2", Path(__file__).resolve().parents[1] / "web" / "server.py")
    srv = importlib.util.module_from_spec(spec); sys.modules["srv2"] = srv; spec.loader.exec_module(srv)
    out = srv._clean({"a": float("nan"), "b": np.float32(1.5), "c": [float("inf")], "d": "NaN city"})
    assert out == {"a": None, "b": 1.5, "c": [None], "d": "NaN city"}
    import pytest
    with pytest.raises(ValueError):
        srv._resolve_dataset_options({"dataset": "manual_doesnotexist"})
