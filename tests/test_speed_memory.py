"""Memory / speed features added in v9.4: safe batch sizes, ViT-224 + no-flip switches, chunked
checkpoint/resume, per-class caps for CIFAR, and the vectorised pixel descriptor."""
import numpy as np
import pandas as pd
from PIL import Image

from src import dataset as D
from src import representations as R


class _P:                       # stand-in for a torchvision preprocessing object
    def __init__(self, side): self.crop_size = [side]


def test_batch_size_scales_with_input_resolution():
    assert R._safe_loader_settings("cpu", 224, None, 0) == (32, 0)
    assert R._safe_loader_settings("cpu", 384, None, 0)[0] == 10        # ViT-B/16 SWAG @384 px on a CPU
    assert R._safe_loader_settings("cuda", 224, None, 0)[0] == 128
    assert R._input_side(_P(384)) == 384


def test_env_switches(monkeypatch):
    monkeypatch.delenv("LEAKGUARD_VIT_RES", raising=False)
    monkeypatch.delenv("LEAKGUARD_FLIP", raising=False)
    assert R._vit_res() == 384 and R._use_flip() and R._cache_name("vit") == "vit"
    monkeypatch.setenv("LEAKGUARD_VIT_RES", "224"); monkeypatch.setenv("LEAKGUARD_FLIP", "0")
    assert R._vit_res() == 224 and not R._use_flip()
    assert R._cache_name("vit") == "vit_224" and R._cache_name("resnet") == "resnet"   # caches never mix
    monkeypatch.setenv("LEAKGUARD_BATCH", "4")
    assert R._safe_loader_settings("cpu", 384, None, None)[0] == 4


def test_extraction_checkpoints_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("LEAKGUARD_CHUNK", "500")
    n = 1700
    man = pd.DataFrame(dict(image_id=[f"id{i}" for i in range(n)], file_path=[f"f{i}.txt" for i in range(n)]))
    for p in man.file_path:
        (tmp_path / p).write_text("x")
    calls = []

    def fake(part, image_root, name, demo=False, **kw):
        calls.append(len(part))
        if len(calls) == 3 and fake.crash:
            raise RuntimeError("simulated out-of-memory")
        return R.FeatureStore(part.image_id.to_numpy(), np.ones((len(part), 4), "float32"))
    fake.crash = True
    monkeypatch.setattr(R, "extract", fake)
    cache = tmp_path / "cache"
    try:
        R.extract_cached(man, tmp_path, "vit", cache)
        assert False, "should have crashed"
    except RuntimeError:
        pass
    calls.clear(); fake.crash = False
    st = R.extract_cached(man, tmp_path, "vit", cache)
    assert sum(calls) == 700                                  # only what the crashed run had not saved
    assert list(st.ids) == list(man.image_id)


def test_cifar_per_class_cap_and_full_unchanged(tmp_path):
    class Fake:
        def __init__(self, root=None, train=True, download=True):
            self.n = 1000 if train else 200
            self.targets = [i % 10 for i in range(self.n)]
            self.classes = [f"c{i}" for i in range(10)]
        def __len__(self): return self.n
        def __getitem__(self, i): return Image.new("RGB", (32, 32), (i % 255, 0, 0)), self.targets[i]
    full = D._prepare_cifar(Fake, tmp_path / "r1", tmp_path / "o1", 100, 42)
    assert full.split.value_counts().to_dict() == {"train": 900, "test": 200, "val": 100}
    cap = D._prepare_cifar(Fake, tmp_path / "r2", tmp_path / "o2", 100, 42, train_per_class=5, test_per_class=2)
    assert cap.split.value_counts().to_dict() == {"train": 50, "val": 20, "test": 20}
    assert set(cap[cap.split == "train"].class_id.value_counts()) == {5}


def test_descriptor_shape_and_flip_sensitivity():
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 256, (40, 50, 3), dtype=np.uint8))
    d = R.handcrafted_descriptor(im)
    assert d.shape == (544,) and d.dtype == np.float32 and np.isfinite(d).all()
    assert np.array_equal(d, R.handcrafted_descriptor(im))                       # deterministic
    assert not np.array_equal(d, R.handcrafted_descriptor(im.transpose(Image.FLIP_LEFT_RIGHT)))


def test_feature_store_roundtrip_uncompressed(tmp_path):
    fs = R.FeatureStore(np.array(["a", "b"]), np.random.rand(2, 5).astype("float32"),
                        np.random.rand(2, 5).astype("float32"), np.array(["s1", "s2"]))
    fs.save(tmp_path / "x.npz")
    g = R.FeatureStore.load(tmp_path / "x.npz")
    assert np.array_equal(g.mat, fs.mat) and np.array_equal(g.flip, fs.flip) and list(g.sig) == ["s1", "s2"]
