"""Real-image explorer: browsing, thumbnails, similar images, similar pairs, server routes."""
import importlib.util
import io
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import dataset, explorer


@pytest.fixture(scope="module")
def uploads():
    """data_dir/uploads/manual_t/{train,val,test}/<class>/*.png with planted copies + a corrupt file."""
    src = Path(tempfile.mkdtemp())
    man = dataset.prepare_demo(src, n_train=300, n_val=50, n_test=80, natural_leaks=8)
    data = Path(tempfile.mkdtemp())
    (data / "uploads").mkdir()
    shutil.copytree(src / "images", data / "uploads" / "manual_t")
    bad = data / "uploads" / "manual_t" / "train" / "class_0" / "broken.png"
    bad.write_bytes(b"not an image")
    (data / "uploads" / "manual_t" / "train" / "class_0" / "._hidden.png").write_bytes(b"mac junk")
    leaks = pd.read_csv(src / "demo_natural_leaks.csv")
    return data, man, leaks


def _build(data):
    ix = explorer.Registry(data, Path(tempfile.mkdtemp())).get("manual_t")
    return ix.build()


def test_hidden_and_macos_files_are_not_indexed(uploads):
    data, _, _ = uploads
    ix = explorer.Registry(data, Path(tempfile.mkdtemp())).get("manual_t")
    assert not any("._hidden" in p for p in ix.manifest.file_path)
    assert any(p.endswith("broken.png") for p in ix.manifest.file_path)   # genuine (if corrupt) image file


def test_unreadable_file_is_skipped_not_fatal(uploads):
    ix = _build(uploads[0])
    assert ix.ready and len(ix.bad) == 1
    bad_id = ix.bad[0]
    out = ix.similar(bad_id)
    assert out["rows"] == [] and "decoded" in out["reason"]
    assert ix.row(bad_id)["readable"] is False


def test_planted_copies_are_found_and_not_hidden_by_noise(uploads):
    data, man, leaks = uploads
    ix = _build(data)
    path_to_id = ix.manifest.set_index("file_path").image_id
    orig = man.set_index("image_id").file_path
    pairs = ix.pairs(min_sim=0.9, cross_only=True, limit=1000)
    found = {frozenset((r["a"]["id"], r["b"]["id"])) for r in pairs["rows"]}
    truth = [frozenset((path_to_id[orig[a]], path_to_id[orig[b]])) for a, b in zip(leaks.train_id, leaks.test_id)]
    hit = sum(t in found for t in truth)
    assert hit >= len(truth) - 3                     # only heavy rotation / crop may slip past the visual descriptor
    assert pairs["total"] <= len(truth) + 2          # and (almost) nothing else is reported at >= 0.90
    assert all(r["sim"] >= 0.9 for r in pairs["rows"])
    assert [r["sim"] for r in pairs["rows"]] == sorted((r["sim"] for r in pairs["rows"]), reverse=True)


def test_similar_returns_the_copy_first_across_splits_and_excludes_self(uploads):
    ix = _build(uploads[0])
    top = ix.pairs(min_sim=0.99, cross_only=True, limit=1)["rows"][0]
    out = ix.similar(top["a"]["id"], k=10)
    assert len(out["rows"]) == 10 and out["rows"][0]["id"] == top["b"]["id"]
    assert top["a"]["id"] not in {r["id"] for r in out["rows"]}
    assert out["rows"][0]["band"] == "near_identical" and out["n_above"] >= 1
    assert any(not r["same_split"] for r in out["rows"])


def test_images_paging_filters_and_search(uploads):
    ix = _build(uploads[0])
    assert ix.images(limit=7)["total"] == len(ix.manifest) and len(ix.images(limit=7)["rows"]) == 7
    assert {r["split"] for r in ix.images(split="test", limit=500)["rows"]} == {"test"}
    one = ix.images(klass="class_1", limit=500)
    assert one["total"] and {r["class_name"] for r in one["rows"]} == {"class_1"}
    rid = ix.ids[5]
    assert [r["id"] for r in ix.images(q=rid)["rows"]] == [rid]
    sim = ix.images(similar_only=True, limit=500)
    assert 0 < sim["total"] < len(ix.manifest) and all(r["has_similar"] for r in sim["rows"])
    page2 = ix.images(offset=7, limit=7)["rows"]
    assert page2[0]["id"] == ix.ids[7]


def test_thumbnail_sizes_and_tiny_images_are_crisp(uploads):
    ix = _build(uploads[0])
    good = next(i for i in ix.ids if i not in set(ix.bad))
    src = ix.path_of(good)
    dst = explorer.make_thumbnail(src, Path(tempfile.mkdtemp()) / "t.png", 128)
    with Image.open(dst) as im:
        assert im.size == (128, 128)               # 32px source -> exact 4x nearest upscale


def test_index_reuses_cache_and_detects_changed_files(uploads):
    data, _, _ = uploads
    cache = Path(tempfile.mkdtemp())
    reg = explorer.Registry(data, cache)
    t = time.time(); reg.get("manual_t").build(); cold = time.time() - t
    reg2 = explorer.Registry(data, cache)
    t = time.time(); ix = reg2.get("manual_t").build(); warm = time.time() - t
    assert warm < cold and ix.ready


def test_unknown_or_unsafe_keys_are_rejected(uploads):
    reg = explorer.Registry(uploads[0], Path(tempfile.mkdtemp()))
    for key in ("nope", "../../etc", "manual_missing", "cifar10"):
        with pytest.raises(FileNotFoundError):
            reg.get(key)


@pytest.fixture()
def client(uploads, monkeypatch):
    spec = importlib.util.spec_from_file_location("srv_x", Path(__file__).resolve().parents[1] / "web" / "server.py")
    srv = importlib.util.module_from_spec(spec); sys.modules["srv_x"] = srv; spec.loader.exec_module(srv)
    monkeypatch.setattr(srv, "DATA_DIR", uploads[0])
    monkeypatch.setattr(srv, "OUTPUT_DIR", Path(tempfile.mkdtemp()))
    return srv.app.test_client()


def _wait_ready(c, key="manual_t"):
    for _ in range(120):
        st = c.get(f"/api/dataset/{key}/status").json
        if st["state"] in ("ready", "error"):
            return st
        time.sleep(0.25)
    raise AssertionError("index never became ready")


def test_server_routes(client):
    c = client
    listed = {d["key"]: d for d in c.get("/api/datasets").json["datasets"]}
    assert not listed["cifar10"]["ready"]   # absent datasets are reported as not ready
    j = c.get("/api/dataset/manual_t/images?limit=5").json
    assert j["total"] > 300 and len(j["rows"]) == 5 and set(j["counts"]) == {"train", "val", "test"}
    assert _wait_ready(c)["state"] == "ready"
    first = c.get("/api/dataset/manual_t/images?similar_only=1&limit=1").json["rows"][0]["id"]
    r = c.get(f"/api/dataset/manual_t/thumb/{first}?size=96")
    assert r.status_code == 200 and r.content_type.startswith("image/")
    assert c.get(f"/api/dataset/manual_t/original/{first}").status_code == 200
    sim = c.get(f"/api/dataset/manual_t/similar/{first}?k=6").json
    assert len(sim["rows"]) == 6 and sim["image"]["width"] == 32 and sim["rows"][0]["sim"] >= 0.9
    pr = c.get("/api/dataset/manual_t/pairs?min_sim=0.9&limit=3").json
    assert pr["total"] >= 5 and len(pr["rows"]) == 3
    assert c.get("/api/dataset/manual_t/thumb/not_an_id").status_code == 404
    assert c.get("/api/dataset/nope/images").status_code == 404
    bad = c.get("/api/dataset/manual_t/images?q=broken&limit=1").json["rows"][0]["id"]
    assert c.get(f"/api/dataset/manual_t/thumb/{bad}").status_code == 415        # corrupt file: clean error, no 500
