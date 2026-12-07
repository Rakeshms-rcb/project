"""v9.5: candidate pairs show the RAW original next to the PROCESSED image - display only.

The audit must keep running on the processed images alone: the raw files are never read by hashing,
feature extraction, retrieval or verification.
"""
import importlib.util
import io
import pickle
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import dataset as D, pairview, pipeline, rawimages as RI
from src.config import RunConfig

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ helpers
def _rand_img(rng, size):
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def _fake_imagenet(raw: Path, n_cls=3, n_train=8, n_val=4):
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("val", n_val)):
        for c in range(n_cls):
            d = raw / split / f"n0000{c}"
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                _rand_img(rng, (500, 375)).save(d / f"img_{i}.JPEG", quality=90)


# ------------------------------------------------- raw reference is recorded
def test_large_dataset_records_raw_file_and_shows_original_size(tmp_path):
    raw = tmp_path / "imagenet" / "raw"
    _fake_imagenet(raw)
    out = tmp_path / "imagenet"
    man = D.prepare_imagenet(tmp_path, out, val_size=5, seed=1, train_per_class=6, test_per_class=3, max_classes=3,
                             max_side=128)
    assert (man.raw_ref.map(RI.kind_of) == "file").all()
    rs = RI.RawResolver(out, out / "images")
    row = man.iloc[0]
    d = rs.describe(row.raw_ref, out / "images" / row.file_path)
    assert d["available"] and d["raw_size"] == [500, 375]            # the original, not the downscaled copy
    assert max(d["processed_size"]) == 128 and "Resized" in d["relation"]
    assert rs.open(row.raw_ref).size == (500, 375)


def test_resolver_never_leaves_the_raw_root(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    (tmp_path / "secret.png").write_bytes(b"x")
    RI.write_sidecar(tmp_path, root=raw)
    rs = RI.RawResolver(tmp_path)
    assert rs.open("file:../secret.png") is None and not rs.available("file:../secret.png")


def test_cifar_originals_are_read_from_the_official_batches(tmp_path):
    rng = np.random.default_rng(1)
    base = tmp_path / "cifar-10-batches-py"; base.mkdir()
    arrs = {}
    for fn in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        a = rng.integers(0, 255, (4, 3, 32, 32), dtype=np.uint8)
        arrs[fn] = a
        with open(base / fn, "wb") as f:
            pickle.dump({"data": a.reshape(4, -1), "labels": [0] * 4}, f)
    out = tmp_path / "cifar10"; out.mkdir()
    RI.write_sidecar(out, torchvision_root=tmp_path)
    rs = RI.RawResolver(out)
    # row 5 of the train set lives in data_batch_2, row 1 of test in test_batch
    got = np.asarray(rs.open("cifar10:train:5"))
    assert np.array_equal(got, arrs["data_batch_2"][1].transpose(1, 2, 0))
    assert np.array_equal(np.asarray(rs.open("cifar10:test:1")), arrs["test_batch"][1].transpose(1, 2, 0))
    assert rs.open("cifar10:train:999") is None                           # out of range -> unavailable, no crash
    # manifests written before v9.5 are upgraded from the ids
    m = pd.DataFrame(dict(image_id=["train_000005", "val_000002", "test_000001"], injected=[False] * 3))
    assert RI.derive_legacy_cifar_refs(m, "cifar10") == ["cifar10:train:5", "cifar10:train:2", "cifar10:test:1"]


def test_old_manifest_without_raw_ref_still_loads(tmp_path):
    m = pd.DataFrame(dict(image_id=["train_0"], file_path=["a.png"], split=["train"], class_id=[0], class_name=["c"]))
    m.to_csv(tmp_path / "manifest.csv", index=False)
    assert D.load_manifest(tmp_path / "manifest.csv")["raw_ref"].tolist() == [""]


# ------------------------------------- folder dataset with a raw/ mirror + audit
@pytest.fixture(scope="module")
def folder_audit():
    base = Path(tempfile.mkdtemp())
    ds, raw = base / "ds", base / "ds" / "raw"
    rng, py = np.random.default_rng(3), random.Random(3)
    train = []
    for split, n in (("train", 90), ("val", 20), ("test", 30)):
        for i in range(n):
            c = f"c{i % 3}"
            img = D._procedural_image(rng, i % 3)
            p = ds / split / c / f"{split}_{i}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            img.save(p)
            if split == "train":
                train.append((img, c))
            big = img.resize((256, 256), Image.BICUBIC)               # the "raw" original: larger, jpeg
            q = raw / split / c / f"{split}_{i}.jpg"
            q.parent.mkdir(parents=True, exist_ok=True)
            big.save(q, quality=95)
    for k, (img, c) in enumerate(py.sample(train, 6)):                # natural leaks: exact copies in test
        p = ds / "test" / c / f"leak_{k}.png"
        img.save(p)
        q = raw / "test" / c / f"leak_{k}.jpg"
        img.resize((256, 256), Image.BICUBIC).save(q, quality=95)
    cfg = RunConfig(dataset="folder", demo=True, root=base / "root", output_dir=base / "out",
                    extra=dict(folder=str(ds)), downstream=False)
    res = pipeline.run(cfg, say=lambda s: None)
    return dict(res=res, base=base, ds=ds, raw=raw, cfg=cfg)


def test_manifest_points_each_image_to_its_raw_mirror(folder_audit):
    man = folder_audit["res"]["manifest"]
    assert (man.raw_ref.map(RI.kind_of) == "file").all()
    rs = RI.RawResolver(folder_audit["ds"])
    r = man.iloc[0]
    assert rs.open(r.raw_ref).size == (256, 256)                      # raw is the big jpg, processed the small png
    assert Path(folder_audit["res"]["image_root"]) == folder_audit["ds"]


def test_audit_never_reads_raw_images(folder_audit, monkeypatch):
    """Same audit with every raw file corrupted AND the resolver made to explode: identical result."""
    import shutil
    base = folder_audit["res"]
    twin = folder_audit["base"] / "ds_corrupt_raw"                    # identical dataset, raw files destroyed
    shutil.copytree(folder_audit["ds"], twin)
    for f in (twin / "raw").rglob("*.jpg"):
        f.write_bytes(b"not an image")

    def boom(*a, **k):
        raise AssertionError("the pipeline touched a raw image")
    for name in ("open", "describe", "available", "_file_path"):
        monkeypatch.setattr(RI.RawResolver, name, boom)
    cfg = folder_audit["cfg"]
    cfg2 = RunConfig(dataset="folder", demo=True, root=cfg.root, output_dir=Path(cfg.output_dir) / "again",
                     extra=dict(folder=str(twin)), downstream=False)
    again = pipeline.run(cfg2, say=lambda s: None)
    key = lambda r: sorted(zip(r["flagged"].query_id, r["flagged"].neighbor_id))
    assert key(again) == key(base) and len(key(base)) > 0
    assert again["verdict_counts"] == base["verdict_counts"]
    np.testing.assert_allclose(again["candidates"].score.to_numpy(), base["candidates"].score.to_numpy())


# --------------------------------------------------------- candidate table + server
def test_candidate_table_is_natural_only_with_verdicts(folder_audit):
    T = pairview.build_table(folder_audit["res"])
    inj = set(folder_audit["res"]["manifest_all"].loc[lambda m: m.injected.astype(bool), "image_id"])
    assert len(T) and not (set(T.query_id) | set(T.neighbor_id)) & inj
    assert T.score.is_monotonic_decreasing
    assert set(T.query_raw_kind) == {"file"}
    c = pairview.counts(T)
    assert c["flagged"] >= c["confirmed"] > 0 and c["all"] == len(T)
    assert len(pairview.select(T, "flagged")) == c["flagged"]
    assert pairview.select(T, "confirmed").verdict.str.startswith("confirmed").all()


def _server(monkeypatch, data_dir, out_dir):
    spec = importlib.util.spec_from_file_location("srv_raw", ROOT / "web" / "server.py")
    srv = importlib.util.module_from_spec(spec); sys.modules["srv_raw"] = srv; spec.loader.exec_module(srv)
    monkeypatch.setattr(srv, "DATA_DIR", Path(data_dir)); monkeypatch.setattr(srv, "OUTPUT_DIR", Path(out_dir))
    srv.STATE.clear(); srv.STATE.update(res=None, image_root=None)
    return srv


def test_endpoints_serve_processed_and_raw_for_a_pair(folder_audit, monkeypatch):
    A = folder_audit
    empty = _server(monkeypatch, A["base"] / "root", A["base"] / "empty_out")
    assert empty.app.test_client().get("/api/audit/candidates").status_code == 409   # no audit yet
    assert empty.app.test_client().get("/api/audit/raw/x").status_code == 409
    srv = _server(monkeypatch, A["base"] / "root", A["base"] / "out")
    c = srv.app.test_client()
    res = A["res"]
    srv.STATE.update(res=res, image_root=Path(res["image_root"]), dataset_key="folder")
    j = c.get("/api/audit/candidates?scope=confirmed&limit=5").get_json()
    assert j["total"] > 0 and len(j["rows"]) <= 5 and j["raw_kinds"] == {"file": len(res["manifest"])}
    p = j["rows"][0]
    assert p["verdict"].startswith("confirmed") and p["query_raw_kind"] == "file"
    # processed image (what the audit used) and raw original (display only) are different files
    proc = c.get(f"/api/audit/original/{p['query_id']}")
    raw = c.get(f"/api/audit/raw/{p['query_id']}")
    assert proc.status_code == 200 and raw.status_code == 200
    assert Image.open(io.BytesIO(proc.data)).size != Image.open(io.BytesIO(raw.data)).size
    assert Image.open(io.BytesIO(c.get(f"/api/audit/raw/{p['query_id']}?size=64").data)).size[0] <= 64
    d = c.get(f"/api/audit/pair?query={p['query_id']}&neighbor={p['neighbor_id']}").get_json()
    for role in ("query", "neighbor"):
        r = d["images"][role]["raw"]
        assert r["available"] and r["raw_size"] == [256, 256] and "Resized" in r["relation"]
    assert c.get("/api/audit/pair?query=nope&neighbor=nope").status_code == 404
    assert c.get("/api/audit/raw/does_not_exist").status_code == 404


def test_missing_raw_is_reported_not_crashing(folder_audit, monkeypatch, tmp_path):
    A = folder_audit
    srv = _server(monkeypatch, A["base"] / "root", A["base"] / "out")
    res = dict(A["res"])
    man = res["manifest"].copy(); man.loc[:, "raw_ref"] = ""           # e.g. a dataset prepared without originals
    res["manifest"] = man
    srv.STATE.update(res=res, image_root=Path(res["image_root"]), dataset_key="folder")
    c = srv.app.test_client()
    p = c.get("/api/audit/candidates?limit=1").get_json()["rows"][0]
    assert p["query_raw_kind"] == "none"
    assert c.get(f"/api/audit/raw/{p['query_id']}").status_code == 404
    d = c.get(f"/api/audit/pair?query={p['query_id']}&neighbor={p['neighbor_id']}").get_json()
    assert d["images"]["query"]["raw"]["available"] is False
    assert c.get(f"/api/audit/thumb/{p['query_id']}").status_code == 200   # processed side is unaffected


def test_candidates_survive_a_server_restart(folder_audit, monkeypatch):
    A = folder_audit
    srv = _server(monkeypatch, A["base"] / "root", A["base"] / "out")  # fresh STATE: reloaded from outputs/
    c = srv.app.test_client()
    j = c.get("/api/audit/candidates?scope=all&limit=3").get_json()
    assert j["total"] == len(pairview.build_table(A["res"])) and j["rows"]
    assert c.get(f"/api/audit/raw/{j['rows'][0]['query_id']}").status_code == 200


def test_report_shows_raw_next_to_processed(folder_audit):
    from src import report
    out = Path(folder_audit["base"]) / "report.html"
    res = folder_audit["res"]
    report.build_report(res, Path(res["image_root"]), out)
    assert "raw original" in out.read_text(encoding="utf-8")
