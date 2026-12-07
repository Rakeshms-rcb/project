"""Every contaminated image is listed (no sampling), the raw dataset can be viewed before any audit."""
import importlib.util
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import pytest

from src import contaminated as CT, pipeline
from src.config import RunConfig

ROOT = Path(__file__).resolve().parents[1]
SIZES = dict(n_train=700, n_val=200, n_test=260, natural_leaks=12)


@pytest.fixture(scope="module")
def audit():
    d = Path(tempfile.mkdtemp())
    cfg = RunConfig(demo=True, root=d, output_dir=d / "out", extra=dict(demo_sizes=SIZES), downstream=False)
    res = pipeline.run(cfg, say=lambda s: None)
    res["_dir"] = d
    return res


def _server(monkeypatch, data_dir, out_dir):
    spec = importlib.util.spec_from_file_location("srv_c", ROOT / "web" / "server.py")
    srv = importlib.util.module_from_spec(spec); sys.modules["srv_c"] = srv; spec.loader.exec_module(srv)
    monkeypatch.setattr(srv, "DATA_DIR", Path(data_dir)); monkeypatch.setattr(srv, "OUTPUT_DIR", Path(out_dir))
    srv.STATE.clear(); srv.STATE.update(res=None, image_root=None)
    return srv


# ------------------------------------------------------------------ tables
def test_pairs_are_cross_split_natural_and_evaluation_side_first(audit):
    P = CT.contaminated_pairs(audit, "confirmed")
    assert len(P) > 0
    pr = {"train": 0, "val": 1, "test": 2}
    assert (P.eval_split != P.source_split).all()
    assert (P.eval_split.map(pr) > P.source_split.map(pr)).all()
    injected = set(audit["manifest_all"].loc[audit["manifest_all"].injected.astype(bool), "image_id"])
    assert not (set(P.eval_id) | set(P.source_id)) & injected
    assert P.verdict.isin(CT.CONFIRMED).all()
    assert not P.duplicated(["eval_id", "source_id"]).any()


def test_every_confirmed_cross_split_pair_is_listed_nothing_capped(audit):
    man = audit["manifest"].set_index("image_id")["split"]
    c = audit["confirmed"]
    expect = {tuple(sorted((a, b))) for a, b in zip(c.query_id, c.neighbor_id)
              if a in man.index and b in man.index and man[a] != man[b]}
    P = CT.contaminated_pairs(audit, "confirmed")
    assert {tuple(sorted(x)) for x in zip(P.eval_id, P.source_id)} == expect
    I = CT.contaminated_images(audit, "confirmed", pairs=P)
    assert set(I.image_id) == set(P.eval_id) | set(P.source_id)          # both sides, every one
    assert I.image_id.is_unique and (I.n_partners >= 1).all()


def test_scopes_nest_and_roles_and_mitigation_agree(audit):
    conf, rev, allp = (CT.contaminated_pairs(audit, s) for s in CT.SCOPES)
    key = lambda df: set(zip(df.eval_id, df.source_id))
    assert key(conf) <= key(allp) and key(rev) <= key(allp)
    I = CT.contaminated_images(audit, "confirmed")
    assert set(I.role) <= {"evaluation", "source"} and (I.role == "evaluation").any()
    assert I.group_id.notna().all()                                       # confirmed images all sit in a leak group
    mit = audit["mitigation"]
    assert int((I.audit_action == "removed").sum()) == mit["removed"]
    if mit["strategy"] == "drop_eval":
        assert (I[I.role == "source"].audit_action == "kept").all() or (I[(I.role == "source")].split == "train").all()


def test_save_and_reload_after_restart(audit):
    out = audit["_dir"] / "out"
    for f in ("contaminated_pairs.csv", "contaminated_images.csv", "last_audit.json"):
        assert (out / f).exists(), f
    saved = CT.load_saved(out)
    assert saved is not None
    res2, root = saved
    assert root.is_dir()
    a, b = CT.contaminated_pairs(audit, "confirmed"), CT.contaminated_pairs(res2, "confirmed")
    assert set(zip(a.eval_id, a.source_id)) == set(zip(b.eval_id, b.source_id))
    assert len(CT.contaminated_images(res2, "confirmed")) == len(CT.contaminated_images(audit, "confirmed"))
    csv = pd.read_csv(out / "contaminated_images.csv")
    assert len(csv) == len(CT.contaminated_images(audit, "all"))          # the file lists every one


# ----------------------------------------------------------------- server
def test_server_pages_deliver_everything_and_serve_images(audit, monkeypatch):
    srv = _server(monkeypatch, audit["_dir"], audit["_dir"] / "out")
    srv.STATE.update(res=audit, image_root=audit["_dir"] / "demo" / "images")
    c = srv.app.test_client()
    full = c.get("/api/audit/contaminated?view=images&scope=confirmed&limit=5000").json
    n = full["total"]; assert n == len(CT.contaminated_images(audit, "confirmed")) and len(full["rows"]) == n
    got, off = [], 0
    while off < n:                                                          # tiny pages reassemble to the same set
        pg = c.get(f"/api/audit/contaminated?view=images&scope=confirmed&limit=7&offset={off}").json
        got += pg["rows"]; off += 7
    assert [r["image_id"] for r in got] == [r["image_id"] for r in full["rows"]]
    assert {"confirmed", "review", "all"} <= set(full["counts"])
    ev = c.get("/api/audit/contaminated?view=images&role=evaluation").json
    assert ev["total"] == full["counts"]["confirmed"]["evaluation_images"]
    pairs = c.get("/api/audit/contaminated?view=pairs&limit=5000").json
    assert pairs["total"] == full["counts"]["confirmed"]["pairs"] == len(pairs["rows"])
    one = full["rows"][0]["image_id"]
    r = c.get(f"/api/audit/thumb/{one}?size=160"); assert r.status_code == 200 and r.mimetype.startswith("image/")
    assert c.get(f"/api/audit/original/{one}").status_code == 200
    assert c.get("/api/audit/thumb/nope").status_code == 404
    assert c.get("/api/audit/contaminated?scope=bogus").status_code == 400
    assert c.get("/api/download/contaminated_images.csv").status_code == 200


def test_server_reloads_last_audit_from_disk_and_409_without_one(audit, monkeypatch, tmp_path):
    srv = _server(monkeypatch, tmp_path, tmp_path / "empty_out")
    assert srv.app.test_client().get("/api/audit/contaminated").status_code == 409
    srv = _server(monkeypatch, audit["_dir"], audit["_dir"] / "out")          # nothing in memory: read outputs/
    j = srv.app.test_client().get("/api/audit/contaminated?limit=5000").json
    assert j["total"] == len(CT.contaminated_images(audit, "confirmed"))


# --------------------------------------------- raw dataset before any audit
def test_prepare_dataset_makes_raw_images_available_without_running_the_audit():
    d = Path(tempfile.mkdtemp())
    cfg = RunConfig(demo=True, root=d, output_dir=d / "out", extra=dict(demo_sizes=SIZES))
    nat, root, data_dir = pipeline.prepare_dataset(cfg)
    assert len(nat) > 0 and not nat.injected.astype(bool).any()
    assert (data_dir / "manifest.csv").exists() and not (d / "out").exists()      # no audit artefacts
    assert all((root / p).exists() for p in nat.file_path.head(50))


def test_browser_can_page_every_raw_image_before_the_audit(monkeypatch):
    d = Path(tempfile.mkdtemp())
    cfg = RunConfig(demo=True, root=d, output_dir=d / "out", extra=dict(demo_sizes=SIZES))
    nat, _, _ = pipeline.prepare_dataset(cfg)
    srv = _server(monkeypatch, d, d / "out")
    c = srv.app.test_client()
    j = c.get("/api/dataset/demo/images?limit=2000").json                     # server cap is 2000 per page
    assert j["total"] == len(nat) and len(j["rows"]) == min(2000, len(nat))
    got, off = [], 0
    while off < j["total"]:                                                   # what the browser's auto-load does
        got += c.get(f"/api/dataset/demo/images?limit=1000&offset={off}").json["rows"]; off += 1000
    assert len(got) == len(nat) and len({r["id"] for r in got}) == len(nat)
    assert c.post("/api/dataset/manual_x/prepare").status_code == 400


def test_prepare_endpoint_runs_as_a_job(monkeypatch):
    d = Path(tempfile.mkdtemp())
    srv = _server(monkeypatch, d, d / "out")
    monkeypatch.setattr(srv.pipeline, "prepare_dataset",
                        lambda cfg: (pd.DataFrame({"split": ["train", "test"]}), d, d))
    c = srv.app.test_client()
    jid = c.post("/api/dataset/cifar10/prepare").json["job_id"]
    for _ in range(50):
        job = c.get(f"/api/job/{jid}").json
        if job["status"] != "running" and job["status"] != "queued":
            break
        time.sleep(0.1)
    assert job["status"] == "done" and job["result"]["images"] == 2
