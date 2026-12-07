import tempfile, time
from pathlib import Path
import pytest
from src import pipeline, report
from src.config import RunConfig


@pytest.fixture(scope="module")
def result():
    d = Path(tempfile.mkdtemp())
    cfg = RunConfig(demo=True, root=d, output_dir=d / "out",
                    extra=dict(demo_sizes=dict(n_train=900, n_val=250, n_test=300, natural_leaks=10)))
    res = pipeline.run(cfg, say=lambda s: None)
    res["_dir"] = d
    return res


def test_pipeline_detects_planted_leaks_on_held_out_test(result):
    d = result["detection"]["learned"]
    assert d["f1"] > .8 and d["auroc"] > .99 and d["ece"] < .02
    assert result["retrieval_recall"]["test"] > .95
    lo, hi = result["ci"]["f1"]; assert lo < d["f1"] < hi


def test_natural_leaks_recovered_and_mitigated_without_touching_train(result):
    nl = result["natural_leak_recall"]; assert nl["recall"] >= .8
    mit = result["mitigation"]; assert mit["removed"] > 0 and mit["after"]["train"] == mit["before"]["train"]
    assert not result["audited_manifest"].injected.any()
    assert set(result["verdict_counts"]) <= {"confirmed_duplicate", "confirmed_near_duplicate", "semantic_similarity", "unrelated", "unresolved"}


def test_threshold_is_calibrated_on_val_not_test(result):
    assert 0 < result["detection"]["learned"]["threshold"] < 1
    assert result["detection"]["learned"]["threshold"] != 0.97          # v8's unreachable default


def test_downstream_classifier_is_actually_trained_and_knn_inflates(result):
    s = result["sweep"]; knn = s[s.classifier == "knn"].sort_values("level")
    assert (s.acc_clean > 1 / 6 + .2).all()                             # v8's untrained head sat at chance
    assert knn.delta_mean.iloc[-1] > knn.delta_mean.iloc[0] > -0.01     # inflation grows with contamination
    assert knn.delta_mean.iloc[-1] > .02


def test_report_and_tables_written(result):
    p = report.build_report(result, result["_dir"] / "demo" / "images", result["_dir"] / "r.html")
    t = p.read_text(); assert "confirmed" in t and "data:image/png;base64" in t
    assert (result["_dir"] / "out" / "summary.json").exists()


def test_server_endpoints(result, monkeypatch):
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("srv", Path(__file__).resolve().parents[1] / "web" / "server.py")
    srv = importlib.util.module_from_spec(spec); sys.modules["srv"] = srv; spec.loader.exec_module(srv)
    monkeypatch.setattr(srv, "OUTPUT_DIR", result["_dir"] / "out")
    srv.STATE.update(res=result, image_root=result["_dir"] / "demo" / "images")
    c = srv.app.test_client()
    assert c.get("/api/health").json["version"] == "v9"
    pr = c.get("/api/pairs?limit=5").json; assert pr["count"] > 0 and "score" in pr["rows"][0]
    sw = c.get("/api/threshold-sweep").json["rows"]; assert len(sw) == 51 and {"precision", "recall", "f1"} <= set(sw[0])
    assert c.get("/api/groups").json["mitigation"]["leak_groups"] > 0
    assert c.get("/api/verified?verdict=confirmed_duplicate").json["count"] >= 1
    iid = pr["rows"][0]["query_id"]; assert c.get(f"/api/image/{iid}").status_code == 200
    assert c.get("/api/image/../../etc/passwd").status_code == 404
    job = srv.spawn("contamination", srv._contamination, {}); time.sleep(1)
    assert job.status == "done" and job.result["detection"]["f1"] > .8
