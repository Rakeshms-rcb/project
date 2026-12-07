import numpy as np, pandas as pd
from src import calibration as CA, mitigation as MI


def test_sweep_matches_bruteforce():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400); s = np.where(y == 1, rng.normal(.7, .2, 400), rng.normal(.4, .2, 400))
    c = CA.sweep(s, y, n_missed=5)
    for t in c.threshold.sample(8, random_state=1):
        m = CA.at_threshold(s, y, t, 5)
        r = c[c.threshold == t].iloc[0]
        assert (r.tp, r.fp, r.fn) == (m["tp"], m["fp"], m["fn"])
        assert abs(r.f1 - m["f1"]) < 1e-9


def test_precision_constrained_threshold():
    s = np.array([.9, .8, .7, .6, .5, .4]); y = np.array([1, 1, 1, 0, 1, 0])
    t = CA.pick_threshold(CA.sweep(s, y), "precision", 1.0)
    assert t["precision"] == 1.0 and t["threshold"] == 0.7


def test_ece_zero_for_perfectly_calibrated():
    rng = np.random.default_rng(1); p = rng.uniform(0, 1, 50000); y = (rng.uniform(0, 1, 50000) < p).astype(int)
    assert CA.ece(p, y) < 0.02
    assert CA.ece(np.ones(1000), np.zeros(1000)) == 1.0


def _manifest():
    rows = [("tr1", "train"), ("tr2", "train"), ("va1", "val"), ("te1", "test"), ("te2", "test"), ("te3", "test")]
    return pd.DataFrame([dict(image_id=i, file_path=i, split=s, class_id=0, class_name="c") for i, s in rows])


def test_groups_are_transitive_and_strategies():
    m = _manifest()
    conf = pd.DataFrame({"query_id": ["te1", "te2"], "neighbor_id": ["tr1", "te1"]})   # tr1 ~ te1 ~ te2
    g = MI.leak_groups(conf, m)
    assert len(g) == 1 and g.iloc[0]["size"] == 3 and g.iloc[0].home_split == "train"
    a, s = MI.apply_mitigation(m, g, "drop_eval"); assert set(a.image_id) == {"tr1", "tr2", "va1", "te3"}
    a, s = MI.apply_mitigation(m, g, "drop_train"); assert "tr1" not in set(a.image_id) and {"te1", "te2"} <= set(a.image_id)
    a, s = MI.apply_mitigation(m, g, "regroup"); assert s["moved"] == 2 and (a.split == "train").sum() == 4
    a, s = MI.apply_mitigation(m, g, "drop_both"); assert s["removed"] == 3
