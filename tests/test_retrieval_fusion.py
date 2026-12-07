import numpy as np, pandas as pd
from src import retrieval as RT, representations as R, evidence as E, fusion as F, scalability as S


def _store(ids, X, flip=None):
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return R.FeatureStore(np.array(ids), X.astype("float32"), None if flip is None else flip.astype("float32"))


def test_cross_scoring_fills_every_space_and_flags_retrieval():
    rng = np.random.default_rng(0)
    ids = [f"tr{i}" for i in range(50)] + [f"te{i}" for i in range(5)]
    man = pd.DataFrame(dict(image_id=ids, split=["train"] * 50 + ["test"] * 5))
    A = rng.normal(size=(55, 16)); B = rng.normal(size=(55, 16))
    A[50] = A[7] + .01; B[50] = B[7] + 2.0              # te0 is a near-copy of tr7 only in space A
    P = RT.build_candidates(man, {"a": _store(ids, A), "b": _store(ids, B)}, k=3, flip_tta=False, csls=True)
    assert P[["similarity_a", "similarity_b"]].notna().all().all()          # v8 left NaNs
    row = P[(P.query_id == "te0") & (P.neighbor_id == "tr7")].iloc[0]
    assert row.retrieved_a and row.similarity_a > .99
    assert "csls_a" in P and P.groupby("query_id").size().min() >= 3


def test_flip_tta_finds_mirrored_copy():
    rng = np.random.default_rng(1)
    T = rng.normal(size=(40, 32)); Q = rng.normal(size=(3, 32))
    ids = [f"tr{i}" for i in range(40)] + [f"te{i}" for i in range(3)]
    man = pd.DataFrame(dict(image_id=ids, split=["train"] * 40 + ["test"] * 3))
    X = np.vstack([T, Q]); Xf = X.copy(); Xf[40] = T[5]     # te0's *flipped* embedding equals tr5
    no = RT.build_candidates(man, {"m": _store(ids, X)}, k=1, flip_tta=False, csls=False)
    yes = RT.build_candidates(man, {"m": _store(ids, X, Xf)}, k=1, flip_tta=True, csls=False)
    assert yes[yes.query_id == "te0"].iloc[0].neighbor_id == "tr5" and yes[yes.query_id == "te0"].iloc[0].similarity_m > .99
    assert no[no.query_id == "te0"].iloc[0].neighbor_id != "tr5"


def test_single_model_evidence_is_pure_similarity():
    df = pd.DataFrame(dict(similarity_a=np.linspace(0, 1, 50), retrieved_a=True))
    s = E.score_candidates(df, ["a"])
    assert np.allclose(s.evidence_score, s.mean_similarity)


def test_learned_fusion_recovers_informative_model():
    rng = np.random.default_rng(2); n = 3000; y = rng.integers(0, 2, n)
    df = pd.DataFrame({"similarity_good": np.where(y, rng.normal(.8, .08, n), rng.normal(.4, .1, n)),
                       "similarity_noise": rng.normal(.5, .1, n)})
    f = F.LearnedFusion(["good", "noise"], "linear").fit(df, y)
    w = f.weights().set_index("feature").weight
    assert abs(w["similarity_good"]) > 5 * abs(w["similarity_noise"])


def test_ann_indexes_reach_reasonable_recall():
    df = S.benchmark(sizes=(4000,), dim=64, kinds=("flat", "hnsw", "ivf"), n_queries=100)
    r = df.set_index("index").recall_at_k
    assert r["flat"] == 1.0 and r["hnsw"] > .9 and r["ivf"] > .8
