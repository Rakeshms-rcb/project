"""Downstream impact of contamination (paper Sec III-N, Eq 18-19, 21).

v8 attached a randomly initialised linear head to ResNet-18 and never trained
it, so accuracy was chance and could not respond to leakage. v9 trains real
classifiers on frozen embeddings of the training split and evaluates them on
clean vs contaminated evaluation sets.

Three classifiers span memorisation capacity, which is the mechanism by which
leakage inflates accuracy:
    logreg  linear probe (lowest capacity)
    mlp     one hidden layer
    knn     1-nearest-neighbour (pure memorisation; the upper bound on inflation)

Experiments
  contamination_sweep   replace p% of the clean test set with leaked images
                        (label = source label) and report  ΔA = A_leaked - A_clean
                        over several seeds, per difficulty of the leak
  original_vs_audited   on the *real* dataset: accuracy on the original test set
                        vs the audited one, and on the removed (leaked) subset,
                        with bootstrap CIs — the paper's original/audited conditions
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from .config import CLASSIFIERS, CONTAMINATION_LEVELS
from .representations import FeatureStore
from .stats import bootstrap_ci, diff_ci, two_proportion_z


def fit_predict(kind: str, Xtr, ytr, Xte, seed: int = 0) -> np.ndarray:
    if kind == "logreg":
        clf = LogisticRegression(C=10.0, max_iter=300).fit(Xtr, ytr)
        return clf.predict(Xte)
    if kind == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=80,
                            random_state=seed).fit(Xtr, ytr)
        return clf.predict(Xte)
    if kind == "knn":
        import faiss
        ix = faiss.IndexFlatIP(Xtr.shape[1]); ix.add(np.ascontiguousarray(Xtr, "float32"))
        _, I = ix.search(np.ascontiguousarray(Xte, "float32"), 1)
        return np.asarray(ytr)[I[:, 0]]
    raise ValueError(kind)


def _split_frames(manifest: pd.DataFrame):
    inj = manifest["injected"].astype(bool) if "injected" in manifest else pd.Series(False, index=manifest.index)
    tr = manifest[(manifest.split == "train") & ~inj]
    te = manifest[(manifest.split == "test") & ~inj]
    pool = manifest[(manifest.split == "test") & inj]
    return tr, te, pool


def contamination_sweep(store: FeatureStore, manifest: pd.DataFrame,
                        levels: Iterable[float] = CONTAMINATION_LEVELS,
                        classifiers: Iterable[str] = CLASSIFIERS, seeds=(0, 1, 2),
                        gt: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    tr, te, pool = _split_frames(manifest)
    if pool.empty:
        raise ValueError("manifest has no injected test rows; run the injection stage first")
    Xtr, ytr = store.rows(tr["image_id"]), tr["class_id"].to_numpy()
    Xte, yte = store.rows(te["image_id"]), te["class_id"].to_numpy()
    Xp, yp = store.rows(pool["image_id"]), pool["class_id"].to_numpy()
    diff = None
    if gt is not None:
        diff = pool["image_id"].map(dict(zip(gt["test_id"], gt["difficulty"]))).fillna("unknown").to_numpy()
    rows = []
    Xall = np.vstack([Xte, Xp])
    for kind in classifiers:
        fitted = None                            # logreg / knn do not depend on the seed: fit once, reuse
        for seed in seeds:                       # model seed (mlp) — others deterministic
            clf_seed = seed
            if kind == "mlp" or fitted is None:
                fitted = fit_predict(kind, Xtr, ytr, Xall, clf_seed)
            pred_all = fitted
            ok_te = pred_all[:len(Xte)] == yte
            ok_pool = pred_all[len(Xte):] == yp
            clean = ok_te.mean()
            for lvl in levels:
                rng = np.random.default_rng(1000 * seed + int(lvl * 1000))
                n = min(int(round(lvl * len(Xte))), len(Xp))
                drop = rng.choice(len(Xte), n, replace=False)
                take = rng.choice(len(Xp), n, replace=False)
                keep = np.ones(len(Xte), bool); keep[drop] = False
                leaked = np.concatenate([ok_te[keep], ok_pool[take]]).mean()
                row = dict(classifier=kind, seed=seed, level=lvl, n_replaced=n,
                           acc_clean=clean, acc_leaked=leaked, delta=leaked - clean,
                           acc_on_leaked_items=ok_pool[take].mean() if n else np.nan)
                if diff is not None and n:
                    for dname in ("exact", "easy", "medium", "hard"):
                        sel = diff[take] == dname
                        row[f"acc_{dname}"] = ok_pool[take][sel].mean() if sel.any() else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_sweep(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["classifier", "level"])
    out = g.agg(acc_clean=("acc_clean", "mean"), acc_leaked=("acc_leaked", "mean"),
                delta_mean=("delta", "mean"), delta_std=("delta", "std"),
                n_seeds=("seed", "nunique")).reset_index()
    return out


def original_vs_audited(store: FeatureStore, original: pd.DataFrame, audited: pd.DataFrame,
                        classifiers: Iterable[str] = CLASSIFIERS, seed: int = 0) -> pd.DataFrame:
    """Real-data comparison. ``original``/``audited`` must contain natural rows only."""
    rows = []
    o_tr, o_te = original[original.split == "train"], original[original.split == "test"]
    a_tr, a_te = audited[audited.split == "train"], audited[audited.split == "test"]
    removed = o_te[~o_te["image_id"].isin(set(a_te["image_id"]))]
    for kind in classifiers:
        pred_o = fit_predict(kind, store.rows(o_tr["image_id"]), o_tr["class_id"].to_numpy(),
                             store.rows(o_te["image_id"]), seed)
        ok_o = pd.Series(pred_o == o_te["class_id"].to_numpy(), index=o_te["image_id"].to_numpy())
        if set(a_tr["image_id"]) == set(o_tr["image_id"]):
            ok_a = ok_o[a_te["image_id"].to_numpy()]
        else:                                    # training set changed -> refit
            pred_a = fit_predict(kind, store.rows(a_tr["image_id"]), a_tr["class_id"].to_numpy(),
                                 store.rows(a_te["image_id"]), seed)
            ok_a = pd.Series(pred_a == a_te["class_id"].to_numpy(), index=a_te["image_id"].to_numpy())
        ok_rem = ok_o[removed["image_id"].to_numpy()] if len(removed) else pd.Series(dtype=bool)
        d, (lo, hi) = diff_ci(ok_o.to_numpy(), ok_a.to_numpy())
        z, p = two_proportion_z(ok_o.to_numpy(), ok_a.to_numpy())
        rows.append(dict(classifier=kind, acc_original=ok_o.mean(), acc_audited=ok_a.mean(),
                         delta=d, delta_ci_low=lo, delta_ci_high=hi, p_value=p,
                         n_original=len(ok_o), n_audited=len(ok_a), n_removed=len(removed),
                         acc_on_removed=ok_rem.mean() if len(ok_rem) else np.nan))
    return pd.DataFrame(rows)


def pick_backbone(stores: Dict[str, FeatureStore], preferred: Optional[str] = None) -> str:
    if preferred and preferred in stores:
        return preferred
    for m in ("clip", "dinov2", "vit", "resnet", "convnext", "handcrafted"):
        if m in stores:
            return m
    return next(iter(stores))
