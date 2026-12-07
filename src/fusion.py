"""Learned multi-representation fusion (paper Eq 6 / Eq 16, "weights from validation").

Three modes
  linear   logistic regression on the per-model similarities only — i.e. the
           paper's L_ij = sum_m w_m S_ij^(m) with w fitted instead of assumed
  logreg   adds CSLS, retrieval rank, support and hash distances
  gbm      gradient-boosted trees on the same features (captures interactions,
           e.g. "CLIP high but ResNet low => semantic, not copy")

Output is a *probability* that a pair is a planted leak, calibrated with
Platt/isotonic scaling, so ``evidence`` means something: 0.9 is ~90% likely.
Fitted on the validation split only; the test split is never seen.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def feature_columns(df: pd.DataFrame, models: List[str], mode: str) -> List[str]:
    sims = [f"similarity_{m}" for m in models]
    if mode == "linear":
        return sims
    cols = list(sims)
    for m in models:
        for c in (f"csls_{m}", f"rank_{m}", f"retrieved_{m}"):
            if c in df.columns:
                cols.append(c)
    cols += [c for c in ("hash_min", "hash_votes", "phash_dist", "dhash_dist", "ahash_dist")
             if c in df.columns]
    return cols


def design_matrix(df: pd.DataFrame, models: List[str], cols: List[str]) -> np.ndarray:
    X = df[cols].copy()
    for m in models:
        if f"rank_{m}" in X:
            X[f"rank_{m}"] = np.log1p(X[f"rank_{m}"])
    X["_n"] = np.sum([df[f"retrieved_{m}"].astype(float) for m in models if f"retrieved_{m}" in df], axis=0) \
        if any(f"retrieved_{m}" in df for m in models) else 0.0
    S = df[[f"similarity_{m}" for m in models]].to_numpy()
    X["_max"], X["_min"], X["_spread"] = S.max(1), S.min(1), S.max(1) - S.min(1)
    return X.astype(float).to_numpy()


class LearnedFusion:
    def __init__(self, models: List[str], mode: str = "logreg", seed: int = 0):
        self.models, self.mode, self.seed = list(models), mode, seed
        self.cols: List[str] = []
        self.scaler = StandardScaler()
        self.clf = None
        self.prevalence = None

    def _extra(self, mode):  # linear mode must use only the sims
        return mode != "linear"

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "LearnedFusion":
        self.cols = feature_columns(df, self.models, self.mode)
        X = self._X(df)
        y = np.asarray(y).astype(int)
        self.prevalence = float(y.mean())
        Xs = self.scaler.fit_transform(X)
        if self.mode in ("linear", "logreg"):
            self.clf = LogisticRegression(C=2.0, max_iter=2000)
        else:
            from sklearn.calibration import CalibratedClassifierCV
            base = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08,
                                                  max_iter=200, random_state=self.seed)
            n_pos = int(y.sum())
            self.clf = CalibratedClassifierCV(base, method="isotonic", cv=max(2, min(3, n_pos))) \
                if n_pos >= 6 else base
        self.clf.fit(Xs, y)
        return self

    def _X(self, df):
        X = design_matrix(df, self.models, self.cols)
        n_base = len(self.cols)
        return X if self._extra(self.mode) else X[:, :n_base]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(self._X(df)))[:, 1]

    def weights(self) -> Optional[pd.DataFrame]:
        """Standardised coefficients (linear/logreg) — the learned w_m of Eq 6."""
        if not hasattr(self.clf, "coef_"):
            return None
        names = list(self.cols) + ([] if not self._extra(self.mode) else ["support", "max_sim", "min_sim", "spread"])
        w = pd.DataFrame({"feature": names, "weight": self.clf.coef_[0]})
        sims = w[w.feature.str.startswith("similarity_")]
        w["share_of_similarity_weight"] = np.where(
            w.feature.str.startswith("similarity_"),
            w.weight / sims.weight.abs().sum() if sims.weight.abs().sum() else 0, np.nan)
        return w

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "LearnedFusion":
        with open(path, "rb") as f:
            return pickle.load(f)
