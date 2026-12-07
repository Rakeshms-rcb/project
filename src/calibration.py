"""Threshold calibration and probability calibration (paper Sec III-J).

``sweep`` evaluates *every* distinct score as a threshold in one sort+cumsum
(v8 re-filtered the whole table at each of 200 thresholds with iterrows).
``n_missed`` counts ground-truth positives that never entered the candidate
table: they are false negatives at every threshold, so recall is measured
against the full injected set, not just the retrieved part.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def sweep(scores: np.ndarray, y: np.ndarray, n_missed: int = 0) -> pd.DataFrame:
    scores = np.asarray(scores, float); y = np.asarray(y, int)
    order = np.argsort(-scores, kind="stable")
    s, yy = scores[order], y[order]
    tp = np.cumsum(yy); fp = np.cumsum(1 - yy)
    last = np.r_[s[1:] != s[:-1], True]                  # one row per distinct threshold
    tp, fp, s = tp[last], fp[last], s[last]
    P = int(y.sum()) + n_missed
    N = int((1 - y).sum())
    prec = np.divide(tp, tp + fp, out=np.zeros_like(s), where=(tp + fp) > 0)
    rec = tp / P if P else np.zeros_like(s)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(s), where=(prec + rec) > 0)
    return pd.DataFrame(dict(threshold=s, flagged=tp + fp, tp=tp, fp=fp, fn=P - tp,
                             precision=prec, recall=rec, f1=f1,
                             fpr=fp / N if N else np.zeros_like(s)))


def pick_threshold(curve: pd.DataFrame, strategy: str = "f1", target: float = 0.95) -> dict:
    """strategy: ``f1`` | ``precision`` (max recall s.t. precision >= target)
    | ``recall`` (max precision s.t. recall >= target)."""
    if curve.empty:
        return dict(threshold=1.0, precision=0.0, recall=0.0, f1=0.0)
    if strategy == "f1":
        row = curve.loc[curve["f1"].idxmax()]
    elif strategy == "precision":
        ok = curve[curve["precision"] >= target]
        row = ok.loc[ok["recall"].idxmax()] if len(ok) else curve.loc[curve["precision"].idxmax()]
    elif strategy == "recall":
        ok = curve[curve["recall"] >= target]
        row = ok.loc[ok["precision"].idxmax()] if len(ok) else curve.loc[curve["recall"].idxmax()]
    else:
        raise ValueError(strategy)
    return {k: float(row[k]) for k in ("threshold", "precision", "recall", "f1")}


def at_threshold(scores, y, tau, n_missed=0) -> dict:
    scores = np.asarray(scores); y = np.asarray(y)
    f = scores >= tau
    tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum())
    fn = int(((~f) & (y == 1)).sum()) + n_missed
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r,
                f1=2 * p * r / (p + r) if p + r else 0.0)


def bootstrap_metrics(scores, y, tau, groups, n_boot=300, seed=0, n_missed=0) -> dict:
    """95% CIs by resampling *query groups* (pairs of one query are not independent)."""
    rng = np.random.default_rng(seed)
    scores, y, groups = np.asarray(scores), np.asarray(y), np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    res = {"precision": [], "recall": [], "f1": []}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ix = np.concatenate([members[g] for g in pick])
        m = at_threshold(scores[ix], y[ix], tau, n_missed)
        for k in res:
            res[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}


# ------------------------------------------------- probability calibration
def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    ix = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = ix == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def reliability_table(p, y, bins: int = 10) -> pd.DataFrame:
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    ix = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = [dict(bin=b, lo=edges[b], hi=edges[b + 1], n=int((ix == b).sum()),
                 mean_pred=float(p[ix == b].mean()), frac_pos=float(y[ix == b].mean()))
            for b in range(bins) if (ix == b).any()]
    return pd.DataFrame(rows)


def prior_shift(p, pi_train: float, pi_target: float):
    """Re-weight probabilities fitted at positive rate pi_train to pi_target."""
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    odds = p / (1 - p) * (pi_target / (1 - pi_target)) / (pi_train / (1 - pi_train))
    return odds / (1 + odds)
