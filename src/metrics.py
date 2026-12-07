"""Detection metrics (paper Eq 8-10, 19-21), vectorised.

Pairs are unordered: (train_id, test_id) and (query_id, neighbor_id) match in
either orientation.
"""
from __future__ import annotations

from typing import Iterable, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _pair_key(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def ground_truth_pair_set(gt: pd.DataFrame, a_col: str = "train_id",
                          b_col: str = "test_id") -> Set[Tuple[str, str]]:
    return {_pair_key(a, b) for a, b in zip(gt[a_col], gt[b_col])}


def label_pairs(pairs: pd.DataFrame, gt_pairs: Set[Tuple[str, str]],
                id_cols=("query_id", "neighbor_id")) -> np.ndarray:
    return np.fromiter((1 if _pair_key(a, b) in gt_pairs else 0
                        for a, b in zip(pairs[id_cols[0]], pairs[id_cols[1]])),
                       dtype=np.int8, count=len(pairs))


def precision_recall_f1(flagged: pd.DataFrame, gt_pairs: Set[Tuple[str, str]],
                        id_cols=("query_id", "neighbor_id")) -> dict:
    fl = {_pair_key(a, b) for a, b in zip(flagged[id_cols[0]], flagged[id_cols[1]])}
    tp, fp, fn = len(fl & gt_pairs), len(fl - gt_pairs), len(gt_pairs - fl)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(true_positives=tp, false_positives=fp, false_negatives=fn,
                precision=p, recall=r, f1=f1, injected_pairs=len(gt_pairs))


def retrieval_recall(universe: pd.DataFrame, gt_pairs, id_cols=("query_id", "neighbor_id")) -> dict:
    cand = {_pair_key(a, b) for a, b in zip(universe[id_cols[0]], universe[id_cols[1]])}
    got = cand & gt_pairs
    return dict(injected_pairs=len(gt_pairs), retrieved_pairs=len(got),
                retrieval_recall=len(got) / len(gt_pairs) if gt_pairs else 0.0)


def ranking_metrics(scored: pd.DataFrame, gt_pairs, score_col="evidence_score",
                    id_cols=("query_id", "neighbor_id")) -> dict:
    y = label_pairs(scored, gt_pairs, id_cols)
    s = scored[score_col].fillna(0.0).to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        return dict(auroc=float("nan"), average_precision=float("nan"))
    return dict(auroc=float(roc_auc_score(y, s)),
                average_precision=float(average_precision_score(y, s)))


def best_f1_over_thresholds(scored: pd.DataFrame, gt_pairs, score_col="evidence_score",
                            id_cols=("query_id", "neighbor_id"), **_) -> dict:
    from .calibration import sweep, pick_threshold
    y = label_pairs(scored, gt_pairs, id_cols)
    curve = sweep(scored[score_col].fillna(0.0).to_numpy(), y, n_missed=len(gt_pairs) - int(y.sum()))
    b = pick_threshold(curve, "f1")
    return dict(threshold=b["threshold"], f1=b["f1"], precision=b["precision"], recall=b["recall"])


def recall_by(gt: pd.DataFrame, flagged: pd.DataFrame, by: str = "difficulty",
              id_cols=("query_id", "neighbor_id")) -> pd.DataFrame:
    """Recall of flagged pairs per ground-truth group (difficulty or transform)."""
    fl = {_pair_key(a, b) for a, b in zip(flagged[id_cols[0]], flagged[id_cols[1]])}
    hit = np.array([_pair_key(a, b) in fl for a, b in zip(gt["train_id"], gt["test_id"])])
    g = gt.assign(hit=hit).groupby(by)["hit"].agg(["sum", "count"])
    g["recall"] = g["sum"] / g["count"]
    return g.rename(columns={"sum": "found", "count": "injected"}).reset_index()
