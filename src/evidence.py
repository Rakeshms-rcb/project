"""Heuristic multi-model evidence fusion (paper Eq 11-17).

Works on the v9 candidate table (every pair cross-scored in every space, with
``retrieved_<m>`` flags) and still accepts v8 tables (NaN = not retrieved).
Single-model configurations are scored on similarity alone: with one model the
agreement term is the constant 1 and would only shift thresholds.
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd

from .config import (PERCENTILE_LOW, PERCENTILE_HIGH, SIM_WEIGHT,
                     AGREEMENT_WEIGHT, EVIDENCE_BANDS)


def _models(models) -> List[str]:
    return list(models)


def percentile_normalize(merged: pd.DataFrame, models: Iterable[str]) -> pd.DataFrame:
    out = merged.copy()
    for m in _models(models):
        col = f"similarity_{m}"
        if col not in out.columns:
            continue
        v = out[col].dropna()
        if v.empty:
            out[f"norm_{m}"] = np.nan
            continue
        lo, hi = np.percentile(v, PERCENTILE_LOW), np.percentile(v, PERCENTILE_HIGH)
        out[f"norm_{m}"] = ((out[col] - lo) / ((hi - lo) if hi > lo else 1.0)).clip(0.0, 1.0)
    return out


def compute_support_and_agreement(df: pd.DataFrame, models: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    ms = [m for m in _models(models) if f"similarity_{m}" in out.columns]
    flags = [(out[f"retrieved_{m}"].astype(bool) if f"retrieved_{m}" in out.columns
              else out[f"similarity_{m}"].notna()) for m in ms]
    out["model_support"] = np.sum(flags, axis=0).astype(int)            # Eq 11
    out["agreement"] = out["model_support"] / max(1, len(ms))           # Eq 13
    return out


def compute_mean_similarity(df: pd.DataFrame, models: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    cols = [f"norm_{m}" for m in _models(models) if f"norm_{m}" in out.columns]
    out["mean_similarity"] = out[cols].mean(axis=1, skipna=True)         # Eq 15
    return out


def compute_evidence_score(df: pd.DataFrame, n_models: int = 3,
                           sim_weight: float = SIM_WEIGHT,
                           agreement_weight: float = AGREEMENT_WEIGHT) -> pd.DataFrame:
    out = df.copy()
    ms = out["mean_similarity"].fillna(0.0)
    out["evidence_score"] = ms if n_models == 1 else (
        sim_weight * ms + agreement_weight * out["agreement"])           # Eq 16
    return out


def assign_band(score: float) -> str:
    for name, lo, hi in EVIDENCE_BANDS:
        if lo <= score < hi:
            return name
    return "low"


def assign_evidence_bands(df: pd.DataFrame, col: str = "evidence_score") -> pd.DataFrame:
    out = df.copy()
    out["evidence_band"] = out[col].apply(assign_band)                   # Eq 17
    return out


def score_candidates(merged: pd.DataFrame, models: Iterable[str],
                     sim_weight: float = SIM_WEIGHT,
                     agreement_weight: float = AGREEMENT_WEIGHT) -> pd.DataFrame:
    models = _models(models)
    d = percentile_normalize(merged, models)
    d = compute_support_and_agreement(d, models)
    d = compute_mean_similarity(d, models)
    d = compute_evidence_score(d, len(models), sim_weight, agreement_weight)
    return assign_evidence_bands(d)
