"""Replace the paper's *illustrative* Tables I-V with measured values.

The paper states Tables I-V are illustrative and "should be replaced by the
measurements obtained from the implemented system". This module writes each
table from pipeline outputs, as CSV and LaTeX, in the paper's column layout.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict
import pandas as pd


def _pct(df, cols):
    d = df.copy()
    for c in cols:
        if c in d: d[c] = (100 * d[c]).round(1)
    return d


def _write(df: pd.DataFrame, out: Path, name: str, caption: str) -> None:
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.tex").write_text(
        df.to_latex(index=False, float_format="%.1f", caption=caption, label=f"tab:{name}", escape=True))


def make_tables(res: Dict, out_dir: Path, ann: pd.DataFrame = None) -> Dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    T = {}
    ab = res.get("ablation")
    if isinstance(ab, pd.DataFrame):
        t1 = _pct(ab[["config", "method", "precision", "recall", "f1"]], ["precision", "recall", "f1"])
        _write(t1, out_dir, "table_I_detection", "Cross-split leakage detection (measured, held-out test pool).")
        T["I"] = t1
        t3 = t1[t1.method.isin(["heuristic", "learned"])]      # every single model and combination
        _write(t3, out_dir, "table_III_ablation", "Ablation of visual representations.")
        T["III"] = t3
    c = res.get("threshold_curve")
    if isinstance(c, pd.DataFrame) and len(c):
        grid = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
        rows = [c.iloc[(c.threshold - g).abs().argmin()] for g in grid]
        t2 = _pct(pd.DataFrame(rows)[["threshold", "precision", "recall", "f1"]], ["precision", "recall", "f1"])
        t2 = t2.drop_duplicates().assign(threshold=lambda d: d.threshold.map(lambda v: f"{v:.3f}"))
        _write(t2, out_dir, "table_II_threshold", "Effect of the decision threshold (validation).")
        T["II"] = t2
    if ann is not None:
        flat = ann[ann["index"] == "flat"].set_index("images")["search_s"]
        t4 = ann[ann["index"] != "flat"].copy()
        t4["exhaustive_s"] = t4.images.map(flat)
        t4 = t4[["images", "index", "exhaustive_s", "search_s", "speedup", "recall_at_k", "size_mb"]]
        _write(t4, out_dir, "table_IV_ann", "Exhaustive search vs ANN indexes (recall@10 against exact).")
        T["IV"] = t4
    s = res.get("sweep")
    if isinstance(s, pd.DataFrame):
        t5 = s.assign(contamination=(100 * s.level).round(0).astype(int), leaked=(100 * s.acc_leaked).round(1),
                      clean=(100 * s.acc_clean).round(1), dA=(100 * s.delta_mean).round(2))[["classifier", "contamination", "leaked", "clean", "dA"]]
        _write(t5, out_dir, "table_V_contamination", "Effect of cross-split contamination (measured).")
        T["V"] = t5
    return T
