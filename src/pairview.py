"""Candidate pairs as shown in the console: real pairs from the audit, with the verdict of the pixel
verifier and a pointer to the *processed* image (what the models saw) and the *raw* original (display only).

Only natural images appear here; the synthetic leaks injected to calibrate the detector are excluded.
Nothing in this module reads image pixels.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import rawimages as RI

SCOPES = ("flagged", "confirmed", "review", "all")


def similarity_models(P: pd.DataFrame) -> List[str]:
    return [c[len("similarity_"):] for c in P.columns if c.startswith("similarity_")]


def build_table(res: Dict) -> pd.DataFrame:
    """One row per natural candidate pair, best score first. Pure pandas, no image access."""
    P = res.get("candidates")
    if P is None or not len(P):
        return pd.DataFrame()
    P = P[~P["query_injected"].astype(bool) & ~P["neighbor_injected"].astype(bool)].copy()
    man = res["manifest"].set_index("image_id")
    refs = man["raw_ref"] if "raw_ref" in man else pd.Series("", index=man.index)
    for side in ("query", "neighbor"):
        ids = P[f"{side}_id"]
        P[f"{side}_class"] = ids.map(man["class_name"]).astype(str)
        P[f"{side}_raw_kind"] = ids.map(refs).fillna("").map(RI.kind_of)
    if "neighbor_split" not in P:
        P["neighbor_split"] = P["neighbor_id"].map(man["split"])
    P["same_class"] = P["query_class"] == P["neighbor_class"]

    v = res.get("verified")
    if v is not None and len(v):
        keep = [c for c in ("query_id", "neighbor_id", "verdict", "stage", "ncc", "ssim", "annotation_conflict") if c in v]
        vv = v[keep].copy()
        vv["_k"] = [tuple(sorted(t)) for t in zip(vv.query_id, vv.neighbor_id)]
        vv = vv.drop_duplicates("_k").set_index("_k")
        P["_k"] = [tuple(sorted(t)) for t in zip(P.query_id, P.neighbor_id)]
        j = vv.reindex(P["_k"]).reset_index(drop=True)
        for c in ("verdict", "stage", "ncc", "ssim", "annotation_conflict"):
            if c in j:
                P[c] = j[c].to_numpy()
        P = P.drop(columns="_k")
    for c, d in (("verdict", ""), ("stage", ""), ("annotation_conflict", False)):
        if c not in P:
            P[c] = d
    P["verdict"] = P["verdict"].fillna("")
    P["stage"] = P["stage"].fillna("")
    P["annotation_conflict"] = P["annotation_conflict"].fillna(False).astype(bool)
    P["flagged"] = P["stage"] == "flagged"
    P = P.sort_values("score", ascending=False, kind="mergesort").reset_index(drop=True)
    return P


def counts(P: pd.DataFrame) -> Dict[str, int]:
    if not len(P):
        return {s: 0 for s in SCOPES}
    return dict(all=int(len(P)), flagged=int(P["flagged"].sum()),
                confirmed=int(P["verdict"].str.startswith("confirmed").sum()),
                review=int((P["verdict"] == "unresolved").sum()))


def select(P: pd.DataFrame, scope: str = "flagged", split: str = "all", verdict: str = "all",
           q: str = "", cross_class: bool = False) -> pd.DataFrame:
    if not len(P):
        return P
    if scope == "flagged":
        P = P[P["flagged"]]
    elif scope == "confirmed":
        P = P[P["verdict"].str.startswith("confirmed")]
    elif scope == "review":
        P = P[P["verdict"] == "unresolved"]
    if split not in ("", "all"):
        P = P[P["query_split"] == split]
    if verdict not in ("", "all"):
        P = P[P["verdict"] == verdict]
    if cross_class:
        P = P[~P["same_class"]]
    q = (q or "").strip().lower()
    if q:
        P = P[P["query_id"].str.lower().str.contains(q, regex=False) | P["neighbor_id"].str.lower().str.contains(q, regex=False)
              | P["query_class"].str.lower().str.contains(q, regex=False)]
    return P


def to_rows(P: pd.DataFrame) -> List[dict]:
    if not len(P):
        return []
    models = similarity_models(P)
    cols = ["query_id", "neighbor_id", "query_split", "neighbor_split", "query_class", "neighbor_class", "same_class",
            "model_support", "agreement", "mean_similarity", "evidence_score", "score", "evidence_band", "flagged",
            "verdict", "ncc", "ssim", "annotation_conflict", "query_raw_kind", "neighbor_raw_kind"]
    cols += [f"similarity_{m}" for m in models]
    cols = [c for c in cols if c in P.columns]
    return _records(P[cols])


def _records(df: pd.DataFrame) -> List[dict]:
    out = []
    for rec in df.to_dict(orient="records"):
        out.append({k: (None if isinstance(v, float) and not np.isfinite(v) else
                        (v.item() if isinstance(v, np.generic) else v)) for k, v in rec.items()})
    return out


def image_info(res: Dict, image_id: str) -> Optional[dict]:
    man = res["manifest"]
    r = man[man["image_id"] == image_id]
    if r.empty:
        return None
    r = r.iloc[0]
    return dict(id=str(r["image_id"]), split=str(r["split"]), class_name=str(r["class_name"]),
                file_path=str(r["file_path"]), raw_ref=str(r.get("raw_ref", "") or ""))
