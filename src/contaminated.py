"""Every contaminated image of an audit, not a sample.

The pipeline's pixel-verified table (``verified``) says, pair by pair, whether two images are the
same picture. This module turns it into the two views the console needs:

* ``pairs``   one row per cross-split pair: the *evaluation-side* image (the one that leaks, in the
              lower-priority split: test < val < train) next to its *source* image (home split)
* ``images``  one row per distinct image that takes part in at least one such pair, with its role,
              how many partners it has, the strongest verdict, its leak group and what the
              mitigation did to it (kept / removed / moved)

Scopes (which pairs count as contaminated)
    confirmed   flagged by the detector AND confirmed by pixels (duplicate / near-duplicate) - the
                pairs that form leak groups and drive mitigation. Default.
    review      flagged by the detector but pixels are inconclusive (``unresolved``): needs a human.
    all         every flagged pair whatever the pixel verdict (adds "same content, different photo").

Nothing is capped here; the HTTP layer pages the result and the browser loads every page.
Planted (synthetic) leaks are never included: they exist only to calibrate the detector.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

SCOPES = ("confirmed", "review", "all")
CONFIRMED = ("confirmed_duplicate", "confirmed_near_duplicate")
PRIORITY = {"train": 0, "val": 1, "test": 2}          # higher = more "evaluation-like"
VERDICT_RANK = {"confirmed_duplicate": 0, "confirmed_near_duplicate": 1, "unresolved": 2,
                "semantic_similarity": 3, "unrelated": 4}

PAIR_COLS = ["eval_id", "eval_split", "eval_class", "source_id", "source_split", "source_class",
             "verdict", "stage", "score", "ncc", "ssim", "label_conflict"]
IMAGE_COLS = ["image_id", "split", "class_name", "role", "n_partners", "verdict", "best_score", "best_ncc",
              "group_id", "audit_action", "label_conflict", "partners"]


def _scope_mask(v: pd.DataFrame, scope: str) -> pd.Series:
    flagged = v["stage"].astype(str) == "flagged"
    if scope == "confirmed":
        return flagged & v["verdict"].isin(CONFIRMED)
    if scope == "review":
        return flagged & (v["verdict"] == "unresolved")
    if scope == "all":
        return flagged
    raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")


def contaminated_pairs(res: Dict, scope: str = "confirmed") -> pd.DataFrame:
    """Cross-split natural pairs of ``scope``, evaluation side first, strongest evidence first."""
    v, man = res.get("verified"), res.get("manifest")
    if v is None or man is None or not len(v):
        return pd.DataFrame(columns=PAIR_COLS)
    v = v[_scope_mask(v, scope)]
    split = dict(zip(man["image_id"], man["split"].astype(str)))
    klass = dict(zip(man["image_id"], man["class_name"].astype(str)))
    qa, nb = v["query_id"].astype(str), v["neighbor_id"].astype(str)
    sa, sb = qa.map(split), nb.map(split)
    keep = sa.notna() & sb.notna() & (sa != sb)            # natural images only, cross-split only
    v, qa, nb, sa, sb = v[keep], qa[keep], nb[keep], sa[keep], sb[keep]
    swap = (sa.map(PRIORITY) < sb.map(PRIORITY)).to_numpy()  # eval side = higher-priority number
    ev = np.where(swap, nb, qa); src = np.where(swap, qa, nb)
    out = pd.DataFrame({
        "eval_id": ev, "eval_split": [split[i] for i in ev], "eval_class": [klass[i] for i in ev],
        "source_id": src, "source_split": [split[i] for i in src], "source_class": [klass[i] for i in src],
        "verdict": v["verdict"].astype(str).to_numpy(), "stage": v["stage"].astype(str).to_numpy(),
        "score": pd.to_numeric(v["score"], errors="coerce").to_numpy(),
        "ncc": pd.to_numeric(v["ncc"], errors="coerce").to_numpy(),
        "ssim": pd.to_numeric(v["ssim"], errors="coerce").to_numpy(),
        "label_conflict": (v["annotation_conflict"].fillna(False).astype(bool).to_numpy()
                           if "annotation_conflict" in v else np.zeros(len(v), bool))})
    # one row per unordered pair, keeping the strongest verdict, then strongest score
    out["_r"] = out["verdict"].map(VERDICT_RANK).fillna(9)
    out = (out.sort_values(["_r", "score"], ascending=[True, False], kind="stable")
              .drop_duplicates(["eval_id", "source_id"]).drop(columns="_r").reset_index(drop=True))
    return out[PAIR_COLS]


def contaminated_images(res: Dict, scope: str = "confirmed",
                        pairs: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per distinct image involved in a contaminated pair (both sides, nothing capped)."""
    P = contaminated_pairs(res, scope) if pairs is None else pairs
    if not len(P):
        return pd.DataFrame(columns=IMAGE_COLS)
    side_e = P.rename(columns={"eval_id": "image_id", "eval_split": "split", "eval_class": "class_name",
                               "source_id": "partner"})[["image_id", "split", "class_name", "partner", "verdict", "score",
                                                         "ncc", "label_conflict"]].assign(role="evaluation")
    side_s = P.rename(columns={"source_id": "image_id", "source_split": "split", "source_class": "class_name",
                               "eval_id": "partner"})[["image_id", "split", "class_name", "partner", "verdict", "score",
                                                       "ncc", "label_conflict"]].assign(role="source")
    long = pd.concat([side_e, side_s], ignore_index=True)
    long["_r"] = long["verdict"].map(VERDICT_RANK).fillna(9)
    long = long.sort_values(["_r", "score"], ascending=[True, False], kind="stable")
    g = long.groupby("image_id", sort=False)
    out = pd.DataFrame({
        "split": g["split"].first(), "class_name": g["class_name"].first(),
        "role": g["role"].agg(lambda r: "evaluation" if (r == "evaluation").any() else "source"),
        "n_partners": g["partner"].nunique(),
        "verdict": g["verdict"].first(),
        "best_score": g["score"].max(), "best_ncc": g["ncc"].max(),
        "label_conflict": g["label_conflict"].any(),
        "partners": g["partner"].agg(lambda p: list(dict.fromkeys(p)))}).reset_index()
    # leak group + what the mitigation did
    gid = {}
    groups = res.get("groups")
    if groups is not None and len(groups):
        for r in groups.itertuples(index=False):
            mem = r.members if not isinstance(r.members, str) else r.members.split(";")
            for m in mem:
                gid[m] = int(r.group_id)
    out["group_id"] = out["image_id"].map(gid)
    out["audit_action"] = _actions(res, out["image_id"])
    out = out.sort_values(["role", "best_score"], ascending=[True, False], kind="stable")   # evaluation first
    return out[IMAGE_COLS].reset_index(drop=True)


def _actions(res: Dict, ids: pd.Series) -> pd.Series:
    man, aud = res.get("manifest"), res.get("audited_manifest")
    if man is None or aud is None:
        return pd.Series("kept", index=ids.index)
    kept = dict(zip(aud["image_id"], aud["split"]))
    before = dict(zip(man["image_id"], man["split"]))

    def one(i):
        if i not in kept:
            return "removed"
        return "moved" if kept[i] != before.get(i) else "kept"
    return ids.map(one)


def counts(res: Dict) -> Dict:
    """Headline numbers for every scope (so the UI can show them side by side)."""
    out = {}
    for sc in SCOPES:
        P = contaminated_pairs(res, sc)
        I = contaminated_images(res, sc, pairs=P)
        out[sc] = dict(pairs=int(len(P)), images=int(len(I)),
                       evaluation_images=int((I["role"] == "evaluation").sum()) if len(I) else 0,
                       source_images=int((I["role"] == "source").sum()) if len(I) else 0)
    return out


# ------------------------------------------------------------------ persistence
def save_tables(res: Dict, out: Path) -> None:
    """Write ``contaminated_pairs.csv`` / ``contaminated_images.csv`` (scope ``all`` = every flagged pair,
    each row carrying its verdict) and ``last_audit.json`` (so the console can reload a finished audit
    after a restart)."""
    out = Path(out)
    P = contaminated_pairs(res, "all")
    I = contaminated_images(res, "all", pairs=P)
    P.to_csv(out / "contaminated_pairs.csv", index=False)
    I.assign(partners=I["partners"].map(";".join)).to_csv(out / "contaminated_images.csv", index=False)
    cfg = res.get("config", {})
    (out / "last_audit.json").write_text(json.dumps(dict(
        dataset=cfg.get("dataset"), demo=bool(cfg.get("demo")), image_root=str(res.get("image_root", "")), data_dir=str(res.get("data_dir", "")),
        dataset_key=str(res.get("dataset_key", cfg.get("dataset", "")))), indent=2))


def load_saved(out: Path) -> Optional[Tuple[Dict, Path]]:
    """Rebuild the few tables this module needs from ``outputs/`` (server restarted). ``None`` if no audit."""
    out = Path(out)
    meta = out / "last_audit.json"
    if not (meta.exists() and (out / "verified.csv").exists() and (out / "manifest.csv").exists()):
        return None
    info = json.loads(meta.read_text())
    root = Path(info.get("image_root") or "")
    if not root.is_dir():
        return None
    res: Dict = dict(verified=pd.read_csv(out / "verified.csv"), manifest=pd.read_csv(out / "manifest.csv"))
    if (out / "audited_manifest.csv").exists():
        res["audited_manifest"] = pd.read_csv(out / "audited_manifest.csv")
    if (out / "leak_groups.csv").exists():
        g = pd.read_csv(out / "leak_groups.csv")
        res["groups"] = g.assign(members=g["members"].fillna("").map(lambda s: [x for x in str(s).split(";") if x]))
    if "raw_ref" in res["manifest"]:
        res["manifest"]["raw_ref"] = res["manifest"]["raw_ref"].fillna("").astype(str)
    if (out / "candidates.csv").exists():
        res["candidates"] = pd.read_csv(out / "candidates.csv")
    res["data_dir"] = info.get("data_dir") or str(root)
    res["config"] = dict(dataset=info.get("dataset"), demo=bool(info.get("demo")))
    res["manifest_all"] = res["manifest"]
    res["dataset_key"] = info.get("dataset_key")
    return res, root
