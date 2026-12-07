"""End-to-end LeakGuard pipeline (paper Fig. 1) — one orchestrator used by the
CLI, the web server and the tests.

    manifest -> hashes -> controlled injection (val: calibration, test: evaluation)
    -> multi-model features -> ANN retrieval + cross-scoring + CSLS
    -> evidence (heuristic and learned) -> threshold calibration on VAL
    -> held-out evaluation on TEST -> baselines/ablation
    -> audit of the *natural* data: verify -> classify -> leak groups -> mitigate
    -> downstream impact -> report

Injected rows exist only to measure the detector; they are excluded from the
audit of the real data, from mitigation and from the audited manifest.
"""
from __future__ import annotations

import itertools
import json
import math
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from . import (calibration as CA, contaminated as CT, contamination as C, dataset as D, downstream as DS,
               evidence as E, exact_duplicate as ED, fusion as F, metrics as M,
               mitigation as MI, perceptual_hash as PH, representations as R,
               rawimages as RI, retrieval as RT, verification as V)
from .config import (CALIBRATION_FRACTION, CONTAMINATION_LEVELS, EVALUATION_FRACTION,
                     TARGET_PRECISION, DEFAULT_AUDIT_THRESHOLD, RunConfig)


class _Timer:
    def __init__(self): self.t, self._s = {}, None
    def __call__(self, name):
        t = self
        class _C:
            def __enter__(s): t._s = time.perf_counter()
            def __exit__(s, *a): t.t[name] = round(time.perf_counter() - t._s, 3)
        return _C()


def _pairs_of(df, a="query_id", b="neighbor_id"):
    return {(x, y) if x <= y else (y, x) for x, y in zip(df[a], df[b])}


def _combos(models: List[str]):
    out = [(m,) for m in models]
    out += list(itertools.combinations(models, 2)) if len(models) <= 4 else []
    if len(models) > 2:
        out.append(tuple(models))
    return out


def prepare_dataset(cfg: RunConfig):
    """Stage 1 on its own: make sure the natural dataset is on disk and return
    ``(manifest, image_root, data_dir)``.

    Used by :func:`run` and by the web console's "prepare dataset" button, so a user can look at the
    original raw images *before* running an audit. Nothing is injected or modified here.
    """
    data_dir = Path(cfg.root) / ("demo" if cfg.demo else cfg.dataset)
    if cfg.dataset == "folder":
        image_root = Path(cfg.extra["folder"]); nat = D.prepare_folder(image_root, seed=cfg.seed)
    else:
        image_root = data_dir / "images"
        mpath = data_dir / "manifest.csv"
        if cfg.demo:
            # The cached demo dataset used to be reused no matter what --demo-scale / --seed
            # were, so every run silently audited the first dataset ever generated.
            want = dict(seed=cfg.seed, sizes=cfg.extra.get("demo_sizes", {}))
            sigp = data_dir / "demo_config.json"
            have = json.loads(sigp.read_text()) if sigp.exists() else None
            if have != want:
                if data_dir.exists() and data_dir.resolve().parent == Path(cfg.root).resolve():
                    shutil.rmtree(data_dir)
                data_dir.mkdir(parents=True, exist_ok=True)
                sigp.write_text(json.dumps(want))
        _opts = cfg.extra.get("dataset_options") or {}
        _cifar_capped = cfg.dataset in ("cifar10", "cifar100") and (
            any(k in _opts for k in ("train_per_class", "test_per_class"))
            or (data_dir / "prepare_config.json").exists())     # also when going back from a capped run to full
        if not cfg.demo and (cfg.dataset in ("coco", "imagenet", "medical") or _cifar_capped):
            # these are subsets: a manifest written with other caps/seed must not be reused. Only the
            # prepared images/manifest are ever deleted - ``raw/`` holds the user's source data.
            want = dict(seed=cfg.seed, val_size=cfg.val_size,
                        options={k: str(v) for k, v in sorted((cfg.extra.get("dataset_options") or {}).items())
                                 if v is not None})
            sigp = data_dir / "prepare_config.json"
            have = json.loads(sigp.read_text()) if sigp.exists() else None
            if mpath.exists() and have != want:
                mpath.unlink()
                shutil.rmtree(data_dir / "images", ignore_errors=True)
            data_dir.mkdir(parents=True, exist_ok=True)
            sigp.write_text(json.dumps(want))
        if mpath.exists() and not cfg.demo and cfg.dataset in ("coco", "imagenet", "medical") \
                and "raw_ref" not in pd.read_csv(mpath, nrows=0).columns:
            # prepared before v9.5: it does not record which raw file each image came from. Re-prepare
            # once (same seed -> same images); only the prepared copy is deleted, never ``raw/``.
            mpath.unlink()
            shutil.rmtree(data_dir / "images", ignore_errors=True)
        if mpath.exists():
            nat = D.load_manifest(mpath)
            if cfg.dataset in ("cifar10", "cifar100") and not cfg.demo and not (nat["raw_ref"] != "").any():
                nat["raw_ref"] = RI.derive_legacy_cifar_refs(nat, cfg.dataset)
                RI.write_sidecar(data_dir, torchvision_root=Path(cfg.root).resolve())
        elif cfg.demo:
            nat = D.prepare_demo(data_dir, seed=cfg.seed, **cfg.extra.get("demo_sizes", {}))
        elif cfg.dataset in D.BUILTIN:
            # cifar10 | cifar100 | coco | imagenet | medical  (subset/source options live in cfg.extra)
            nat = D.prepare_builtin(cfg.dataset, cfg.root, data_dir, cfg.val_size, cfg.seed,
                                    options=cfg.extra.get("dataset_options"))
        else:
            raise ValueError(f"unknown dataset {cfg.dataset!r}; choose one of {', '.join(D.BUILTIN)}, folder, demo")
        D.save_manifest(nat, mpath)
    nat = nat.copy()
    return nat, image_root, data_dir


def run(cfg: RunConfig, say: Callable[[str], None] = print) -> Dict:
    T = _Timer()
    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
    models = list(cfg.models)
    res: Dict = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cfg).items()}}

    # ------------------------------------------------------------------ data
    with T("dataset"):
        say("1/9 Preparing dataset")
        nat, image_root, data_dir = prepare_dataset(cfg)
        res["dataset_sizes"] = nat.split.value_counts().to_dict()
        res["image_root"] = str(image_root)
        res["data_dir"] = str(data_dir if cfg.dataset != "folder" else image_root)

    # ------------------------------------------------------------- injection
    gt_val = gt_test = pd.DataFrame()
    mm = nat
    with T("injection"):
        if cfg.inject:
            say("2/9 Injecting controlled leaks (val=calibration pool, test=evaluation pool)")
            n_val, n_te = (nat.split == "val").sum(), (nat.split == "test").sum()
            n_cal = int(min(n_val, max(60, CALIBRATION_FRACTION * n_val)))
            # ceil, not int(): the sweep below asks for round(level * n_te) injected images, and
            # truncating here made the largest contamination level silently disappear.
            n_ev = int(max(20, math.ceil(EVALUATION_FRACTION * n_te)))
            # never write synthetic images into a user-supplied dataset folder
            dest = (out / "injected_images") if cfg.dataset == "folder" else None
            rv, gt_val = C.inject(nat, image_root, n_cal, "val", cfg.seed + 1, tag="cal", dest_root=dest)
            rt, gt_test = C.inject(nat, image_root, n_ev, "test", cfg.seed + 2,
                                   exclude_sources=set(gt_val.train_id), tag="ev", dest_root=dest)
            mm = pd.concat([nat, rv, rt], ignore_index=True)
            mm["raw_ref"] = mm["raw_ref"].fillna("")     # injected rows have no raw original
            C.save_ground_truth(gt_val, out / "ground_truth_val.csv")
            C.save_ground_truth(gt_test, out / "ground_truth_test.csv")
    injected_ids = set(mm.loc[mm.injected.astype(bool), "image_id"])

    # ---------------------------------------------------------------- hashes
    with T("hashing"):
        say("3/9 Exact + perceptual hashing")
        hashed, exact_pairs = ED.run(mm, image_root)
        ph = PH.compute_perceptual_hashes(hashed, image_root)
        ph_pairs, ph_exhaustive = PH.find_perceptual_candidates(ph)
    res["exact_pairs"], res["perceptual_pairs"] = exact_pairs, ph_pairs

    # -------------------------------------------------------------- features
    cache = out / "features" / ("demo" if cfg.demo else "real")
    stores: Dict[str, R.FeatureStore] = {}
    with T("features"):
        say(f"4/9 Extracting features: {', '.join(models)}")
        for m in models:
            stores[m] = R.extract_cached(mm, image_root, m, cache, demo=cfg.demo)

    # ------------------------------------------------------------- retrieval
    with T("retrieval"):
        say("5/9 ANN retrieval, cross-scoring, CSLS")
        P = RT.build_candidates(mm, stores, k=cfg.top_k, kind=cfg.index_kind,
                                flip_tta=cfg.flip_tta, csls=cfg.csls,
                                val_vs_test=cfg.extra.get("val_vs_test", True))
        P = pd.concat([P.reset_index(drop=True),
                       PH.pair_hash_features(ph, P.query_id, P.neighbor_id)], axis=1)
        P["query_injected"] = P.query_id.isin(injected_ids)
        P["neighbor_injected"] = P.neighbor_id.isin(injected_ids)
        P = E.score_candidates(P, models, cfg.sim_weight, cfg.agreement_weight)
    res["n_candidates"] = len(P)

    # --------------------------------------------- scoring + calibration + eval
    det: Dict = {}
    with T("scoring"):
        say("6/9 Fusion, threshold calibration (val) and held-out evaluation (test)")
        P["score"] = P["evidence_score"]
        tau = cfg.threshold if cfg.threshold is not None else DEFAULT_AUDIT_THRESHOLD
        if cfg.inject:
            tr_ix = (P.neighbor_split == "train")
            V_, T_ = P[tr_ix & (P.query_split == "val")], P[tr_ix & (P.query_split == "test")]
            gpv, gpt = M.ground_truth_pair_set(gt_val), M.ground_truth_pair_set(gt_test)
            yv, yt = M.label_pairs(V_, gpv), M.label_pairs(T_, gpt)
            miss_v, miss_t = len(gpv) - int(yv.sum()), len(gpt) - int(yt.sum())
            res["retrieval_recall"] = dict(val=1 - miss_v / len(gpv), test=1 - miss_t / len(gpt))

            def evaluate(col_v, col_t, name, strategy=cfg.calibration):
                curve = CA.sweep(col_v, yv, miss_v)
                if cfg.threshold is not None or strategy == "fixed":
                    t = tau
                else:
                    t = CA.pick_threshold(curve, "precision" if strategy == "precision" else "f1",
                                          TARGET_PRECISION)["threshold"]
                m = CA.at_threshold(col_t, yt, t, miss_t)
                m.update(name=name, threshold=float(t),
                         auroc=M.ranking_metrics(T_.assign(_s=col_t), gpt, "_s")["auroc"],
                         ap=M.ranking_metrics(T_.assign(_s=col_t), gpt, "_s")["average_precision"])
                return m, curve

            heur, curve_h = evaluate(V_["evidence_score"].to_numpy(), T_["evidence_score"].to_numpy(), "heuristic")
            det["heuristic"] = heur
            if cfg.fusion == "learned":
                fus = F.LearnedFusion(models, "logreg").fit(V_, yv)
                P["p_leak"] = fus.predict_proba(P)
                P["score"] = P["p_leak"]
                fus.save(out / "fusion_model.pkl")
                lw = F.LearnedFusion(models, "linear").fit(V_, yv)
                res["learned_weights"] = lw.weights()
                V_, T_ = P[tr_ix & (P.query_split == "val")], P[tr_ix & (P.query_split == "test")]
                learned, curve_l = evaluate(V_["p_leak"].to_numpy(), T_["p_leak"].to_numpy(), "learned")
                learned.update(ece=CA.ece(T_["p_leak"], yt), brier=CA.brier(T_["p_leak"], yt))
                det["learned"] = learned
                res["reliability"] = CA.reliability_table(T_["p_leak"], yt)
                final, curve = learned, curve_l
            else:
                final, curve = heur, curve_h
            tau = final["threshold"]
            res["threshold_curve"] = curve
            # bootstrap CIs on the held-out set
            col = "p_leak" if cfg.fusion == "learned" else "evidence_score"
            res["ci"] = CA.bootstrap_metrics(T_[col].to_numpy(), yt, tau, T_["query_id"].to_numpy(), 200, cfg.seed, miss_t)
            # recall by transform difficulty
            fl_t = T_[T_[col] >= tau]
            res["recall_by_difficulty"] = M.recall_by(gt_test, fl_t, "difficulty")
            res["recall_by_transform"] = M.recall_by(gt_test, fl_t, "transforms")
            # precision as a function of leak prevalence (nested subsets of the pool)
            prev = []
            for frac in CONTAMINATION_LEVELS:
                n_inj = int(round(frac * (nat.split == "test").sum()))
                sub_gt = gt_test.head(min(n_inj, len(gt_test)))
                keep = ~T_["query_injected"] | T_["query_id"].isin(set(sub_gt.test_id))
                Ts = T_[keep]
                m = CA.at_threshold(Ts[col].to_numpy(), M.label_pairs(Ts, M.ground_truth_pair_set(sub_gt)), tau,
                                    len(sub_gt) - int(M.label_pairs(Ts, M.ground_truth_pair_set(sub_gt)).sum()))
                prev.append(dict(contamination=frac, injected=len(sub_gt), **{k: m[k] for k in ("precision", "recall", "f1", "fp")}))
            res["precision_vs_prevalence"] = pd.DataFrame(prev)
            res["detection"] = det

            # ----- baselines + ablation (paper Table I / III)
            rows = []
            base_gt = gpt
            tq = set(T_.query_id)
            ep = exact_pairs[exact_pairs.image_id_a.isin(tq) | exact_pairs.image_id_b.isin(tq)]
            r = M.precision_recall_f1(ep, base_gt, ("image_id_a", "image_id_b"))
            rows.append(dict(config="Exact hash (file+pixel)", method="baseline",
                             precision=r["precision"], recall=r["recall"], f1=r["f1"]))
            pp = ph_pairs[ph_pairs.image_id_a.isin(set(T_.query_id))]
            r = M.precision_recall_f1(pp, base_gt, ("image_id_a", "image_id_b"))
            rows.append(dict(config="Perceptual hash (>=2/3, <=10 bits)", method="baseline",
                             precision=r["precision"], recall=r["recall"], f1=r["f1"]))
            for combo in _combos(models):
                name = "+".join(combo)
                Pc = E.score_candidates(P, combo, cfg.sim_weight, cfg.agreement_weight)
                Vc, Tc = Pc[tr_ix & (Pc.query_split == "val")], Pc[tr_ix & (Pc.query_split == "test")]
                curve_c = CA.sweep(Vc.evidence_score.to_numpy(), yv, miss_v)
                tc = CA.pick_threshold(curve_c, "f1")["threshold"]
                mh = CA.at_threshold(Tc.evidence_score.to_numpy(), yt, tc, miss_t)
                rk = M.ranking_metrics(Tc, gpt)
                rows.append(dict(config=name, method="heuristic", threshold=tc, auroc=rk["auroc"], ap=rk["average_precision"],
                                 **{k: mh[k] for k in ("precision", "recall", "f1")}))
                if cfg.fusion == "learned":
                    fu = F.LearnedFusion(list(combo), "logreg").fit(Vc, yv)
                    pv, pt = fu.predict_proba(Vc), fu.predict_proba(Tc)
                    tl = CA.pick_threshold(CA.sweep(pv, yv, miss_v), "f1")["threshold"]
                    ml = CA.at_threshold(pt, yt, tl, miss_t)
                    rl = M.ranking_metrics(Tc.assign(_s=pt), gpt, "_s")
                    rows.append(dict(config=name, method="learned", threshold=tl, auroc=rl["auroc"],
                                     ap=rl["average_precision"], **{k: ml[k] for k in ("precision", "recall", "f1")}))
            res["ablation"] = pd.DataFrame(rows)

    # ------------------------------------------------------- audit natural data
    nat_ids = set(nat.image_id)
    with T("verification"):
        say("7/9 Auditing the natural data: verify -> classify -> group -> mitigate")
        N = P[~P.query_injected & ~P.neighbor_injected].copy()
        flagged = N[N.score >= tau].copy()
        # exact-hash pairs are leakage regardless of embedding score
        ex_nat = exact_pairs[exact_pairs.image_id_a.isin(nat_ids) & exact_pairs.image_id_b.isin(nat_ids)]
        extra = pd.DataFrame({"query_id": ex_nat.image_id_a, "neighbor_id": ex_nat.image_id_b})
        have = _pairs_of(flagged)
        extra = extra[[((a, b) if a <= b else (b, a)) not in have
                       for a, b in zip(extra.query_id, extra.neighbor_id)]]
        flagged = pd.concat([flagged, extra], ignore_index=True)
        flagged["score"] = flagged["score"].fillna(1.0)
        hm = ph.set_index("image_id")
        vsrc = ph.copy()
        review = N[(N.score >= 0.5 * tau) & (N.score < tau)].nlargest(500, "score")  # for semantic/unrelated labelling
        to_verify = pd.concat([flagged.assign(stage="flagged"), review.assign(stage="review")], ignore_index=True)
        to_verify = to_verify.drop_duplicates(["query_id", "neighbor_id"]).head(40000)
        vtab = V.verify_pairs(to_verify, vsrc, image_root, show_progress=False)
        thr = {}
        if cfg.inject and len(gt_val):
            pos = gt_val[gt_val.transforms != "exact"].rename(columns={"test_id": "query_id", "train_id": "neighbor_id"})
            vp = V.verify_pairs(pos, vsrc, image_root, show_progress=False)
            negs = N.sample(min(300, len(N)), random_state=cfg.seed)
            vn = V.verify_pairs(negs[["query_id", "neighbor_id"]], vsrc, image_root, show_progress=False)
            thr = V.calibrate_thresholds(vp.ncc, vn.ncc)
        vtab = V.classify_pairs(vtab, "score", tau, thr)
        res["verification_thresholds"] = thr
        confirmed = vtab[vtab.verdict.isin(["confirmed_duplicate", "confirmed_near_duplicate"])
                         & (vtab.stage == "flagged")]
        groups = MI.leak_groups(confirmed, nat)
        audited, mit = MI.apply_mitigation(nat, groups, cfg.mitigation)
    res.update(flagged=flagged, verified=vtab, confirmed=confirmed, groups=groups,
               audited_manifest=audited, mitigation=mit, candidates=P, manifest=nat, manifest_all=mm,
               verdict_counts=vtab[vtab.stage == "flagged"].verdict.value_counts().to_dict())
    if cfg.demo and (Path(data_dir) / "demo_natural_leaks.csv").exists():
        tl = pd.read_csv(Path(data_dir) / "demo_natural_leaks.csv")
        found = _pairs_of(confirmed)
        hit = sum(((a, b) if a <= b else (b, a)) in found for a, b in zip(tl.train_id, tl.test_id))
        res["natural_leak_recall"] = dict(planted=len(tl), confirmed=hit,
                                          recall=hit / len(tl) if len(tl) else None)

    # -------------------------------------------------------------- downstream
    with T("downstream"):
        if cfg.downstream and cfg.inject:
            say("8/9 Training classifiers: contamination sweep + original vs audited")
            bb = DS.pick_backbone(stores, cfg.classifier_backbone)
            n_te = (nat.split == "test").sum()
            lv = [l for l in CONTAMINATION_LEVELS if int(round(l * n_te)) <= len(gt_test)]
            sw = DS.contamination_sweep(stores[bb], mm, lv, seeds=(0, 1, 2), gt=gt_test)
            res["sweep_raw"], res["sweep"] = sw, DS.summarize_sweep(sw)
            res["original_vs_audited"] = DS.original_vs_audited(stores[bb], nat, audited)
            res["classifier_backbone"] = bb

    res["timings_s"] = dict(T.t)
    say("9/9 Writing outputs")
    _save(res, out, cfg)
    return res


def _save(res: Dict, out: Path, cfg: RunConfig) -> None:
    tables = ["flagged", "verified", "confirmed", "ablation", "threshold_curve", "reliability",
              "recall_by_difficulty", "recall_by_transform", "precision_vs_prevalence",
              "sweep", "sweep_raw", "original_vs_audited", "learned_weights", "exact_pairs", "perceptual_pairs"]
    for t in tables:
        if isinstance(res.get(t), pd.DataFrame):
            res[t].to_csv(out / f"{t}.csv", index=False)
    if "groups" in res:
        res["groups"].assign(members=res["groups"]["members"].map(lambda m: ";".join(m))).to_csv(out / "leak_groups.csv", index=False)
    res["audited_manifest"].to_csv(out / "audited_manifest.csv", index=False)
    CT.save_tables(res, out)          # every contaminated image / pair (not a sample) + last_audit.json
    if isinstance(res.get("manifest"), pd.DataFrame):
        res["manifest"].to_csv(out / "manifest.csv", index=False)
    res["candidates"].to_csv(out / "candidates.csv", index=False)
    summary = {k: v for k, v in res.items() if not isinstance(v, (pd.DataFrame, np.ndarray))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
