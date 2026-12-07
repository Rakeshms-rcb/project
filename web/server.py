"""HTTP server for the LeakGuard audit console (v9).

    python web/server.py --port 8000
    python web/server.py --port 8000 --demo     # procedural data + surrogate backbones, no weights

The server is a thin layer over ``src.pipeline.run`` — the same function the CLI
and the tests use, so the console can no longer drift from the scripts. Jobs run
on a background thread; the browser polls ``/api/job/<id>``.

All v8 routes keep their response shapes. New in v9:
    GET /report            self-contained HTML audit report
    GET /api/summary       headline numbers of the last run
    GET /api/verified      pixel-verified pairs with verdicts (paper's 5 labels)
    GET /api/groups        duplicate/leak groups and mitigation summary
New in v9.3 (see docs/CHANGES_v9.3.md):
    POST /api/dataset/<key>/prepare       make a built-in dataset's real images available *before* any audit
    GET  /api/audit/contaminated          EVERY contaminated image / pair of the last audit (paged, nothing capped)
    GET  /api/audit/thumb|original/<id>   thumbnails / full files of the audited dataset
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
import uuid
import zipfile
import shutil
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, request, send_file, Response
from werkzeug.utils import secure_filename
from flask_cors import CORS
import numpy as np
import pandas as pd
from PIL import Image as PILImage

from src import pipeline, report, scalability, paper_tables, explorer, contaminated, pairview, rawimages
from src.config import (DATA_DIR, OUTPUT_DIR, TOP_K, SIM_WEIGHT, AGREEMENT_WEIGHT,
                        CONTAMINATION_LEVELS, SCALABILITY_SIZES, EMBED_DIMS,
                        DEFAULT_AUDIT_THRESHOLD, RunConfig)

APP_DIR = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024 * 1024  # allow large dataset ZIPs
CORS(app)
DEMO_DEFAULT = False


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"
    stage: str = ""
    progress: float = 0.0
    log: List[str] = field(default_factory=list)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    started: str = field(default_factory=lambda: datetime.now().isoformat())

    def say(self, message: str, progress: Optional[float] = None) -> None:
        self.log.append(f"{datetime.now().strftime('%H:%M:%S')}  {message}")
        self.stage = message
        if progress is not None:
            self.progress = progress
        print(f"[{self.id[:6]}] {message}", flush=True)


JOBS: Dict[str, Job] = {}
STATE: Dict[str, Any] = {"res": None, "image_root": None}
LOCK = threading.Lock()


def spawn(kind: str, target, *args) -> Job:
    job = Job(id=uuid.uuid4().hex, kind=kind)
    JOBS[job.id] = job

    def wrapper():
        job.status = "running"
        try:
            job.result = target(job, *args)
            job.status, job.progress = "done", 1.0
            job.say("complete")
        except Exception as exc:                        # noqa: BLE001
            job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
            job.say(f"failed — {job.error}")
            traceback.print_exc()

    threading.Thread(target=wrapper, daemon=True).start()
    return job


def _sanitize(o):
    """Recursively make ``o`` strict-JSON safe: NaN/Inf -> None, numpy -> python, DataFrame -> records,
    tuples/sets -> lists. (The old version string-replaced "NaN" in the serialised text, which also
    corrupted any value that merely contained those letters, and left Infinity untouched.)"""
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, dict):
        return {str(k): _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [_sanitize(v) for v in o]
    if isinstance(o, np.ndarray):
        return _sanitize(o.tolist())
    if isinstance(o, pd.DataFrame):
        return _sanitize(o.to_dict(orient="records"))
    if isinstance(o, pd.Series):
        return _sanitize(o.tolist())
    if isinstance(o, (Path, datetime)):
        return str(o)
    if o is pd.NaT:
        return None
    return str(o)


def _clean(o):
    return _sanitize(o)


def _records(df: pd.DataFrame, limit=None) -> list:
    df = df if limit is None else df.head(limit)
    return json.loads(df.to_json(orient="records"))


def _pairs_payload(res, limit: int = 12000) -> list:
    P = res["candidates"]
    P = P[~P.query_injected & ~P.neighbor_injected]
    cols = ["query_id", "neighbor_id", "query_split", "model_support", "agreement",
            "mean_similarity", "evidence_score", "evidence_band", "score"]
    cols += [c for c in P.columns if c.startswith("similarity_")]
    sub = P.sort_values("score", ascending=False).head(limit)
    sub = sub[[c for c in cols if c in sub.columns]]
    v = res.get("verified")
    if v is not None and len(v):
        sub = sub.merge(v[["query_id", "neighbor_id", "verdict", "ncc", "ssim", "annotation_conflict"]]
                        .drop_duplicates(["query_id", "neighbor_id"]), on=["query_id", "neighbor_id"], how="left")
    return _records(sub)


def _resolve_dataset_options(opts: Dict[str, Any]) -> tuple[str, dict]:
    """Resolve UI dataset names to the pipeline's native dataset/folder modes."""
    requested = str(opts.get("dataset", "cifar10"))
    extra = {}
    if requested.startswith("manual_"):            # dataset uploaded through /api/upload-dataset
        folder = DATA_DIR / "uploads" / requested
        if not folder.is_dir():
            raise ValueError(f"Uploaded dataset '{requested}' no longer exists on the server.")
        extra["folder"] = str(folder)
        return "folder", extra
    if requested == "folder":
        folder = opts.get("folder")
        if not folder:
            raise ValueError("Manual dataset is not configured. Upload a ZIP or provide a folder path.")
        extra["folder"] = str(Path(folder).resolve())
        return "folder", extra
    return requested, extra


def _pipeline(job: Job, opts: Dict[str, Any]) -> Dict[str, Any]:
    demo = bool(opts.get("demo", DEMO_DEFAULT))
    dataset_name, dataset_extra = _resolve_dataset_options(opts)
    extra = dict(dataset_extra)
    if demo:
        extra["demo_sizes"] = dict(n_train=2500, n_val=500, n_test=800, natural_leaks=16)
    # optional subset/source settings for coco / imagenet / medical (see src/dataset.SUBSET_DEFAULTS)
    sub = {k: opts[k] for k in ("max_classes", "train_per_class", "test_per_class", "max_side", "flag", "size")
           if opts.get(k) not in (None, "")}
    # quick-run caps from the environment (only if the request did not set them), e.g.
    #   LEAKGUARD_TRAIN_PER_CLASS=300 LEAKGUARD_TEST_PER_CLASS=60 python web/server.py
    for k, env in (("train_per_class", "LEAKGUARD_TRAIN_PER_CLASS"), ("test_per_class", "LEAKGUARD_TEST_PER_CLASS")):
        if k not in sub and os.environ.get(env, "").strip().isdigit():
            sub[k] = os.environ[env].strip()
    for k in ("max_classes", "train_per_class", "test_per_class", "max_side", "size"):
        if k in sub:
            sub[k] = int(sub[k])
    if sub:
        extra["dataset_options"] = sub
    cfg = RunConfig(
        dataset=dataset_name, demo=demo, root=DATA_DIR,
        models=tuple(opts.get("models", ["resnet", "vit", "clip"])),
        top_k=int(opts.get("k", TOP_K)),
        threshold=(float(opts["threshold"]) if opts.get("threshold") not in (None, "", "auto") else None),
        fusion=opts.get("fusion", "learned"), mitigation=opts.get("mitigation", "drop_eval"),
        flip_tta=bool(opts.get("flip_tta", True)), index_kind=opts.get("index", "auto"),
        sim_weight=float(opts.get("sim_weight", SIM_WEIGHT)),
        val_size=int(opts.get("val_size", 5000)), output_dir=OUTPUT_DIR, extra=extra)
    cfg.agreement_weight = 1.0 - cfg.sim_weight
    n = {"c": 0}

    def say(msg):
        n["c"] += 1
        job.say(msg, min(0.95, 0.05 + 0.1 * n["c"]))

    res = pipeline.run(cfg, say)
    image_root = Path(res["config"]["root"]) / ("demo" if demo else cfg.dataset) / "images"
    if cfg.dataset == "folder":
        image_root = Path(cfg.extra["folder"])
    report.build_report(res, image_root, OUTPUT_DIR / "audit_report.html")
    with LOCK:
        STATE.update(res=res, image_root=image_root, dataset_key=str(opts.get("dataset", cfg.dataset)))
    best = (res.get("detection", {}).get("learned") or res.get("detection", {}).get("heuristic") or {})
    return _clean({
        "dataset": opts.get("dataset", cfg.dataset), "models": list(cfg.models), "top_k": cfg.top_k, "threshold": best.get("threshold"),
        "manifest_rows": len(res["manifest"]), "splits": res["dataset_sizes"],
        "classes": sorted(res["manifest"]["class_name"].unique().tolist()),
        "exact_duplicates": len(res["exact_pairs"]), "perceptual_candidates": len(res["perceptual_pairs"]),
        "summary": {"flagged_candidate_pairs": len(res["flagged"]), "verdicts": res["verdict_counts"],
                    "mitigation": res["mitigation"], "detection": res.get("detection"), "ci": res.get("ci"),
                    "natural_leak_recall": res.get("natural_leak_recall")},
        "pairs": _pairs_payload(res)})


def _need():
    res = STATE.get("res")
    if res is None:
        raise RuntimeError("Run the pipeline first.")
    return res


def _contamination(job: Job, opts):
    res = _need(); det = res.get("detection") or {}
    best = det.get("learned") or det.get("heuristic")
    if not best:
        return {"injected": 0, "detection": None}
    rr = res["retrieval_recall"]["test"]
    return _clean({"injected": len(pd.read_csv(OUTPUT_DIR / "ground_truth_test.csv")), "mode": "mixed",
                   "detection": {k: best[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")},
                   "retrieval": {"retrieval_recall": rr},
                   "ranking": {"auroc": best["auroc"], "average_precision": best["ap"]},
                   "best": {k: best[k] for k in ("threshold", "f1", "precision", "recall")},
                   "recall_by_difficulty": _records(res["recall_by_difficulty"]),
                   "precision_vs_prevalence": _records(res["precision_vs_prevalence"])})


def _ablation(job: Job, opts):
    res = _need(); a = res["ablation"]
    rows = _records(a.rename(columns={"config": "configuration", "ap": "average_precision"}))
    a.to_csv(OUTPUT_DIR / "ablation.csv", index=False)
    return _clean({"rows": rows})


def _downstream(job: Job, opts):
    res = _need()
    if "sweep" not in res:
        raise RuntimeError("Pipeline was run without the downstream stage.")
    return _clean({"rows": _records(res["sweep"]), "original_vs_audited": _records(res["original_vs_audited"]),
                   "backbone": res.get("classifier_backbone")})


def _scalability(job: Job, opts):
    sizes = opts.get("sizes") or list(SCALABILITY_SIZES)
    job.say(f"benchmarking {len(sizes)} index sizes x flat/hnsw/ivf/ivfpq", 0.1)
    frame = scalability.benchmark(sizes, dim=int(opts.get("dim", 512)))
    frame.to_csv(OUTPUT_DIR / "scalability.csv", index=False)
    return _clean({"rows": _records(frame)})


# ----------------------------------------------------------------------------
@app.get("/")
def index() -> Response:
    return send_file(APP_DIR / "index.html")


@app.get("/static/<path:filename>")
def static_asset(filename: str):
    path = (APP_DIR / "static" / filename).resolve()
    static_root = (APP_DIR / "static").resolve()
    if static_root not in path.parents or not path.exists() or not path.is_file():
        return jsonify(error="static asset not found"), 404
    return send_file(path)


@app.get("/report")
def get_report():
    p = OUTPUT_DIR / "audit_report.html"
    return send_file(p) if p.exists() else (jsonify(error="no report yet — run the pipeline"), 404)



@app.get("/api/datasets")
def datasets():
    """Return built-in dataset availability and locally configured datasets."""
    items = []
    for key, label, description in (
        ("cifar10", "CIFAR-10", "Built-in benchmark; downloaded/prepared on first run."),
        ("cifar100", "CIFAR-100", "Built-in benchmark; downloaded/prepared on first run."),
        ("coco", "COCO 2017", "Dominant-object classification subset; val2017 + annotations download on first run "
                             "(put train2017 in data/coco/raw/ for the official split)."),
        ("imagenet", "ImageNet", "Class-balanced ILSVRC-2012 subset; place the raw data in data/imagenet/raw/ first."),
        ("medical", "Medical (MedMNIST PathMNIST)", "Colon-pathology tiles; downloaded/prepared on first run "
                                                      "(pip install medmnist)."),
        ("demo", "Synthetic demo", "Procedural images; created by the first demo pipeline run."),
    ):
        p = DATA_DIR / key
        info = {"key": key, "label": label, "description": description, "ready": False,
                "path": str(p), "nTrain": 0, "nVal": 0, "nTest": 0, "classes": []}
        try:                                    # ready = real image files are on this server
            ix = _registry().get(key)
            c = ix.counts()
            info.update(ready=True, nTrain=c["train"], nVal=c["val"], nTest=c["test"], classes=ix.classes())
        except FileNotFoundError:
            pass
        except Exception:                       # unreadable dataset: report as not ready
            traceback.print_exc()
        items.append(info)
    reg = DATA_DIR / "uploads" / "registry.json"
    if reg.exists():
        try:
            items.extend(json.loads(reg.read_text()))
        except Exception:
            pass
    return jsonify(datasets=items)


def _find_dataset_root(base: Path) -> Path:
    """Find a directory containing train/ and test/ after ZIP extraction."""
    if (base / "train").is_dir() and (base / "test").is_dir():
        return base
    candidates = []
    for p in base.rglob("*"):
        if p.is_dir() and (p / "train").is_dir() and (p / "test").is_dir():
            candidates.append(p)
    if candidates:
        return min(candidates, key=lambda p: len(p.parts))
    raise ValueError("Uploaded dataset must contain train/ and test/ folders. Each split should contain class folders with images.")


@app.post("/api/upload-dataset")
def upload_dataset():
    """Upload a ZIP containing an ImageFolder-style dataset."""
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(error="No dataset ZIP was uploaded."), 400
    filename = secure_filename(f.filename)
    if not filename.lower().endswith(".zip"):
        return jsonify(error="Please upload a .zip dataset. Expected train/<class>/... and test/<class>/... folders."), 400

    uploads = DATA_DIR / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:10]
    staging = uploads / f"_staging_{uid}"
    staging.mkdir(parents=True, exist_ok=True)
    archive = staging / filename
    try:
        f.save(archive)
        with zipfile.ZipFile(archive) as z:
            # Protect against path traversal.
            base = staging.resolve()
            for member in z.infolist():
                target = (staging / member.filename).resolve()
                if base not in target.parents and target != base:
                    raise ValueError("Unsafe ZIP path detected.")
            z.extractall(staging)
        archive.unlink(missing_ok=True)                 # free the ZIP's disk space before the move

        source_root = _find_dataset_root(staging)
        key = f"manual_{uid}"
        final = uploads / key
        if final.exists():
            shutil.rmtree(final)
        shutil.move(str(source_root), str(final))        # was copytree: doubled disk use for big ZIPs
        shutil.rmtree(staging, ignore_errors=True)

        # Build a lightweight inventory without loading image pixels.
        from src.dataset import prepare_folder
        manifest = prepare_folder(final, seed=42)
        counts = manifest["split"].value_counts().to_dict()
        classes = sorted(manifest["class_name"].unique().tolist())
        info = {
            "key": key,
            "label": filename.rsplit(".", 1)[0],
            "description": "Uploaded manual dataset",
            "ready": True,
            "path": str(final),
            "nTrain": int(counts.get("train", 0)),
            "nVal": int(counts.get("val", 0)),
            "nTest": int(counts.get("test", 0)),
            "classes": classes,
        }
        reg = uploads / "registry.json"
        registry = []
        if reg.exists():
            try:
                registry = json.loads(reg.read_text())
            except Exception:
                registry = []
        registry = [x for x in registry if x.get("key") != key] + [info]
        reg.write_text(json.dumps(registry, indent=2))
        return jsonify(dataset=info)
    except Exception as exc:
        shutil.rmtree(staging, ignore_errors=True)
        return jsonify(error=str(exc)), 400


@app.get("/api/health")
def health():
    return jsonify(status="ok", demo=DEMO_DEFAULT, version="v9", project=str(PROJECT_ROOT),
                   outputs=str(OUTPUT_DIR), has_run=STATE.get("res") is not None)


@app.get("/api/config")
def get_config():
    return jsonify(top_k=TOP_K, threshold=DEFAULT_AUDIT_THRESHOLD, sim_weight=SIM_WEIGHT,
                   agreement_weight=AGREEMENT_WEIGHT, embed_dims=EMBED_DIMS,
                   contamination_levels=list(CONTAMINATION_LEVELS), scalability_sizes=list(SCALABILITY_SIZES),
                   fusion_modes=["heuristic", "learned"], mitigation=["drop_eval", "drop_train", "regroup", "drop_both"])


@app.post("/api/run/<kind>")
def start(kind: str):
    handlers = {"pipeline": _pipeline, "contamination": _contamination, "ablation": _ablation,
                "downstream": _downstream, "scalability": _scalability}
    if kind not in handlers:
        return jsonify(error=f"unknown job '{kind}'"), 404
    job = spawn(kind, handlers[kind], request.get_json(silent=True) or {})
    return jsonify(job_id=job.id, status=job.status), 202


@app.get("/api/job/<job_id>")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        return jsonify(error="no such job"), 404
    payload = asdict(job); payload["log"] = job.log[-200:]
    return jsonify(payload)


@app.get("/api/pairs")
def pairs():
    res = STATE.get("res")
    if res is None:
        return jsonify(error="no audit in memory — run the pipeline first"), 409
    P = res["candidates"]; P = P[~P.query_injected & ~P.neighbor_injected]
    tau = request.args.get("threshold", type=float)
    frame = P if tau is None else P[P["score"] >= tau]
    limit = request.args.get("limit", default=5000, type=int)
    return jsonify(count=len(frame), rows=_records(frame.sort_values("score", ascending=False), limit))


@app.get("/api/threshold-sweep")
def sweep():
    res = STATE.get("res")
    if res is None or "threshold_curve" not in res:
        return jsonify(error="no ground truth — run the pipeline with injection enabled"), 409
    c = res["threshold_curve"]
    grid = np.linspace(c.threshold.min(), c.threshold.max(), 51)
    rows = [c.iloc[(c.threshold - g).abs().argmin()] for g in grid]
    return jsonify(rows=[dict(threshold=float(r.threshold), flagged=int(r.flagged), true_positives=int(r.tp),
                              false_positives=int(r.fp), false_negatives=int(r.fn), precision=float(r.precision),
                              recall=float(r.recall), f1=float(r.f1)) for r in rows])


@app.get("/api/summary")
def summary():
    res = STATE.get("res")
    if res is None:
        p = OUTPUT_DIR / "summary.json"
        return (jsonify(json.loads(p.read_text())) if p.exists() else (jsonify(error="no run"), 409))
    keep = ("detection", "ci", "retrieval_recall", "verdict_counts", "mitigation", "natural_leak_recall",
            "verification_thresholds", "timings_s", "dataset_sizes", "classifier_backbone")
    return jsonify(_clean({k: res[k] for k in keep if k in res}))


@app.get("/api/verified")
def verified():
    res = STATE.get("res")
    if res is None:
        return jsonify(error="no audit in memory"), 409
    v = res["verified"]
    if request.args.get("verdict"):
        v = v[v.verdict == request.args["verdict"]]
    return jsonify(count=len(v), rows=_clean(_records(v.sort_values("score", ascending=False), request.args.get("limit", 500, int))))


@app.get("/api/groups")
def groups():
    res = STATE.get("res")
    if res is None:
        return jsonify(error="no audit in memory"), 409
    g = res["groups"].copy(); g["members"] = g["members"].map(list)
    return jsonify(mitigation=_clean(res["mitigation"]), groups=_clean(_records(g, 500)))


@app.get("/api/image/<image_id>")
def image(image_id: str):
    res, root = STATE.get("res"), STATE.get("image_root")
    if res is None:
        mp = OUTPUT_DIR / "manifest.csv"
        return jsonify(error="no manifest — run the pipeline first"), 409
    man = res["manifest_all"]
    row = man[man["image_id"] == image_id]
    if row.empty:
        return jsonify(error=f"no image '{image_id}' in the manifest"), 404
    root = Path(root).resolve(); path = (root / str(row.iloc[0]["file_path"])).resolve()
    if root not in path.parents:
        return jsonify(error="path outside the image root"), 403
    if not path.exists():
        return jsonify(error="file is in the manifest but missing on disk"), 404
    resp = send_file(path); resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


@app.get("/api/thumbnails")
def thumbnails():
    res = STATE.get("res")
    if res is None:
        return jsonify(error="no manifest in memory"), 409
    frame = res["manifest"]
    split, klass = request.args.get("split"), request.args.get("class")
    if split and split != "all":
        frame = frame[frame["split"] == split]
    if klass and klass != "all":
        frame = frame[frame["class_name"] == klass]
    off = request.args.get("offset", 0, int); lim = min(request.args.get("limit", 120, int), 500)
    return jsonify(total=len(frame), classes=sorted(res["manifest"]["class_name"].unique().tolist()),
                   rows=_records(frame.iloc[off:off + lim]))


# ------------------------------------------------------------------ image explorer
_REG: Dict[str, Any] = {"paths": None, "reg": None}


def _registry() -> "explorer.Registry":
    """Registry bound to the *current* DATA_DIR/OUTPUT_DIR (tests and --root can change them)."""
    paths = (str(DATA_DIR), str(OUTPUT_DIR))
    if _REG["paths"] != paths:
        _REG.update(paths=paths, reg=explorer.Registry(DATA_DIR, Path(OUTPUT_DIR) / "explorer"))
    return _REG["reg"]


def _index_or_error(key: str):
    try:
        return _registry().get(key), None
    except FileNotFoundError as exc:
        return None, (jsonify(error=str(exc)), 404)


def _audit_lookup(ix) -> Dict[tuple, dict]:
    """Verdicts of the last full audit for pairs of *this* dataset (empty if none / different data)."""
    res = STATE.get("res")
    if res is None or STATE.get("dataset_key") != ix.key:
        return {}
    try:
        man = res["manifest"].set_index("image_id")["file_path"]
        mine = ix.manifest.set_index("image_id")["file_path"]
        common = man.index.intersection(mine.index)
        if len(common) != len(man) or not (man.loc[common].values == mine.loc[common].values).all():
            return {}                      # the audit ran on different files: do not mislabel pairs
    except Exception:
        return {}
    cache = STATE.get("_audit_cache")
    if cache and cache[0] is res:
        return cache[1]
    v = res["verified"]
    out = {}
    for r in v.itertuples(index=False):
        out[tuple(sorted((r.query_id, r.neighbor_id)))] = dict(
            verdict=str(r.verdict), stage=str(r.stage), audit_score=_sanitize(float(r.score)),
            ncc=_sanitize(float(r.ncc)), ssim=_sanitize(float(r.ssim)),
            label_conflict=bool(getattr(r, "annotation_conflict", False)))
    STATE["_audit_cache"] = (res, out)
    return out


@app.get("/api/dataset/<key>/status")
def ds_status(key: str):
    ix, err = _index_or_error(key)
    return err if err else jsonify(ix.status())


@app.post("/api/dataset/<key>/index")
def ds_index(key: str):
    ix, err = _index_or_error(key)
    if err:
        return err
    ix.start()
    return jsonify(ix.status()), 202


@app.get("/api/dataset/<key>/images")
def ds_images(key: str):
    """The real images of a dataset (paged). Starts the similarity index in the background."""
    ix, err = _index_or_error(key)
    if err:
        return err
    if ix.state == "idle":                       # a failed build is retried only by an explicit POST /index
        ix.start()
    a = request.args
    min_sim = a.get("min_sim", explorer.SIM_LIKELY_DUPLICATE, float)
    page = ix.images(split=a.get("split", "all"), klass=a.get("class", "all"), q=a.get("q", ""),
                     offset=max(0, a.get("offset", 0, int)), limit=min(a.get("limit", 120, int), 2000),
                     similar_only=a.get("similar_only", "0") in ("1", "true"), min_sim=min_sim)
    return jsonify(_clean(dict(page, counts=ix.counts(), classes=ix.classes(), index=ix.status(),
                               audited=bool(_audit_lookup(ix)))))


def _file_response(ix, image_id: str, size: Optional[int]):
    src = ix.path_of(image_id)
    if src is None:
        return jsonify(error=f"no image '{image_id}' in this dataset"), 404
    root = Path(ix.root).resolve()
    src = src.resolve()
    if root not in src.parents:                          # ids come from the manifest, but never trust paths
        return jsonify(error="path outside the dataset"), 403
    if not src.exists():
        return jsonify(error="file is in the manifest but missing on disk"), 404
    if size is None:
        resp = send_file(src)
    else:
        size = min(explorer.THUMB_SIZES, key=lambda s: abs(s - size))
        dst = ix.cache_dir / "thumbs" / str(size) / f"{image_id}.{explorer.thumb_ext(src)}"
        try:
            if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                explorer.make_thumbnail(src, dst, size)
        except Exception as exc:                         # noqa: BLE001  (corrupt / non-image file)
            return jsonify(error=f"cannot decode this file as an image: {exc}"), 415
        resp = send_file(dst)
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


@app.get("/api/dataset/<key>/thumb/<image_id>")
def ds_thumb(key: str, image_id: str):
    ix, err = _index_or_error(key)
    return err if err else _file_response(ix, image_id, request.args.get("size", 128, int))


@app.get("/api/dataset/<key>/original/<image_id>")
def ds_original(key: str, image_id: str):
    ix, err = _index_or_error(key)
    return err if err else _file_response(ix, image_id, None)


@app.get("/api/dataset/<key>/similar/<image_id>")
def ds_similar(key: str, image_id: str):
    """Images that look like ``image_id`` (all splits), with the audit verdict when one exists."""
    ix, err = _index_or_error(key)
    if err:
        return err
    row = ix.row(image_id)
    if row is None:
        return jsonify(error=f"no image '{image_id}' in this dataset"), 404
    try:
        with PILImage.open(ix.path_of(image_id)) as im:
            row["width"], row["height"] = im.size
    except Exception:
        row["width"] = row["height"] = None
    if not ix.ready:
        if ix.state == "idle":
            ix.start()
        return jsonify(_clean(dict(image=row, index=ix.status(), rows=[], n_above=0))), 202
    a = request.args
    min_sim = a.get("min_sim", explorer.SIM_LIKELY_DUPLICATE, float)
    out = ix.similar(image_id, k=min(a.get("k", 24, int), 200), min_sim=min_sim)
    audit = _audit_lookup(ix)
    for r in out["rows"]:
        r.update(audit.get(tuple(sorted((image_id, r["id"]))), {}))
    return jsonify(_clean(dict(out, image=row, index=ix.status(), audited=bool(audit))))


@app.get("/api/dataset/<key>/pairs")
def ds_pairs(key: str):
    """Every similar pair in the dataset (most similar first), merged with audit verdicts."""
    ix, err = _index_or_error(key)
    if err:
        return err
    if not ix.ready:
        if ix.state == "idle":
            ix.start()
        return jsonify(_clean(dict(index=ix.status(), rows=[], total=0))), 202
    a = request.args
    audit = _audit_lookup(ix)
    confirmed = [k for k, v in audit.items() if v["stage"] == "flagged" and v["verdict"].startswith("confirmed")]
    out = ix.pairs(min_sim=a.get("min_sim", explorer.SIM_LIKELY_DUPLICATE, float),
                   cross_only=a.get("cross", "1") in ("1", "true"), offset=max(0, a.get("offset", 0, int)),
                   limit=min(a.get("limit", 60, int), 200), extra=confirmed)
    for r in out["rows"]:
        r.update(audit.get(tuple(sorted((r["a"]["id"], r["b"]["id"]))), {}))
    return jsonify(_clean(dict(out, index=ix.status(), audited=bool(audit))))



# ------------------------------------------------- raw dataset before any audit
def _prepare(job: Job, key: str, opts: Dict[str, Any]) -> Dict[str, Any]:
    """Download / prepare a built-in dataset so its *real* images can be browsed without running an audit."""
    demo = key == "demo" or bool(opts.get("demo", DEMO_DEFAULT) and key == "demo")
    extra: Dict[str, Any] = {}
    if demo:
        extra["demo_sizes"] = dict(n_train=2500, n_val=500, n_test=800, natural_leaks=16)
    sub = {k: opts[k] for k in ("max_classes", "train_per_class", "test_per_class", "max_side", "flag", "size")
           if opts.get(k) not in (None, "")}
    # quick-run caps from the environment (only if the request did not set them), e.g.
    #   LEAKGUARD_TRAIN_PER_CLASS=300 LEAKGUARD_TEST_PER_CLASS=60 python web/server.py
    for k, env in (("train_per_class", "LEAKGUARD_TRAIN_PER_CLASS"), ("test_per_class", "LEAKGUARD_TEST_PER_CLASS")):
        if k not in sub and os.environ.get(env, "").strip().isdigit():
            sub[k] = os.environ[env].strip()
    for k in ("max_classes", "train_per_class", "test_per_class", "max_side", "size"):
        if k in sub:
            sub[k] = int(sub[k])
    if sub:
        extra["dataset_options"] = sub
    cfg = RunConfig(dataset=key, demo=demo, root=DATA_DIR, val_size=int(opts.get("val_size", 5000)),
                    output_dir=OUTPUT_DIR, extra=extra)
    job.say(f"preparing {key} (first time this downloads / unpacks the images)", 0.1)
    nat, _, _ = pipeline.prepare_dataset(cfg)
    c = nat["split"].value_counts().to_dict()
    job.say(f"{len(nat)} images ready", 0.95)
    return _clean({"key": key, "images": len(nat), "splits": c})


@app.post("/api/dataset/<key>/prepare")
def ds_prepare(key: str):
    if key.startswith("manual_") or key not in ("cifar10", "cifar100", "coco", "imagenet", "medical", "demo"):
        return jsonify(error="this dataset is already on the server or cannot be prepared automatically"), 400
    job = spawn("prepare", _prepare, key, request.get_json(silent=True) or {})
    return jsonify(job_id=job.id, status=job.status), 202


# ------------------------------------------------ every contaminated image (after an audit)
def _audit_state():
    """(res, image_root) of the last audit - in memory, or reloaded from outputs/ after a restart."""
    res, root = STATE.get("res"), STATE.get("image_root")
    if res is not None and root is not None:
        return res, Path(root)
    saved = STATE.get("_saved")
    if saved is None:
        saved = contaminated.load_saved(OUTPUT_DIR) or False
        STATE["_saved"] = saved
    return (saved[0], saved[1]) if saved else (None, None)


def _cont_tables(res, scope: str):
    cache = STATE.setdefault("_cont_cache", {})
    hit = cache.get(scope)
    if hit is not None and hit[0] is res:
        return hit[1], hit[2]
    P = contaminated.contaminated_pairs(res, scope)
    I = contaminated.contaminated_images(res, scope, pairs=P)
    cache[scope] = (res, P, I)
    return P, I


@app.get("/api/audit/contaminated")
def audit_contaminated():
    """All contaminated images (``view=images``) or pairs (``view=pairs``) of the last audit, paged.
    ``limit`` up to 5000 per request; the console keeps requesting pages until everything is loaded."""
    res, _ = _audit_state()
    if res is None:
        return jsonify(error="no audit yet - run the pipeline first"), 409
    a = request.args
    scope = a.get("scope", "confirmed")
    if scope not in contaminated.SCOPES:
        return jsonify(error=f"scope must be one of {list(contaminated.SCOPES)}"), 400
    view = a.get("view", "images")
    P, I = _cont_tables(res, scope)
    split, klass, q = a.get("split", "all"), a.get("class", "all"), a.get("q", "").strip().lower()
    off, lim = max(0, a.get("offset", 0, int)), min(max(1, a.get("limit", 500, int)), 5000)
    if view == "pairs":
        F = P
        if split != "all":
            F = F[F["eval_split"] == split]
        if klass != "all":
            F = F[(F["eval_class"] == klass) | (F["source_class"] == klass)]
        if q:
            F = F[F["eval_id"].str.lower().str.contains(q, regex=False) | F["source_id"].str.lower().str.contains(q, regex=False)]
    else:
        F = I
        if split != "all":
            F = F[F["split"] == split]
        if a.get("role", "all") != "all":
            F = F[F["role"] == a["role"]]
        if klass != "all":
            F = F[F["class_name"] == klass]
        if q:
            F = F[F["image_id"].str.lower().str.contains(q, regex=False)]
    if STATE.get("_cont_counts", {}).get("res") is not res:
        cnt = {}
        for sc in contaminated.SCOPES:                      # reuse the cached tables
            P_, I_ = _cont_tables(res, sc)
            cnt[sc] = dict(pairs=int(len(P_)), images=int(len(I_)),
                           evaluation_images=int((I_["role"] == "evaluation").sum()) if len(I_) else 0,
                           source_images=int((I_["role"] == "source").sum()) if len(I_) else 0)
        STATE["_cont_counts"] = dict(res=res, counts=cnt)
    man = res["manifest"]
    return jsonify(_clean(dict(
        view=view, scope=scope, total=int(len(F)), offset=off, rows=_records(F.iloc[off:off + lim]),
        counts=STATE["_cont_counts"]["counts"],
        splits={k: int(v) for k, v in man["split"].value_counts().items()},
        n_images=int(len(man)), classes=sorted(man["class_name"].astype(str).unique().tolist()),
        mitigation=res.get("mitigation"))))


def _audit_file(image_id: str, size: Optional[int]):
    res, root = _audit_state()
    if res is None:
        return jsonify(error="no audit yet - run the pipeline first"), 409
    man = res["manifest"]
    row = man[man["image_id"] == image_id]
    if row.empty:
        return jsonify(error=f"no image '{image_id}' in the audited dataset"), 404
    root = root.resolve(); src = (root / str(row.iloc[0]["file_path"])).resolve()
    if root not in src.parents:
        return jsonify(error="path outside the image root"), 403
    if not src.exists():
        return jsonify(error="file is in the manifest but missing on disk"), 404
    if size is None:
        resp = send_file(src)
    else:
        size = min(explorer.THUMB_SIZES, key=lambda s: abs(s - size))
        dst = Path(OUTPUT_DIR) / "explorer" / "_audit" / "thumbs" / str(size) / f"{image_id}.{explorer.thumb_ext(src)}"
        try:
            if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                explorer.make_thumbnail(src, dst, size)
        except Exception as exc:                                  # noqa: BLE001
            return jsonify(error=f"cannot decode this file as an image: {exc}"), 415
        resp = send_file(dst)
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


@app.get("/api/audit/thumb/<image_id>")
def audit_thumb(image_id: str):
    return _audit_file(image_id, request.args.get("size", 160, int))


@app.get("/api/audit/original/<image_id>")
def audit_original(image_id: str):
    return _audit_file(image_id, None)



# ------------------------------------------------ candidate pairs: processed + raw side by side (v9.5)
# The audit ran on the PROCESSED images (the already-split dataset). The raw originals are served here
# for display only - nothing below feeds them back into hashing, features, retrieval or verification.
def _raw_resolver(res, root: Path):
    dd = res.get("data_dir") or str(root)
    key = ("_raw_resolver", str(dd), str(root))
    hit = STATE.get(key)
    if hit is None:
        hit = rawimages.RawResolver(Path(dd), Path(root))
        STATE[key] = hit
    return hit


def _pair_table(res):
    hit = STATE.get("_pair_cache")
    if hit is not None and hit[0] is res:
        return hit[1]
    T = pairview.build_table(res)
    STATE["_pair_cache"] = (res, T)
    return T


@app.get("/api/audit/candidates")
def audit_candidates():
    """Real candidate pairs of the last audit (natural images only), paged, with verdicts."""
    res, root = _audit_state()
    if res is None:
        return jsonify(error="no audit yet - run the pipeline first"), 409
    if res.get("candidates") is None:
        return jsonify(error="this audit has no candidate table (outputs/candidates.csv is missing) - run the pipeline again"), 409
    T = _pair_table(res)
    a = request.args
    F = pairview.select(T, scope=a.get("scope", "flagged"), split=a.get("split", "all"),
                        verdict=a.get("verdict", "all"), q=a.get("q", ""),
                        cross_class=a.get("cross_class", "0") in ("1", "true"))
    off, lim = max(0, a.get("offset", 0, int)), min(max(1, a.get("limit", 100, int)), 1000)
    man = res["manifest"]
    return jsonify(_clean(dict(
        total=int(len(F)), offset=off, rows=pairview.to_rows(F.iloc[off:off + lim]),
        counts=pairview.counts(T), models=pairview.similarity_models(T) if len(T) else [],
        splits={k: int(v) for k, v in man["split"].value_counts().items()},
        raw_kinds={k: int(v) for k, v in (man["raw_ref"].map(rawimages.kind_of).value_counts().items()
                                          if "raw_ref" in man else [])},
        dataset=res.get("dataset_key") or (res.get("config") or {}).get("dataset"))))


@app.get("/api/audit/pair")
def audit_pair():
    """Detail of one pair: metrics + for each image the processed file and the raw original."""
    res, root = _audit_state()
    if res is None:
        return jsonify(error="no audit yet - run the pipeline first"), 409
    qid, nid = request.args.get("query", ""), request.args.get("neighbor", "")
    T = _pair_table(res)
    row = T[(T["query_id"] == qid) & (T["neighbor_id"] == nid)] if len(T) else T
    if row.empty:
        return jsonify(error="that pair is not in the candidate table"), 404
    rs = _raw_resolver(res, root)
    root = Path(root).resolve()
    images = {}
    for role, iid in (("query", qid), ("neighbor", nid)):
        info = pairview.image_info(res, iid)
        proc = (root / info["file_path"]).resolve()
        if root not in proc.parents:
            return jsonify(error="path outside the image root"), 403
        images[role] = dict(info, raw=rs.describe(info["raw_ref"], proc if proc.exists() else None))
    return jsonify(_clean(dict(pair=pairview.to_rows(row)[0], images=images)))


def _raw_response(rs, ref: str, processed: Optional[Path], size: Optional[int], image_id: str):
    if rawimages.kind_of(ref) == "none":
        return jsonify(error="no raw original is recorded for this image"), 404
    img = rs.open(ref, processed)
    if img is None:
        return jsonify(error="the raw original is not available on this server"), 404
    data, mime = rawimages.thumb_bytes(img, size)
    resp = Response(data, mimetype=mime)
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


@app.get("/api/audit/raw/<image_id>")
def audit_raw(image_id: str):
    """The raw original behind an audited image (display only). ``?size=`` = longest side, omitted = full."""
    res, root = _audit_state()
    if res is None:
        return jsonify(error="no audit yet - run the pipeline first"), 409
    info = pairview.image_info(res, image_id)
    if info is None:
        return jsonify(error=f"no image '{image_id}' in the audited dataset"), 404
    root = Path(root).resolve()
    proc = (root / info["file_path"]).resolve()
    if root not in proc.parents:
        return jsonify(error="path outside the image root"), 403
    size = request.args.get("size", type=int)
    return _raw_response(_raw_resolver(res, root), info["raw_ref"], proc if proc.exists() else None, size, image_id)


@app.get("/api/dataset/<key>/raw/<image_id>")
def ds_raw(key: str, image_id: str):
    """Raw original of a dataset image *before* any audit (display only)."""
    ix, err = _index_or_error(key)
    if err:
        return err
    i = ix.pos.get(image_id)
    if i is None:
        return jsonify(error=f"no image '{image_id}' in this dataset"), 404
    ref = str(ix.manifest.iloc[i].get("raw_ref", "") or "")
    dd = Path(ix.root) if key.startswith("manual_") else Path(DATA_DIR) / key
    return _raw_response(rawimages.RawResolver(dd, Path(ix.root)), ref, ix.path_of(image_id),
                         request.args.get("size", type=int), image_id)


ALLOWED = {"manifest.csv", "candidates.csv", "flagged.csv", "verified.csv", "confirmed.csv", "leak_groups.csv",
           "audited_manifest.csv", "ablation.csv", "sweep.csv", "original_vs_audited.csv", "scalability.csv",
           "ground_truth_test.csv", "ground_truth_val.csv", "threshold_curve.csv", "summary.json", "audit_report.html",
           "contaminated_images.csv", "contaminated_pairs.csv"}


@app.get("/api/download/<name>")
def download(name: str):
    if name not in ALLOWED:
        return jsonify(error="not an audit artefact"), 404
    path = OUTPUT_DIR / name
    return send_file(path, as_attachment=True) if path.exists() else (jsonify(error=f"{name} not produced yet"), 404)


def main() -> None:
    global DEMO_DEFAULT
    ap = argparse.ArgumentParser(description="LeakGuard audit console server")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--demo", action="store_true"); ap.add_argument("--debug", action="store_true")
    a = ap.parse_args(); DEMO_DEFAULT = a.demo
    print(f"\n  LeakGuard v9 console  →  http://{a.host}:{a.port}\n  outputs  {OUTPUT_DIR}\n"
          f"  mode     {'demo (procedural data, surrogate backbones)' if a.demo else 'full'}\n")
    app.run(host=a.host, port=a.port, debug=a.debug, threaded=True)


if __name__ == "__main__":
    main()
