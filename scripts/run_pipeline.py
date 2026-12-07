#!/usr/bin/env python
"""Run the complete LeakGuard audit (all stages) and write every artefact.

Examples
  python scripts/run_pipeline.py --demo                       # offline, no weights
  python scripts/run_pipeline.py --dataset cifar10            # paper setup
  python scripts/run_pipeline.py --dataset cifar100 --models resnet vit clip dinov2
  python scripts/run_pipeline.py --dataset folder --folder /data/mydataset   # train/ val/ test/ class dirs
  python scripts/run_pipeline.py --dataset coco                # val2017 auto-download; train2017 optional
  python scripts/run_pipeline.py --dataset imagenet --source /data/ILSVRC2012 --max-classes 100
  python scripts/run_pipeline.py --dataset medical             # MedMNIST PathMNIST (pip install medmnist)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import pipeline, report, paper_tables, scalability
from src.config import RunConfig, DATA_DIR, OUTPUT_DIR, EMBED_DIMS, MITIGATION_STRATEGIES


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "coco", "imagenet", "medical", "folder", "demo"])
    ap.add_argument("--folder", help="root of an ImageFolder-style dataset (with --dataset folder)")
    ap.add_argument("--demo", action="store_true", help="procedural data + pixel surrogate backbones; no downloads")
    ap.add_argument("--demo-scale", type=float, default=1.0)
    ap.add_argument("--models", nargs="+", default=["resnet", "vit", "clip"], choices=list(EMBED_DIMS))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--index", default="auto", choices=["auto", "flat", "hnsw", "ivf", "ivfpq"])
    ap.add_argument("--no-flip", action="store_true", help="disable flip test-time augmentation")
    ap.add_argument("--no-csls", action="store_true")
    ap.add_argument("--fusion", default="learned", choices=["heuristic", "learned"])
    ap.add_argument("--calibration", default="f1", choices=["f1", "precision", "fixed"])
    ap.add_argument("--threshold", type=float, help="fix tau instead of calibrating it on the val split")
    ap.add_argument("--mitigation", default="drop_eval", choices=MITIGATION_STRATEGIES)
    ap.add_argument("--no-inject", action="store_true", help="audit only (no ground truth, no calibration)")
    ap.add_argument("--no-downstream", action="store_true")
    ap.add_argument("--backbone", help="embedding used by the downstream classifiers")
    ap.add_argument("--ann-benchmark", action="store_true", help="also run the FAISS index benchmark")
    ap.add_argument("--val-size", type=int, default=5000)
    ap.add_argument("--source", help="raw COCO / ImageNet location (default <root>/<dataset>/raw)")
    ap.add_argument("--max-classes", type=int, help="coco/imagenet/medical: use at most this many classes")
    ap.add_argument("--train-per-class", type=int); ap.add_argument("--test-per-class", type=int)
    ap.add_argument("--max-side", type=int, help="coco/imagenet: downscale images so the longer side <= this")
    ap.add_argument("--medical-flag", help="MedMNIST dataset for --dataset medical (default pathmnist)")
    ap.add_argument("--medical-size", type=int, help="MedMNIST resolution: 28, 64, 128 or 224")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--root", default=str(DATA_DIR))
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    a = ap.parse_args()

    demo = a.demo or a.dataset == "demo"
    extra = {}
    if a.folder:
        extra["folder"] = a.folder
    sub = dict(max_classes=a.max_classes, train_per_class=a.train_per_class, test_per_class=a.test_per_class,
               max_side=a.max_side, flag=a.medical_flag, size=a.medical_size,
               source=(Path(a.source) if a.source and a.dataset in ("coco", "imagenet") else None))
    sub = {k: v for k, v in sub.items() if v is not None}
    if sub:
        extra["dataset_options"] = sub
    if demo:
        s = a.demo_scale
        extra["demo_sizes"] = dict(n_train=int(2500 * s), n_val=int(500 * s), n_test=int(800 * s), natural_leaks=max(6, int(16 * s)))
    native_dataset = ("cifar10" if a.dataset == "demo" else a.dataset)
    cfg = RunConfig(dataset=native_dataset, root=Path(a.root), demo=demo,
                    seed=a.seed, models=tuple(a.models), top_k=a.k, index_kind=a.index,
                    flip_tta=not a.no_flip, csls=not a.no_csls, threshold=a.threshold,
                    calibration=a.calibration, fusion=a.fusion, mitigation=a.mitigation,
                    inject=not a.no_inject, downstream=not a.no_downstream and not a.no_inject,
                    classifier_backbone=a.backbone, output_dir=Path(a.out), val_size=a.val_size, extra=extra)
    res = pipeline.run(cfg)

    root = Path(a.folder) if a.dataset == "folder" else Path(a.root) / ("demo" if demo else cfg.dataset) / "images"
    out = Path(a.out)
    ann = None
    if a.ann_benchmark:
        ann = scalability.benchmark(sizes=(10_000, 20_000, 40_000), dim=512)
        ann.to_csv(out / "scalability.csv", index=False)
    report.build_report(res, root, out / "audit_report.html")
    paper_tables.make_tables(res, out / "paper_tables", ann)

    det = res.get("detection", {})
    best = det.get("learned") or det.get("heuristic")
    print("\n================ LeakGuard summary ================")
    print("splits:", res["dataset_sizes"])
    if best:
        ci = res["ci"]
        print(f"held-out detection @ tau={best['threshold']:.3f}:  P={best['precision']:.3f}  R={best['recall']:.3f}  "
              f"F1={best['f1']:.3f}  (F1 95% CI {ci['f1'][0]:.3f}-{ci['f1'][1]:.3f})  AUROC={best['auroc']:.4f}")
    print("verdicts on natural data:", res["verdict_counts"])
    print("mitigation:", {k: v for k, v in res["mitigation"].items() if k in ('strategy', 'leak_groups', 'removed', 'moved')})
    if "natural_leak_recall" in res:
        print("planted natural leaks recovered:", res["natural_leak_recall"])
    print(f"\nreport  -> {out / 'audit_report.html'}\ntables  -> {out / 'paper_tables'}\ntimings -> {res['timings_s']}")


if __name__ == "__main__":
    main()
