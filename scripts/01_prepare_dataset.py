#!/usr/bin/env python
"""Build and validate the dataset manifest only (paper Sec III-A)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import dataset
from src.config import OUTPUT_DIR, DATA_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "coco", "imagenet", "medical", "folder", "demo"])
    ap.add_argument("--folder"); ap.add_argument("--root", default=str(DATA_DIR))
    ap.add_argument("--source", help="raw COCO / ImageNet location (default <root>/<dataset>/raw)")
    ap.add_argument("--max-classes", type=int); ap.add_argument("--train-per-class", type=int)
    ap.add_argument("--test-per-class", type=int); ap.add_argument("--max-side", type=int)
    ap.add_argument("--medical-flag", help="MedMNIST dataset for --dataset medical (default pathmnist)")
    ap.add_argument("--medical-size", type=int, help="MedMNIST resolution: 28, 64, 128 or 224")
    ap.add_argument("--out", default=str(OUTPUT_DIR / "manifest.csv")); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    root = Path(a.root)
    if a.dataset == "demo":
        m = dataset.prepare_demo(root / "demo", seed=a.seed)
    elif a.dataset == "folder":
        m = dataset.prepare_folder(Path(a.folder), seed=a.seed)
    else:
        opts = dict(max_classes=a.max_classes, train_per_class=a.train_per_class, test_per_class=a.test_per_class,
                    max_side=a.max_side, flag=a.medical_flag, size=a.medical_size)
        if a.source and a.dataset in ("coco", "imagenet"):
            opts["source"] = Path(a.source)
        m = dataset.prepare_builtin(a.dataset, root, root / a.dataset, seed=a.seed, options=opts)
    dataset.save_manifest(m, Path(a.out))
    print(f"manifest -> {a.out}\nsplits: {m.split.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
