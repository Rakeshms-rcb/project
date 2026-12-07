# LeakGuard AI v9.5 — evidence-calibrated cross-split leakage auditing

Implementation of *"An Evidence-Calibrated Framework for Detecting and Quantifying
Cross-Split Leakage in Image Classification Benchmarks"*, extended with calibrated
learned fusion, pixel-level verification, real ANN indexes, leak groups and
mitigation, trained downstream classifiers, and an HTML audit report.
See `docs/CHANGES_v9.md` for what was fixed and added relative to v8, and
`docs/METHODS.md` for how each module maps to the paper.

## Quick start

```bash
pip install -r requirements.txt

# 1. Offline demo — procedural images + pixel "surrogate" backbones, no downloads, ~1 min
python scripts/run_pipeline.py --demo

# 2. The paper's setup (downloads CIFAR-10, needs torch + pretrained weights)
python scripts/run_pipeline.py --dataset cifar10 --models resnet vit clip

# 3. Extended models and CIFAR-100
python scripts/run_pipeline.py --dataset cifar100 --models resnet vit clip dinov2 convnext handcrafted

# 4. Audit your own dataset  (<root>/train/<class>/*.jpg, <root>/test/<class>/*.jpg, optional val/)
python scripts/03_audit_folder.py /path/to/dataset --models clip dinov2

# 5. The other built-in datasets (same procedure as CIFAR: prepared once into data/<name>/)
python scripts/run_pipeline.py --dataset coco                       # val2017 + annotations auto-download
python scripts/run_pipeline.py --dataset imagenet --max-classes 100 # needs ILSVRC-2012 in data/imagenet/raw/
python scripts/run_pipeline.py --dataset medical                    # MedMNIST PathMNIST, auto-download

# 6. Manual dataset
python scripts/run_pipeline.py --dataset folder --folder /path/to/my_dataset --models resnet vit clip

# Web console + report viewer
python web/server.py --port 8000 --demo        # then open http://127.0.0.1:8000  and /report

# Tests
python -m pytest tests -q
```

Everything lands in `outputs/`: `audit_report.html` (open this first), `flagged.csv`,
`verified.csv`, `leak_groups.csv`, `audited_manifest.csv`, `ablation.csv`,
`sweep.csv`, `paper_tables/table_{I..V}.{csv,tex}`, `summary.json`.

## What the pipeline does

```
manifest ─ hashes (file + pixel + perceptual) ─ controlled injection
  val  = calibration pool        test = held-out evaluation pool
 → features (ResNet/ViT/CLIP[/DINOv2/ConvNeXt/SigLIP/handcrafted], flip-TTA)
 → FAISS retrieval (flat/HNSW/IVF/IVF-PQ) → cross-score every pair in every space (+CSLS)
 → evidence: heuristic (paper Eq 11-17)  and  learned+calibrated probability
 → threshold τ chosen on VAL only → precision/recall/F1 (bootstrap CIs) on TEST
 → audit of the natural data: pixel verification → 5 verdicts → leak groups → mitigation
 → downstream: trained classifiers, ΔA sweep, original-vs-audited → report
```

## Modes and flags (`scripts/run_pipeline.py --help`)

| flag | meaning |
|---|---|
| `--fusion learned\|heuristic` | calibrated logistic fusion (default) vs the paper's Eq 16 score |
| `--calibration f1\|precision\|fixed`, `--threshold` | how τ is picked on the validation split |
| `--mitigation drop_eval\|drop_train\|regroup\|drop_both` | paper's "removed or regrouped" |
| `--index auto\|flat\|hnsw\|ivf\|ivfpq` | FAISS index; `auto` = HNSW above 200k vectors |
| `--no-flip`, `--no-csls` | ablate flip-TTA / hubness correction |
| `--no-inject` | audit only: no ground truth, no calibration (uses τ=`--threshold`, default 0.9) |

## Honest limits

* **Demo mode is not the paper's models.** `--demo` swaps ResNet/ViT/CLIP for fixed random
  projections of a pixel descriptor so the pipeline runs anywhere. It exercises every code path
  with real pixels, but numbers from it say nothing about pretrained-model performance.
* Injected leaks are synthetic. Detection metrics measure recall on *those* transforms; natural
  near-duplicates (different photos of the same object) are harder. Natural pairs that were not
  planted count as negatives, so reported precision is conservative.
* Probabilities are calibrated at the injection prevalence. `src/calibration.prior_shift` rescales
  them to a different expected leak rate.
* The real-backbone extractors (`resnet vit clip dinov2 convnext siglip`) and CIFAR download were
  not executed in the development sandbox (no torch / no network to the weight hosts); they follow
  the standard torchvision / open_clip / timm APIs. Run `python scripts/run_pipeline.py --dataset cifar10`
  once and check the first model loads.


## Dataset options and manual upload

The web console supports:
- **CIFAR-10** and **CIFAR-100** as built-in benchmarks, downloaded automatically on first run.
- **COCO 2017**, **ImageNet** and a **medical** benchmark (MedMNIST **PathMNIST**), prepared the same way
  (see the table below).
- **Manual Dataset Upload**: upload a ZIP containing `train/<class>/...`, `test/<class>/...`,
  and optionally `val/<class>/...`. If `val/` is missing, LeakGuard creates a validation split
  from the training images.

| key | source | how it gets onto the server | what is audited |
|---|---|---|---|
| `coco` | COCO 2017; label = category covering the most annotated area | `val2017` + annotations download automatically (~1.2 GB). Put `train2017` + `instances_train2017.json` in `data/coco/raw/` for the official split | official split: train ← train2017, test ← val2017. Without train2017: val2017 split 70/30 into train/test (recorded in `data/coco/split_source.txt`). Class-balanced, longer side ≤ 256 px, ≤ 200 train / 50 test per class |
| `imagenet` | ILSVRC-2012 | **manual** (licence login): `data/imagenet/raw/{train,val}/<wnid>/*.JPEG`, or the official archives + devkit | 100 random classes (seeded), ≤ 100 train / 50 test per class, test ← official val, longer side ≤ 256 px |
| `medical` | MedMNIST v2, default `pathmnist` (colon pathology, 9 classes) | downloads automatically (`pip install medmnist`) | official train/val/test as given, 64 px |

For all three, a 10 % validation split is held out of train (COCO/ImageNet) or taken from the official val (medical).
Tune the subsets with `--max-classes`, `--train-per-class`, `--test-per-class`, `--max-side`, `--source`
(raw COCO/ImageNet location), `--medical-flag` (`pathmnist dermamnist bloodmnist octmnist pneumoniamnist
retinamnist breastmnist tissuemnist organamnist`) and `--medical-size` (28/64/128/224). Changing any of them
re-prepares the subset on the next run; your `raw/` folder is never modified.

Example:
```
my_dataset/
├── train/
│   ├── class_a/
│   └── class_b/
├── val/                 # optional
│   ├── class_a/
│   └── class_b/
└── test/
    ├── class_a/
    └── class_b/
```

## Raw vs processed images on the Candidate pairs page (v9.5)

The audit always runs on the **processed** dataset: the images already split into `train/ val/ test/`
(`data/<name>/images/...`, or your own ImageFolder tree). Hashing, features, retrieval, pixel verification
and the classifiers never open a raw file. The **Candidate pairs** page lists the real pairs of the last audit and
shows, for each image, the **raw original** next to the **processed** one so you can see what the dataset looked
like before preparation. Raw images are display-only.

| dataset | what "raw" is |
|---|---|
| CIFAR-10 / 100 | the image in the official `cifar-*-batches` files (read on demand; same pixels as the PNG) |
| COCO / ImageNet | the original full-size file; the processed copy is downscaled (longer side <= 256) |
| MedMNIST | the array in the downloaded `.npz` |
| your folder / ZIP | optional `raw/` folder mirroring `train/ val/ test/` (same relative paths, any image extension). Without it the dataset file is already the original and the page says so |
| demo | generated images, no separate raw |

Each manifest row has a `raw_ref` column (a pointer, not pixels). Datasets prepared by an older version are upgraded
automatically (CIFAR from the image ids; COCO/ImageNet/MedMNIST are re-prepared once, `raw/` is never touched).
See `docs/CHANGES_v9.5.md`.

## Seeing the images (v9.3)

* **Before running:** *Dataset -> Original raw dataset* lists **every** real image of the selected dataset (it keeps
  loading until all are shown). For a built-in dataset that is not on the server yet, press *Download / prepare the real
  images*; nothing is audited or modified.
* **After running:** *Audit -> Contaminated images* lists **every** contaminated image (evaluation images and their
  train-side originals), as tiles or side-by-side pairs, with verdicts, filters and CSV download.
  See `docs/CHANGES_v9.3.md`.

## Browsing your real images and their similar images

```bash
python web/server.py            # add --demo to use the weight-free backbones (no torch needed)
```

Open the console → **Dataset** → upload a ZIP containing `train/<class>/`, `test/<class>/` (and optionally
`val/<class>/`) folders.

* **Image browser** shows every real image (search, split, class, *has a similar image*, *load more*).
* **Click an image** to see the images most similar to it from all splits; click one of those to follow the chain.
* **Similar images found** lists every similar pair side by side, with a similarity threshold and an
  across-splits / anywhere switch.
* **Pipeline → Run** runs the full audit on the server for these files; its pixel-verified verdicts
  (confirmed duplicate / near-duplicate / needs review) then appear on the pairs.

The similarity shown before the audit is a visual signal (handcrafted descriptor): it finds copies,
re-encodes, rescales and brightness changes, not heavy rotation/cropping. The full audit covers those.

## Speed and memory (v9.4)

Real ViT-B/16 extraction on a CPU is the slow step. For a quick end-to-end check use a capped run:

    LEAKGUARD_TRAIN_PER_CLASS=500 LEAKGUARD_TEST_PER_CLASS=100 LEAKGUARD_VIT_RES=224 LEAKGUARD_FLIP=0 python web/server.py

Run without the variables for the full, paper-setting audit. Features are checkpointed, so an interrupted
run resumes. See `docs/CHANGES_v9.4.md` for every switch.
