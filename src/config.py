"""Central configuration: paths, model registry, thresholds.

Every constant here corresponds to a value fixed in the paper's methodology
(Section III) or to a documented v9 extension, kept in one place so
experiments stay consistent across scripts.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Representation registry ------------------------------------------------
# name -> embedding dimensionality. "handcrafted" needs no weights at all and
# is used both as a cheap fourth view and as the backbone of demo mode.
EMBED_DIMS = {
    "resnet": 2048,       # ResNet-50, torchvision          (paper, Eq 3)
    "vit": 768,           # ViT-B/16, torchvision           (paper, Eq 4)
    "clip": 512,          # CLIP ViT-B/32, open_clip        (paper, Eq 5)
    "dinov2": 384,        # DINOv2 ViT-S/14, timm           (paper Sec I/IV-C, optional)
    "convnext": 768,      # ConvNeXt-Tiny, timm             (v9)
    "siglip": 768,        # SigLIP ViT-B/16, open_clip      (v9)
    "handcrafted": 544,   # thumbnail + colour + gradient + DCT, no weights (v9)
}
CORE_MODELS = ("resnet", "vit", "clip")
EXTENDED_MODELS = ("resnet", "vit", "clip", "dinov2", "convnext", "handcrafted")

# --- Datasets ----------------------------------------------------------------
# Built-in benchmarks prepared into data/<key>/{images,manifest.csv}; see src/dataset.py.
BUILTIN_DATASETS = ("cifar10", "cifar100", "coco", "imagenet", "medical")

# --- Retrieval ---------------------------------------------------------------
TOP_K = 10
TOP_K_LARGE = 50
ANN_AUTO_THRESHOLD = 200_000    # above this many indexed vectors, default to HNSW
ANN_PARAMS = dict(hnsw_m=32, hnsw_ef_construction=200, hnsw_ef_search=128,
                  ivf_nlist=None, ivf_nprobe=16, pq_m=None, pq_bits=8)
FLIP_TTA = True                 # also query with the horizontally flipped image
CSLS_K = 10                     # neighbourhood size for hubness correction

# --- Hashing -----------------------------------------------------------------
HASH_SIZE = 8
HAMMING_THRESHOLD = 10
MIN_HASH_AGREEMENT = 2

# --- Evidence scoring (paper Eq 14-17) --------------------------------------
SIM_WEIGHT = 0.70
AGREEMENT_WEIGHT = 0.30
PERCENTILE_LOW = 5
PERCENTILE_HIGH = 95
EVIDENCE_BANDS = (
    ("very_high", 0.90, 1.01),
    ("high", 0.70, 0.90),
    ("medium", 0.40, 0.70),
    ("low", 0.0, 0.40),
)

# --- Auditing / calibration --------------------------------------------------
# v8 shipped a fixed 0.97, which a two-of-three-model pair can never reach
# (see docs/METHODS.md). v9 calibrates tau; this is only a last-resort fallback.
DEFAULT_AUDIT_THRESHOLD = 0.90
TARGET_PRECISION = 0.95         # for the "precision-constrained" operating point
MITIGATION_STRATEGIES = ("drop_eval", "drop_train", "regroup", "drop_both")
DEFAULT_MITIGATION = "drop_eval"

# --- Verification (pixel-level, paper Sec III-M) -----------------------------
VERIFY_THUMB = 32               # comparison resolution
VERIFY_MAX_SHIFT = 4            # pixels of translation search
VERIFY_NCC_DUP = 0.90           # >= -> near-duplicate (overridden by calibration)
VERIFY_NCC_SEMANTIC = 0.60      # <  -> semantic-only / unrelated
VERIFY_SSIM_DUP = 0.75
ORB_MIN_INLIERS = 15
ORB_MIN_SIDE = 64               # ORB is meaningless on 32x32 thumbnails

# --- Controlled contamination (paper Sec III-N) -----------------------------
CONTAMINATION_LEVELS = (0.01, 0.05, 0.10, 0.20)
TRANSFORMS_EASY = ("exact", "jpeg", "resize", "brightness")
TRANSFORMS_MEDIUM = ("rotate", "flip", "noise", "blur", "color")
TRANSFORMS_HARD = ("crop", "composite")
CALIBRATION_FRACTION = 0.10    # of the val split injected for calibration
EVALUATION_FRACTION = 0.20      # of the test split injected (max level)

# --- Scalability ---------------------------------------------------------------
SCALABILITY_SIZES = (10_000, 20_000, 40_000, 60_000)
ANN_KINDS = ("flat", "hnsw", "ivf", "ivfpq")

# --- Downstream ----------------------------------------------------------------
CLASSIFIERS = ("logreg", "mlp", "knn")


@dataclass
class RunConfig:
    """Bundle of options threaded through pipeline.run()."""
    dataset: str = "cifar10"
    root: Path = DATA_DIR
    demo: bool = False
    seed: int = 42
    models: tuple = CORE_MODELS
    top_k: int = TOP_K
    index_kind: str = "auto"
    flip_tta: bool = FLIP_TTA
    csls: bool = True
    threshold: float | None = None        # None -> calibrate
    calibration: str = "f1"               # f1 | precision | fixed
    fusion: str = "learned"               # heuristic | learned
    mitigation: str = DEFAULT_MITIGATION
    inject: bool = True
    verify: bool = True
    downstream: bool = True
    classifier_backbone: str | None = None
    output_dir: Path = OUTPUT_DIR
    sim_weight: float = SIM_WEIGHT
    agreement_weight: float = AGREEMENT_WEIGHT
    val_size: int = 5000
    extra: dict = field(default_factory=dict)
