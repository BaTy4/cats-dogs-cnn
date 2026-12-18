"""Single source of configuration for the cats-vs-dogs controlled study.

Every constant used anywhere in the project lives here. Other modules must
access values as ``C.NAME`` at call time (``from src import config as C``),
never ``from src.config import NAME``, so that ``set_quick_mode()`` and the
post-pilot / post-tuning values below take effect everywhere.

Values marked ``None`` are *pre-registered to be filled in* at a specific point
in the protocol (see the comments). Functions that need them assert they are
set, so nothing runs on an accidental default.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment and paths
# ---------------------------------------------------------------------------
IN_COLAB: bool = "google.colab" in sys.modules or Path("/content").exists()
REPO_ROOT: Path = Path(__file__).resolve().parents[1]

# Shared Google Drive folder (each member adds a shortcut to the same folder).
DRIVE_ROOT: Path = Path(os.environ.get(
    "CDC_DRIVE_ROOT",
    "/content/drive/MyDrive/cats-dogs-cnn" if IN_COLAB else str(REPO_ROOT / "_drive"),
))
# Fast local disk for extracted images and the working copy of the cache.
LOCAL_ROOT: Path = Path(os.environ.get(
    "CDC_LOCAL_ROOT", "/content/work" if IN_COLAB else str(REPO_ROOT / "_local"),
))

RAW_DIR: Path = LOCAL_ROOT / "raw"                 # extracted PetImages/
CACHE_DIR_LOCAL: Path = LOCAL_ROOT / "cache"       # X_*.npy working copy
CACHE_DIR_DRIVE: Path = DRIVE_ROOT / "cache"       # persistent copy
CHECKPOINT_DIR: Path = DRIVE_ROOT / "checkpoints"  # per-run best/last .keras
BACKUP_DIR: Path = DRIVE_ROOT / "backup"           # BackupAndRestore state
RUNS_DIR: Path = DRIVE_ROOT / "runs"               # one JSON per finished run
PREDS_DIR: Path = DRIVE_ROOT / "preds"             # saved logits per run

# Outputs that must survive a Colab runtime reset (manifest, hand-labelled CSVs,
# figures, tables, demo model). In Colab they live on Drive, mirroring the repo
# layout; copy them into the repo on a laptop to commit. Locally: the repo itself.
OUTPUT_ROOT: Path = Path(os.environ.get(
    "CDC_OUTPUT_ROOT", str(DRIVE_ROOT / "repo_outputs") if IN_COLAB else str(REPO_ROOT),
))
SPLITS_DIR: Path = OUTPUT_ROOT / "data" / "splits"   # committed manifests
WILD_DIR: Path = OUTPUT_ROOT / "data" / "in_the_wild"  # committed, EXIF-stripped
MODELS_DIR: Path = OUTPUT_ROOT / "models"            # demo model (+ Drive link)
RESULTS_DIR: Path = OUTPUT_ROOT / "results"
FIG_DIR: Path = RESULTS_DIR / "figures"
TAB_DIR: Path = RESULTS_DIR / "tables"
RUNS_CSV: Path = RESULTS_DIR / "runs.csv"           # aggregated from RUNS_DIR

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
ASIRRA_URL = ("https://download.microsoft.com/download/3/E/1/"
              "3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip")
ASIRRA_ZIP_NAME = "kagglecatsanddogs_5340.zip"
# Filled in after the first successful download; afterwards every download is
# verified against it. [NOT YET MEASURED]
ASIRRA_ZIP_SHA256: str | None = "b7974bd00a84a99921f36ee4403f089853777b5ae8d151c76a86e64900334af9"  # set 2026-12-19
DATA_SOURCE: str = "microsoft_zip"   # or "tfds_cats_vs_dogs" (fallback, document!)
KERAS_EXAMPLE_REFERENCE_COUNT = 23_410  # reference only, never assumed

OXFORD_TFDS_NAME = "oxford_iiit_pet"
OXFORD_TFDS_SPLIT = "train+test"
OXFORD_CAT_BREEDS = (  # the 12 cat breeds of Oxford-IIIT Pet (Parkhi et al., 2012)
    "Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair",
    "Egyptian_Mau", "Maine_Coon", "Persian", "Ragdoll", "Russian_Blue",
    "Siamese", "Sphynx",
)
TRIMAP_PET, TRIMAP_BACKGROUND, TRIMAP_BORDER = 1, 2, 3
# Pixels counted as "pet" for quantitative Grad-CAM (primary analysis).
# Sensitivity analysis with (TRIMAP_PET,) only is reported as well.
GRADCAM_MASK_VALUES = (TRIMAP_PET, TRIMAP_BORDER)

WILD_CLASSES = ("cat", "dog", "non_pet")
WILD_HASH_LIST: Path = WILD_DIR / "hashes_v1.txt"

# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
CLASS_NAMES = ("Cat", "Dog")          # index = label
LABEL_OF = {"Cat": 0, "Dog": 1}       # Dog is the positive class
DECISION_THRESHOLD = 0.5              # on P(Dog); fixed a priori

# ---------------------------------------------------------------------------
# Integrity and preprocessing
# ---------------------------------------------------------------------------
PREPROCESS_VERSION = "v1"
IMG_SIZE = 160
MIN_SIDE = 32
BACKGROUND_RGB = (255, 255, 255)      # transparent pixels composited on white
NON_IMAGE_NAMES = ("Thumbs.db", ".DS_Store", "desktop.ini")
IO_WORKERS = 8

# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------
PHASH_SIZE = 8                        # 8x8 -> 64-bit hash
DEDUP_INSPECT_MAX_DISTANCE = 12
DEDUP_PAIRS_PER_DISTANCE = 20
DEDUP_PRECISION_TARGET = 0.95
DEDUP_INSPECT_SEED = 1337
# Set from the inspection table (results/tables/dedup_inspection.csv) BEFORE the
# split is created. [NOT YET MEASURED]
DEDUP_TAU: int | None = 0  # set 2026-12-19 from dedup_inspection.csv (AI-labelled, CHANGELOG F34)
DEDUP_TAU_QUICK = 4                   # QUICK_MODE smoke test only
LARGE_GROUP_INSPECT = 20
HAMMING_CHUNK = 512

# ---------------------------------------------------------------------------
# Label audit and shortcut check
# ---------------------------------------------------------------------------
LABEL_AUDIT_PER_CLASS = 100
LABEL_AUDIT_SEED = 1337
LABEL_AUDIT_CATEGORIES = ("Cat", "Dog", "Both", "Neither", "Unclear")
SHORTCUT_CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
SPLIT_SEED = 1337
N_FOLDS = 20
TEST_FOLDS = (0, 1, 2)
VAL_FOLDS = (3, 4, 5)
CLASS_RATIO_TOL = 0.01
MANIFEST_NAME = "manifest_v1.csv"
# SHA-256 of data/splits/manifest_v1.csv, written once the split is final.
# Every run logs it; training refuses to start if the file hash differs.
MANIFEST_SHA256: str | None = "f5f939bb43947e0f3216d9c96bab0d1f7d01b6b67b48cfd1770855741f86ce3f"  # set 2026-12-19

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------
TUNING_SEED = 7
TRAIN_SEEDS = (42, 123, 2025)
DIAGNOSTIC_SEED = 42

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BATCH_SIZE = 64
MIXED_PRECISION = True
ADAM_BETA_1, ADAM_BETA_2, ADAM_EPSILON = 0.9, 0.999, 1e-7
WARMUP_EPOCHS = 1
PILOT_EPOCHS = 3
# Fixed epoch budget; provisional until the pilot P0 has been timed.
E_MAX = 40
CLEAN_TRAIN_N = 3000
CLEAN_TRAIN_SEED = 1337
# Train on a fixed, class-stratified subset of the train split to save compute
# (CHANGELOG F32). None = all train images. Decide from the P0 budget BEFORE
# tuning (T1-T6) and never change it afterwards. Val/test are never subsampled.
TRAIN_SUBSET_N: int | None = None
TRAIN_SUBSET_SEED = 1337
LOADER = "pydataset"                  # "pydataset" (default) or "numpy"
LOADER_WORKERS = 4

TUNING_LRS = (3e-4, 1e-3, 3e-3)
TUNING_DROPOUTS = (0.3, 0.5)
L2_LAMBDA = 1e-4                      # fixed, not tuned
# Written here after T1-T6 (validation loss only), BEFORE any E-run.
FROZEN_LR: float | None = None        # [NOT YET MEASURED]
FROZEN_DROPOUT: float | None = None   # [NOT YET MEASURED]
# H1 threshold. Pre-registered rule (see CHANGELOG F2):
# TAU = TAU_FRACTION * best validation accuracy of the selected tuning run.
TAU_FRACTION = 0.95
TAU: float | None = None              # [NOT YET MEASURED]
LR_DIAGNOSTIC_DIVISOR = 3.0

# Fallbacks used ONLY in QUICK_MODE so the smoke test can run end to end.
QUICK_FALLBACK_LR = 1e-3
QUICK_FALLBACK_DROPOUT = 0.5
QUICK_FALLBACK_TAU = 0.55

# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
FILTERS = {3: (32, 64, 128), 4: (32, 64, 128, 256), 5: (32, 64, 128, 256, 512)}
CONV_KERNEL = 3
POOL_SIZE = 2
BN_MOMENTUM = 0.99
BN_EPSILON = 1e-3
EXPECTED_PARAMS = {"A": 93_377, "B": 390_113, "E3": 388_673,
                   "E8": 94_049, "E9": 1_572_065}
EXPECTED_NON_TRAINABLE = {"A": 0, "B": 960, "E3": 0, "E8": 448, "E9": 1_984}

# Augmentation (before Rescaling, value range 0-255)
AUG_ROTATION = 10.0 / 360.0           # +-10 degrees as a fraction of a full turn
AUG_ZOOM = 0.10
AUG_BRIGHTNESS = 0.20                 # additive, fraction of the value range
AUG_CONTRAST = 0.20

# MobileNetV2 reference (Model C)
MNV2_ALPHA = 1.0
MNV2_DROPOUT = 0.2
MNV2_PHASE1_EPOCHS = 10
MNV2_PHASE1_LR = 1e-3
MNV2_PHASE2_EPOCHS = 10
MNV2_PHASE2_LR = 1e-5
MNV2_UNFREEZE_TOP = 30

# ---------------------------------------------------------------------------
# Experiment matrix. "lr": "frozen" -> FROZEN_LR, "frozen/3" -> FROZEN_LR / 3.
# ---------------------------------------------------------------------------
_B = dict(kind="custom", n_blocks=4, use_bn=True, dropout="frozen",
          l2=L2_LAMBDA, augment=True, lr="frozen")
EXPERIMENTS: dict[str, dict] = {
    "E1": dict(kind="custom", n_blocks=3, use_bn=False, dropout=0.0, l2=0.0,
               augment=False, lr="frozen", label="A (baseline)"),
    "E2": dict(_B, label="B-full"),
    "E3": dict(_B, use_bn=False, label="B - BN"),
    "E4": dict(_B, dropout=0.0, label="B - Dropout"),
    "E5": dict(_B, l2=0.0, label="B - L2"),
    "E6": dict(_B, augment=False, label="B - Aug"),
    "E7": dict(_B, use_bn=False, dropout=0.0, l2=0.0, augment=False,
               label="B - all"),
    "E8": dict(_B, n_blocks=3, label="B, 3 blocks"),
    "E9": dict(_B, n_blocks=5, label="B, 5 blocks"),
    "E10": dict(kind="mnv2", augment=True, label="C (MobileNetV2)"),
    # Diagnostics (1 seed): BN-LR confound
    "E3b": dict(_B, use_bn=False, lr="frozen/3", label="B - BN @ LR/3"),
    "D1": dict(kind="custom", n_blocks=3, use_bn=False, dropout=0.0, l2=0.0,
               augment=False, lr="frozen/3", label="A @ LR/3"),
    "D2": dict(_B, use_bn=False, dropout=0.0, l2=0.0, augment=False,
               lr="frozen/3", label="B - all @ LR/3"),
}
MAIN_EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10")
DIAGNOSTIC_EXPERIMENTS = ("E3b", "D1", "D2")
ROBUSTNESS_EXPERIMENTS = ("E1", "E2", "E6", "E10")
RUN_ORDER = ("E2", "E6", "E3", "E1", "E10", "E4", "E5", "E7", "E9", "E8",
             "E3b", "D1", "D2")
NEVER_CUT_SEEDS = ("E2", "E3", "E6")

# Static assignment of runs to Colab accounts (avoids write conflicts).
MEMBER_RUNS = {
    1: ["E2", "E3", "E4", "E8"],
    2: ["P0", "T", "E6", "E5", "E9"],
    3: ["E1", "E7", "E10", "E3b", "D1", "D2"],
}

# ---------------------------------------------------------------------------
# Robustness (locked) + exploratory matched families (flagged, CHANGELOG F1)
# ---------------------------------------------------------------------------
CORRUPTIONS = {
    "gaussian_noise":  {"seen": False, "levels": (0.04, 0.08, 0.16)},
    "gaussian_blur":   {"seen": False, "levels": (1.0, 2.0, 3.0)},
    "brightness_down": {"seen": True,  "levels": (0.7, 0.5, 0.3)},
    "brightness_up":   {"seen": True,  "levels": (1.3, 1.6, 2.0)},
    "jpeg":            {"seen": False, "levels": (50, 20, 10)},
    "downup":          {"seen": False, "levels": (0.5, 0.33, 0.25)},
}
EXPLORATORY_CORRUPTIONS = {
    # Same parameterisation as keras RandomBrightness / RandomContrast.
    "brightness_add_down": {"seen": True, "levels": (-0.10, -0.20, -0.40)},
    "brightness_add_up":   {"seen": True, "levels": (0.10, 0.20, 0.40)},
    "contrast_down":       {"seen": True, "levels": (0.9, 0.8, 0.5)},
}
INCLUDE_EXPLORATORY_CORRUPTIONS = True

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
N_BOOT = 2000
BOOT_SEED = 20261218
ALPHA = 0.05
N_PRIMARY_HYPOTHESES = 6
ALPHA_BONF = ALPHA / N_PRIMARY_HYPOTHESES     # 0.00833 -> 99.17% CI
DELTA = 0.01                                  # 1 pp practical margin
DELTA_EPOCHS = 2                              # H1a margin (CHANGELOG F7)
ECE_BINS = 15
MCNEMAR_EXACT_BELOW = 25
LATENCY_REPEATS = 7
LATENCY_BATCH_SIZES = (1, 64)

# ---------------------------------------------------------------------------
# Plot style (validated categorical palette; colour follows the entity)
# ---------------------------------------------------------------------------
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MODEL_COLORS = {"E1": PALETTE[0], "E2": PALETTE[1], "E6": PALETTE[2],
                "E10": PALETTE[3]}
NEUTRAL_BAR = "#257de0"
TEXT_PRIMARY, TEXT_SECONDARY, GRID_COLOR = "#191919", "#666666", "#e5e5e5"
FIG_DPI = 150

# ---------------------------------------------------------------------------
# QUICK_MODE: tiny subset, 1 seed, 2 epochs, < ~10 minutes end to end
# ---------------------------------------------------------------------------
QUICK_MODE: bool = os.environ.get("CDC_QUICK", "0") == "1"
QUICK_FILES_PER_CLASS = 300
QUICK_OXFORD_SPLIT = "test[:150]"
QUICK_INCLUDE_OXFORD = True           # TFDS still downloads the full archive (~1-3 min)
QUICK_EPOCHS = 2
QUICK_N_BOOT = 200


def set_quick_mode(enabled: bool = True) -> None:
    """Switch QUICK_MODE on or off by mutating this module's globals.

    QUICK_MODE writes to separate ``*_quick`` folders so smoke-test artefacts
    can never be mistaken for real results.
    """
    g = globals()
    if g.get("_QUICK_PATHS_APPLIED") and not enabled:
        # Paths, seeds and epochs were already switched to QUICK values in this
        # Python process; turning that back partially would mix real and smoke-test
        # settings (real flag, QUICK folders and data).
        raise RuntimeError("QUICK_MODE was True earlier in this kernel. Restart the "
                           "kernel (Restart button) and run again with QUICK_MODE = False.")
    g["QUICK_MODE"] = enabled
    if not enabled:
        return
    suffix = "_quick"
    for name in ("CACHE_DIR_LOCAL", "CACHE_DIR_DRIVE", "CHECKPOINT_DIR",
                 "BACKUP_DIR", "RUNS_DIR", "PREDS_DIR"):
        p: Path = g[name]
        if not p.name.endswith(suffix):
            g[name] = p.with_name(p.name + suffix)
    g["SPLITS_DIR"] = OUTPUT_ROOT / "data" / "splits_quick"
    g["MODELS_DIR"] = OUTPUT_ROOT / "models_quick"
    g["RESULTS_DIR"] = OUTPUT_ROOT / "results_quick"
    g["FIG_DIR"] = g["RESULTS_DIR"] / "figures"
    g["TAB_DIR"] = g["RESULTS_DIR"] / "tables"
    g["RUNS_CSV"] = g["RESULTS_DIR"] / "runs.csv"
    g["_QUICK_PATHS_APPLIED"] = True
    g["E_MAX"] = QUICK_EPOCHS
    g["PILOT_EPOCHS"] = 1
    g["TRAIN_SEEDS"] = (42,)
    g["TUNING_LRS"] = (1e-3,)
    g["TUNING_DROPOUTS"] = (0.5,)
    g["MNV2_PHASE1_EPOCHS"] = 1
    g["MNV2_PHASE2_EPOCHS"] = 1
    g["CLEAN_TRAIN_N"] = 128
    g["N_BOOT"] = QUICK_N_BOOT
    g["LATENCY_REPEATS"] = 2


def resolved_lr() -> float:
    """Return FROZEN_LR, or the QUICK fallback; fail loudly otherwise."""
    if FROZEN_LR is not None:
        return FROZEN_LR
    if QUICK_MODE:
        return QUICK_FALLBACK_LR
    raise RuntimeError("FROZEN_LR is not set in config.py. Finish tuning (T1-T6) "
                       "and paste the selected value before any E-run.")


def resolved_dropout() -> float:
    """Return FROZEN_DROPOUT, or the QUICK fallback; fail loudly otherwise."""
    if FROZEN_DROPOUT is not None:
        return FROZEN_DROPOUT
    if QUICK_MODE:
        return QUICK_FALLBACK_DROPOUT
    raise RuntimeError("FROZEN_DROPOUT is not set in config.py (after T1-T6).")


def resolved_tau() -> float:
    """Return TAU, or the QUICK fallback; fail loudly otherwise."""
    if TAU is not None:
        return TAU
    if QUICK_MODE:
        return QUICK_FALLBACK_TAU
    raise RuntimeError("TAU is not set in config.py (rule: TAU_FRACTION x best "
                       "val accuracy of the selected tuning run).")


def resolved_dedup_tau() -> int:
    """Return DEDUP_TAU, or the QUICK fallback; fail loudly otherwise."""
    if DEDUP_TAU is not None:
        return DEDUP_TAU
    if QUICK_MODE:
        return DEDUP_TAU_QUICK
    raise RuntimeError("DEDUP_TAU is not set. Label results/tables/"
                       "dedup_inspection.csv and run choose_dedup_tau().")


def ensure_dirs() -> None:
    """Create every output directory used by the pipeline."""
    for p in (RAW_DIR, CACHE_DIR_LOCAL, CACHE_DIR_DRIVE, CHECKPOINT_DIR,
              BACKUP_DIR, RUNS_DIR, PREDS_DIR, SPLITS_DIR, MODELS_DIR,
              FIG_DIR, TAB_DIR, WILD_DIR):
        Path(p).mkdir(parents=True, exist_ok=True)
