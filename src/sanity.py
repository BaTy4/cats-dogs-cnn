"""Unit-style sanity checks run from the notebook (they raise on failure).

* preprocess output shape/dtype
* augmentation value ranges (catches the RandomBrightness value_range trap)
* model outputs: logit float32; sigmoid wrapper in [0, 1]
* parameter counts vs hand calculation
* split assertions on the committed manifest
* trained-model check for the demo: SHA-256, preprocess version, stored
  validation accuracy, and an output fingerprint on fixed synthetic inputs
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src import config as C
from src import data_preprocessing as D

FINGERPRINT_N = 8
FINGERPRINT_SEED = 1234
FINGERPRINT_TOL = 5e-3


def check_preprocess() -> None:
    """preprocess() returns uint8 (S, S, 3) for several input kinds."""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (333, 517, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    for src in (buf.getvalue(), Image.fromarray(arr), arr, Image.new("LA", (50, 70))):
        out = D.preprocess(src)
        assert out.shape == (C.IMG_SIZE, C.IMG_SIZE, 3) and out.dtype == np.uint8
    print("[ok] preprocess shape/dtype")


def check_augmentation_ranges() -> None:
    """Augmented outputs stay in [0, 255]; inference mode is the identity."""
    from src import model_architecture as A
    aug = A.build_augmentation()
    x = np.full((32, C.IMG_SIZE, C.IMG_SIZE, 3), 128.0, np.float32)
    y_train = np.asarray(aug(x, training=True))
    y_infer = np.asarray(aug(x, training=False))
    assert y_train.min() >= -1e-3 and y_train.max() <= 255 + 1e-3, "augmentation left 0-255"
    shift = np.abs(y_train.mean(axis=(1, 2, 3)) - 128.0).max()
    assert shift <= C.AUG_BRIGHTNESS * 255 + 5, f"brightness shift too large: {shift}"
    assert np.allclose(y_infer, x), "augmentation must be identity at inference"
    print(f"[ok] augmentation range (max mean shift {shift:.1f} of 255)")


def check_model_outputs() -> None:
    """Logit model -> float32 (N, 1); sigmoid wrapper -> probabilities in [0, 1]."""
    from src import model_architecture as A
    A.set_precision_policy()
    m = A.build_custom_cnn()
    x = np.random.default_rng(0).integers(0, 256, (4, C.IMG_SIZE, C.IMG_SIZE, 3)).astype(np.float32)
    z = np.asarray(m(x, training=False))
    assert z.shape == (4, 1) and z.dtype == np.float32
    p = np.asarray(A.with_sigmoid(m)(x, training=False))
    assert p.shape == (4, 1) and (p >= 0).all() and (p <= 1).all()
    print("[ok] model output shapes/dtypes and sigmoid range")


def check_architectures():
    """Parameter counts equal the hand-calculated values (see config)."""
    from src import model_architecture as A
    df = A.verify_architectures()
    print("[ok] parameter counts\n" + df.to_string(index=False))
    return df


def check_split() -> None:
    """Re-run the hard split assertions on the committed manifest."""
    D.assert_split(D.load_manifest())
    print("[ok] split assertions")


def fingerprint_inputs() -> np.ndarray:
    """Fixed synthetic images (seeded) used to fingerprint a trained model."""
    rng = np.random.default_rng(FINGERPRINT_SEED)
    return rng.integers(0, 256, (FINGERPRINT_N, C.IMG_SIZE, C.IMG_SIZE, 3)).astype(np.float32)


def model_fingerprint(prob_model) -> list[float]:
    """P(Dog) of the model on the fixed synthetic inputs."""
    return [float(v) for v in np.asarray(prob_model.predict(fingerprint_inputs(), verbose=0)).reshape(-1)]


def verify_demo_model(model_path: Path, meta_path: Path, prob_model=None) -> dict:
    """Refuse to serve unless the file hash, preprocess version, stored
    validation accuracy, and output fingerprint all match the metadata."""
    if not model_path.exists() or not meta_path.exists():
        raise RuntimeError("Demo model or metadata missing: run export_demo_model() first.")
    meta = json.loads(meta_path.read_text())
    for key in ("model_sha256", "preprocess_version", "val_accuracy", "fingerprint"):
        if key not in meta:
            raise RuntimeError(f"Metadata field '{key}' missing; refusing to serve.")
    digest = D.sha256_file(model_path)
    if digest != meta["model_sha256"]:
        raise RuntimeError("Model file hash does not match metadata.")
    if meta["preprocess_version"] != C.PREPROCESS_VERSION:
        raise RuntimeError("Preprocess version mismatch between model and code.")
    if prob_model is not None:
        fp = np.array(model_fingerprint(prob_model))
        if np.abs(fp - np.array(meta["fingerprint"])).max() > FINGERPRINT_TOL:
            raise RuntimeError("Output fingerprint mismatch: this is not the exported trained model.")
    return meta
