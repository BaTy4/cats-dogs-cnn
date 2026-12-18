"""Gradio demo: classify a new photo as cat or dog with the validation-selected
model B, using the SAME ``preprocess()`` as training.

Run in Colab (after ``export_demo_model()``):
    !python app/demo.py --share
or from the notebook: ``from app.demo import build_ui; build_ui().launch(share=True)``.

The demo refuses to start unless the model file hash, preprocess version,
stored validation accuracy and output fingerprint match its metadata.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import keras  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

from src import config as C  # noqa: E402
from src import data_preprocessing as D  # noqa: E402
from src import sanity  # noqa: E402

NOTE = ("**Note:** this model always answers *cat* or *dog*, even for non-animals; "
        "the score is a model output, not a guaranteed probability.")

_STATE: dict = {}


def load_verified_model() -> tuple[keras.Model, dict]:
    """Load models/demo_model.keras and verify it before serving."""
    from src import evaluation as E
    path, meta_path = C.MODELS_DIR / E.DEMO_MODEL, C.MODELS_DIR / E.DEMO_META
    model = keras.models.load_model(path, compile=False)
    meta = sanity.verify_demo_model(path, meta_path, model)
    try:   # optional second check on the fixed validation subset (if the cache is present)
        from src import metrics as M
        Xv, yv, _ = D.load_split("val", mmap=True)
        idx = E.demo_check_indices(len(yv))
        p = np.asarray(model.predict(np.asarray(Xv[idx], np.float32), verbose=0)).reshape(-1)
        acc = M.accuracy(yv[idx], p)
        if abs(acc - meta["val_check_accuracy"]) > E.DEMO_CHECK_TOL:
            raise RuntimeError(f"Validation check failed: {acc:.4f} vs stored "
                               f"{meta['val_check_accuracy']:.4f}")
        meta["val_check_now"] = acc
    except (FileNotFoundError, KeyError):
        meta["val_check_now"] = "skipped (validation cache not available; fingerprint passed)"
    print(f"[demo] model {meta['run_id']} sha256={meta['model_sha256'][:16]}... "
          f"preprocess={meta['preprocess_version']} val_acc={meta['val_accuracy']:.4f} "
          f"quick_mode={meta.get('quick_mode')}")
    return model, meta


def _gradcam_overlay(model: keras.Model, x: np.ndarray, target: int) -> np.ndarray:
    """Grad-CAM (logit of the predicted class) blended over the 160x160 input."""
    from src import interpretability as I
    logit_view = keras.Model(model.input, model.get_layer("logit").output)
    cam, _ = I.gradcam(logit_view, x[None].astype(np.float32), np.array([target]))
    cam = cam[0] / cam[0].max() if cam[0].max() > 0 else cam[0]
    heat = matplotlib.colormaps["inferno"](cam)[..., :3]
    return np.clip(0.55 * x / 255.0 + 0.45 * heat, 0, 1)


def classify(file_path, show_cam: bool):
    """Validate -> preprocess() -> P(Dog) -> optional Grad-CAM."""
    if not file_path:
        raise gr.Error("Please upload an image.")
    data = Path(file_path).read_bytes()
    try:
        canon = D.canonical_image(data)
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(f"Could not decode this file as an image ({exc}).") from exc
    if min(canon.size) < C.MIN_SIDE:
        raise gr.Error(f"Image too small: the shorter side must be at least {C.MIN_SIDE} px.")
    x = D.preprocess(data)                                   # single source of truth
    model, _ = _STATE["model"], _STATE["meta"]
    p_dog = float(np.asarray(model.predict(x[None].astype(np.float32), verbose=0)).reshape(-1)[0])
    pred = 1 if p_dog >= C.DECISION_THRESHOLD else 0
    scores = {"Cat": 1.0 - p_dog, "Dog": p_dog}
    text = (f"**Predicted class:** {C.CLASS_NAMES[pred]}  \n"
            f"P(Cat) = {1 - p_dog:.3f}, P(Dog) = {p_dog:.3f} (model scores)  \n{NOTE}")
    cam = _gradcam_overlay(model, x, pred) if show_cam else None
    return x, scores, text, cam


def example_paths(max_per_class: int = 3) -> list[list[str]]:
    """Examples from the in-the-wild set only (never the test set), incl. a non-pet."""
    out = []
    for cls in C.WILD_CLASSES:
        files = sorted((C.WILD_DIR / cls).glob("*.jpg"))[:max_per_class]
        out += [[str(f)] for f in files]
    return out


def build_ui() -> gr.Blocks:
    """Create the Gradio interface (loads and verifies the model first)."""
    D.enable_heic()
    model, meta = load_verified_model()
    _STATE.update(model=model, meta=meta)
    with gr.Blocks(title="Cat vs Dog: research demo") as ui:
        gr.Markdown("# Cat vs Dog classifier (compact custom CNN, model B)\n" + NOTE)
        if meta.get("quick_mode"):
            gr.Markdown("**WARNING: QUICK_MODE smoke-test model -- not a real result.**")
        with gr.Row():
            inp = gr.File(label="Upload a JPG / PNG / HEIC photo", type="filepath",
                          file_types=[".jpg", ".jpeg", ".png", ".heic", ".heif"])
            preview = gr.Image(label="What the model sees (preprocess v1: 160x160, stretched)")
        show_cam = gr.Checkbox(value=True, label="Show Grad-CAM overlay (predicted class)")
        button = gr.Button("Classify", variant="primary")
        with gr.Row():
            scores = gr.Label(num_top_classes=2, label="Model scores")
            cam = gr.Image(label="Grad-CAM (coarse 20x20 map, upsampled; not proof of reasoning)")
        text = gr.Markdown()
        examples = example_paths()
        if examples:
            gr.Examples(examples=examples, inputs=inp,
                        label="In-the-wild examples (team photos; includes a non-pet failure case)")
        gr.Markdown(f"Model run `{meta['run_id']}` | SHA-256 `{meta['model_sha256'][:16]}...` | "
                    f"preprocess `{meta['preprocess_version']}` | stored validation accuracy "
                    f"{meta['val_accuracy']:.4f} (selected on validation only)")
        button.click(classify, [inp, show_cam], [preview, scores, text, cam])
    return ui


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="public Gradio share link")
    parser.add_argument("--quick", action="store_true", help="serve the QUICK_MODE model")
    args = parser.parse_args()
    if args.quick:
        C.set_quick_mode(True)
    build_ui().launch(share=args.share)
