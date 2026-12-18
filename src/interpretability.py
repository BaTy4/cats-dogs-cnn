"""Grad-CAM (Selvaraju et al., 2017) on the logit, qualitative overlays, and
chance-corrected quantitative scores on Oxford-IIIT Pet trimaps.

* Target score s = +z for Dog and s = -z for Cat (z = logit; sigmoid saturates).
* Grad-CAM is computed on a float32 rebuild of the trained model (weights are
  copied), so gradients are not affected by float16 rounding.
* Feature maps: custom CNN ``block{n}_relu`` (20x20 for 4 blocks at 160 px);
  MobileNetV2 base output (5x5). Different resolutions confound localisation
  comparisons between B and C; this is reported as a limitation.
* Quantitative: energy ratio E = sum_M cam / sum cam; chance-corrected
  E - |M|/HW (0 = no better than a uniform map). Pointing game: hit if argmax
  of cam lies in M; chance = |M|/HW.
Heatmaps are not proof of model reasoning (Adebayo et al., 2018).
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import data_preprocessing as D
from src import metrics as M
from src import plotting as P
from src import stats as S


# ===========================================================================
# Float32 rebuild and Grad-CAM
# ===========================================================================
def float32_model(run_id: str, ckpt: str = "best"):
    """Rebuild the run's architecture in float32 and copy the trained weights."""
    import keras

    from src import model_architecture as A
    from src import training as T
    runs = T.aggregate_runs().set_index("run_id")
    cfg = json.loads(runs.loc[run_id, "cfg"])
    src = keras.models.load_model(C.CHECKPOINT_DIR / run_id / f"{ckpt}.keras", compile=False)
    previous = keras.mixed_precision.global_policy().name
    A.set_precision_policy(False)
    try:
        if cfg["kind"] == "mnv2":
            m32, _ = A.build_mobilenetv2(dropout=cfg.get("dropout"), augment=cfg.get("augment", True),
                                         weights=None)
        else:
            m32 = A.build_custom_cnn(n_blocks=cfg["n_blocks"], use_bn=cfg["use_bn"],
                                     dropout=cfg["dropout"], l2=cfg["l2"],
                                     augment=cfg["augment"], name=f"{run_id}_f32")
    finally:
        keras.mixed_precision.set_global_policy(previous)
    dst_w, src_w = m32.weights, src.weights
    if len(dst_w) != len(src_w):
        raise RuntimeError("Weight lists differ; cannot rebuild in float32.")
    for d, s in zip(dst_w, src_w):
        if tuple(d.shape) != tuple(s.shape):
            raise RuntimeError(f"Shape mismatch {d.path} {d.shape} vs {s.path} {s.shape}")
        d.assign(np.asarray(s).astype("float32"))
    return m32


def gradcam(model, X: np.ndarray, targets: np.ndarray, batch: int = 32,
            upsample: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return (cams, logits). cams are ReLU(sum_k alpha_k A^k), upsampled
    bilinearly to the input size if ``upsample``; targets: 1 Dog, 0 Cat."""
    import keras
    import tensorflow as tf

    from src import model_architecture as A
    base = A.get_base(model)
    if base is None:
        layer = model.get_layer(A.gradcam_layer_name(model))
        grad_model = keras.Model(model.inputs, [layer.output, model.output])

        def forward(x):
            return grad_model(x, training=False)
    else:
        pre, gap, logit = (model.get_layer(n) for n in ("mnv2_preprocess", "gap", "logit"))

        def forward(x):
            fmap = base(pre(x), training=False)
            return fmap, logit(gap(fmap))

    cams, logits = [], []
    for s in range(0, len(X), batch):
        x = tf.convert_to_tensor(np.asarray(X[s:s + batch], dtype=np.float32))
        sign = tf.constant(np.where(np.asarray(targets[s:s + batch]) == 1, 1.0, -1.0), tf.float32)
        with tf.GradientTape() as tape:
            fmap, z = forward(x)
            score = tf.reduce_sum(tf.cast(z[:, 0], tf.float32) * sign)
        grads = tape.gradient(score, fmap)
        alpha = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(alpha * fmap, axis=-1))
        if upsample:
            cam = tf.image.resize(cam[..., None], (C.IMG_SIZE, C.IMG_SIZE), method="bilinear")[..., 0]
        cams.append(cam.numpy())
        logits.append(z.numpy().reshape(-1))
    return np.concatenate(cams), np.concatenate(logits)


# ===========================================================================
# Quantitative scores
# ===========================================================================
def mask_scores(cams: np.ndarray, masks: np.ndarray,
                values: tuple[int, ...] | None = None) -> pd.DataFrame:
    """Per-image energy ratio, chance-corrected energy, pointing-game hit."""
    values = values or C.GRADCAM_MASK_VALUES
    rows = []
    for cam, m in zip(cams, masks):
        region = np.isin(m, values)
        area = float(region.mean())
        total = float(cam.sum())
        if total <= 0 or not np.isfinite(total):
            rows.append(dict(area_fraction=area, energy=np.nan, energy_minus_chance=np.nan,
                             pointing_hit=np.nan, zero_cam=True))
            continue
        energy = float(cam[region].sum() / total)
        r, c = np.unravel_index(int(np.argmax(cam)), cam.shape)
        rows.append(dict(area_fraction=area, energy=energy, energy_minus_chance=energy - area,
                         pointing_hit=float(region[r, c]), zero_cam=False))
    return pd.DataFrame(rows)


def oxford_gradcam(run_id: str) -> pd.DataFrame:
    """Grad-CAM for the TRUE class on every kept Oxford image; per-image scores
    for the primary mask (pet + border) and the sensitivity mask (pet only)."""
    X, y, index = D.load_split("oxford", mmap=True)
    masks = D.load_oxford_masks()
    model = float32_model(run_id)
    cams, logits = gradcam(model, X, y)
    prim = mask_scores(cams, masks)
    sens = mask_scores(cams, masks, (C.TRIMAP_PET,)).add_suffix("_petonly")
    df = pd.concat([index[["file_name", "breed"]].reset_index(drop=True), prim, sens], axis=1)
    df["y"], df["p_dog"] = y, M.sigmoid(logits)
    df["correct"] = M.predict_label(df.p_dog) == df.y
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / f"gradcam_oxford_{run_id}.csv", index=False)
    return df


def _score_run(df: pd.DataFrame, col: str) -> dict:
    v = df[col].values.astype(float)
    return {"oxford": {"y": v, "p": v}}


def mean_score(key: str = "oxford"):
    """Run value for per-image scores stored under 'y' (NaN-aware mean)."""
    return lambda r: float(np.nanmean(r[key]["y"]))


def gradcam_summary(run_ids_by_exp: dict[str, list[str]]) -> tuple[pd.DataFrame, list[dict]]:
    """Per run: mean chance-corrected energy and pointing hit minus chance with
    95% bootstrap CIs; B vs C hierarchical comparison."""
    rows, per_exp = [], {}
    for exp, run_ids in run_ids_by_exp.items():
        per_exp[exp] = []
        for r in run_ids:
            df = pd.read_csv(C.TAB_DIR / f"gradcam_oxford_{r}.csv")
            df["pointing_minus_chance"] = df.pointing_hit - df.area_fraction
            per_exp[exp].append(df)
            for col in ("energy_minus_chance", "pointing_minus_chance",
                        "energy_minus_chance_petonly"):
                v = df[col].dropna().values
                est, lo, hi = S.bootstrap_single(v, v, lambda a, _b: float(np.mean(a)))
                rows.append(dict(exp_id=exp, run_id=r, score=col, mean=est, ci95_low=lo,
                                 ci95_high=hi, n=len(v), n_zero_cam=int(df.zero_cam.sum())))
    comparisons = []
    if {"E2", "E10"} <= per_exp.keys():
        for col in ("energy_minus_chance", "pointing_minus_chance"):
            cmp = S.compare([_score_run(d, col) for d in per_exp["E10"]],
                            [_score_run(d, col) for d in per_exp["E2"]], mean_score())
            comparisons.append(dict(score=col, comparison="E10 - E2", estimate=cmp.estimate,
                                    ci95=cmp.ci(0.95), note="exploratory; map resolution differs"))
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB_DIR / "gradcam_summary.csv", index=False)
    return out, comparisons


# ===========================================================================
# Qualitative figures
# ===========================================================================
def overlay(ax, image: np.ndarray, cam: np.ndarray, title: str) -> None:
    """Draw a normalised heatmap over an image (visualisation only)."""
    ax.imshow(image)
    if cam.max() > 0:
        ax.imshow(cam / cam.max(), cmap="inferno", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def qualitative_grid(run_id: str, exp_id: str, dataset: str = "test", n: int = 6) -> P.Path:
    """Most confident correct and most confident wrong predictions with Grad-CAM
    for the PREDICTED class."""
    from src import evaluation as E
    X, y, _ = D.load_split(dataset, mmap=True)
    p = M.sigmoid(E.load_preds(run_id)[dataset])
    yhat = M.predict_label(p)
    conf = np.maximum(p, 1 - p)
    right = np.flatnonzero(yhat == y)
    wrong = np.flatnonzero(yhat != y)
    pick_r = right[np.argsort(-conf[right])[:n]]
    pick_w = wrong[np.argsort(-conf[wrong])[:n]]
    model = float32_model(run_id)
    fig, axes = plt.subplots(2, n, figsize=(2.1 * n, 4.8), squeeze=False)
    for row, pick, tag in ((0, pick_r, "correct"), (1, pick_w, "wrong")):
        cams, _ = gradcam(model, np.asarray(X[pick]), yhat[pick]) if len(pick) else (np.zeros((0,)), None)
        for c in range(n):
            ax = axes[row, c]
            if c >= len(pick):
                ax.axis("off")
                continue
            i = pick[c]
            overlay(ax, X[i], cams[c], f"{tag}: true {C.CLASS_NAMES[y[i]]}\n"
                                       f"pred {C.CLASS_NAMES[yhat[i]]}, P(Dog)={p[i]:.2f}")
    fig.suptitle(f"Grad-CAM ({exp_id}, {dataset}): heatmap for the predicted class; "
                 f"brighter = higher contribution (normalised per image)", fontsize=9)
    return P.save(fig, f"gradcam_{exp_id}_{dataset}", "interpretability")


def oxford_overlay_grid(run_id: str, exp_id: str, n: int = 6, seed: int = 0) -> P.Path:
    """Oxford images with Grad-CAM (true class) and the pet-mask contour."""
    X, y, _ = D.load_split("oxford", mmap=True)
    masks = D.load_oxford_masks()
    pick = np.sort(np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False))
    cams, _ = gradcam(float32_model(run_id), np.asarray(X[pick]), y[pick])
    sc = mask_scores(cams, masks[pick])
    fig, axes = plt.subplots(1, len(pick), figsize=(2.3 * len(pick), 2.8), squeeze=False)
    for ax, k, i in zip(axes[0], range(len(pick)), pick):
        overlay(ax, X[i], cams[k], f"E-chance {sc.energy_minus_chance[k]:+.2f}\n"
                                   f"hit={int(sc.pointing_hit[k]) if sc.pointing_hit[k] == sc.pointing_hit[k] else 'n/a'}")
        ax.contour(np.isin(masks[i], C.GRADCAM_MASK_VALUES), levels=[0.5], colors=[C.PALETTE[2]],
                   linewidths=1.0)
    fig.suptitle(f"Grad-CAM on Oxford-IIIT Pet ({exp_id}); green contour = pet mask", fontsize=9)
    return P.save(fig, f"gradcam_oxford_{exp_id}", "interpretability")
