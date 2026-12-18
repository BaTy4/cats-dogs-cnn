"""Synthetic corruption robustness (protocol after Hendrycks & Dietterich, 2019).

Corruptions are applied to the canonical uint8 160x160 test images (the output
of ``preprocess``), re-quantised to uint8, with a deterministic random stream
per (image SHA-256, corruption, severity). The same corrupted images are fed
to every model. Synthetic corruptions do NOT establish real-world robustness.

Locked families (C.CORRUPTIONS) define the primary H4 analysis. None of the
locked multiplicative brightness levels lies within the +-20% (additive)
training augmentation range, so they are labelled "seen family, larger
magnitude" (CHANGELOG F1). Exploratory families (C.EXPLORATORY_CORRUPTIONS)
use the exact augmentation parameterisation and are reported separately.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from src import config as C
from src import metrics as M
from src import plotting as P


# ===========================================================================
# Corruption operators (uint8 HxWx3 in -> uint8 HxWx3 out)
# ===========================================================================
def _to_unit(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float64) / 255.0


def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def gaussian_noise(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """x/255 + N(0, sigma^2) per pixel and channel, clipped to [0, 1]."""
    return _to_u8(np.clip(_to_unit(x) + rng.normal(0.0, sigma, x.shape), 0, 1))


def gaussian_blur(x: np.ndarray, sigma: float, rng=None) -> np.ndarray:
    """Isotropic Gaussian blur with std ``sigma`` pixels (per channel, reflect)."""
    return _to_u8(gaussian_filter(_to_unit(x), sigma=(sigma, sigma, 0), mode="reflect"))


def brightness_mult(x: np.ndarray, factor: float, rng=None) -> np.ndarray:
    """Multiplicative brightness: clip(factor * x)."""
    return _to_u8(np.clip(_to_unit(x) * factor, 0, 1))


def brightness_add(x: np.ndarray, delta: float, rng=None) -> np.ndarray:
    """Additive brightness, same parameterisation as keras RandomBrightness."""
    return _to_u8(np.clip(_to_unit(x) + delta, 0, 1))


def contrast(x: np.ndarray, factor: float, rng=None) -> np.ndarray:
    """(x - per-channel mean) * factor + mean, as keras RandomContrast."""
    u = _to_unit(x)
    mean = u.mean(axis=(0, 1), keepdims=True)
    return _to_u8(np.clip((u - mean) * factor + mean, 0, 1))


def jpeg(x: np.ndarray, quality: int, rng=None) -> np.ndarray:
    """Re-encode with PIL JPEG at the given quality."""
    buf = io.BytesIO()
    Image.fromarray(x).save(buf, format="JPEG", quality=int(quality))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), dtype=np.uint8)


def downup(x: np.ndarray, scale: float, rng=None) -> np.ndarray:
    """Bilinear downscale by ``scale`` then bilinear upscale to the input size."""
    h, w = x.shape[:2]
    small = Image.fromarray(x).resize((max(1, round(w * scale)), max(1, round(h * scale))),
                                      Image.Resampling.BILINEAR)
    return np.asarray(small.resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)


OPERATORS = {
    "gaussian_noise": gaussian_noise, "gaussian_blur": gaussian_blur,
    "brightness_down": brightness_mult, "brightness_up": brightness_mult,
    "jpeg": jpeg, "downup": downup,
    "brightness_add_down": brightness_add, "brightness_add_up": brightness_add,
    "contrast_down": contrast,
}


def image_rng(image_id: str, family: str, level: int) -> np.random.Generator:
    """Deterministic, order-independent random stream per (image, family, level)."""
    digest = hashlib.sha256(f"{image_id}|{family}|{level}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


# ===========================================================================
# Conditions
# ===========================================================================
@dataclass(frozen=True)
class Condition:
    """One evaluation condition (``family='clean'`` for the uncorrupted set)."""
    family: str
    level: int            # 1..3 (0 for clean)
    value: float | None
    seen: bool | None
    magnitude: str        # within training range / larger magnitude / unseen
    exploratory: bool

    @property
    def key(self) -> str:
        return "test::clean" if self.family == "clean" else f"test::{self.family}::{self.level}"


def _magnitude_label(family: str, value: float, seen: bool) -> str:
    if not seen:
        return "unseen family"
    if family in ("brightness_down", "brightness_up"):
        inside = abs(value - 1.0) <= C.AUG_BRIGHTNESS + 1e-9
    elif family.startswith("brightness_add"):
        inside = abs(value) <= C.AUG_BRIGHTNESS + 1e-9
    elif family == "contrast_down":
        inside = abs(value - 1.0) <= C.AUG_CONTRAST + 1e-9
    else:
        inside = False
    return "seen, within training range" if inside else "seen family, larger magnitude"


def conditions(include_exploratory: bool | None = None) -> list[Condition]:
    """Clean + every (family, severity) condition in a fixed order."""
    include_exploratory = (C.INCLUDE_EXPLORATORY_CORRUPTIONS if include_exploratory is None
                           else include_exploratory)
    out = [Condition("clean", 0, None, None, "clean", False)]
    groups = [(C.CORRUPTIONS, False)]
    if include_exploratory:
        groups.append((C.EXPLORATORY_CORRUPTIONS, True))
    for table, exploratory in groups:
        for fam, spec in table.items():
            for lvl, val in enumerate(spec["levels"], start=1):
                out.append(Condition(fam, lvl, float(val), spec["seen"],
                                     _magnitude_label(fam, float(val), spec["seen"]), exploratory))
    return out


def corrupt_set(X: np.ndarray, image_ids, cond: Condition) -> np.ndarray:
    """Apply one condition to every image (deterministic per image)."""
    if cond.family == "clean":
        return np.asarray(X)
    op = OPERATORS[cond.family]
    out = np.empty_like(np.asarray(X[:1]), shape=(len(X),) + X.shape[1:])
    for i in range(len(X)):
        out[i] = op(np.asarray(X[i]), cond.value, image_rng(image_ids[i], cond.family, cond.level))
    return out


# ===========================================================================
# Running the evaluation
# ===========================================================================
def _robust_path(run_id: str):
    return C.PREDS_DIR / f"robust__{run_id}.npz"


def run_robustness(run_ids: list[str], save_examples: bool = True) -> None:
    """Predict every condition for every run (best checkpoint); skip done runs."""
    import keras

    from src import data_preprocessing as D
    from src import training as T
    todo = [r for r in run_ids if not _robust_path(r).exists()]
    if not todo:
        return
    X, _, index = D.load_split("test")
    ids = index.sha256.values
    models = {r: keras.models.load_model(C.CHECKPOINT_DIR / r / "best.keras", compile=False)
              for r in todo}
    out = {r: {} for r in todo}
    for cond in conditions():
        Xc = corrupt_set(X, ids, cond)
        if save_examples:
            _save_example(Xc[:6], cond)
        for r, model in models.items():
            out[r][cond.key] = T.predict_logits(model, Xc)
        print(f"[robustness] {cond.key} done")
    C.PREDS_DIR.mkdir(parents=True, exist_ok=True)
    for r in todo:
        np.savez_compressed(_robust_path(r), **{k.replace("::", "__"): v for k, v in out[r].items()})


def _save_example(X6: np.ndarray, cond: Condition) -> None:
    fig, axes = plt.subplots(1, len(X6), figsize=(1.8 * len(X6), 2.1))
    for ax, x in zip(np.atleast_1d(axes), X6):
        ax.imshow(x)
        ax.axis("off")
    title = "clean" if cond.family == "clean" else f"{cond.family} level {cond.level} (value {cond.value})"
    fig.suptitle(title, fontsize=9)
    P.save(fig, f"example_{cond.key.replace('::', '_')}", "robustness/examples")


def load_robust_preds(run_id: str) -> dict[str, np.ndarray]:
    """condition key -> logits."""
    with np.load(_robust_path(run_id)) as f:
        return {k.replace("__", "::"): f[k] for k in f.files}


def robust_runs_for_stats(run_ids_by_exp: dict[str, list[str]], y_test: np.ndarray) -> dict:
    """Format robustness predictions as stats.Run dicts (test::* share indices)."""
    out = {}
    for exp, run_ids in run_ids_by_exp.items():
        out[exp] = [{k: {"y": y_test, "p": M.sigmoid(z)} for k, z in load_robust_preds(r).items()}
                    for r in run_ids]
    return out


# ===========================================================================
# Tables and plots
# ===========================================================================
def robustness_long(run_ids_by_exp: dict[str, list[str]], y_test: np.ndarray) -> pd.DataFrame:
    """Accuracy, F1, absolute and relative drop per run and condition."""
    rows = []
    for exp, run_ids in run_ids_by_exp.items():
        for r in run_ids:
            preds = load_robust_preds(r)
            clean_acc = M.accuracy(y_test, M.sigmoid(preds["test::clean"]))
            for cond in conditions():
                if cond.key not in preds:
                    continue
                p = M.sigmoid(preds[cond.key])
                m = M.binary_metrics(y_test, p)
                rows.append(dict(exp_id=exp, run_id=r, family=cond.family, level=cond.level,
                                 value=cond.value, seen=cond.seen, magnitude=cond.magnitude,
                                 exploratory=cond.exploratory, accuracy=m["accuracy"],
                                 f1=m["f1"], abs_drop=clean_acc - m["accuracy"],
                                 rel_drop=(clean_acc - m["accuracy"]) / clean_acc))
    df = pd.DataFrame(rows)
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / "robustness_long.csv", index=False)
    return df


def robustness_summary(long: pd.DataFrame) -> pd.DataFrame:
    """Per experiment: clean accuracy, mCA (locked corruptions), mean relative
    drop on seen vs unseen locked families, and mCE relative to E1 (exploratory)."""
    rows = []
    locked = long[~long.exploratory & (long.family != "clean")]
    for exp, g in long.groupby("exp_id"):
        per_run = []
        for r, gr in g.groupby("run_id"):
            lk = gr[~gr.exploratory & (gr.family != "clean")]
            per_run.append(dict(
                clean=float(gr.loc[gr.family == "clean", "accuracy"].iloc[0]),
                mca=float(lk.accuracy.mean()),
                rd_seen=float(lk[lk.seen == True].groupby("family").rel_drop.mean().mean()),  # noqa: E712
                rd_unseen=float(lk[lk.seen == False].groupby("family").rel_drop.mean().mean())))  # noqa: E712
        pr = pd.DataFrame(per_run)
        rows.append(dict(exp_id=exp, n_seeds=len(pr),
                         **{f"{c}_mean": pr[c].mean() for c in pr.columns},
                         **{f"{c}_std": pr[c].std(ddof=1) for c in pr.columns}))
    out = pd.DataFrame(rows)
    if "E1" in set(locked.exp_id):
        err = locked.assign(err=1 - locked.accuracy).groupby(["exp_id", "family"]).err.mean().unstack()
        ce = err.div(err.loc["E1"])
        out["mCE_rel_E1"] = out.exp_id.map(ce.mean(axis=1))
    return out


def plot_severity(long: pd.DataFrame, exploratory: bool = False) -> P.Path:
    """Accuracy vs severity per family; one line per model (mean +- std over seeds)."""
    sub = long[(long.exploratory == exploratory) & (long.family != "clean")]
    fams = list(dict.fromkeys(sub.family))
    cols = 3
    rows = int(np.ceil(len(fams) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.8 * rows), squeeze=False,
                             sharey=True, layout="constrained")
    clean = long[long.family == "clean"]
    for ax, fam in zip(axes.ravel(), fams):
        for k, exp in enumerate(dict.fromkeys(long.exp_id)):
            g = sub[(sub.family == fam) & (sub.exp_id == exp)]
            c = clean[clean.exp_id == exp].accuracy
            lv = [0] + sorted(g.level.unique())
            mean = [c.mean()] + [g[g.level == l].accuracy.mean() for l in lv[1:]]
            std = [c.std(ddof=1)] + [g[g.level == l].accuracy.std(ddof=1) for l in lv[1:]]
            ax.errorbar(lv, mean, yerr=np.nan_to_num(std), marker="o", capsize=3,
                        color=P.color_for(exp, k), label=f"{exp} {C.EXPERIMENTS[exp]['label']}")
        spec = {**C.CORRUPTIONS, **C.EXPLORATORY_CORRUPTIONS}[fam]
        ax.set(title=f"{fam} ({'seen family' if spec['seen'] else 'unseen family'})",
               xlabel="Corruption parameter (severity 1 to 3)", ylabel="Test accuracy",
               xticks=[0, 1, 2, 3],
               xticklabels=["clean"] + [str(v) for v in spec["levels"]])
    for ax in axes.ravel()[len(fams):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=8)
    tag = "exploratory" if exploratory else "locked"
    fig.suptitle(f"Accuracy vs corruption severity ({tag} families); error bars = std over seeds")
    return P.save(fig, f"severity_{tag}", "robustness")
