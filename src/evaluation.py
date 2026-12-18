"""Evaluation of trained runs on validation, test, Oxford-IIIT Pet (covariate
shift) and the in-the-wild set: predictions, metric tables, calibration,
plots, latency, error analysis, and export of the demo model.

Test, Oxford and in-the-wild predictions are computed only AFTER the protocol
is frozen and are never used for any design decision. Single-model displays
use, per configuration, the seed with the lowest best validation BCE
(``selected_runs``) -- a validation-only choice.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import data_preprocessing as D
from src import metrics as M
from src import plotting as P
from src import stats as S
from src import training as T

DATASETS = ("val", "test", "ctrain", "oxford", "wild")
CKPTS = ("best", "last")


# ===========================================================================
# Data and predictions
# ===========================================================================
def load_eval_data() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """All evaluation arrays: name -> (X uint8, y). Wild non-pets have y = -1."""
    out = {}
    Xtr, ytr, _ = D.load_split("train", mmap=True)
    idx = D.clean_train_indices(ytr)
    out["ctrain"] = (np.asarray(Xtr[idx]), ytr[idx])
    for split in ("val", "test"):
        X, y, _ = D.load_split(split)
        out[split] = (X, y)
    try:
        X, y, _ = D.load_split("oxford")
        out["oxford"] = (X, y)
    except FileNotFoundError:
        print("[eval] Oxford cache missing; skipping Oxford.")
    Xw, yw, _ = D.load_in_the_wild()
    if len(Xw):
        out["wild"] = (Xw, yw)
    return out


def _pred_path(run_id: str, ckpt: str) -> Path:
    return C.PREDS_DIR / f"{run_id}__{ckpt}.npz"


def predict_run(run_id: str, data: dict, ckpts=CKPTS) -> None:
    """Save logits of each checkpoint on every evaluation dataset."""
    for ckpt in ckpts:
        path = _pred_path(run_id, ckpt)
        if path.exists():
            continue
        model = keras.models.load_model(C.CHECKPOINT_DIR / run_id / f"{ckpt}.keras",
                                        compile=False)
        logits = {f"z_{name}": T.predict_logits(model, X) for name, (X, _) in data.items()}
        C.PREDS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **logits)
        keras.backend.clear_session()


def predict_all(stages=("E", "D")) -> None:
    """Predict every finished run of the given stages (skips existing files)."""
    runs = T.aggregate_runs()
    data = load_eval_data()
    for run_id in runs.loc[runs.stage.isin(stages), "run_id"]:
        print(f"[predict] {run_id}")
        predict_run(run_id, data)


def load_preds(run_id: str, ckpt: str = "best") -> dict[str, np.ndarray]:
    """name -> logits for one run/checkpoint."""
    with np.load(_pred_path(run_id, ckpt)) as f:
        return {k[2:]: f[k] for k in f.files}


def load_labels() -> dict[str, np.ndarray]:
    """name -> labels, aligned with the saved predictions."""
    out = {}
    _, ytr, _ = D.load_split("train", mmap=True)
    out["ctrain"] = ytr[D.clean_train_indices(ytr)]
    for split in ("val", "test", "oxford"):
        try:
            out[split] = D.load_split(split, mmap=True)[1]
        except FileNotFoundError:
            pass
    _, yw, _ = D.load_in_the_wild()
    if len(yw):
        out["wild"] = yw
    return out


def selected_runs(runs: pd.DataFrame | None = None) -> dict[str, str]:
    """Per configuration: the run (seed) with the lowest best validation BCE."""
    runs = T.aggregate_runs() if runs is None else runs
    sub = runs[runs.stage.isin(["E", "D"])]
    return {e: g.sort_values("best_val_bce").run_id.iloc[0] for e, g in sub.groupby("exp_id")}


# ===========================================================================
# Metric tables
# ===========================================================================
def metrics_long(runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (run, checkpoint, dataset, variant) with all metrics.

    variant 'raw' uses sigmoid(z); 'temp_scaled' uses sigmoid(z / T) with T fit
    on the run's own validation logits (best checkpoint only).
    """
    runs = T.aggregate_runs() if runs is None else runs
    labels = load_labels()
    rows = []
    for r in runs[runs.stage.isin(["E", "D"])].itertuples():
        for ckpt in CKPTS:
            if not _pred_path(r.run_id, ckpt).exists():
                continue
            z = load_preds(r.run_id, ckpt)
            temp = M.fit_temperature(z["val"], labels["val"]) if ckpt == "best" else None
            for name, logits in z.items():
                y = labels[name]
                mask = y >= 0                       # wild: drop non-pets for metrics
                for variant, zz in (("raw", logits), ("temp_scaled", None if temp is None else logits / temp)):
                    if zz is None or mask.sum() == 0 or len(np.unique(y[mask])) < 2:
                        continue
                    m = M.binary_metrics(y[mask], M.sigmoid(zz[mask]), zz[mask])
                    rows.append(dict(run_id=r.run_id, exp_id=r.exp_id, seed=r.seed, ckpt=ckpt,
                                     dataset=name, variant=variant, temperature=temp, **m))
    df = pd.DataFrame(rows)
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / "metrics_long.csv", index=False)
    return df


def summary_table(long: pd.DataFrame, dataset: str, ckpt: str = "best",
                  variant: str = "raw",
                  metrics=("accuracy", "balanced_accuracy", "f1", "macro_f1", "roc_auc",
                           "average_precision", "ece", "brier", "nll")) -> pd.DataFrame:
    """Mean +- std across seeds per experiment (and n seeds)."""
    sub = long[(long.dataset == dataset) & (long.ckpt == ckpt) & (long.variant == variant)]
    agg = sub.groupby("exp_id")[list(metrics)].agg(["mean", "std", "count"])
    out = pd.DataFrame({"exp_id": agg.index})
    for m in metrics:
        out[m] = [f"{a:.4f} +- {b:.4f}" if b == b else f"{a:.4f}"
                  for a, b in zip(agg[(m, "mean")], agg[(m, "std")])]
    out["n_seeds"] = agg[(metrics[0], "count")].values
    order = {e: k for k, e in enumerate(C.MAIN_EXPERIMENTS + C.DIAGNOSTIC_EXPERIMENTS)}
    return out.sort_values("exp_id", key=lambda s: s.map(order)).reset_index(drop=True)


def single_model_cis(run_id: str, datasets=("test", "oxford")) -> pd.DataFrame:
    """95% percentile bootstrap CIs of accuracy and F1 for one run."""
    labels, z = load_labels(), load_preds(run_id)
    f1 = lambda y, p: M.binary_metrics(y, p)["f1"]   # noqa: E731
    rows = []
    for name in datasets:
        if name not in z:
            continue
        y, p = labels[name], M.sigmoid(z[name])
        for metric, fn in (("accuracy", M.accuracy), ("balanced_accuracy", M.balanced_accuracy),
                           ("f1", f1)):
            est, lo, hi = S.bootstrap_single(y, p, fn)
            rows.append(dict(run_id=run_id, dataset=name, metric=metric, estimate=est,
                             ci95_low=lo, ci95_high=hi))
    return pd.DataFrame(rows)


def wild_table(run_id: str) -> tuple[pd.DataFrame, dict]:
    """Per-image predictions on the in-the-wild set + Wilson CI of pet accuracy."""
    _, yw, index = D.load_in_the_wild()
    if not len(yw):
        return pd.DataFrame(), {}
    p = M.sigmoid(load_preds(run_id)["wild"])
    df = index.assign(p_dog=p, p_cat=1 - p,
                      predicted=np.where(p >= C.DECISION_THRESHOLD, "dog", "cat"))
    pets = df[df.label >= 0]
    k = int((M.predict_label(pets.p_dog) == pets.label).sum())
    nonpet = df[df.label < 0]
    summary = dict(n_pets=len(pets), correct=k,
                   accuracy=k / len(pets) if len(pets) else float("nan"),
                   wilson95=S.wilson_ci(k, len(pets)),
                   n_non_pet=len(nonpet),
                   non_pet_mean_max_score=float(np.maximum(nonpet.p_dog, nonpet.p_cat).mean())
                   if len(nonpet) else float("nan"))
    return df, summary


def mcnemar_table(sel: dict[str, str]) -> pd.DataFrame:
    """McNemar B vs A and B vs C on the same test (and Oxford) images."""
    labels = load_labels()
    rows = []
    for other in ("E1", "E10"):
        if "E2" not in sel or other not in sel:
            continue
        zb, zo = load_preds(sel["E2"]), load_preds(sel[other])
        for name in ("test", "oxford"):
            if name not in zb:
                continue
            y = labels[name]
            cb = M.predict_label(M.sigmoid(zb[name])) == y
            co = M.predict_label(M.sigmoid(zo[name])) == y
            r = S.mcnemar(co, cb)          # n01 = other wrong & B right
            rows.append(dict(comparison=f"E2 ({sel['E2']}) vs {other} ({sel[other]})",
                             dataset=name, **r))
    return pd.DataFrame(rows)


# ===========================================================================
# Figures
# ===========================================================================
def plot_confusion(run_id: str, exp_id: str, dataset: str) -> Path:
    """Confusion matrix heatmap with counts and row percentages."""
    y = load_labels()[dataset]
    p = M.sigmoid(load_preds(run_id)[dataset])
    tn, fp, fn, tp = M.confusion(y, p)
    cm = np.array([[tn, fp], [fn, tp]])
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.grid(False)
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.1%})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else C.TEXT_PRIMARY)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=C.CLASS_NAMES, yticklabels=C.CLASS_NAMES,
           xlabel="Predicted class", ylabel="True class",
           title=f"Confusion matrix: {exp_id} on {dataset}")
    fig.colorbar(im, ax=ax, label="Row fraction")
    return P.save(fig, f"confusion_{exp_id}_{dataset}", "evaluation")


def plot_roc_pr(sel: dict[str, str], dataset: str, exps=("E1", "E2", "E6", "E10")) -> list[Path]:
    """ROC and PR curves for the validation-selected run of each configuration."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    y = load_labels()[dataset]
    paths = []
    fig1, ax1 = plt.subplots(figsize=(5, 4.5))
    fig2, ax2 = plt.subplots(figsize=(5, 4.5))
    for k, e in enumerate([e for e in exps if e in sel]):
        p = M.sigmoid(load_preds(sel[e])[dataset])
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        label = f"{C.EXPERIMENTS[e]['label']} (AUC {M.roc_auc_mann_whitney(y, p):.3f})"
        ax1.plot(fpr, tpr, color=P.color_for(e, k), label=label)
        ax2.plot(rec, prec, color=P.color_for(e, k),
                 label=f"{C.EXPERIMENTS[e]['label']} (AP {M.average_precision(y, p):.3f})")
    ax1.plot([0, 1], [0, 1], ls="--", color=C.TEXT_SECONDARY, lw=1, label="Chance")
    ax1.set(title=f"ROC curves ({dataset})", xlabel="False positive rate (cats called dog)",
            ylabel="True positive rate (dog recall)")
    ax2.axhline(y.mean(), ls="--", color=C.TEXT_SECONDARY, lw=1,
                label=f"Prevalence baseline ({y.mean():.3f})")
    ax2.set(title=f"Precision-recall curves ({dataset}, positive = Dog)",
            xlabel="Recall (Dog)", ylabel="Precision (Dog)")
    for ax in (ax1, ax2):
        ax.legend(fontsize=8)
    paths.append(P.save(fig1, f"roc_{dataset}", "evaluation"))
    paths.append(P.save(fig2, f"pr_{dataset}", "evaluation"))
    return paths


def plot_reliability(run_id: str, exp_id: str, dataset: str = "test") -> Path:
    """Reliability diagram before and after temperature scaling (T from val)."""
    labels, z = load_labels(), load_preds(run_id)
    temp = M.fit_temperature(z["val"], labels["val"])
    y = labels[dataset]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (name, zz) in zip(axes, (("raw", z[dataset]), (f"T = {temp:.2f}", z[dataset] / temp))):
        edges, acc, conf, cnt = M.reliability_bins(y, M.sigmoid(zz))
        centers = (edges[:-1] + edges[1:]) / 2
        used = cnt > 0
        ax.bar(centers[used], acc[used], width=(edges[1] - edges[0]) * 0.9,
               color=C.NEUTRAL_BAR, alpha=0.8, label="Accuracy in bin")
        ax.plot([0.5, 1], [0.5, 1], ls="--", color=C.TEXT_SECONDARY, lw=1, label="Perfect calibration")
        ax.set(xlim=(0.45, 1.0), ylim=(0.0, 1.02), xlabel="Confidence max(p, 1-p)",
               title=f"{exp_id} {dataset}, {name}: ECE {M.ece(y, M.sigmoid(zz)):.4f}")
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Accuracy")
    return P.save(fig, f"reliability_{exp_id}_{dataset}", "evaluation")


def plot_learning_curves(runs: pd.DataFrame, exps=("E2", "E3", "E4", "E5", "E6", "E7")) -> Path:
    """Train (logged, augmented) / clean-train / validation accuracy per epoch."""
    exps = [e for e in exps if e in set(runs.exp_id)]
    if not exps:
        return Path()
    cols = 3
    rows = int(np.ceil(len(exps) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.8 * rows), squeeze=False,
                             sharey=True, layout="constrained")
    series = (("train_acc_logged", "Train (logged: aug+dropout on)", C.PALETTE[0]),
              ("ctrain_acc", "Clean-train (inference mode)", C.PALETTE[1]),
              ("val_acc", "Validation", C.PALETTE[2]))
    for ax, e in zip(axes.ravel(), exps):
        curves = [pd.read_csv(p) for p in runs.loc[runs.exp_id == e, "curves_path"]]
        for col, label, color in series:
            mat = np.array([c[col].values for c in curves if len(c) == len(curves[0])])
            for row in mat:
                ax.plot(np.arange(1, len(row) + 1), row, color=color, lw=0.6, alpha=0.35)
            ax.plot(np.arange(1, mat.shape[1] + 1), mat.mean(axis=0), color=color, label=label)
        ax.set(title=f"{e}: {C.EXPERIMENTS[e]['label']} (n={len(curves)} seeds)",
               xlabel="Epoch", ylabel="Accuracy")
    for ax in axes.ravel()[len(exps):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Learning curves: thin lines = seeds, thick = mean")
    return P.save(fig, "learning_curves", "evaluation")


def plot_seed_bars(long: pd.DataFrame, metric: str, dataset: str, ckpt: str = "best",
                   exps=C.MAIN_EXPERIMENTS, ylabel: str | None = None) -> Path:
    """Mean +- std across seeds (bars with error bars) with every seed as a dot."""
    sub = long[(long.dataset == dataset) & (long.ckpt == ckpt) & (long.variant == "raw")]
    exps = [e for e in exps if e in set(sub.exp_id)]
    fig, ax = plt.subplots(figsize=(1.0 * len(exps) + 2, 4))
    for k, e in enumerate(exps):
        v = sub.loc[sub.exp_id == e, metric].values
        ax.bar(k, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, color=C.NEUTRAL_BAR,
               alpha=0.55, width=0.6, capsize=4, label="Mean +- std (seeds)" if k == 0 else None)
        ax.scatter(np.full(len(v), k), v, color=C.TEXT_PRIMARY, s=14, zorder=3,
                   label="Individual seed" if k == 0 else None)
    ax.set_xticks(range(len(exps)), [f"{e}\n{C.EXPERIMENTS[e]['label']}" for e in exps],
                  fontsize=7, rotation=0)
    lo = sub.loc[sub.exp_id.isin(exps), metric].min()
    hi = sub.loc[sub.exp_id.isin(exps), metric].max()
    pad = max((hi - lo) * 0.5, 0.005)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set(title=f"{metric} on {dataset} ({ckpt} checkpoint) across seeds",
           ylabel=ylabel or metric, xlabel="Configuration")
    ax.legend(fontsize=8)
    return P.save(fig, f"bars_{metric}_{dataset}_{ckpt}", "evaluation")


# ===========================================================================
# Latency
# ===========================================================================
def measure_latency(run_id: str) -> list[dict]:
    """Median per-image latency over C.LATENCY_REPEATS timed repeats (warm-up
    excluded) for each batch size in C.LATENCY_BATCH_SIZES."""
    import tensorflow as tf
    model = keras.models.load_model(C.CHECKPOINT_DIR / run_id / "best.keras", compile=False)
    infer = tf.function(lambda t: model(t, training=False))  # graph mode: no eager overhead
    env = T._env_info()
    rows = []
    for bs in C.LATENCY_BATCH_SIZES:
        x = np.random.default_rng(0).integers(0, 256, (bs, C.IMG_SIZE, C.IMG_SIZE, 3)).astype(np.float32)
        for _ in range(5):                                   # warm-up (graph tracing, autotune)
            np.asarray(infer(x))
        times = []
        for _ in range(C.LATENCY_REPEATS):
            t0 = time.perf_counter()
            np.asarray(infer(x))                           # host->device->host, forces sync
            times.append(time.perf_counter() - t0)
        rows.append(dict(run_id=run_id, batch_size=bs, median_ms_per_batch=1e3 * np.median(times),
                         median_ms_per_image=1e3 * np.median(times) / bs,
                         repeats=C.LATENCY_REPEATS, hardware=env["gpu"],
                         params=int(model.count_params())))
    keras.backend.clear_session()
    return rows


# ===========================================================================
# Error analysis (inspection only -- nothing is removed or relabelled)
# ===========================================================================
ERROR_CATEGORIES = ("label_noise", "multiple_animals", "occlusion", "unusual_pose",
                    "non_animal", "image_quality", "other")


def confident_errors(run_id: str, exp_id: str, dataset: str = "test", k: int = 24) -> Path:
    """Grid + CSV (blank 'category' column) of the most confident wrong predictions."""
    X, y, index = D.load_split(dataset, mmap=True)
    p = M.sigmoid(load_preds(run_id)[dataset])
    wrong = np.flatnonzero(M.predict_label(p) != y)
    conf = np.maximum(p, 1 - p)[wrong]
    top = wrong[np.argsort(-conf)[:k]]
    table = pd.DataFrame(dict(rel_path=index.rel_path.values[top] if "rel_path" in index else top,
                              true=[C.CLASS_NAMES[v] for v in y[top]],
                              p_dog=p[top], category=""))
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(C.TAB_DIR / f"confident_errors_{exp_id}_{dataset}.csv", index=False)
    cols = 6
    fig, axes = plt.subplots(int(np.ceil(len(top) / cols)), cols, figsize=(2.2 * cols, 2.6 * np.ceil(len(top) / cols)),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), top):
        ax.imshow(X[i])
        ax.set_title(f"true {C.CLASS_NAMES[y[i]]}\nP(Dog)={p[i]:.3f}", fontsize=8)
    fig.suptitle(f"Most confident errors: {exp_id} on {dataset} (categorise in CSV: "
                 f"{', '.join(ERROR_CATEGORIES)})", fontsize=9)
    return P.save(fig, f"confident_errors_{exp_id}_{dataset}", "evaluation")


# ===========================================================================
# Demo model export (validation-only selection)
# ===========================================================================
DEMO_MODEL = "demo_model.keras"
DEMO_META = "demo_model.json"
DEMO_CHECK_N = 512
DEMO_CHECK_TOL = 0.01


def demo_check_indices(n_val: int) -> np.ndarray:
    """Fixed validation subset used to prove the demo loads the trained model."""
    return np.sort(np.random.default_rng(C.SPLIT_SEED).choice(n_val, min(DEMO_CHECK_N, n_val),
                                                             replace=False))


def export_demo_model(exp_id: str = "E2") -> dict:
    """Wrap the validation-selected run of ``exp_id`` with a sigmoid, save it to
    models/, and write metadata the demo verifies before serving."""
    from src import model_architecture as A
    from src import sanity
    runs = T.aggregate_runs()
    sel = selected_runs(runs)[exp_id]
    row = runs.set_index("run_id").loc[sel]
    logit_model = keras.models.load_model(C.CHECKPOINT_DIR / sel / "best.keras", compile=False)
    prob_model = A.with_sigmoid(logit_model)
    Xv, yv, _ = D.load_split("val")
    idx = demo_check_indices(len(yv))
    p = np.asarray(prob_model.predict(np.asarray(Xv[idx], np.float32), verbose=0)).reshape(-1)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.MODELS_DIR / DEMO_MODEL
    prob_model.save(path)
    meta = dict(run_id=sel, exp_id=exp_id, model_sha256=D.sha256_file(path),
                preprocess_version=C.PREPROCESS_VERSION, img_size=C.IMG_SIZE,
                val_accuracy=float(row.best_val_acc), val_bce=float(row.best_val_bce),
                val_check_accuracy=float(M.accuracy(yv[idx], p)), val_check_n=len(idx),
                fingerprint=sanity.model_fingerprint(prob_model),
                manifest_sha256=row.manifest_sha256, class_names=list(C.CLASS_NAMES),
                output="P(Dog)", selection="lowest best validation BCE among seeds",
                quick_mode=C.QUICK_MODE)
    (C.MODELS_DIR / DEMO_META).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return meta


def results_json(obj, name: str) -> Path:
    """Write a JSON artefact to results/tables (numpy-safe)."""
    path = C.TAB_DIR / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist()
                               if hasattr(o, "tolist") else str(o)))
    return path
