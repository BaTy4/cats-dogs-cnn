"""Pure-NumPy classification and calibration metrics (no TensorFlow), so they
can be unit-tested anywhere and reused by evaluation, robustness, and stats.

Conventions: y in {0, 1} with Dog = 1 (positive); p = P(Dog | x) in [0, 1];
prediction = 1 if p >= C.DECISION_THRESHOLD.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from src import config as C

EPS = 1e-7


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def predict_label(p: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Hard labels from P(Dog) with the a-priori threshold."""
    thr = C.DECISION_THRESHOLD if threshold is None else threshold
    return (np.asarray(p) >= thr).astype(np.int8)


def confusion(y: np.ndarray, p: np.ndarray) -> tuple[int, int, int, int]:
    """Return (tn, fp, fn, tp) with Dog as the positive class."""
    y = np.asarray(y).astype(int)
    yhat = predict_label(p)
    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    return tn, fp, fn, tp


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    """Fraction of correct hard predictions."""
    return float((predict_label(p) == np.asarray(y)).mean())


def balanced_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    """Mean of recall (Dog) and specificity (Cat recall)."""
    tn, fp, fn, tp = confusion(y, p)
    return 0.5 * (_safe_div(tp, tp + fn) + _safe_div(tn, tn + fp))


def roc_auc_mann_whitney(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC = P(score_pos > score_neg) + 0.5 P(tie), via average ranks."""
    y = np.asarray(y).astype(int)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    """AP = sum_k (R_k - R_{k-1}) P_k over descending distinct thresholds."""
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(p), kind="mergesort")
    ys, ps = y[order], np.asarray(p)[order]
    distinct = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    tps = np.cumsum(ys)[distinct]
    fps = (distinct + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / y.sum()
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error between P(Dog) and the 0/1 label."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def nll(y: np.ndarray, p: np.ndarray, logits: np.ndarray | None = None) -> float:
    """Mean binary cross-entropy; uses the stable logit form when available."""
    y = np.asarray(y, float)
    if logits is not None:
        z = np.asarray(logits, float)
        return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int | None = None):
    """Equal-width bins on max-probability confidence in [0, 1].

    Returns (bin_edges, accuracy per bin, mean confidence per bin, count per bin).
    In the binary case confidence >= 0.5, so only the upper bins are populated.
    """
    n_bins = n_bins or C.ECE_BINS
    p = np.asarray(p, float)
    conf = np.maximum(p, 1 - p)
    correct = (predict_label(p) == np.asarray(y)).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(float)
    acc = np.bincount(idx, weights=correct, minlength=n_bins) / np.maximum(count, 1)
    mconf = np.bincount(idx, weights=conf, minlength=n_bins) / np.maximum(count, 1)
    return edges, acc, mconf, count


def ece(y: np.ndarray, p: np.ndarray, n_bins: int | None = None) -> float:
    """Expected Calibration Error = sum_b |B_b|/N * |acc_b - conf_b|."""
    _, acc, mconf, count = reliability_bins(y, p, n_bins)
    return float(np.sum(count / count.sum() * np.abs(acc - mconf)))


def binary_metrics(y: np.ndarray, p: np.ndarray, logits: np.ndarray | None = None) -> dict:
    """All headline metrics for one model on one dataset."""
    y = np.asarray(y).astype(int)
    tn, fp, fn, tp = confusion(y, p)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    npv = _safe_div(tn, tn + fn)
    # Count form: F1 = 2TP / (2TP + FP + FN). A class that is present but never
    # predicted gets F1 = 0 (scikit-learn's zero_division=0), not NaN.
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    f1_cat = _safe_div(2 * tn, 2 * tn + fn + fp)
    return dict(
        n=len(y), prevalence_dog=float(y.mean()),
        accuracy=_safe_div(tp + tn, len(y)), precision=precision, recall=recall,
        specificity=specificity, f1=f1, macro_f1=0.5 * (f1 + f1_cat),
        balanced_accuracy=0.5 * (recall + specificity),
        roc_auc=roc_auc_mann_whitney(y, p), average_precision=average_precision(y, p),
        brier=brier(y, p), nll=nll(y, p, logits), ece=ece(y, p),
        tn=tn, fp=fp, fn=fn, tp=tp,
    )


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature T > 0 minimising validation NLL of sigmoid(z / T)."""
    from scipy.optimize import minimize_scalar
    z, y = np.asarray(logits, float), np.asarray(y, float)

    def objective(log_t: float) -> float:
        return nll(y, None, z / np.exp(log_t))

    res = minimize_scalar(objective, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))
