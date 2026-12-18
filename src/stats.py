"""Statistical procedures (pre-registered; see report Section 'Statistics').

* ``wilson_ci``                   small-n binomial CIs
* ``bootstrap_single``            percentile bootstrap CI for one model
* ``compare``                     paired hierarchical bootstrap of a difference
                                  of seed-means (resample seeds per configuration,
                                  resample images with the SAME indices for both)
* ``complete_separation``         consistency check (exact p = 1/20 for 3 vs 3)
* ``mcnemar``                     exact binomial if n01 + n10 < 25, else chi^2 (cc)
* ``superiority/noninferiority/equivalence_verdict``  verdict rules
* ``hypothesis_table``            H1-H6 verdicts from prepared run data

Run data format
---------------
A *run* is ``dict[str, dict]``: keys are dataset names and values are
``{"y": labels, "p": P(Dog)}``. Keys sharing a base before ``"::"`` share the
same bootstrap image indices (e.g. ``"test::clean"`` and
``"test::gaussian_blur::2"`` are the same images). Keys starting with ``"_"``
hold per-run scalars (e.g. ``"_e_tau"``) and are never resampled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Callable, Sequence

import numpy as np
from scipy import stats as sps

from src import config as C
from src import metrics as M

Run = dict
RunValue = Callable[[Run], float]


# ---------------------------------------------------------------------------
# Basic intervals
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = sps.norm.ppf(1 - alpha / 2)
    phat = k / n
    denom = 1 + z ** 2 / n
    centre = (phat + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def percentile_ci(dist: np.ndarray, level: float) -> tuple[float, float]:
    """Two-sided percentile interval at confidence ``level``."""
    a = (1 - level) / 2
    return (float(np.quantile(dist, a)), float(np.quantile(dist, 1 - a)))


def bootstrap_single(y: np.ndarray, p: np.ndarray, metric: Callable,
                     n_boot: int | None = None, level: float = 0.95,
                     seed: int | None = None) -> tuple[float, float, float]:
    """Percentile bootstrap CI of ``metric(y, p)`` for a single model."""
    n_boot = n_boot or C.N_BOOT
    rng = np.random.default_rng(C.BOOT_SEED if seed is None else seed)
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    dist = np.empty(n_boot)
    for b in range(n_boot):
        ix = rng.integers(0, n, n)
        dist[b] = metric(y[ix], p[ix])
    lo, hi = percentile_ci(dist, level)
    return float(metric(y, p)), lo, hi


# ---------------------------------------------------------------------------
# Hierarchical paired bootstrap
# ---------------------------------------------------------------------------
def _base(key: str) -> str:
    return key.split("::")[0]


def _sizes(runs: Sequence[Run]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for run in runs:
        for k, v in run.items():
            if k.startswith("_"):
                continue
            n = len(v["y"])
            if sizes.setdefault(_base(k), n) != n:
                raise ValueError(f"Inconsistent size for dataset base '{_base(k)}'")
    return sizes


def _resample(run: Run, idx: dict[str, np.ndarray]) -> Run:
    out = {}
    for k, v in run.items():
        if k.startswith("_"):
            out[k] = v
        else:
            ix = idx[_base(k)]
            out[k] = {"y": v["y"][ix], "p": v["p"][ix]}
    return out


@dataclass
class Comparison:
    """Result of ``compare``: Delta = mean_x - mean_y of a per-run value."""
    estimate: float
    dist: np.ndarray
    vals_x: list[float]
    vals_y: list[float]

    def ci(self, level: float) -> tuple[float, float]:
        return percentile_ci(self.dist, level)


def compare(runs_x: Sequence[Run], runs_y: Sequence[Run], run_value: RunValue,
            n_boot: int | None = None, seed: int | None = None) -> Comparison:
    """Paired hierarchical bootstrap of mean_s v(X_s) - mean_s v(Y_s).

    Each replicate: (1) resample the seeds of X and of Y independently, with
    replacement; (2) resample image indices once per dataset base and use the
    SAME indices for every run (paired design); (3) recompute the difference
    of seed-means. With 3 seeds there are only 10 distinct seed multisets per
    configuration, so the intervals are approximate.
    """
    n_boot = n_boot or C.N_BOOT
    rng = np.random.default_rng(C.BOOT_SEED if seed is None else seed)
    vals_x = [float(run_value(r)) for r in runs_x]
    vals_y = [float(run_value(r)) for r in runs_y]
    estimate = float(np.mean(vals_x) - np.mean(vals_y))
    sizes = _sizes(list(runs_x) + list(runs_y))
    dist = np.empty(n_boot)
    for b in range(n_boot):
        idx = {k: rng.integers(0, n, n) for k, n in sizes.items()}
        sx = rng.integers(0, len(runs_x), len(runs_x))
        sy = rng.integers(0, len(runs_y), len(runs_y))
        cache: dict[tuple[str, int], float] = {}

        def value(tag: str, runs: Sequence[Run], i: int) -> float:
            key = (tag, int(i))
            if key not in cache:
                cache[key] = float(run_value(_resample(runs[i], idx)))
            return cache[key]

        mx = np.mean([value("x", runs_x, i) for i in sx])
        my = np.mean([value("y", runs_y, i) for i in sy])
        dist[b] = mx - my
    return Comparison(estimate, dist, vals_x, vals_y)


def complete_separation(vals_x: Sequence[float], vals_y: Sequence[float],
                        direction: int = 1) -> bool:
    """True if every X value beats every Y value in the predicted direction.

    For 3 vs 3 the exact one-sided permutation p-value of this event is
    1 / C(6, 3) = 0.05, the smallest attainable -- so it can never reach the
    Bonferroni level 0.0083 and serves only as a consistency check.
    """
    x = np.asarray(vals_x) * direction
    y = np.asarray(vals_y) * direction
    return bool(len(x) and len(y) and x.min() > y.max())


def separation_p_value(n_x: int, n_y: int) -> float:
    """Exact one-sided p-value of complete separation under exchangeability."""
    return 1.0 / comb(n_x + n_y, n_x)


# ---------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------
def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Paired test of error rates on the same images.

    n01 = A wrong & B right, n10 = A right & B wrong. Exact two-sided binomial
    test when n01 + n10 < C.MCNEMAR_EXACT_BELOW, otherwise chi^2 with
    continuity correction: (|n01 - n10| - 1)^2 / (n01 + n10), 1 df.
    """
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return dict(n01=0, n10=0, statistic=0.0, p_value=1.0, method="none")
    if n < C.MCNEMAR_EXACT_BELOW:
        p = min(1.0, 2 * sps.binom.cdf(min(n01, n10), n, 0.5))
        return dict(n01=n01, n10=n10, statistic=float(min(n01, n10)),
                    p_value=float(p), method="exact")
    stat = (abs(n01 - n10) - 1) ** 2 / n
    return dict(n01=n01, n10=n10, statistic=float(stat),
                p_value=float(sps.chi2.sf(stat, 1)), method="chi2_cc")


# ---------------------------------------------------------------------------
# Verdict rules
# ---------------------------------------------------------------------------
LEVEL_95 = 1 - C.ALPHA


def level_bonf() -> float:
    """Two-sided Bonferroni confidence level (99.17% for 6 hypotheses)."""
    return 1 - C.ALPHA_BONF


def level_tost() -> float:
    """TOST at the Bonferroni alpha -> (1 - 2 alpha') = 98.33% CI."""
    return 1 - 2 * C.ALPHA_BONF


def superiority_verdict(cmp: Comparison, delta: float, direction: int = 1) -> dict:
    """Locked rule for 'X better than Y' (direction=+1: Delta > 0 predicted).

    Supported  : Bonferroni CI excludes 0 (predicted side), estimate >= delta,
                 and complete separation.
    Weak       : 95% CI excludes 0 (predicted side) or complete separation.
    Otherwise 'Not supported', refined (CHANGELOG F5) as 'significant opposite
    effect' when the 95% CI excludes 0 on the wrong side, or 'practically
    equivalent' when the Bonferroni CI lies within +-delta.
    """
    s = direction
    est = s * cmp.estimate
    lo95, hi95 = sorted(s * np.array(cmp.ci(LEVEL_95)))
    lob, hib = sorted(s * np.array(cmp.ci(level_bonf())))
    sep = complete_separation(cmp.vals_x, cmp.vals_y, direction)
    if lob > 0 and est >= delta and sep:
        verdict = "Supported"
    elif lo95 > 0 or sep:
        verdict = "Weak"
    elif hi95 < 0:
        verdict = "Not supported (significant opposite effect)"
    elif -delta < lob and hib < delta:
        verdict = "Not supported (practically equivalent)"
    else:
        verdict = "Not supported"
    return _row(cmp, verdict, sep)


def noninferiority_verdict(cmp: Comparison, delta: float) -> dict:
    """'X is not worse than Y by more than delta' (Delta = X - Y).

    Supported if the lower Bonferroni bound > -delta; Weak if the lower 95%
    bound > -delta; otherwise Not supported (CHANGELOG F5).
    """
    lob = cmp.ci(level_bonf())[0]
    lo95 = cmp.ci(LEVEL_95)[0]
    verdict = ("Supported" if lob > -delta else "Weak" if lo95 > -delta
               else "Not supported")
    return _row(cmp, verdict, None)


def equivalence_verdict(cmp: Comparison, delta: float) -> dict:
    """TOST equivalence: Supported iff the 98.33% CI lies within (-delta, delta).

    Weak if only the conventional 90% CI (alpha = 0.05 TOST) lies within the
    margin. If the Bonferroni CI excludes 0 the difference is reported as
    significant (direction stated).
    """
    lo_t, hi_t = cmp.ci(level_tost())
    lo90, hi90 = cmp.ci(1 - 2 * C.ALPHA)
    lob, hib = cmp.ci(level_bonf())
    if -delta < lo_t and hi_t < delta:
        verdict = "Supported (equivalent within delta)"
    elif -delta < lo90 and hi90 < delta:
        verdict = "Weak (equivalent at alpha=0.05 only)"
    elif lob > 0:
        verdict = "Not supported (significant improvement)"
    elif hib < 0:
        verdict = "Not supported (significant deterioration)"
    else:
        verdict = "Not supported (inconclusive)"
    return _row(cmp, verdict, None)


def _row(cmp: Comparison, verdict: str, sep: bool | None) -> dict:
    return dict(estimate=cmp.estimate,
                ci95=cmp.ci(LEVEL_95), ci_bonf=cmp.ci(level_bonf()),
                ci_tost=cmp.ci(level_tost()),
                separation=sep, vals_x=cmp.vals_x, vals_y=cmp.vals_y,
                verdict=verdict)


def combine_iut(verdicts: Sequence[str]) -> str:
    """Intersection-union: a conjunction is only as strong as its weakest part."""
    if all(v.startswith("Supported") for v in verdicts):
        return "Supported"
    if all(v.startswith(("Supported", "Weak")) for v in verdicts):
        return "Weak"
    return "Not supported"


# ---------------------------------------------------------------------------
# Per-run values used by the hypotheses
# ---------------------------------------------------------------------------
def acc_of(key: str) -> RunValue:
    """Accuracy on dataset ``key``."""
    return lambda r: M.accuracy(r[key]["y"], r[key]["p"])


def bal_acc_of(key: str) -> RunValue:
    """Balanced accuracy on dataset ``key``."""
    return lambda r: M.balanced_accuracy(r[key]["y"], r[key]["p"])


def scalar_of(key: str) -> RunValue:
    """A stored per-run scalar such as ``'_e_tau'``."""
    return lambda r: float(r[key])


def gap_of(ckpt: str) -> RunValue:
    """Generalisation gap = clean-train accuracy - validation accuracy."""
    return lambda r: (M.accuracy(r[f"ctrain::{ckpt}"]["y"], r[f"ctrain::{ckpt}"]["p"])
                      - M.accuracy(r[f"val::{ckpt}"]["y"], r[f"val::{ckpt}"]["p"]))


def did_value(r: Run) -> float:
    """H3 per-run quantity: BA(Oxford) - Acc(test)."""
    return (M.balanced_accuracy(r["oxford"]["y"], r["oxford"]["p"])
            - M.accuracy(r["test"]["y"], r["test"]["p"]))


def relative_drop(r: Run, family: str, n_levels: int = 3) -> float:
    """Mean over severities of (acc_clean - acc_c,s) / acc_clean."""
    clean = M.accuracy(r["test::clean"]["y"], r["test::clean"]["p"])
    drops = []
    for s in range(1, n_levels + 1):
        d = r[f"test::{family}::{s}"]
        drops.append((clean - M.accuracy(d["y"], d["p"])) / clean)
    return float(np.mean(drops))


def seen_minus_unseen(seen: Sequence[str], unseen: Sequence[str]) -> RunValue:
    """H4 per-run quantity g = mean_seen RD - mean_unseen RD."""
    return lambda r: (np.mean([relative_drop(r, f) for f in seen])
                      - np.mean([relative_drop(r, f) for f in unseen]))


# ---------------------------------------------------------------------------
# Hypothesis table
# ---------------------------------------------------------------------------
@dataclass
class HypothesisInputs:
    """Prepared run data per experiment ID (lists over seeds)."""
    runs_best: dict[str, list[Run]] = field(default_factory=dict)  # test/oxford/val at best
    runs_gap: dict[str, list[Run]] = field(default_factory=dict)   # ctrain/val at best+last
    runs_robust: dict[str, list[Run]] = field(default_factory=dict)  # test::* conditions
    e_tau: dict[str, list[float]] = field(default_factory=dict)
    seen_families: tuple[str, ...] = ()
    unseen_families: tuple[str, ...] = ()


def _scalar_runs(values: Sequence[float]) -> list[Run]:
    return [{"_v": float(v)} for v in values]


def hypothesis_table(inp: HypothesisInputs) -> list[dict]:
    """Compute every primary claim and its verdict. Missing inputs -> skipped."""
    rows: list[dict] = []

    def add(h: str, claim: str, res: dict, **extra) -> None:
        rows.append(dict(hypothesis=h, claim=claim, **res, **extra))

    rb, rg, rr = inp.runs_best, inp.runs_gap, inp.runs_robust

    # H1a: epochs to tau, Delta = E3 - E2 (positive = BN faster)
    if {"E2", "E3"} <= inp.e_tau.keys():
        cmp = compare(_scalar_runs(inp.e_tau["E3"]), _scalar_runs(inp.e_tau["E2"]),
                      scalar_of("_v"))
        add("H1a", "BN reduces epochs to tau (E3 - E2, epochs)",
            superiority_verdict(cmp, C.DELTA_EPOCHS, +1))
    # H1b: non-inferiority of validation accuracy, Delta = E2 - E3
    if {"E2", "E3"} <= rb.keys():
        cmp = compare(rb["E2"], rb["E3"], acc_of("val"))
        add("H1b", "BN does not lower val accuracy (E2 - E3 > -delta)",
            noninferiority_verdict(cmp, C.DELTA))
        cmp_t = compare(rb["E2"], rb["E3"], acc_of("test"))
        add("H1b-test", "[secondary] same on test accuracy",
            noninferiority_verdict(cmp_t, C.DELTA))
    # H2: gap reduction, Delta = gap(E2 - F) - gap(E2); primary = last checkpoint
    for factor, exp in (("Dropout", "E4"), ("L2", "E5")):
        for ckpt in ("last", "best"):
            if {"E2", exp} <= rg.keys():
                cmp = compare(rg[exp], rg["E2"], gap_of(ckpt))
                tag = "H2-" + ("DO" if factor == "Dropout" else "L2")
                add(tag if ckpt == "last" else tag + "-best",
                    f"{factor} reduces train-val gap at {ckpt} checkpoint "
                    f"({exp} - E2, accuracy gap)" + ("" if ckpt == "last" else " [secondary]"),
                    superiority_verdict(cmp, C.DELTA, +1))
    # H3: difference in differences, Delta = did(E2) - did(E6)
    if {"E2", "E6"} <= rb.keys():
        cmp = compare(rb["E2"], rb["E6"], did_value)
        add("H3", "Aug gain on Oxford BA exceeds gain on test acc (DiD)",
            superiority_verdict(cmp, C.DELTA, +1))
    # H4: Delta = g(E6) - g(E2) > 0
    if {"E2", "E6"} <= rr.keys() and inp.seen_families and inp.unseen_families:
        fn = seen_minus_unseen(inp.seen_families, inp.unseen_families)
        cmp = compare(rr["E6"], rr["E2"], fn)
        add("H4", "Aug reduces relative drop more on seen than unseen families",
            superiority_verdict(cmp, C.DELTA, +1))
    # H5: equivalence, Delta = E9 - E2 on test accuracy
    if {"E2", "E9"} <= rb.keys():
        cmp = compare(rb["E9"], rb["E2"], acc_of("test"))
        add("H5", "5 vs 4 blocks equivalent on test accuracy (|Delta| < delta)",
            equivalence_verdict(cmp, C.DELTA))
    # H6: E10 - E2 on test accuracy and Oxford balanced accuracy (IUT)
    if {"E2", "E10"} <= rb.keys():
        a = superiority_verdict(compare(rb["E10"], rb["E2"], acc_of("test")), C.DELTA, +1)
        b = superiority_verdict(compare(rb["E10"], rb["E2"], bal_acc_of("oxford")), C.DELTA, +1)
        add("H6-test", "MobileNetV2 > B on test accuracy", a)
        add("H6-oxford", "MobileNetV2 > B on Oxford balanced accuracy", b)
    # Composite verdicts (intersection-union, no extra correction needed)
    by = {r["hypothesis"]: r["verdict"] for r in rows}
    for h, parts in (("H1", ("H1a", "H1b")), ("H2", ("H2-DO", "H2-L2")),
                     ("H6", ("H6-test", "H6-oxford"))):
        if all(p in by for p in parts):
            rows.append(dict(hypothesis=h, claim="overall (intersection-union of "
                             + " & ".join(parts) + ")", verdict=combine_iut([by[p] for p in parts])))
    return rows
