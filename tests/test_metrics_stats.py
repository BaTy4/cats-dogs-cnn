"""Unit tests for the TensorFlow-free numerical core (run: ``pytest -q``)."""
import numpy as np
import pytest
from sklearn import metrics as skm

from src import config as C
from src import metrics as M
from src import stats as S

RNG = np.random.default_rng(0)


def _toy(n=500, shift=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    z = rng.normal(shift * (2 * y - 1), 1.5)
    return y, M.sigmoid(z), z


def test_metrics_match_sklearn():
    y, p, z = _toy()
    m = M.binary_metrics(y, p, z)
    yhat = (p >= 0.5).astype(int)
    assert m["accuracy"] == pytest.approx(skm.accuracy_score(y, yhat))
    assert m["precision"] == pytest.approx(skm.precision_score(y, yhat))
    assert m["recall"] == pytest.approx(skm.recall_score(y, yhat))
    assert m["f1"] == pytest.approx(skm.f1_score(y, yhat))
    assert m["macro_f1"] == pytest.approx(skm.f1_score(y, yhat, average="macro"))
    assert m["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(y, yhat))
    assert m["roc_auc"] == pytest.approx(skm.roc_auc_score(y, p))
    assert m["average_precision"] == pytest.approx(skm.average_precision_score(y, p))
    assert m["brier"] == pytest.approx(skm.brier_score_loss(y, p))
    assert m["nll"] == pytest.approx(skm.log_loss(y, p), rel=1e-6)


def test_auc_with_ties():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.2, 0.5, 0.5, 0.9, 0.5, 0.1])
    assert M.roc_auc_mann_whitney(y, p) == pytest.approx(skm.roc_auc_score(y, p))


def test_ece_perfectly_calibrated_is_small():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 200_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert M.ece(y, p) < 0.01
    assert M.ece(y, np.where(p >= 0.5, 1.0, 0.0)) > 0.1   # overconfident


def test_temperature_recovers_scale():
    rng = np.random.default_rng(3)
    z = rng.normal(0, 2, 50_000)                       # calibrated logits
    y = (rng.uniform(size=z.size) < M.sigmoid(z)).astype(int)
    t = M.fit_temperature(z * 3.0, y)                  # logits inflated 3x
    assert t == pytest.approx(3.0, rel=0.1)


def test_wilson_known_value():
    lo, hi = S.wilson_ci(2, 200)
    assert lo == pytest.approx(0.0027, abs=5e-4)
    assert hi == pytest.approx(0.0357, abs=5e-4)


def test_separation_p_value():
    assert S.separation_p_value(3, 3) == pytest.approx(0.05)
    assert S.complete_separation([3, 4, 5], [0, 1, 2])
    assert not S.complete_separation([3, 4, 1.5], [0, 1, 2])
    assert S.complete_separation([0, 1, 2], [3, 4, 5], direction=-1)


def test_mcnemar_exact_and_chi2():
    a = np.array([1] * 10 + [0] * 2 + [1] * 50, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 50, bool)
    r = S.mcnemar(a, b)
    assert (r["n01"], r["n10"], r["method"]) == (2, 10, "exact")
    assert r["p_value"] == pytest.approx(2 * __import__("scipy").stats.binom.cdf(2, 12, 0.5))
    a2 = np.r_[np.ones(40, bool), np.zeros(10, bool)]
    b2 = np.r_[np.zeros(40, bool), np.ones(10, bool)]
    assert S.mcnemar(a2, b2)["method"] == "chi2_cc"


def _runs(acc_target, n_seeds=3, n=2000, seed=0, key="test"):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    runs = []
    for s in range(n_seeds):
        correct = rng.uniform(size=n) < acc_target
        p = np.where(correct, np.where(y == 1, 0.9, 0.1), np.where(y == 1, 0.1, 0.9))
        runs.append({key: {"y": y, "p": p}, "val": {"y": y, "p": p}})
    return runs


def test_hierarchical_bootstrap_detects_large_difference():
    C.N_BOOT = 300
    x = _runs(0.95, seed=1)
    y = _runs(0.85, seed=1)
    cmp = S.compare(x, y, S.acc_of("test"))
    assert cmp.estimate == pytest.approx(0.10, abs=0.02)
    lo, hi = cmp.ci(0.95)
    assert lo > 0.05 and hi < 0.15
    v = S.superiority_verdict(cmp, C.DELTA, +1)
    assert v["verdict"] == "Supported"


def test_equivalence_and_null():
    C.N_BOOT = 300
    x = _runs(0.90, seed=2, n=20_000)
    y = _runs(0.90, seed=2, n=20_000)
    cmp = S.compare(x, y, S.acc_of("test"))
    assert S.equivalence_verdict(cmp, C.DELTA)["verdict"].startswith("Supported")
    sup = S.superiority_verdict(cmp, C.DELTA, +1)["verdict"]
    assert sup.startswith("Not supported")


def test_shared_indices_across_conditions():
    """Keys with the same base are resampled with identical indices."""
    y = np.arange(10) % 2
    run = {"test::clean": {"y": y, "p": y.astype(float)},
           "test::noise::1": {"y": y, "p": y.astype(float)}}
    idx = {"test": np.array([3, 3, 1, 0, 9, 9, 2, 5, 7, 8])}
    out = S._resample(run, idx)
    assert np.array_equal(out["test::clean"]["y"], out["test::noise::1"]["y"])


def test_hypothesis_table_runs_end_to_end():
    C.N_BOOT = 100
    rb = {e: _runs(a, seed=k) for k, (e, a) in enumerate(
        [("E2", 0.9), ("E3", 0.88), ("E6", 0.87), ("E9", 0.9), ("E10", 0.97)])}
    for e in rb:
        for r in rb[e]:
            r["oxford"] = r["test"]
    inp = S.HypothesisInputs(runs_best=rb, e_tau={"E2": [3, 4, 3], "E3": [8, 9, 10]})
    rows = S.hypothesis_table(inp)
    names = {r["hypothesis"] for r in rows}
    assert {"H1a", "H1b", "H3", "H5", "H6-test", "H6-oxford", "H1", "H6"} <= names
    h1a = next(r for r in rows if r["hypothesis"] == "H1a")
    assert h1a["separation"] is True
