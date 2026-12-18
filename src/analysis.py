"""Stage 5/6 analysis: turn results/runs.csv and the saved predictions into every
table, figure, and the H1-H6 verdict table, then fill the report placeholders.

Placeholders in report/report.md have the form ``[NOT YET MEASURED: key]``.
``fill_report`` replaces each one whose key exists in the computed values and
leaves the rest untouched, writing report/report_filled.md (the template is
never modified).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src import evaluation as E
from src import metrics as M
from src import plotting as P
from src import stats as S
from src import training as T

PLACEHOLDER = re.compile(r"\[NOT YET MEASURED: ([A-Za-z0-9_.\-]+)\]")


# ===========================================================================
# Collect run data for the hypotheses
# ===========================================================================
def runs_by_exp(runs: pd.DataFrame, stages=("E", "D")) -> dict[str, list[str]]:
    """exp_id -> run_ids (sorted by seed)."""
    sub = runs[runs.stage.isin(stages)].sort_values(["exp_id", "seed"])
    return {e: list(g.run_id) for e, g in sub.groupby("exp_id")}


def e_tau_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Epochs to reach TAU (validation accuracy) per run; censored = E_MAX + 1."""
    tau = C.resolved_tau()
    rows = []
    for r in runs[runs.stage.isin(["E", "D"])].itertuples():
        curves = pd.read_csv(r.curves_path)
        e = T.epochs_to_tau(curves, tau, C.E_MAX)
        rows.append(dict(run_id=r.run_id, exp_id=r.exp_id, seed=r.seed, tau=tau,
                         e_tau=e, censored=e > C.E_MAX))
    df = pd.DataFrame(rows)
    df.to_csv(C.TAB_DIR / "e_tau.csv", index=False)
    return df


def hypothesis_inputs(runs: pd.DataFrame) -> S.HypothesisInputs:
    """Assemble stats.HypothesisInputs from saved predictions."""
    from src import robustness as R
    labels = E.load_labels()
    by_exp = runs_by_exp(runs)
    inp = S.HypothesisInputs()
    for exp, run_ids in by_exp.items():
        best, gap = [], []
        for r in run_ids:
            zb, zl = E.load_preds(r, "best"), E.load_preds(r, "last")
            best.append({k: {"y": labels[k], "p": M.sigmoid(zb[k])}
                         for k in ("val", "test", "oxford") if k in zb})
            gap.append({f"{k}::{ck}": {"y": labels[k], "p": M.sigmoid(z[k])}
                        for ck, z in (("best", zb), ("last", zl)) for k in ("ctrain", "val")})
        inp.runs_best[exp], inp.runs_gap[exp] = best, gap
    robust = {e: by_exp[e] for e in ("E2", "E6") if e in by_exp
              and all((C.PREDS_DIR / f"robust__{r}.npz").exists() for r in by_exp[e])}
    if robust:
        inp.runs_robust = R.robust_runs_for_stats(robust, labels["test"])
    et = e_tau_table(runs)
    inp.e_tau = {e: list(g.sort_values("seed").e_tau) for e, g in et.groupby("exp_id")}
    inp.seen_families = tuple(f for f, s in C.CORRUPTIONS.items() if s["seen"])
    inp.unseen_families = tuple(f for f, s in C.CORRUPTIONS.items() if not s["seen"])
    return inp


def _fmt_ci(ci) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if isinstance(ci, (tuple, list)) else ""


def verdict_table(rows: list[dict]) -> pd.DataFrame:
    """Readable verdict table (also saved as CSV and Markdown)."""
    out = pd.DataFrame([dict(
        hypothesis=r["hypothesis"], claim=r["claim"],
        estimate=f"{r['estimate']:+.4f}" if "estimate" in r else "",
        ci95=_fmt_ci(r.get("ci95")), ci_bonferroni_99_17=_fmt_ci(r.get("ci_bonf")),
        ci_tost_98_33=_fmt_ci(r.get("ci_tost")) if r["hypothesis"].startswith("H5") else "",
        complete_separation="" if r.get("separation") is None else str(r["separation"]),
        per_seed_x=", ".join(f"{v:.4f}" for v in r.get("vals_x", [])),
        per_seed_y=", ".join(f"{v:.4f}" for v in r.get("vals_y", [])),
        verdict=r["verdict"]) for r in rows])
    out.to_csv(C.TAB_DIR / "hypothesis_verdicts.csv", index=False)
    (C.TAB_DIR / "hypothesis_verdicts.md").write_text(P.md_table(out), encoding="utf-8")
    return out


# ===========================================================================
# Full analysis
# ===========================================================================
def _mean_std(values: np.ndarray) -> str:
    v = np.asarray(values, float)
    return f"{v.mean():.4f} +- {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.mean():.4f}"


def run_full_analysis(include_latency: bool = True) -> dict:
    """Compute every table/figure and return the placeholder values."""
    from src import interpretability as I
    from src import robustness as R
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    runs = T.aggregate_runs()
    values: dict[str, str] = {}
    sel = E.selected_runs(runs)
    by_exp = runs_by_exp(runs)

    # --- metrics -----------------------------------------------------------
    long = E.metrics_long(runs)
    for ds in ("test", "oxford", "val", "wild"):
        if ds in set(long.dataset):
            E.summary_table(long, ds).to_csv(C.TAB_DIR / f"summary_{ds}.csv", index=False)
    for (exp, ds, var), g in long[long.ckpt == "best"].groupby(["exp_id", "dataset", "variant"]):
        for m in ("accuracy", "balanced_accuracy", "f1", "macro_f1", "roc_auc",
                  "average_precision", "ece", "brier", "nll", "precision", "recall", "specificity"):
            suffix = "" if var == "raw" else "_ts"
            values[f"{exp}.{ds}.{m}{suffix}"] = _mean_std(g[m].values)
    for metric, ds in (("accuracy", "test"), ("balanced_accuracy", "oxford"), ("ece", "test"),
                       ("f1", "test")):
        if ds in set(long.dataset):
            E.plot_seed_bars(long, metric, ds)
    E.plot_learning_curves(runs)
    for exp, rid in sel.items():
        values[f"{exp}.selected_run"] = rid
        values[f"{exp}.params"] = str(int(runs.set_index("run_id").loc[rid, "params_total"]))
        values[f"{exp}.mean_epoch_seconds"] = f"{runs.loc[runs.exp_id == exp, 'mean_epoch_seconds'].mean():.1f}"

    # --- single-model displays (validation-selected seeds) ------------------
    for ds in ("test", "oxford"):
        if ds in set(long.dataset):
            E.plot_roc_pr(sel, ds)
            for exp in ("E1", "E2", "E10"):
                if exp in sel:
                    E.plot_confusion(sel[exp], exp, ds)
    for exp in ("E2", "E10"):
        if exp in sel:
            E.plot_reliability(sel[exp], exp)
            E.confident_errors(sel[exp], exp)
            I.qualitative_grid(sel[exp], exp)
    cis = pd.concat([E.single_model_cis(sel[e]) for e in ("E1", "E2", "E6", "E10") if e in sel],
                    ignore_index=True)
    cis.to_csv(C.TAB_DIR / "single_model_cis.csv", index=False)
    for r in cis.itertuples():
        exp = runs.set_index("run_id").loc[r.run_id, "exp_id"]
        values[f"{exp}.sel.{r.dataset}.{r.metric}"] = f"{r.estimate:.4f} [{r.ci95_low:.4f}, {r.ci95_high:.4f}]"
    mc = E.mcnemar_table(sel)
    mc.to_csv(C.TAB_DIR / "mcnemar.csv", index=False)
    for r in mc.itertuples():
        # comparison = "E2 (run) vs E1 (run)" or "... vs E10 (run)"; note "E10" contains "E1"
        key = "B_vs_C" if " vs E10 (" in r.comparison else "B_vs_A"
        values[f"mcnemar.{key}.{r.dataset}"] = (f"n01={r.n01}, n10={r.n10}, "
                                                f"p={r.p_value:.2e} ({r.method})")
    if "E2" in sel:
        wild_df, wild = E.wild_table(sel["E2"])
        if len(wild_df):
            wild_df.to_csv(C.TAB_DIR / "in_the_wild_E2.csv", index=False)
            values["wild.E2.accuracy"] = (f"{wild['correct']}/{wild['n_pets']} = {wild['accuracy']:.3f} "
                                          f"(Wilson 95% [{wild['wilson95'][0]:.3f}, {wild['wilson95'][1]:.3f}])")
            values["wild.E2.nonpet_mean_max_score"] = f"{wild['non_pet_mean_max_score']:.3f}"

    # --- robustness -----------------------------------------------------------
    rob_ids = {e: by_exp[e] for e in C.ROBUSTNESS_EXPERIMENTS if e in by_exp}
    if rob_ids and all((C.PREDS_DIR / f"robust__{r}.npz").exists() for v in rob_ids.values() for r in v):
        y_test = E.load_labels()["test"]
        rl = R.robustness_long(rob_ids, y_test)
        rs = R.robustness_summary(rl)
        rs.to_csv(C.TAB_DIR / "robustness_summary.csv", index=False)
        R.plot_severity(rl, exploratory=False)
        if C.INCLUDE_EXPLORATORY_CORRUPTIONS:
            R.plot_severity(rl, exploratory=True)
        for r in rs.itertuples():
            for c in ("clean", "mca", "rd_seen", "rd_unseen"):
                values[f"{r.exp_id}.{c}"] = f"{getattr(r, c + '_mean'):.4f} +- {getattr(r, c + '_std'):.4f}"
            if hasattr(r, "mCE_rel_E1"):
                values[f"{r.exp_id}.mce_rel_E1"] = f"{r.mCE_rel_E1:.3f}"

    # --- Grad-CAM -------------------------------------------------------------
    gc_ids = {e: by_exp[e] for e in ("E2", "E10") if e in by_exp}
    if gc_ids and "oxford" in set(long.dataset):
        for run_ids in gc_ids.values():
            for rid in run_ids:
                if not (C.TAB_DIR / f"gradcam_oxford_{rid}.csv").exists():
                    I.oxford_gradcam(rid)
        gs, comps = I.gradcam_summary(gc_ids)
        for (exp, score), g in gs.groupby(["exp_id", "score"]):
            values[f"{exp}.gradcam.{score}"] = _mean_std(g["mean"].values)
        for c in comps:
            values[f"gradcam.{c['score']}.E10_minus_E2"] = f"{c['estimate']:+.4f} {_fmt_ci(c['ci95'])}"
        for exp in gc_ids:
            I.oxford_overlay_grid(sel[exp], exp)

    # --- latency -------------------------------------------------------------
    if include_latency:
        lat = pd.DataFrame([row for e in ("E1", "E2", "E9", "E10") if e in sel
                            for row in E.measure_latency(sel[e])])
        lat.to_csv(C.TAB_DIR / "latency.csv", index=False)
        for r in lat.itertuples():
            exp = runs.set_index("run_id").loc[r.run_id, "exp_id"]
            values[f"{exp}.latency_ms_bs{r.batch_size}"] = f"{r.median_ms_per_image:.3f} ms/image ({r.hardware})"

    # --- hypotheses ----------------------------------------------------------
    rows = S.hypothesis_table(hypothesis_inputs(runs))
    vt = verdict_table(rows)
    for r in rows:
        h = r["hypothesis"]
        values[f"{h}.verdict"] = r["verdict"]
        if "estimate" in r:
            values[f"{h}.estimate"] = f"{r['estimate']:+.4f}"
            values[f"{h}.ci95"] = _fmt_ci(r["ci95"])
            values[f"{h}.ci_bonf"] = _fmt_ci(r["ci_bonf"])
            values[f"{h}.ci_tost"] = _fmt_ci(r["ci_tost"])
            values[f"{h}.separation"] = str(r["separation"])
    values["tau"] = f"{C.resolved_tau():.4f}"
    values["e_max"] = str(C.E_MAX)
    if "n_train_used" in runs:
        used = runs.loc[runs.stage.isin(["E", "D"]), "n_train_used"].dropna().unique()
        values["train.n_used"] = ", ".join(str(int(u)) for u in used)
    # Exploratory interaction: drop of E7 vs sum of single-factor drops (test accuracy).
    acc = long[(long.dataset == "test") & (long.ckpt == "best") & (long.variant == "raw")]
    means = acc.groupby("exp_id").accuracy.mean()
    if {"E2", "E3", "E4", "E5", "E6", "E7"} <= set(means.index):
        single = sum(means["E2"] - means[e] for e in ("E3", "E4", "E5", "E6"))
        values["interaction"] = (f"E7 drop {means['E2'] - means['E7']:+.4f} vs sum of single "
                                 f"drops {single:+.4f} (exploratory, no CI)")
    data_values = C.TAB_DIR / "data_values.json"
    if data_values.exists():
        values.update(json.loads(data_values.read_text()))
    (C.TAB_DIR / "report_values.json").write_text(json.dumps(values, indent=2))
    print(vt.to_string())
    return values


def fill_report(values: dict | None = None, template: Path | None = None,
                out: Path | None = None) -> tuple[Path, list[str]]:
    """Replace known placeholders; return (output path, keys still missing)."""
    template = template or C.REPO_ROOT / "report" / "report.md"
    out = out or C.RESULTS_DIR / "report_filled.md"  # persists on Drive in Colab
    if values is None:
        values = json.loads((C.TAB_DIR / "report_values.json").read_text())
    text = template.read_text(encoding="utf-8")
    missing = sorted({k for k in PLACEHOLDER.findall(text) if k not in values})
    filled = PLACEHOLDER.sub(lambda m: str(values.get(m.group(1), m.group(0))), text)
    out.write_text(filled, encoding="utf-8")
    return out, missing
