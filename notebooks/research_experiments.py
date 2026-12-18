# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Regularization, Augmentation, and Robustness in a Compact Custom CNN
# Orchestration notebook. It only calls functions in `src/`. Convert with
# `jupytext --to ipynb notebooks/research_experiments.py`.
#
# **How to use**
# 1. Set `QUICK_MODE = True` for the < 10-minute smoke test (tiny subset, 1 seed,
#    2 epochs, separate `*_quick` folders). Set it to `False` for real runs.
# 2. Set `MEMBER` (1, 2 or 3): each Colab account runs only its assigned
#    experiments (`config.MEMBER_RUNS`), so results never collide.
# 3. Cells marked **HUMAN STEP** pause the protocol: label inspection tables
#    (they are on Drive under `cats-dogs-cnn/repo_outputs/`), edit `src/config.py`
#    on GitHub (or a laptop) and push, then re-run from the top: the setup
#    cell pulls the change. Everything already done is skipped automatically.

# %% Parameters
QUICK_MODE = True
MEMBER = 1
REPO_URL = "https://github.com/<team>/cats-dogs-cnn.git"   # <- set once
REPO_DIR = "/content/cats-dogs-cnn"
RUN_DATA_STAGE = True      # download/integrity/dedup/split/cache (Member 1, once)
RUN_TRAINING = True
RUN_ANALYSIS = QUICK_MODE  # real mode: set True only after ALL members' runs finished
LAUNCH_DEMO = False

# %% Colab setup: Drive, repository, dependencies
import os
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    url = REPO_URL
    try:  # private repo: add a Colab secret GITHUB_TOKEN (key icon, left sidebar)
        from google.colab import userdata
        url = REPO_URL.replace("https://", f"https://{userdata.get('GITHUB_TOKEN')}@")
    except Exception:
        pass  # public repo, or no secret set
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "-q", url, REPO_DIR], check=True)
    else:  # pick up config.py edits pushed after a HUMAN STEP
        if subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only", "-q"]).returncode:
            print("WARNING: git pull failed; do not edit files inside the Colab clone.")
    os.chdir(REPO_DIR)
    # Outputs (manifest, labelled CSVs, figures, tables, demo model) go to
    # MyDrive/cats-dogs-cnn/repo_outputs/ and survive runtime resets.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                   check=True)
sys.path.insert(0, os.getcwd() if os.path.exists("src") else os.path.dirname(os.getcwd()))
os.environ["CDC_QUICK"] = "1" if QUICK_MODE else "0"

from src import config as C  # noqa: E402

C.set_quick_mode(QUICK_MODE)
C.ensure_dirs()
print("QUICK_MODE:", C.QUICK_MODE, "| Drive root:", C.DRIVE_ROOT, "| E_MAX:", C.E_MAX)

# %% Imports
import json  # noqa: E402

import pandas as pd  # noqa: E402

from src import data_analysis as DA  # noqa: E402
from src import data_preprocessing as D  # noqa: E402
from src import plotting as P  # noqa: E402
from src import sanity  # noqa: E402

VALUES_JSON = C.TAB_DIR / "data_values.json"


def record(values: dict) -> None:
    """Merge measured values into results/tables/data_values.json (report placeholders)."""
    current = json.loads(VALUES_JSON.read_text()) if VALUES_JSON.exists() else {}
    current.update({k: str(v) for k, v in values.items()})
    VALUES_JSON.write_text(json.dumps(current, indent=2))


if IN_COLAB and not QUICK_MODE:   # freeze the exact environment of the real runs
    with open("requirements-lock.txt", "w") as fh:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=fh, check=True)

# %% [markdown]
# ## Stage 2 - Data pipeline
# Download -> integrity funnel -> near-duplicate candidates -> **HUMAN STEP**
# (label the inspection table, set `DEDUP_TAU`) -> groups -> split -> manifest
# -> caches -> Oxford -> in-the-wild -> data-quality report.

# %% Download and integrity
if RUN_DATA_STAGE:
    raw_root = D.download_asirra()
    integrity_csv = C.TAB_DIR / "integrity_full.csv"
    if integrity_csv.exists():          # re-runs after a HUMAN STEP reuse the inspection
        full = pd.read_csv(integrity_csv, keep_default_na=False, na_values=[""],
                           dtype={"phash": str, "phash_mirror": str, "drop_reason": str,
                                  "format": str, "mode": str})
        full[["phash", "phash_mirror", "drop_reason", "format", "mode"]] = \
            full[["phash", "phash_mirror", "drop_reason", "format", "mode"]].fillna("")
    else:
        files = D.list_raw_files(raw_root)
        full = D.inspect_all(files, raw_root)
        full.to_csv(integrity_csv, index=False)
    zip_path = C.DRIVE_ROOT / "source" / C.ASIRRA_ZIP_NAME
    record({"data.zip_sha256": D.sha256_file(zip_path) if zip_path.exists()
            else "TFDS fallback (no zip)"})
    print(DA.drop_funnel(full).to_string(index=False))

# %% Near-duplicate candidates and the inspection table
if RUN_DATA_STAGE:
    kept = full[full.status == "kept"].reset_index(drop=True)
    h, m = D.hex_to_u64(kept.phash), D.hex_to_u64(kept.phash_mirror)
    pairs = D.near_duplicate_pairs(h, m, C.DEDUP_INSPECT_MAX_DISTANCE)
    print("candidate pairs (d <= 12):", len(pairs))
    print(pairs.d.value_counts().sort_index().to_string())
    inspection = D.dedup_inspection_sample(kept, pairs, raw_root)

# %% [markdown]
# **HUMAN STEP (dedup).** Open `results/figures/dedup_inspection/distance_XX.png`,
# fill `is_true_duplicate` (1/0) in `results/tables/dedup_inspection.csv`, then run
# the next cell; paste the printed `DEDUP_TAU` into `src/config.py`.

# %% Choose tau, build groups, split, manifest
if RUN_DATA_STAGE:
    if C.QUICK_MODE:
        tau, per_d = C.resolved_dedup_tau(), pd.DataFrame()
    else:
        tau, per_d = D.choose_dedup_tau()
        print(per_d.to_string(index=False))
        print(f"-> DEDUP_TAU = {tau}  (paste into config.py)")
        assert C.DEDUP_TAU == tau, "Paste DEDUP_TAU into config.py and re-run."
    grouped = D.assign_groups(kept, pairs, tau)
    big = D.large_groups(grouped)
    print("groups larger than", C.LARGE_GROUP_INSPECT, ":", big.group_id.nunique())
    split = D.make_split(grouped)
    checks = D.assert_split(split)
    others = full[full.status != "kept"].assign(group_id=-1, fold=-1, split="")
    manifest_full = pd.concat([split, others], ignore_index=True)
    manifest_path, manifest_sha = D.write_manifest(manifest_full)
    print(checks.to_string(index=False))
    record({"data.manifest_sha256": manifest_sha,
            "data.keras_diff": int((manifest_full.status == "kept").sum()) - C.KERAS_EXAMPLE_REFERENCE_COUNT})

# %% [markdown]
# **HUMAN STEP (manifest).** Paste the printed `MANIFEST_SHA256` into `config.py`,
# commit `data/splits/manifest_v1.csv` + config, and re-run. From now on every run
# refuses to start if the manifest changes.

# %% Array caches (train/val/test)
if RUN_DATA_STAGE:
    manifest = D.load_manifest()
    cache_meta = D.build_cache(manifest, raw_root)
    print(cache_meta)

# %% Oxford-IIIT Pet (evaluation only) + cross-dataset dedup
if RUN_DATA_STAGE and (not C.QUICK_MODE or C.QUICK_INCLUDE_OXFORD):
    oxford_index = D.build_oxford_cache(manifest, tau)

# %% In-the-wild set (HUMAN STEP: put raw photos in /content/drive/.../wild_raw/{cat,dog,non_pet})
WILD_RAW = C.DRIVE_ROOT / "wild_raw"
if RUN_DATA_STAGE and WILD_RAW.exists() and not C.WILD_HASH_LIST.exists():
    wild_table = D.prepare_in_the_wild(WILD_RAW)
    print(wild_table.cls.value_counts())   # commit data/in_the_wild/ afterwards

# %% Label audit sheets (HUMAN STEP: two raters fill rater1.csv / rater2.csv independently)
if RUN_DATA_STAGE:
    DA.make_label_audit_sheets(manifest, raw_root)

# %% Data-quality report
if RUN_DATA_STAGE:
    Xtr, ytr, _ = D.load_split("train", mmap=True)
    sections = {
        "Drop funnel per class": DA.drop_funnel(manifest),
        "True format and PIL mode": DA.mode_format_table(full),
        "Comparison with the Keras example (reference 23,410)": DA.keras_comparison(manifest),
        "Image size and aspect ratio": DA.plot_sizes(full[full.status == "kept"]),
        "Deduplication inspection (per distance)": per_d if len(per_d) else "QUICK_MODE: skipped",
        "Duplicate groups": DA.group_stats(grouped, pairs, tau),
        "Split": [DA.split_table(manifest), checks],
        "Sample grid": DA.sample_grid(Xtr, ytr, "train"),
    }
    px_path, px_stats = DA.pixel_histograms(Xtr, ytr)
    sections["Per-channel pixel intensity"] = [px_path, px_stats]
    shortcut, uni = DA.shortcut_check(manifest)
    sections["Metadata shortcut check (logistic regression, grouped 5-fold CV)"] = [shortcut, uni]
    try:
        _, audit = DA.summarize_label_audit()
        sections["Label audit"] = audit
        record({"data.audit.kappa": f"{audit['kappa']:.3f}",
                "data.audit.noise": f"{audit['n_noisy']}/{audit['n_denominator']} = "
                                    f"{audit['noise_rate']:.3f} (Wilson 95% [{audit['noise_ci95'][0]:.3f}, "
                                    f"{audit['noise_ci95'][1]:.3f}])",
                "data.audit.both": str(audit["n_both"])})
    except (FileNotFoundError, ValueError) as exc:
        sections["Label audit"] = f"[NOT YET MEASURED] ({exc})"
    if (C.CACHE_DIR_LOCAL / "index_oxford.csv").exists():
        ox_full = pd.read_csv(C.TAB_DIR / "oxford_index_full.csv")
        Xo, yo, _ = D.load_split("oxford", mmap=True)
        Mo = D.load_oxford_masks()
        ox = DA.oxford_summary(ox_full, Mo)
        sections["Oxford-IIIT Pet"] = [ox, DA.oxford_mask_grid(Xo, Mo)]
        record({f"data.oxford.{k}": v for k, v in ox.items()
                if k in ("n_total", "n_dropped_duplicates", "n_kept", "n_cat", "n_dog",
                         "n_mask_shape_mismatch", "n_exif_rotated")})
    Xw, yw, iw = D.load_in_the_wild()
    sections["In-the-wild set"] = (iw.cls.value_counts().rename("n").reset_index()
                                   if len(iw) else "[NOT YET MEASURED] (set not collected yet)")
    if len(iw):
        record({f"data.wild.{k}": v for k, v in iw.cls.value_counts().items()})
    print("report:", DA.write_data_quality_report(sections))
    funnel = DA.drop_funnel(manifest).set_index("class")
    record({f"data.{k.strip('- ').replace(' ', '_')}.{c}": v
            for c, row in funnel.iterrows() for k, v in row.items()})
    record({f"data.split.{r.split}.{col}": getattr(r, col)
            for r in DA.split_table(manifest).itertuples() for col in ("Cat", "Dog", "total", "groups")})
    gs = DA.group_stats(grouped, pairs, tau).set_index("quantity")["value"]
    record({"data.dedup_tau": tau, "data.groups_total": gs["groups total"],
            "data.largest_group": gs["largest group size"],
            "data.exact_dup_sets": gs["exact duplicate sets (SHA-256, size > 1)"],
            "data.cross_class_groups": gs["cross-class groups dropped"],
            "data.shortcut_auc": f"{shortcut['cv_auc_mean']:.3f} +- {shortcut['cv_auc_std']:.3f}"})

# %% [markdown]
# ## Stage 3/4 - Sanity checks (architecture, preprocessing, split, augmentation)

# %% Sanity checks
sanity.check_preprocess()
sanity.check_architectures()
sanity.check_model_outputs()
sanity.check_augmentation_ranges()
sanity.check_split()

# %% [markdown]
# ## Stage 5 - Training. P0 (pilot) -> budget -> T1-T6 -> **HUMAN STEP** -> E/D runs

# %% Pilot P0 and budget (Member 2)
from src import training as T  # noqa: E402

if RUN_TRAINING:
    data = T.load_train_data()
    if C.QUICK_MODE or MEMBER == 2:
        T.train_run(T.pilot_spec(), data)
        s_epoch = T.pilot_seconds_per_epoch()
        budget = T.budget_table(s_epoch)
        print(f"P0 seconds/epoch (epochs 2+): {s_epoch:.1f}")
        print(budget.to_string(index=False))
        budget.to_csv(C.TAB_DIR / "budget.csv", index=False)
        p0 = T.aggregate_runs().set_index("run_id").loc["P0_s7"]
        record({"pilot.s_per_epoch": f"{s_epoch:.1f}", "pilot.gpu": p0.gpu,
                "budget.total_gpu_h": f"{budget.est_gpu_hours.iloc[-1]:.1f}",
                **{f"budget.member{r.member}_gpu_h": f"{r.est_gpu_hours:.1f}"
                   for r in budget.iloc[:-1].itertuples()}})

# %% Tuning T1-T6 (Member 2) and selection on validation loss
if RUN_TRAINING and (C.QUICK_MODE or MEMBER == 2):
    T.run_all(T.tuning_specs(), data)
    tuning_table, chosen = T.select_tuning()
    print(tuning_table.to_string(index=False))
    record({f"tuning.{k}": v for k, v in chosen.items()})

# %% [markdown]
# **HUMAN STEP (freeze).** Paste `FROZEN_LR`, `FROZEN_DROPOUT`, `TAU` into
# `src/config.py`, add a CHANGELOG entry, commit, and only then start E-runs.

# %% Main and diagnostic runs for this member (skips finished runs; resumable)
if RUN_TRAINING:
    specs = T.experiment_specs(member=None if C.QUICK_MODE else MEMBER)
    print([s.run_id for s in specs])
    T.run_all(specs, data)

# %% [markdown]
# ## Stage 6 - Evaluation, robustness, interpretability, statistics
# Run after **all** members' runs are finished (check `results/runs.csv`).

# %% Predictions (test/Oxford/wild computed only now; never used for decisions)
if RUN_ANALYSIS:
    from src import evaluation as E
    from src import robustness as R
    from src import analysis as AN
    E.predict_all()
    runs = T.aggregate_runs()
    by_exp = AN.runs_by_exp(runs)
    R.run_robustness([r for e in C.ROBUSTNESS_EXPERIMENTS for r in by_exp.get(e, [])])

# %% Full analysis -> tables, figures, verdicts, report values
if RUN_ANALYSIS:
    values = AN.run_full_analysis()
    out, missing = AN.fill_report(values)
    print("filled report:", out, "| placeholders still open:", len(missing))
    display_cols = ["hypothesis", "estimate", "ci95", "ci_bonferroni_99_17", "verdict"]
    print(pd.read_csv(C.TAB_DIR / "hypothesis_verdicts.csv")[display_cols].to_string(index=False))

# %% [markdown]
# ## Stage 7 - Demo (model chosen on validation only)

# %% Export and launch
if RUN_ANALYSIS or C.QUICK_MODE:
    from src import evaluation as E
    meta = E.export_demo_model("E2")
if LAUNCH_DEMO:
    from app.demo import build_ui
    build_ui().launch(share=True)
