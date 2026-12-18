# cats-dogs-cnn

**Regularization, Augmentation, and Robustness in a Compact Custom CNN: a controlled study of cat vs dog image classification with out-of-distribution evaluation.** ML II semester project (team of three).

This is static i.i.d. image classification, not forecasting. The repository contains the full, pre-registered protocol and the code. **It contains no measured results yet.** Every result in `report/report.md` is a `[NOT YET MEASURED: key]` placeholder that `src/analysis.py` fills from our own runs.

The official Keras "image classification from scratch" example uses the same raw archive. It is **not** part of this work and is cited only as an external reference count.

## Repository layout

```
src/config.py               every constant, path, seed, experiment and threshold
src/data_preprocessing.py   download, integrity funnel, preprocess() v1, pHash dedup, split, caches, Oxford, in-the-wild
src/data_analysis.py        EDA, label audit, shortcut check, data-quality report
src/model_architecture.py   model factory (A, B, ablations, depth variants, MobileNetV2), layer tables
src/training.py             resumable training loop, tuning, budget, runs.csv
src/evaluation.py           predictions, metrics, calibration, figures, latency, demo export
src/robustness.py           deterministic corruptions, mCA / relative drop
src/interpretability.py     Grad-CAM, chance-corrected mask scores
src/stats.py                hierarchical bootstrap, TOST, McNemar, Wilson, verdicts
src/analysis.py             verdict table and report filling
src/metrics.py, plotting.py, sanity.py
app/demo.py                 Gradio demo (refuses to start on an unverified model)
notebooks/research_experiments.py   the single notebook (jupytext percent format)
tests/                      unit tests (no TensorFlow needed)
report/                     stage-1 pre-registration, report template, defense Q&A
slides/slides.md            15-slide plan with speaker notes
CHANGELOG.md                pre-registration flags F1-F30 + every later change
```

## Reproduce in Colab

1. **Open the notebook.** Open `notebooks/research_experiments.ipynb` in Colab (File → Open notebook → GitHub) with a **T4 GPU** runtime. The `.py` file is the source of truth; after editing it, regenerate the notebook with `jupytext --to ipynb notebooks/research_experiments.py`.
2. **Set `REPO_URL`** in the first cell. For a private repo, add a Colab secret `GITHUB_TOKEN` (a fine-grained, read-only token).

**Where things live in Colab.** The clone in `/content` is erased on every runtime reset. Everything worth keeping goes to the shared Drive folder `MyDrive/cats-dogs-cnn/`: data cache, checkpoints, predictions, and `repo_outputs/` (manifest, tables, figures, label sheets, demo model, `report_filled.md`). Paths in the table below are relative to `repo_outputs/`. **Never edit files inside the Colab clone.** Edit `src/config.py` on GitHub or a laptop and push; the setup cell pulls on the next run. To commit outputs, copy them from `repo_outputs/` into the repo on a laptop.
3. **Smoke test (< 10 min):** run everything with `QUICK_MODE = True`. Outputs go to `*_quick` folders, which are git-ignored, and every QUICK number is meaningless by design. A QUICK run must finish without errors before any real run starts.
4. **Real run:** set `QUICK_MODE = False` and work through the stages in order. The notebook stops at each **HUMAN STEP**:

| Step | What you do | Where it goes |
|---|---|---|
| Zip hash | copy the printed SHA-256 | `config.ASIRRA_ZIP_SHA256` |
| Dedup τ | label `results/tables/dedup_inspection.csv` (`is_true_duplicate` 0/1), run the τ cell | `config.DEDUP_TAU` |
| Manifest | commit `data/splits/manifest_v1.csv`, copy its SHA-256 | `config.MANIFEST_SHA256` |
| In-the-wild | phone photos into `MyDrive/cats-dogs-cnn/wild_raw/{cat,dog,non_pet}/`; no people | processed copies in `data/in_the_wild/` |
| Label audit | two raters fill `rater1.csv` / `rater2.csv` from the contact sheets, **independently and without opening the key file** | `results/tables/label_audit/` |
| Freeze | after T1–T6, copy the printed values | `config.FROZEN_LR`, `FROZEN_DROPOUT`, `TAU` |

5. **Commit the pre-registration** (config + manifest + CHANGELOG) **before** any E-run, and write the commit hash into the report.

Training refuses to start an E/D run while `MANIFEST_SHA256`, `FROZEN_LR` or `TAU` is unset, or if the manifest hash changed.

## Who runs what (three Colab accounts, shared Drive folder)

Set `MEMBER = 1 | 2 | 3` in the notebook. `config.MEMBER_RUNS` assigns the runs:

| Member | Runs | When |
|---|---|---|
| 2 | P0, T1–T6 → **freeze** → E6, E5, E9 | starts first: everyone else waits for the freeze |
| 1 | E2, E3, E4, E8 | after the freeze |
| 3 | E1, E7, E10, E3b, D1, D2 | after the freeze |

Every member writes to the **same shared Drive folder** (`MyDrive/cats-dogs-cnn`, shared with the team and added as a shortcut). A run that disconnects resumes from its last epoch when the cell is re-run. Finished runs are skipped. Analysis (`RUN_ANALYSIS = True`) is run once, by any member, after all runs exist.

GPU-hour estimate: after P0, the notebook prints `budget_table()`,

$$\text{GPU-h} = \sum_\text{runs} n_\text{seeds}\cdot E_\text{max}\cdot t_\text{epoch}(B)\cdot \frac{\text{MACs(model)}}{\text{MACs}(B)} / 3600,$$

plus E10's own measured epoch time. If the total does not fit, follow the reduction order in `CHANGELOG.md` and log it there.

## Demo

```bash
python -m app.demo            # serves models/demo_model.keras after verification
python -m app.demo --quick    # serves the QUICK smoke-test model (shows a warning banner)
python -m app.demo --share    # public Gradio link (only for the presentation)
```

The demo checks four things before it starts: the model file's SHA-256, the preprocessing version, the stored validation accuracy, and an output fingerprint. It refuses to start otherwise. It always answers "cat" or "dog", even for non-animals, and says so on screen. The demo model file is large and lives on Drive; only `models/demo_model.json` is committed.

## Local tests (no GPU / TensorFlow needed)

```bash
pip install "numpy>=2.0" scipy scikit-learn pandas matplotlib pillow pytest
python -m pytest tests
```

The tests cover metrics against scikit-learn, the bootstrap, TOST, McNemar, Wilson, the hypothesis table, corruption determinism, `preprocess()` edge cases, pHash pair search and union-find. The TensorFlow code paths are exercised first by the Colab QUICK run.

## Rules we hold ourselves to

- No number in the report, slides or code is typed in by hand. Every number comes from `results/` produced by this code.
- Test, Oxford-IIIT Pet and in-the-wild data are never used for tuning, model or checkpoint selection, thresholds, τ or temperature.
- Failed runs and unsupported hypotheses stay in the report.
- Any deviation from the pre-registered protocol goes into `CHANGELOG.md`, section B, with its reason and validation-only evidence.
