# CHANGELOG

Every change to the locked protocol is logged here: **what** changed, **why**, and **which
validation evidence** motivated it. Test, Oxford and in-the-wild results may never motivate
a change.

Status values: `PROPOSED` (needs a team decision before the first E-run), `ACCEPTED`,
`REJECTED`, `CLARIFICATION` (fills a gap in the locked text without changing its intent).

## A. Flags raised against the locked decisions (Stage 1 review, 2026-12-18)

| ID | Status | What | Why | Evidence |
|----|--------|------|-----|----------|
| F1 | PROPOSED | The locked brightness corruptions (×0.7/0.5/0.3, ×1.3/1.6/2.0) are kept unchanged as the primary H4 "seen" families. Every one of them is labelled "seen family, larger magnitude". Exploratory families are added and reported separately (not used in the primary H4): additive brightness ±0.10/0.20/0.40 and contrast 0.9/0.8/0.5 (`EXPLORATORY_CORRUPTIONS`). | `RandomBrightness` is **additive** (±20% of the value range), while the locked corruptions are **multiplicative**. No locked level lies within ±20%, so H4 cannot contain any condition that is actually "seen". The exploratory families use the augmentation's exact parameterisation, so their severities fall inside, at the edge of, and beyond the training range. | Design analysis (no data) |
| F2 | PROPOSED | τ (H1) = `TAU_FRACTION` (0.95) × the best validation accuracy of the selected tuning run. It is written to `config.py` after T1–T6 and before any E-run. | A 3-epoch pilot cannot show what accuracy is reachable, so τ "from P0" would be arbitrary. The rule is fixed now and only its value is computed later. Censoring at E_max + 1 handles runs that never reach τ. | Design analysis |
| F3 | CLARIFICATION | H1b (non-inferiority) uses validation accuracy at the best checkpoint, as locked. The test-set version is reported as a secondary result. | Validation also selects the checkpoint, so it is optimistically biased (probably similarly for both configurations). | — |
| F4 | CLARIFICATION | H2 primary measurement = **last** checkpoint; best checkpoint = secondary. H2 overall = intersection–union of H2-DO and H2-L2, so no extra multiplicity correction is needed. | Locked text says "at best and last"; one primary measurement must be pre-specified. Early stopping (best) can mask regularisation effects. | — |
| F5 | CLARIFICATION | Verdict refinements. (a) If the 95% CI excludes 0 on the wrong side, the verdict is "Not supported (significant opposite effect)". (b) Non-inferiority (H1b): Supported if the Bonferroni lower bound > −δ, Weak if the 95% lower bound > −δ. (c) H5: Weak if only the 90% CI (α = 0.05 TOST) is within ±δ. | The locked rules did not cover these cases. | — |
| F6 | CLARIFICATION | "Supported" requires complete separation, as locked. Note: this means all 3 seeds must agree in addition to the Bonferroni CI. | Consistency check (p = 1/20 can never reach α′ by itself). | — |
| F7 | PROPOSED | δ for H1a (epochs to τ) = 2 epochs (`DELTA_EPOCHS`). | The locked δ = 1 pp is in accuracy units and does not apply to epochs. | — |
| F8 | CLARIFICATION | Dedup τ = the largest distance d such that **every** inspected distance ≤ d has ≥ 95% true near-duplicates (monotone rule). | "Largest d with ≥ 95%" alone could skip over a failing smaller distance. | Inspection table |
| F9 | CLARIFICATION | Each run writes `runs/{run_id}.json` on the shared Drive; `results/runs.csv` is rebuilt from these files. | Three Colab accounts appending to one CSV on Drive would create conflicting copies or lose rows. | — |
| F10 | PROPOSED | Default loader = `keras.utils.PyDataset` (per-batch cast to float32, seeded shuffle, memmap-compatible). `model.fit(numpy)` remains available as `LOADER="numpy"`. | No 5 GB float32 copy, and shuffling is controlled by the run seed. | — |
| F11 | CLARIFICATION | MobileNetV2 `preprocess_input` (x/127.5 − 1) is implemented as `Rescaling(1/127.5, offset=-1)`. | Mathematically identical, and the saved `.keras` file contains no Lambda layer (safe loading). | — |
| F12 | CLARIFICATION | "Validation loss" for checkpoint selection = mean validation BCE **without** the L2 penalty. | Keras' `val_loss` includes the regularisation term, which differs between configurations with and without L2 and changes as the weights shrink. | — |
| F13 | PROPOSED | Grad-CAM mask M = trimap {pet, border}; pet-only is a sensitivity analysis. | Locked text did not define M. With 20×20 (B) and 5×5 (C) maps the boundary cannot be resolved. | — |
| F14 | CLARIFICATION | ECE uses 15 equal-width bins on [0, 1] of max(p, 1−p); in the binary case only the ~8 bins ≥ 0.5 are populated. | Locked "15 bins" kept; this consequence is reported. | — |
| F15 | CLARIFICATION | Additional drop reason `convert_failed` (after `load()`, before the min-side check). | An image that loads but cannot be converted to RGB must not crash the pipeline. Expected count ≈ 0, reported. | Integrity table |
| F16 | CLARIFICATION | QUICK_MODE uses separate `*_quick` folders and a relaxed class-ratio tolerance (max(1 pp, 2/n)). | In ~100-image splits a single image moves the ratio by more than 1 pp. Real-data checks are unchanged. | — |
| F17 | CLARIFICATION | If an Oxford JPEG has an EXIF orientation ≠ 1, the same transpose is applied to its trimap. Images whose mask and image sizes do not match are excluded from Grad-CAM scoring (count reported). | Keeps masks aligned with `preprocess()`. | Oxford summary |
| F18 | PROPOSED | Terminology: Oxford-IIIT Pet = *cross-dataset / covariate-shift* evaluation; non-pet photos = *semantic OOD*. The title is unchanged (team decision). | "OOD" usually means unseen classes in the literature (e.g. Hendrycks & Gimpel, 2017). | — |
| F19 | CLARIFICATION | Model C schedule: phase 1 = 1-epoch warm-up + cosine from 1e-3; phase 2 = cosine from 1e-5, no warm-up. The base's BN layers always run in inference mode (`training=False`). γ/β of the unfrozen top layers remain trainable. | Locked text did not specify the schedule per phase. | — |
| F20 | CLARIFICATION | Grad-CAM runs on a float32 rebuild of each model, with the trained weights copied. | Avoids float16 rounding in the gradients (locked: "Grad-CAM in float32"). | — |
| F21 | CLARIFICATION | Demo trained-model check = SHA-256 + preprocess version + stored validation accuracy + an output fingerprint on fixed synthetic inputs, plus a validation-subset check when the cache is available. | Detects an untrained or substituted model even without data access. | — |
| F22 | OPEN | "Saravanan et al. 2020" could not be identified and is **not cited** until the team supplies and verifies the full entry. | No fabricated references. | — |
| F23 | CLARIFICATION | If the TFDS `cats_vs_dogs` fallback is used, the drop funnel is not comparable: TFDS likely downloads the same zip and skips undecodable files itself `[VERIFY]`. | Documented source provenance. | — |
| F24 | CLARIFICATION | Label-audit noise rate = consensus is the opposite class or "Neither"; "Both" is reported separately. Unclear ratings and rater disagreements are excluded from the denominator. | Locked text named the categories but not the definition. | — |
| F25 | CLARIFICATION | The Keras JFIF rule is approximated as `b"JFIF" in first 10 bytes`. The example uses `fobj.peek(10)`, which may return more bytes `[VERIFY]`. | Report-only comparison column. | — |
| F26 | CLARIFICATION | Kernel initialiser = Keras default (Glorot-uniform), not tuned. | Stated for reproducibility. | — |
| F27 | CLARIFICATION | Single-model displays (confusion matrix, ROC/PR, McNemar, error analysis, Grad-CAM grids, demo) use, per configuration, the seed with the lowest best validation BCE. | Locked: "demo-selected models"; the selection uses validation data only. | — |
| F28 | CLARIFICATION | Label-audit rater sheets contain only `audit_id` (the file path contains the folder = label). The key file is committed so it survives runtime resets; blindness is enforced by procedure: raters do not open it before both sheets are complete. | Locked: raters must not see the folder label. | — |
| F29 | CLARIFICATION | Every E/D run checks that the manifest on disk matches `MANIFEST_SHA256` and refuses to start otherwise. | Pre-registration integrity. | — |
| F30 | CLARIFICATION | In Colab, persistent outputs (splits, in-the-wild set, results, demo model) are written to `DRIVE_ROOT/repo_outputs/` with the repo layout, because `/content` is wiped on reset. Locally they stay in the repo. | Prevents losing hand-labelled tables and the manifest. | — |
| F31 | CLARIFICATION | F1 uses the count form 2TP/(2TP+FP+FN): a class that is present but never predicted gets F1 = 0 (scikit-learn `zero_division=0`), not NaN. Latency is timed on a `tf.function`-compiled forward pass (graph mode), median of `LATENCY_REPEATS`, including host-device transfer. | Found in the QUICK smoke test: NaN macro-F1 for one-class predictions; eager-mode latency (~85 ms/img) measured Python overhead, not the model. | QUICK run only (no real data) |

## B. Changes after experiments start

| Date | ID | What changed | Why | Validation evidence (never test/Oxford/wild) |
|------|----|--------------|-----|----------------------------------------------|
| | | `[none yet]` | | |

Required entries when they happen: `ASIRRA_ZIP_SHA256`, `DEDUP_TAU`, `MANIFEST_SHA256`, E_MAX after P0, `FROZEN_LR`, `FROZEN_DROPOUT`, `TAU`, and any use of the reduction ladder (E_max → E8/E9 to 2 seeds).
