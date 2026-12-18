# PROJECT STATE (paste into a new chat to continue)

Stage: 1–8 WRITTEN. QUICK_MODE smoke test PASSED end to end on 2026-12-19 (local WSL2, RTX 4050, TF 2.22 / Keras 3.16, Python 3.14).
Next: human steps → pre-registration commit → P0 → T1–T6 → freeze → E/D runs.
Date: 2026-12-18. Deadline: [INSERT]. Rubric: [INSERT].

## Locked decisions (unchanged; deviations proposed only as CHANGELOG flags)
- Cat=0, Dog=1 (positive); model outputs a logit z, P(Dog)=σ(z); threshold 0.5.
- Data: Asirra MS zip (TFDS fallback); Oxford-IIIT Pet = cross-dataset test only; in-the-wild = qualitative + demo.
- PIL is the canonical decoder; preprocess v1 = exif_transpose → frame 0 → alpha over white → RGB → stretch bilinear 160 → uint8.
- Integrity order: non-image → zero bytes → verify → load (no truncation) → convert → min side < 32 → cross-class dup group.
- Dedup: SHA-256 + pHash + mirrored pHash, τ by the ≥95%-of-inspected-pairs monotone rule, union-find.
- Split: StratifiedGroupKFold(20, shuffle, 1337): folds 0–2 test, 3–5 val, rest train.
- Seeds: split 1337, tuning 7, training 42/123/2025.
- Training: batch 64, mixed precision, Adam + coupled L2 1e-4, 1-epoch warm-up + cosine, E_max 40 (after pilot), best (min val BCE w/o penalty) + last ckpt.
- Stats: paired hierarchical bootstrap B=2000, Bonferroni α′=0.05/6, δ=1 pp (2 epochs H1a), TOST for H5, separation p=1/20 as a consistency check, IUT for composites.
- Experiments: P0; T1–T6; E1–E10 ×3 seeds; E3b, D1, D2 at LR/3 seed 42; R on E1, E2, E6, E10 (40 runs).
- Members: M1 = E2, E3, E4, E8 | M2 = P0, T, E6, E5, E9 | M3 = E1, E7, E10, E3b, D1, D2.

## Verified by computation (no training needed)
B 390,113 params (960 non-trainable), 0.376 GMACs, last conv 20×20, RF 38 | E3/E7 388,673 | E8 94,049 | E9 1,572,065 (RF 78) | A 93,377.
MobileNetV2 numbers are [VERIFY with model.summary()].

## Human steps still open (config.py values = None)
ASIRRA_ZIP_SHA256, DEDUP_TAU, MANIFEST_SHA256, FROZEN_LR, FROZEN_DROPOUT, TAU; label-audit ratings; in-the-wild photos; REPO_URL; team names; pre-registration commit hash.

## Open flags (CHANGELOG.md section A, F1–F31): PROPOSED, need team decision
F1 brightness additive vs multiplicative (+ exploratory matched families) | F2 τ rule | F7 δ = 2 epochs for H1a | F10 PyDataset loader | F13 Grad-CAM mask {1,3} | F18 OOD terminology. F22: "Saravanan et al. 2020" not identifiable → not cited.

## Files
src/{config, data_preprocessing, data_analysis, plotting, metrics, stats, model_architecture, training, evaluation, robustness, interpretability, analysis, sanity}.py
app/demo.py · notebooks/research_experiments.py (jupytext) · tests/ (22 pass locally)
report/{stage1_preregistration, report (template, 265 placeholder keys), defense_qa}.md · slides/slides.md
CHANGELOG.md · README.md · requirements.txt · .gitignore

## Verification status
- Local (no TF): py_compile OK for all files; pytest 22/22; data-pipeline integration on synthetic images OK; robustness/H4 integration on fake predictions OK; fill_report OK.
- TF code executed in the QUICK run: all 15 runs, predictions, robustness, Grad-CAM, stats, demo export. Bugs found and fixed: is_done dict access, McNemar key (E10 contains 'E1'), F1 NaN, eager-mode latency, missing importlib_resources. Colab itself not yet tested.
- Verified: MobileNetV2 = 2,259,265 params (1,527,681 trainable in phase 2).

MEASURED RESULTS: none [NOT YET MEASURED]
