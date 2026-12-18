# Stage 1: Pre-registration and critical review (v1.0, 2026-12-18)

> v1.0 replaces the v0.1 draft and follows the team's locked decisions. The open flags are listed in `CHANGELOG.md` (F1–F27). Commit this file before any E-run: the commit timestamp is the pre-registration.

**Research question.** How do BN, Dropout, L2, augmentation and depth affect (a) in-distribution accuracy, (b) generalisation to an external dataset (Oxford-IIIT Pet: same labels, different source = covariate shift), (c) robustness to synthetic corruptions, and (d) calibration of a compact custom CNN? The comparison points are a minimal baseline (A) and an ImageNet-pretrained MobileNetV2 (C).

**Contribution.** Methodological rigour, not peak accuracy:
- leave-one-out ablations over 3 seeds, with a leakage-controlled split;
- an external test set;
- corruptions separated into seen and unseen families;
- chance-corrected quantitative Grad-CAM;
- calibration analysis.

**Hypotheses and decision rules.** There is one primary metric per hypothesis. All are tested with a paired hierarchical bootstrap (B = 2000) and Bonferroni α′ = 0.05/6 (99.17% CIs), with δ = 1 pp. Verdicts:
- **Supported**: the Bonferroni CI excludes 0, the estimate is ≥ δ, and the seeds show complete separation.
- **Weak**: the 95% CI excludes 0, or the seeds show complete separation.
- **Not supported**: anything else. If the Bonferroni CI lies within ±δ, the result is "practically equivalent".

| H | Claim | Primary metric (Δ) | Rule |
|---|-------|--------------------|------|
| H1a | BN speeds up convergence | epochs to τ: E3 − E2 (δ = 2 epochs, F7) | superiority |
| H1b | BN does not lower validation accuracy | E2 − E3 | non-inferiority (lower bound > −δ) |
| H2 | Dropout and L2 each reduce the gap | (clean-train − val accuracy) at the last checkpoint: E4 − E2 and E5 − E2 | superiority, both factors (IUT) |
| H3 | Augmentation helps Oxford more than test | [BA_ox − Acc_test](E2) − [same](E6) | superiority |
| H4 | Augmentation lowers the relative drop more on seen families | [RD_seen − RD_unseen](E6) − [same](E2) | superiority |
| H5 | 5 blocks ≈ 4 blocks | test accuracy E9 − E2 | TOST: 98.33% CI within ±δ |
| H6 | C beats B on test and Oxford | E10 − E2 | superiority, both datasets (IUT) |

H2/E5 mechanism, stated in advance: conv weights followed by BN are scale-invariant, so L2 on them mainly changes the effective learning rate (van Laarhoven, 2017). Only the Dense head receives classical L2.

**Threats to validity.**
1. **Label noise.** The audit (n = 200) gives a rate with a wide Wilson CI. The test set is not cleaned.
2. **Synthetic corruptions are not real-world shift.** Also, none of the locked brightness levels lies inside the additive augmentation range (F1).
3. **ImageNet overlap.** It contains many cat and dog breeds and possibly Oxford-like or identical Flickr images, so C is an upper reference.
4. **3 seeds.** Only 10 distinct seed multisets exist, CIs are approximate, and complete separation (p = 0.05) can never pass α′.
5. **A single training source.** Asirra/Petfinder adoption photos, possibly several photos of the same animal, which pHash cannot detect.
6. **Depth is confounded** with parameters, receptive field and MACs.
7. **Grad-CAM resolution differs** between models: 20×20 for B vs 5×5 for C.
8. **The validation set has several roles**: tuning, checkpoint selection, temperature fitting.

**Timeline.** Weeks count from the day this file is committed. Map them onto the deadline `[INSERT]`, merging weeks 3 and 4 if fewer than 5 weeks remain.

| Week | Member 1 (data, theory) | Member 2 (model, training) | Member 3 (experiments, analysis) |
|------|------------------------|----------------------------|----------------------------------|
| 1 | Download + SHA-256; integrity; pHash; dedup inspection → τ; split; manifest; caches | Smoke test (QUICK_MODE); sanity checks; P0 timing → budget | Collect the in-the-wild set; label audit with Member 1 (2 raters); evaluation dry run on QUICK artefacts |
| 2 | Oxford cache; data-quality report; math section; after the freeze, runs E2, E3, E4, E8 on own account | T1–T6 → freeze FROZEN_*, TAU → commit; then runs E6, E5, E9 | After the freeze, runs E1, E7, E10, E3b, D1, D2 on own account |
| 3 | Report: data and theory sections | Remaining runs; demo export | Predictions, robustness, Grad-CAM, statistics, figures |
| 4 | Report integration; references verified | Demo rehearsal; architecture section | Results and verdict tables; Discussion |
| 5 | Slides and defense rehearsal ×2 (all) | | |
