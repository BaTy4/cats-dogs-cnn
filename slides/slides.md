# Presentation plan (15 minutes, English)

Every number on the slides comes from `results/tables/` after the runs. Until then each one shows `[NOT YET MEASURED]`. Figures are referenced by path. Speakers: **M1** = Member 1 (data, theory), **M2** = Member 2 (model, training, demo), **M3** = Member 3 (experiments, analysis).

| # | Title | Speaker | Time | Cumulative |
|---|---|---|---|---|
| 1 | Title and team | M2 | 0:30 | 0:30 |
| 2 | Why study a "solved" dataset? | M2 | 1:00 | 1:30 |
| 3 | Research question and hypotheses | M3 | 1:00 | 2:30 |
| 4 | Data and the quality problems we found | M1 | 1:15 | 3:45 |
| 5 | Leakage-safe split | M1 | 0:45 | 4:30 |
| 6 | Key math (one slide) | M1 | 1:00 | 5:30 |
| 7 | Architecture | M2 | 1:00 | 6:30 |
| 8 | Experimental design and statistics | M3 | 1:00 | 7:30 |
| 9 | Main results | M3 | 1:15 | 8:45 |
| 10 | Ablations: what mattered | M3 | 1:15 | 10:00 |
| 11 | Cross-dataset (Oxford) and corruption robustness | M3 | 1:15 | 11:15 |
| 12 | Calibration and Grad-CAM | M1 | 1:00 | 12:15 |
| 13 | Live demo, including a failure case | M2 | 1:30 | 13:45 |
| 14 | Limitations | M1 | 0:45 | 14:30 |
| 15 | Conclusion | M2 | 0:30 | 15:00 |

---

## Slide 1: Title and team (M2, 0:30)
- **Content:** Full title; ML II semester project; three names with their roles (data and theory / model and training / experiments and analysis); repository link.
- **Visual:** One sample grid row (`results/figures/eda/samples_train.png`, cropped).
- **Speaker notes:** "We built and stress-tested a small CNN for cats versus dogs. The point is not a record accuracy. The point is how much we can trust each claim about what makes such a model work."

## Slide 2: Why study a "solved" dataset? (M2, 1:00)
- **Content:** High accuracy is easy to report and hard to interpret. Four questions:
  - (1) Is it a lucky seed?
  - (2) Did duplicates leak?
  - (3) Does it transfer to another source?
  - (4) Is the "confidence" calibrated?

  Our contribution: rigour (multi-seed ablations, external test set, seen/unseen corruptions, chance-corrected Grad-CAM, calibration).
- **Visual:** Four-icon row (dice, copy icon, globe, gauge) with one line each.
- **Speaker notes:** "A solved benchmark is ideal for learning methodology, because we can focus on *why* rather than *whether*. We also say upfront that MobileNetV2 will very likely beat us. That gap is part of the result."

## Slide 3: Research question and hypotheses (M3, 1:00)
- **Content:** The RQ in one sentence. Table H1–H6, each with its primary metric and predicted direction. Rules: hierarchical bootstrap, Bonferroni α′ = 0.0083, δ = 1 pp; verdicts Supported / Weak / Not supported. "Pre-registered: commit `[hash]` before any main run."
- **Visual:** Compact hypothesis table.
- **Speaker notes:** "Each hypothesis has exactly one primary metric chosen in advance. A hypothesis that is not supported is a valid result. H5 is an equivalence claim, so we needed an equivalence test rather than 'not significant'."

## Slide 4: Data and the quality problems we found (M1, 1:15)
- **Content:**
  - Drop funnel: files [NOT YET MEASURED] → kept [NOT YET MEASURED]; zero-byte, truncated and undecodable files counted per class.
  - Why our count differs from the Keras example's 23,410: their JFIF-marker rule versus our decoder-matched rule.
  - Exact and mirror near-duplicate groups [NOT YET MEASURED]; cross-class duplicates dropped.
  - Label-noise audit: [NOT YET MEASURED] with a Wilson CI; κ = [NOT YET MEASURED]. Measured, not "cleaned".
  - Metadata shortcut AUC [NOT YET MEASURED].
- **Visual:** Funnel bar (from `data_quality.md`) + 2–3 duplicate pairs from `dedup_inspection/`.
- **Speaker notes:** "The filter must match the decoder: we decode with exactly the PIL function used for training. We never relabelled anything, because relabelling the test set with model predictions would make the evaluation circular."

## Slide 5: Leakage-safe split (M1, 0:45)
- **Content:** pHash + mirrored pHash → union-find groups → StratifiedGroupKFold (20 folds: 14 train / 3 val / 3 test). Assertions: no group or hash in two splits; class ratio within ±1 pp. Manifest SHA-256 is checked by every run.
- **Visual:** Diagram: images → groups → folds → splits; split table.
- **Speaker notes:** "Mirrored copies count as duplicates because we train with horizontal flips. pHash cannot catch two different photos of the same animal. We state that as a limitation."

## Slide 6: Key math (M1, 1:00)
- **Content:** $p = \sigma(z) = P(\text{Dog}\mid x)$; BCE $= \max(z,0) - zy + \log(1+e^{-|z|})$, $\partial\ell/\partial z = p - y$; coupled L2 $\lambda\sum\|W\|^2$ is not AdamW; BN scale invariance ⇒ L2 on pre-BN kernels changes only the effective LR; Grad-CAM energy minus chance $|M|/HW$.
- **Visual:** Four boxed equations.
- **Speaker notes:** "Two consequences drive our interpretation. With Adam, our L2 is not weight decay. Under BN, L2 on conv kernels cannot restrict the function, so we predicted a small L2 effect before running anything."

## Slide 7: Architecture (M2, 1:00)
- **Content:** Block = Conv3×3 (no bias) → BN → ReLU → MaxPool; 4 blocks 32–256; GAP → Dropout → Dense logit. 390,113 parameters, 0.376 GMACs. Receptive field of the last conv: 38 px ("bag of local features"). Model C: MobileNetV2, frozen BN, 2 phases.
- **Visual:** Block diagram with output shapes 160 → 80 → 40 → 20 → 10; a parameter table for A / B / E8 / E9 / C.
- **Speaker notes:** "Compact in parameters is not compact in compute: B needs more multiply-adds than MobileNetV2 at the same resolution. We report measured latency instead of claiming speed."

## Slide 8: Experimental design and statistics (M3, 1:00)
- **Content:** Leave-one-out matrix E1–E10 × 3 seeds + diagnostics (40 runs); HPs tuned once on validation and frozen; fixed epoch budget with best/last checkpoints; clean-train gap; hierarchical paired bootstrap; why complete separation (p = 1/20) can never pass Bonferroni; compute: [NOT YET MEASURED] GPU-h over 3 accounts.
- **Visual:** Matrix table + a "data used for what" mini-table.
- **Speaker notes:** "Early stopping is itself a regulariser, so we keep both checkpoints. Keras' logged training accuracy includes Dropout and augmentation, so we measure the gap in inference mode."

## Slide 9: Main results (M3, 1:15)
- **Content:** Test accuracy and Oxford balanced accuracy, mean ± std over seeds, for E1, E2, E6 and E10: [NOT YET MEASURED]. One sentence per model, no interpretation beyond the numbers.
- **Visual:** `bars_accuracy_test_best.png` (bars + seed dots).
- **Speaker notes:** Read the numbers. "These are means over three seeds; the dots are individual seeds. Single-model CIs and McNemar tests are in the backup slide."

## Slide 10: Ablations: what mattered (M3, 1:15)
- **Content:** Verdict table H1–H5 (estimate, 99.17% CI, verdict). Highlight which verdicts are Supported, Weak, or Not supported (equivalent / inconclusive).
- **Visual:** `hypothesis_verdicts.md` rendered as a table, verdict cells coloured via a status icon + label (not colour alone).
- **Speaker notes:** Use the verdict template sentences from report Section 10.2 verbatim. Do not upgrade "Weak" to "Supported" orally.

## Slide 11: Cross-dataset (Oxford) and corruption robustness (M3, 1:15)
- **Content:** Oxford BA per model; H3 verdict. Severity curves; mCA; seen versus unseen relative drop; H4 verdict. Caveat: the "seen" brightness levels are multiplicative and beyond the additive training range (F1). Synthetic ≠ real-world.
- **Visual:** `severity_locked.png` (6 panels).
- **Speaker notes:** "Oxford is the same two classes from a different source, which is covariate shift, and possibly a mild one. Synthetic corruptions are a controlled probe, not evidence of real-world robustness."

## Slide 12: Calibration and Grad-CAM (M1, 1:00)
- **Content:** ECE raw vs temperature-scaled (T fitted on validation): [NOT YET MEASURED]. Grad-CAM examples; chance-corrected energy and pointing game: [NOT YET MEASURED]. Caveats: 20×20 vs 5×5 maps; saliency is not proof of reasoning.
- **Visual:** `reliability_E2_test.png` (left) + `gradcam_oxford_E2.png` (right).
- **Speaker notes:** "A pet fills much of an Oxford image, so a blank heatmap would already put most energy inside the mask. That is why we subtract the area fraction."

## Slide 13: Live demo, including a failure case (M2, 1:30)
- **Content:** Gradio app: upload → same `preprocess()` → P(Cat), P(Dog) → Grad-CAM. Model hash and validation accuracy are shown. Live: one in-the-wild cat, one dog, and **one non-pet image** (e.g. a car), which still gets "cat" or "dog".
- **Visual:** Live app (fallback: screenshots in `slides/demo_screens/`).
- **Speaker notes:** "The app refuses to start if the model file, preprocessing version, or output fingerprint do not match. Watch the car: the model has no 'neither' option, and its score is a model output, not a probability that a pet is present."

## Slide 14: Limitations (M1, 0:45)
- **Content:** 3 seeds; one source + possible same-animal leakage; label noise; HPs tuned only for B; synthetic corruptions with a parameterisation mismatch; Oxford/ImageNet overlap; coarse Grad-CAM; tiny in-the-wild set.
- **Visual:** Bulleted list with icons.
- **Speaker notes:** "Test accuracy on a split of the same source is not real-world reliability. We tried to make each limitation measurable rather than hide it."

## Slide 15: Conclusion (M2, 0:30)
- **Content:** Three take-aways, written only from the final verdicts: which components mattered for which kind of generalisation, how big the gap to transfer learning is, and what we would do next.
- **Visual:** Three numbered boxes.
- **Speaker notes:** "Thank you. The full protocol, code and every per-seed number are in the repository."

---

## Backup slides
- **B1: Full results table.** `summary_test.csv`, `summary_oxford.csv` (all metrics, mean ± std, n seeds).
- **B2: Full verdict table** with per-seed values, TOST CI and composites.
- **B3: Single-model CIs + McNemar** (B vs A, B vs C on test and Oxford).
- **B4: Per-condition robustness table** + exploratory matched families.
- **B5: Learning curves** E2–E7 (train logged vs clean-train vs validation).
- **B6: Data-quality details:** format/mode table, Keras comparison, dedup inspection precision per distance.
- **B7: Diagnostics** E3b / D1 / D2 at LR/3.
- **B8: Confident errors** grid with categories.
- **B9: Budget and hardware:** P0 s/epoch, GPU-h per member, GPUs used.
