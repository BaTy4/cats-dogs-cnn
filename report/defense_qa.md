# Defense Q&A

Answers state the method precisely and never quote results we have not measured. Where a result matters, the answer says where to read it (`results/tables/...`). Every member must be able to answer the shared questions.

## Member 1: data, quality, deduplication, split, audit, external sets, mathematics

1. **Why did you decode with PIL instead of `tf.io.decode_image`?**
   The integrity filter must match the decoder used for training, otherwise "valid" files could still fail or be decoded differently at training time. We use one PIL-based `preprocess()` everywhere: cache building, evaluation, robustness, Grad-CAM and the demo. It handles EXIF orientation (which `tf.io.decode_jpeg` ignores) and fails on truncated JPEGs (`LOAD_TRUNCATED_IMAGES=False`). TF decodability is still recorded as a report-only column.

2. **Why does your number of valid images differ from the Keras example's 23,410?**
   The Keras example keeps a file if the `JFIF` marker appears in its first bytes. That is a heuristic: it rejects valid Exif-JPEGs without the marker and does not test whether a file actually decodes. We test decodability with the training decoder, apply a minimum size, and drop cross-class duplicate groups. The cross-tabulation is in `data_quality.md`. The 23,410 is a reference only; we never assume it.

3. **How did you choose the pHash threshold, and what can it not detect?**
   We inspected up to 20 random pairs at each Hamming distance 0–12. τ is the largest distance up to which every inspected distance had at least 95% true near-duplicates (a monotone rule, F8). pHash catches copies, re-encodings, rescalings and (with the mirror hash) flips. It does not catch two different photographs of the same animal, or heavy crops. That identity leakage is a stated limitation.

4. **Why do you hash the mirrored image too?**
   We train with random horizontal flips, so an image and its mirror are effectively the same training example. A mirror in the test set would be leakage. Distance = min over {h_i vs h_j, h_i vs m_j, m_i vs h_j}.

5. **Why `StratifiedGroupKFold` with 20 folds instead of `train_test_split`?**
   Duplicate groups must never cross partitions, so we split by group, not by image. Stratification keeps the class ratio. Twenty folds give 5% granularity, so 3/3/14 folds produce 15/15/70. The assertions (no shared group or hash; ratio within ±1 pp; row counts) are hard checks.

6. **The audit found mislabelled images. Why didn't you remove them?**
   The audit is a measurement of the noise rate with a Wilson CI. Removing images by our own judgement would change the evaluation distribution selectively. Removing them using model predictions would be circular, because it inflates accuracy by deleting the model's errors. Label noise is reported as a limitation and as an error-analysis category.

7. **Why do you call Oxford-IIIT Pet "covariate shift" rather than OOD?**
   It has the same two labels; only the image source differs. In the literature, "out-of-distribution" often means inputs from unseen classes (Hendrycks & Gimpel, 2017). Our non-pet photos are that kind of input. The title uses OOD in the broad sense, and the report defines both terms.

8. **Derive the gradient of the loss with respect to the logit.**
   $\ell = -[y\log\sigma(z) + (1-y)\log(1-\sigma(z))]$. Since $\frac{d}{dz}\log\sigma(z) = 1-\sigma(z)$ and $\frac{d}{dz}\log(1-\sigma(z)) = -\sigma(z)$, we get $\partial\ell/\partial z = -[y(1-\sigma) - (1-y)\sigma] = \sigma(z) - y = p - y$.

9. **Why is the convolution bias redundant before BatchNorm?**
   BN subtracts the batch mean, which absorbs any constant $b$: $\text{BN}(Wx+b) = \text{BN}(Wx)$. The learned shift $\beta$ takes over the role of the bias. In configurations without BN, the bias is restored.

10. **What are the weaknesses of ECE?**
    It depends on the binning (15 equal-width bins; in the binary case only the bins ≥ 0.5 are used). It is noisy for small n. It can be low for a useless classifier that predicts 0.5 with 50% accuracy. It averages over classes. We therefore also report Brier score, NLL and reliability diagrams, and fit temperature on validation only.

## Member 2: architecture, training pipeline, tuning, budget, Colab, demo

1. **Why 160×160 input?**
   MobileNetV2 has ImageNet weights at 160 px, so all models see identical pixels and every corruption is pixel-identical across models. It reduces compute, and the uint8 cache fits in Colab RAM. Resolution is fixed for all models and never reduced further.

2. **Count the parameters of block 4 of model B.**
   Conv: $3\cdot3\cdot128\cdot256 = 294{,}912$ (no bias). BN: $4\cdot256 = 1{,}024$, of which 512 are trainable (γ, β) and 512 non-trainable (moving mean and variance). MACs: $20\cdot20\cdot9\cdot128\cdot256 = 117{,}964{,}800$.

3. **Why global average pooling instead of Flatten + Dense?**
   The head needs 257 parameters instead of 25,601, which reduces overfitting. It aggregates evidence over all positions (approximate translation invariance). Grad-CAM's weights are defined through exactly this averaging.

4. **What is the receptive field of B, and why does it matter?**
   38 px for the last convolution (about 24% of the width), and the effective RF is smaller. B is therefore close to a "bag of local features" model. This predicts sensitivity to texture-destroying corruptions. It also means E9 (RF 78 px) changes depth, RF, width and parameters at once, a confound we report.

5. **Why a fixed epoch budget with cosine decay instead of EarlyStopping and ReduceLROnPlateau?**
   The schedule is then identical for every configuration and does not depend on each run's noisy validation curve. Keeping the best-validation-loss checkpoint is early stopping with unlimited patience, and we also keep the last checkpoint. That lets us measure the gap at both points, which matters because early stopping can hide the effect of Dropout and L2.

6. **Why select checkpoints on validation BCE without the L2 term?**
   Keras' `val_loss` includes the regularisation penalty. The penalty differs between configurations with and without L2 and changes as the weights shrink, so it would distort the epoch selection. The data term is comparable across all configurations.

7. **How do you know the demo serves the trained model and not an untrained one?**
   The demo refuses to start unless four checks pass:
   - the file's SHA-256 matches the metadata;
   - the preprocess version matches;
   - the stored validation accuracy is present;
   - the model reproduces a stored output fingerprint on fixed synthetic inputs.

   When the cache is available, it also re-checks accuracy on a fixed validation subset. An untrained model fails the fingerprint check immediately.

8. **Why is augmentation placed before Rescaling?**
   `RandomBrightness` assumes `value_range=(0, 255)` by default. After `Rescaling(1/255)` it would shift [0,1] images by up to ±51 and destroy them. We augment on raw 0–255 values, pass the value range explicitly, and unit-test the output range.

9. **What happens if Colab disconnects during a run?**
   After every epoch the full model (weights and optimizer state, including the schedule step) is saved to Drive. Per-epoch curves and the best checkpoint are written too. On restart the run resumes from the last finished epoch, and duplicate curve rows are dropped. A finished run writes one JSON file and is skipped afterwards. Resumed runs are flagged, because they are not bit-identical.

10. **Why didn't you re-tune the hyperparameters for every ablation?**
    Our estimand is "the effect of removing a factor at the hyperparameters tuned for the full model". Re-tuning each configuration would change two things at once and would need roughly 10× the compute. The known exception is the BN–learning-rate interaction, which we diagnose with E3b, D1 and D2 at LR/3.

## Member 3: ablations, robustness, OOD, calibration, statistics, Grad-CAM, figures

1. **Explain your hierarchical bootstrap. Why is it "paired"?**
   Each replicate resamples the 3 seeds of each configuration with replacement (training variability) and resamples the test images with replacement (test-set variability). It then recomputes the difference of seed-means. It is paired because the same image indices are used for both configurations, so per-image difficulty cancels out.

2. **Why can complete separation never pass your Bonferroni threshold?**
   With 3 vs 3 runs there are $\binom{6}{3} = 20$ equally likely orderings under the null hypothesis, so the probability that all three runs of X beat all three of Y is 1/20 = 0.05. That is the smallest attainable p-value, larger than α′ = 0.05/6 ≈ 0.0083. We use it only as a consistency requirement.

3. **Why an equivalence test (TOST) for H5 instead of "no significant difference"?**
   With three seeds almost any comparison is "not significant", so absence of significance would "support" H5 automatically. TOST reverses the burden of proof: we claim equivalence only if the 98.33% CI lies entirely within ±1 pp.

4. **Why isn't McNemar's test enough?**
   McNemar compares two fixed models on the same test images, so it captures only test-set sampling variability, not the variability from retraining (Dietterich, 1998). A different seed could reverse the result. Our hierarchical bootstrap includes seed variability. McNemar is reported for the validation-selected models only.

5. **Why do you measure the generalisation gap on a clean-train subset?**
   Keras' logged training accuracy is computed with Dropout and augmentation active and averaged over a changing model. Removing Dropout or augmentation would raise it mechanically and "reduce the gap" by construction. We evaluate 3,000 fixed training images in inference mode at every epoch.

6. **How is H4 defined, and what is its main weakness?**
   $\Delta_{H4} = [\overline{RD}_\text{seen} - \overline{RD}_\text{unseen}](E6) - [\cdot](E2)$, a difference of relative drops. Weakness: training brightness augmentation is additive (±20%), while the locked "seen" corruptions are multiplicative and all beyond that range. So "seen" means "same family, larger magnitude". The exploratory matched families address this but are not the primary test.

7. **Why does temperature scaling not change accuracy or AUC?**
   $\sigma(z/T)$ with $T > 0$ is monotone in $z$ and preserves its sign. The 0.5 decision threshold (z = 0) and the ranking are unchanged; only the confidence values move.

8. **Why does the Grad-CAM energy ratio need a chance correction?**
   A uniform heatmap puts a fraction $|M|/HW$ of its energy inside the mask. Pets cover a large part of many Oxford images, so a raw ratio would look good for a useless map. We report $E - |M|/HW$, and the pointing-game hit rate against its chance level $|M|/HW$.

9. **Why compute Grad-CAM on the logit, and why use −z for Cat?**
   The sigmoid saturates for confident predictions, so its gradients vanish. The logit is the class score before the nonlinearity. With a single output, evidence for Cat is evidence against Dog, so the Cat score is −z.

10. **A result came out "Weak". What may you say?**
    That there is evidence in the predicted direction (95% CI excludes 0, or all seeds agree) that does not meet the pre-registered Bonferroni criterion. We may not call it "supported", "significant" or an "effect" without that qualification.

## Shared questions (all members)

1. **Why is your test accuracy not proof of real-world reliability?**
   The test set is a held-out split of the *same* source (Asirra adoption photos), with estimated label noise and possible same-animal leakage. Real use brings other cameras, framings and non-pet inputs, and the model cannot abstain. The Oxford evaluation and the corruptions probe some shifts, but neither represents the real world.

2. **Why does L2 with Adam differ from weight decay?**
   With coupled L2 the decay gradient $2\lambda W$ enters Adam's moment estimates and is divided by $\sqrt{\hat v}$, so parameters with large historical gradients are decayed less. AdamW applies the decay directly, $\theta \leftarrow \theta - \eta w\theta$, outside the adaptive normalisation. The two are equivalent for SGD but not for Adam (Loshchilov & Hutter, 2019). We use coupled L2 on purpose.

3. **Why might L2 do almost nothing in model B?**
   Every convolution is followed by BN, which makes the output invariant to the kernel's scale. L2 then only shrinks the norm, which changes the effective learning rate, not the function (van Laarhoven, 2017). Only the 257-parameter Dense head receives classical L2. We stated this expectation before running E5.

4. **How do you know there is no leakage?**
   - Exact (SHA-256) and mirror-aware near-duplicates (pHash ≤ τ) are grouped, and groups never cross splits (hard assertions).
   - Cross-class duplicates are dropped.
   - Oxford images matching any Asirra image are removed.
   - Test, Oxford and in-the-wild data are never used for tuning, selection, τ or temperature.
   - The manifest hash is checked by every run.

   What we cannot exclude: different photos of the same animal.

5. **Why only 3 seeds?**
   Compute: 40 training runs on free Colab accounts. Three seeds give a first estimate of training variability, but only 10 seed multisets, so CIs are approximate and small effects are undetectable. That is also why complete separation (p = 0.05) cannot pass α′ = 0.0083 and is used only as a consistency check.

6. **Why does MobileNetV2 win, and does that make your CNN useless?**
   C starts from ImageNet features, and ImageNet contains many cat and dog breeds and possibly similar web images. It is knowledge transfer, an upper reference, not a fair from-scratch competitor. B's value is a small, fully controlled model whose components we can ablate and explain. The size of the gap is itself a finding.

7. **Why does Grad-CAM localisation need a chance correction, and does a good score prove the model "looks at the pet"?**
   A uniform map already scores the mask's area fraction, hence the correction. Even a high corrected score is not proof of reasoning: saliency can be insensitive to the model (Adebayo et al., 2018), and fur texture inside the mask can itself be a shortcut (Geirhos et al., 2020).

8. **Why is this not forecasting?**
   The samples are independent photographs with no time index, no ordering and no lagged dependence. We predict the label of the current image, not a future value. Generalisation here means new images, possibly from another source, not future time steps.

9. **Did you use the test set for any decision?**
   No. Hyperparameters, checkpoints, τ, temperature and the demo model were all chosen on validation data. Test, Oxford and in-the-wild predictions were computed only after the protocol was frozen (commit `[hash]`). Any later change is logged in the CHANGELOG with validation evidence only.

10. **How is your work different from the official Keras example?**
    We use the same raw archive but none of its pipeline:
    - our own decoder-matched integrity filter;
    - deduplication and a grouped split;
    - a different architecture family with configurable ablations;
    - a pre-registered multi-seed protocol with statistics;
    - external, corruption, calibration and Grad-CAM evaluations.

    The Keras example appears only as an external reference count.
