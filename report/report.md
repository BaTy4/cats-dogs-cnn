---
title: "Regularization, Augmentation, and Robustness in a Compact Custom CNN: A Controlled Study of Cat vs Dog Image Classification with Out-of-Distribution Evaluation"
subtitle: "Machine Learning II - Semester Research Project"
author: "Member 1 [NAME], Member 2 [NAME], Member 3 [NAME]"
date: "[INSERT DATE]"
---

<!--
HOW TO USE THIS TEMPLATE
* Every number that must come from our runs is a placeholder of the form
  [NOT YET MEASURED: key]. `src/analysis.py::fill_report()` writes
  report/report_filled.md with every key it knows; anything left open must be
  filled by hand from results/tables/ and then removed from this comment.
* Sentences in "Verdict templates" blocks: keep ONLY the sentence that matches
  the verdict in results/tables/hypothesis_verdicts.csv and delete the others.
  Never edit a template to imply a direction the verdict does not support.
* Paragraphs tagged [Literature] report published findings; paragraphs tagged
  [Ours] report our own measurements. Keep this separation.
* Equations use LaTeX ($...$, $$...$$) and paste into Overleaf or Word (with a
  LaTeX-equation add-in or Pandoc) unchanged.
-->

# Abstract

Cat-versus-dog classification is a largely solved benchmark, so our contribution is methodological rather than a new accuracy record. We train a compact custom convolutional network (model B, 390,113 parameters, 0.376 GMACs at 160×160 px) and run a pre-registered, multi-seed, leave-one-out ablation of Batch Normalization, Dropout, coupled L2 regularization, data augmentation, and depth (3/4/5 blocks). We compare it with a minimal baseline (A) and an ImageNet-pretrained MobileNetV2 reference (C). The data pipeline removes undecodable files with a single canonical decoder and groups exact and mirror-aware perceptual-hash near-duplicates before a stratified group split, so duplicates cannot cross partitions. Every configuration is trained with three seeds and evaluated on four sets:
1. an in-distribution test split;
2. the external Oxford-IIIT Pet dataset (same labels, different source);
3. synthetic corruptions, separating families represented in training augmentation from unseen ones;
4. a small set of our own photos.

We also measure calibration (ECE, Brier, temperature scaling) and Grad-CAM localisation against pet segmentation masks with an explicit chance correction. Differences are tested with a paired hierarchical bootstrap over seeds and images under a Bonferroni correction for six hypotheses.

Model B reached a test accuracy of [NOT YET MEASURED: E2.test.accuracy] (mean ± std over seeds) and a balanced accuracy of [NOT YET MEASURED: E2.oxford.balanced_accuracy] on Oxford-IIIT Pet. The corresponding MobileNetV2 values were [NOT YET MEASURED: E10.test.accuracy] and [NOT YET MEASURED: E10.oxford.balanced_accuracy]. Hypothesis verdicts: H1 [NOT YET MEASURED: H1.verdict], H2 [NOT YET MEASURED: H2.verdict], H3 [NOT YET MEASURED: H3.verdict], H4 [NOT YET MEASURED: H4.verdict], H5 [NOT YET MEASURED: H5.verdict], H6 [NOT YET MEASURED: H6.verdict]. [Write one sentence on the main lesson ONLY after the verdict table is final.]

# 1. Introduction

Convolutional neural networks (CNNs) have been the dominant architecture for image classification since LeCun et al. (1998) and Krizhevsky et al. (2012). On simple binary tasks such as cats versus dogs, small custom CNNs and especially pretrained networks reach high accuracy. A high held-out accuracy is easy to report but hard to interpret, for four reasons:

1. it may depend on a single lucky seed;
2. duplicates may leak between splits;
3. performance on a held-out split of the *same* source says little about images from another source;
4. the "confidence" shown to a user may not be a calibrated probability.

This project therefore asks *which design components of a compact CNN matter, for which kind of generalisation, and how sure we can be*, instead of *how high can accuracy go*. The study follows a protocol fixed before the main experiments (pre-registration commit `[INSERT COMMIT HASH]`, Stage 1 document `report/stage1_preregistration.md`).

**Contributions.**
1. Controlled, multi-seed leave-one-out ablations of BN, Dropout, L2, augmentation and depth, with confounders addressed explicitly: early stopping, the BN–learning-rate interaction, and parameter count versus depth.
2. Evaluation on an external dataset (Oxford-IIIT Pet) after cross-dataset deduplication.
3. A corruption-robustness analysis that separates corruption families represented in training augmentation from unseen ones, and states where the "seen" magnitudes actually lie relative to the augmentation range.
4. Chance-corrected quantitative Grad-CAM using pet segmentation trimaps.
5. Calibration analysis, because the demo displays a "confidence".

# 2. Problem Statement

Given an RGB photograph $x$ that shows either a cat or a dog, predict the label $y \in \{0 = \text{Cat}, 1 = \text{Dog}\}$, together with a score $\hat p = \hat P(y=1 \mid x)$.

**This is static i.i.d. image classification, not time-series forecasting.** Each sample is an independent photograph. There is no temporal order, no lagged dependence between samples, and no future value to predict. The order of images in the dataset carries no information. Our generalisation question concerns *new images*, possibly from a *different source* (Section 13), not *future time steps*.

The system must also handle inputs outside its label space (a car, a person). A binary classifier cannot abstain, so we quantify this limitation instead of hiding it (Sections 13 and 16).

# 3. Research Questions and Hypotheses

**Main research question.** How do Batch Normalization, Dropout, L2 regularization, data augmentation, and depth affect (a) in-distribution accuracy, (b) generalisation to an external dataset, (c) robustness to synthetic corruptions, and (d) calibration of a compact custom CNN, compared with a minimal baseline and an ImageNet-pretrained reference?

**Hypotheses.** Each has exactly one primary metric and a decision rule fixed in advance (Section 9.6). A rejected or unsupported hypothesis is a valid result and is reported as such.

| ID | Hypothesis | Primary metric (Δ, predicted sign) | Rule |
|----|-----------|-------------------------------------|------|
| H1a | BN reduces the epochs needed to reach validation accuracy τ | $e_\tau(\text{E3}) - e_\tau(\text{E2})$, $>0$; $\delta_e = 2$ epochs | superiority |
| H1b | BN does not lower validation accuracy | $\text{Acc}_\text{val}(\text{E2}) - \text{Acc}_\text{val}(\text{E3}) > -\delta$ | non-inferiority |
| H2 | Dropout and L2 each reduce the train–validation gap | $\Delta_\text{gap}$ at the last checkpoint: E4 − E2 and E5 − E2, both $>0$ | superiority, both (IUT) |
| H3 | Augmentation improves Oxford balanced accuracy more than test accuracy | $[\text{BA}_\text{ox} - \text{Acc}_\text{test}](\text{E2}) - [\cdot](\text{E6})$, $>0$ | superiority |
| H4 | Augmentation reduces the relative drop more for seen than unseen corruption families | $[\overline{RD}_\text{seen} - \overline{RD}_\text{unseen}](\text{E6}) - [\cdot](\text{E2})$, $>0$ | superiority |
| H5 | 5 vs 4 blocks: practically equivalent test accuracy | $\text{Acc}_\text{test}(\text{E9}) - \text{Acc}_\text{test}(\text{E2})$ within $\pm\delta$ | equivalence (TOST) |
| H6 | MobileNetV2 outperforms B on test and Oxford | E10 − E2 on test accuracy and Oxford BA, $>0$ | superiority, both (IUT) |

**Expected mechanism for H2/E5 (stated before the experiments).** Every convolution in B is followed by BN, so the network function is invariant to the scale of those kernels. L2 on them therefore acts mainly as a change of the effective learning rate, not as capacity control (van Laarhoven, 2017; Section 7.6). Only the final Dense layer receives "classical" L2. A small E5 effect is expected and will be interpreted in this light.

# 4. Related Work

*[Literature] All statements in this section are published findings, not our measurements.*

**CNNs and depth.** LeCun et al. (1998) established gradient-trained convolutional networks for document recognition. Krizhevsky et al. (2012) showed that a deep CNN trained on ImageNet with GPUs, ReLU, Dropout and data augmentation substantially improved large-scale image classification. Simonyan and Zisserman (2015) studied depth with stacks of small 3×3 convolutions (VGG). He et al. (2016) introduced residual connections to train much deeper networks. These works motivate our design choices (3×3 convolutions, ReLU, pooling) but say nothing directly about the optimal depth of a small network on a two-class problem with ~$10^4$ images, which is what H5 tests.

**Normalisation.** Ioffe and Szegedy (2015) introduced Batch Normalization and attributed its benefit to reducing "internal covariate shift". Santurkar et al. (2018) argued instead that BN's main effect is a smoother optimisation landscape and that the reduction of internal covariate shift is not what explains it. We present both views as an open debate. van Laarhoven (2017) showed that when a layer is followed by normalisation, L2 regularisation of that layer's weights does not regularise the function but changes the effective learning rate.

**Regularisation and optimisation.** Srivastava et al. (2014) proposed Dropout. Kingma and Ba (2015) proposed Adam. Loshchilov and Hutter (2019) showed that L2 regularisation and weight decay are not equivalent for adaptive optimisers such as Adam, and proposed decoupled weight decay (AdamW). Loshchilov and Hutter (2017) proposed cosine learning-rate schedules (SGDR). Goyal et al. (2017) used a learning-rate warm-up for large-batch training.

**Augmentation and transfer.** Shorten and Khoshgoftaar (2019) survey image augmentation. Sandler et al. (2018) introduced MobileNetV2 (inverted residuals, linear bottlenecks), a compact architecture commonly used for transfer learning.

**Robustness and shortcuts.** Hendrycks and Dietterich (2019) introduced ImageNet-C, a benchmark of 15 algorithmically generated corruptions at 5 severities, with a mean corruption error normalised by AlexNet. Our protocol follows its spirit at smaller scale. Geirhos et al. (2020) describe *shortcut learning*: networks exploiting decision rules that work on the benchmark but not under the intended conditions.

**Calibration.** Guo et al. (2017) reported that modern deep networks are often miscalibrated (typically overconfident) and that temperature scaling is a simple and effective post-hoc remedy in their experiments. Naeini et al. (2015) defined the binned expected calibration error used here. Brier (1950) proposed the quadratic score.

**Explanations.** Selvaraju et al. (2017) proposed Grad-CAM. Zhang et al. (2018) proposed the pointing game for evaluating attention maps against object annotations. Adebayo et al. (2018) showed that some saliency methods are largely insensitive to model and data randomisation, so visual plausibility alone is not evidence of faithfulness. In their tests, gradient-based Grad-CAM was among the methods that passed `[VERIFY]`.

**Statistics.** Dietterich (1998) analysed statistical tests for comparing classifiers, including McNemar's test (McNemar, 1947), which only captures test-set sampling variability and not training variability. Efron and Tibshirani (1993) describe the bootstrap. Schuirmann (1987) and Lakens (2017) describe equivalence testing with two one-sided tests (TOST).

**Datasets.** Elson et al. (2007) introduced Asirra, a CAPTCHA built on cat and dog photographs from the adoption site Petfinder; the Kaggle/Microsoft Cats-vs-Dogs archive derives from it. Parkhi et al. (2012) introduced the Oxford-IIIT Pet dataset (37 breeds, 12 cat and 25 dog breeds `[VERIFY counts]`) with pixel-level trimap annotations.

**Positioning.** The official Keras "image classification from scratch" example uses the same archive. It is **not** our work and is used only as an external reference: its reported count of 23,410 valid images is compared with our own integrity funnel (Section 6). Our pipeline, splits, models, protocol and analyses are our own.

# 5. Dataset

## 5.1 Primary dataset

Source: the Microsoft Cats-vs-Dogs archive (`kagglecatsanddogs_5340.zip`), folders `PetImages/Cat` and `PetImages/Dog`. A canonical copy is stored on our shared Drive with SHA-256 `[NOT YET MEASURED: data.zip_sha256]`. [If the TFDS `cats_vs_dogs` fallback was used, state it here; CHANGELOG F23.]

| Quantity | Cat | Dog | All |
|---|---|---|---|
| Files in archive (image files + non-image files) | [NOT YET MEASURED: data.files.Cat] | [NOT YET MEASURED: data.files.Dog] | [NOT YET MEASURED: data.files.All] |
| Kept after integrity and dedup rules | [NOT YET MEASURED: data.kept.Cat] | [NOT YET MEASURED: data.kept.Dog] | [NOT YET MEASURED: data.kept.All] |

The Keras example reports 23,410 valid images. Our count differs by [NOT YET MEASURED: data.keras_diff] images. The difference is explained in Section 6.1.

## 5.2 External evaluation set (Oxford-IIIT Pet)

Loaded from TFDS (`oxford_iiit_pet`, train + test). Used **only** for final evaluation and quantitative Grad-CAM, never for training, tuning or model selection. The species encoding is asserted against breed names and filename capitalisation (cat breeds are capitalised). Trimap values are asserted to be in {1 = pet, 2 = background, 3 = border} and checked visually. Images that duplicate any Asirra image (mirror-aware pHash ≤ τ, or identical SHA-256) are removed.

| Quantity | Value |
|---|---|
| Images loaded | [NOT YET MEASURED: data.oxford.n_total] |
| Removed as duplicates of Asirra images | [NOT YET MEASURED: data.oxford.n_dropped_duplicates] |
| Kept: cats / dogs | [NOT YET MEASURED: data.oxford.n_cat] / [NOT YET MEASURED: data.oxford.n_dog] |
| EXIF-rotated images (mask transposed accordingly) | [NOT YET MEASURED: data.oxford.n_exif_rotated] |
| Mask/image size mismatches (excluded from Grad-CAM) | [NOT YET MEASURED: data.oxford.n_mask_shape_mismatch] |

The set is imbalanced (roughly 1:2 cat:dog according to TFDS; measured above), so we report balanced accuracy and macro-F1 next to accuracy.

**Terminology.** Oxford-IIIT Pet has the *same labels* from a *different source*: this is covariate (dataset) shift, which we call *cross-dataset* evaluation. In the literature, "out-of-distribution" often means inputs from *unseen classes* (e.g. Hendrycks & Gimpel, 2017). Our non-pet photos (Section 5.3) are of that kind. The title keeps "OOD" in its broad sense.

## 5.3 In-the-wild set

Our own phone photographs were labelled at collection time (cat: [NOT YET MEASURED: data.wild.cat], dog: [NOT YET MEASURED: data.wild.dog], non-pet: [NOT YET MEASURED: data.wild.non_pet]). They were converted from HEIC where needed, EXIF-transposed, re-encoded as JPEG without metadata, and frozen by a SHA-256 list. The photos are not independent (several show the same animal), so results are qualitative and always reported with Wilson intervals. No people are shown.

# 6. Data Preprocessing and Quality

## 6.1 Integrity (canonical decoder: PIL)

The filter must match the decoder used for training. We decode everything with PIL inside a single function and apply rules in this order, logging the first failing rule. Truncated JPEGs must fail rather than be silently padded (`LOAD_TRUNCATED_IMAGES=False`).

| Rule (in order) | Cat | Dog | All |
|---|---|---|---|
| non-image file (e.g. `Thumbs.db`) | [NOT YET MEASURED: data.non_image_file.Cat] | [NOT YET MEASURED: data.non_image_file.Dog] | [NOT YET MEASURED: data.non_image_file.All] |
| zero bytes | [NOT YET MEASURED: data.zero_bytes.Cat] | [NOT YET MEASURED: data.zero_bytes.Dog] | [NOT YET MEASURED: data.zero_bytes.All] |
| `verify()` fails | [NOT YET MEASURED: data.verify_failed.Cat] | [NOT YET MEASURED: data.verify_failed.Dog] | [NOT YET MEASURED: data.verify_failed.All] |
| `load()` fails | [NOT YET MEASURED: data.load_failed.Cat] | [NOT YET MEASURED: data.load_failed.Dog] | [NOT YET MEASURED: data.load_failed.All] |
| conversion to RGB fails (F15) | [NOT YET MEASURED: data.convert_failed.Cat] | [NOT YET MEASURED: data.convert_failed.Dog] | [NOT YET MEASURED: data.convert_failed.All] |
| shorter side < 32 px | [NOT YET MEASURED: data.min_side.Cat] | [NOT YET MEASURED: data.min_side.Dog] | [NOT YET MEASURED: data.min_side.All] |
| member of a cross-class duplicate group | [NOT YET MEASURED: data.cross_class_duplicate_group.Cat] | [NOT YET MEASURED: data.cross_class_duplicate_group.Dog] | [NOT YET MEASURED: data.cross_class_duplicate_group.All] |

For comparison (report-only columns): the Keras example keeps files containing the `JFIF` marker at the start of the file. This rule rejects valid Exif-JPEGs that do not carry the marker, which plausibly explains much of the count difference. See `results/tables/data_quality.md` for the cross-tabulation with our rules and with `tf.io.decode_image`.

## 6.2 Canonical preprocessing `preprocess()` v1

One function in `src/data_preprocessing.py` is imported by training-cache construction, evaluation, robustness, Grad-CAM and the demo:

$$\text{bytes} \xrightarrow{\text{PIL}} \text{exif\_transpose} \rightarrow \text{frame }0 \rightarrow \text{alpha over white} \rightarrow \text{RGB} \xrightarrow{\text{stretch, bilinear}} 160\times160\times3,\ \text{uint8}.$$

Rescaling to $[0,1]$ (or to $[-1,1]$ for MobileNetV2) happens *inside* the model, so the saved model accepts raw 0–255 RGB.

**Resize policy: stretch.** Center-cropping can remove the animal and part of the trimap foreground. Letterboxing adds bars whose width encodes the aspect ratio, a potential shortcut if aspect ratio correlates with class (we test this in Section 6.5). Stretching keeps all content at the cost of geometric distortion. Aspect-ratio histograms: `results/figures/eda/eda_aspect_hist.png`.

## 6.3 Duplicates and leakage control

Exact duplicates are grouped by SHA-256. Near-duplicates are found with a 64-bit pHash of the canonical image and of its horizontal mirror (training uses horizontal flips, so mirrored copies are effectively duplicates). The distance is

$$d(i,j) = \min\{\,H(h_i, h_j),\ H(h_i, m_j),\ H(m_i, h_j)\,\},$$

where $H$ is the Hamming distance, $h$ the pHash and $m$ the mirrored pHash. We compute it over all pairs (chunked `bitwise_count` on `uint64`).

The threshold τ_dedup = [NOT YET MEASURED: data.dedup_tau] is the largest distance up to which every inspected distance had at least 95% true near-duplicates among up to 20 inspected pairs per distance (inspection table in `data_quality.md`; CHANGELOG F8). The inspection pairs were labelled by an AI model (Claude) from thumbnails at the team's request and spot-checked by Batyr (CHANGELOG F34). pHash distances between median-thresholded hashes are always even (F33); candidate pairs occurred only at d = 0, 8, 10, 12, so any τ between 0 and 6 yields the same groups. Four copies of the adoption site's "PHOTO UNAVAILABLE" placeholder drawing (one in the Cat folder, three in the Dog folder) formed a cross-class group, as did two byte-identical copies of an "Adopted" text banner (one per folder); these 6 placeholder images, none of which shows a pet, were dropped by the existing rule. Union-find over all pairs with $d \le \tau$ yields [NOT YET MEASURED: data.groups_total] groups; the largest group has [NOT YET MEASURED: data.largest_group] images. Groups larger than 20 images were inspected for chaining. [NOT YET MEASURED: data.cross_class_groups] cross-class groups were dropped entirely.

*Limitation.* pHash detects copies and near-copies, not *different photographs of the same animal*. Asirra images come from adoption listings, which may contain several photos of one animal. Such identity leakage cannot be excluded.

## 6.4 Label-noise audit

Two raters independently labelled 200 kept images (100 per folder, fixed seed) as {Cat, Dog, Both, Neither, Unclear} without seeing the folder label. Results:
- Cohen's κ = [NOT YET MEASURED: data.audit.kappa].
- Estimated noise rate (consensus is the opposite class or "Neither"): [NOT YET MEASURED: data.audit.noise].
- "Both": [NOT YET MEASURED: data.audit.both].

This is a measurement only. **No image was relabelled or removed**, in any split, and the test set was not "cleaned" with model predictions. Label noise caps the attainable test accuracy and is a candidate category in the error analysis.

## 6.5 Metadata shortcut check

A logistic regression on [width, height, aspect ratio, log file size, grayscale-source flag], with grouped 5-fold CV inside the training split, reached ROC-AUC [NOT YET MEASURED: data.shortcut_auc]. AUC ≈ 0.5 means metadata alone does not predict the class. A clearly higher value would indicate a potential shortcut that the CNN could also exploit.

## 6.6 Split

`StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=1337)` on duplicate groups: folds 0–2 → test, 3–5 → validation, 6–19 → train (≈ 15/15/70). Hard assertions, all passed:
- no group and no SHA-256 occurs in two splits;
- the per-split dog ratio is within ±1 pp of the overall ratio;
- row counts match.

| Split | Cat | Dog | Total | Groups |
|---|---|---|---|---|
| train | [NOT YET MEASURED: data.split.train.Cat] | [NOT YET MEASURED: data.split.train.Dog] | [NOT YET MEASURED: data.split.train.total] | [NOT YET MEASURED: data.split.train.groups] |
| val | [NOT YET MEASURED: data.split.val.Cat] | [NOT YET MEASURED: data.split.val.Dog] | [NOT YET MEASURED: data.split.val.total] | [NOT YET MEASURED: data.split.val.groups] |
| test | [NOT YET MEASURED: data.split.test.Cat] | [NOT YET MEASURED: data.split.test.Dog] | [NOT YET MEASURED: data.split.test.total] | [NOT YET MEASURED: data.split.test.groups] |

The manifest `data/splits/manifest_v1.csv` (SHA-256 `[NOT YET MEASURED: data.manifest_sha256]`) is committed. Every run logs its hash and refuses to start if it changed.

# 7. Mathematical Formulation

## 7.1 Data and notation

The dataset is $\mathcal D = \{(x_i, y_i)\}_{i=1}^{N}$ with $x_i \in \{0,\dots,255\}^{H\times W\times 3}$, $H = W = 160$ after `preprocess()`, and $y_i \in \{0,1\}$ (Cat = 0, Dog = 1; Dog is the positive class). We assume the pairs are drawn **independently and identically** from an unknown distribution $P_{\text{Asirra}}(x, y)$. There is no time index and no dependence between samples, so this is not a forecasting problem. Oxford-IIIT Pet samples come from a different distribution $P_{\text{Oxford}}$ with the same label space (covariate/dataset shift).

## 7.2 Model output

A network $g_\theta : \mathbb R^{H\times W\times 3} \to \mathbb R$ produces a logit $z = g_\theta(x)$. The model probability is

$$f_\theta(x) = \sigma(z) = \frac{1}{1+e^{-z}} = \hat P(y = 1 \mid x) = \hat P(\text{Dog} \mid x), \qquad \hat P(\text{Cat}\mid x) = 1 - \sigma(z).$$

The decision rule, fixed a priori, is $\hat y = \mathbb 1[\sigma(z) \ge 0.5] = \mathbb 1[z \ge 0]$.

## 7.3 Convolution, pooling, activation

**Convolution (implemented as cross-correlation).** For an input $A \in \mathbb R^{H\times W\times C_\text{in}}$, kernel $K \in \mathbb R^{k\times k\times C_\text{in}\times C_\text{out}}$, bias $b \in \mathbb R^{C_\text{out}}$, stride $s$ and zero padding $p$ (padded input $\tilde A$):

$$Y_{u,v,o} = b_o + \sum_{c=1}^{C_\text{in}} \sum_{i=0}^{k-1}\sum_{j=0}^{k-1} K_{i,j,c,o}\, \tilde A_{s u + i,\; s v + j,\; c}.$$

**Output size:** $H_\text{out} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1$. With $k = 3$, $s = 1$, `same` padding ($p=1$): $H_\text{out} = H$. Max pooling $2\times 2$ with stride 2 gives $\lfloor H/2 \rfloor$.

**Parameters and cost:** $k^2 C_\text{in} C_\text{out}$ weights (+ $C_\text{out}$ biases); multiply–accumulates $= H_\text{out} W_\text{out} k^2 C_\text{in} C_\text{out}$.

**Why convolution suits images.**
- *Locality*: nearby pixels are strongly dependent.
- *Weight sharing*: the same detector is useful at every position, so the parameter count is independent of $H, W$.
- *Translation equivariance*: shifting the input shifts the feature map, up to boundary effects. Pooling and global averaging then add approximate translation invariance.

A dense layer on a $160\times160\times3$ input would need 76,800 weights *per unit*.

**ReLU** $\phi(a) = \max(0, a)$. **Max pooling** $Y_{u,v,c} = \max_{0\le i,j<2} A_{2u+i,\,2v+j,\,c}$. **Global average pooling** (GAP) $h_c = \frac{1}{H'W'}\sum_{u,v} A_{u,v,c}$, which has no parameters (contrast with Flatten→Dense: $10\cdot10\cdot256 = 25{,}600$ inputs per unit).

**Receptive field** of layer $\ell$ (theoretical): $r_\ell = r_{\ell-1} + (k_\ell - 1)\, j_{\ell-1}$, $j_\ell = j_{\ell-1} s_\ell$, with $r_0 = j_0 = 1$.

## 7.4 Batch Normalization

For channel $c$ and a mini-batch $\mathcal B$ of $m = n_B \cdot H \cdot W$ activations $a$:

$$\mu_\mathcal B = \frac1m\sum a, \quad \sigma^2_\mathcal B = \frac1m\sum (a-\mu_\mathcal B)^2, \quad \hat a = \frac{a - \mu_\mathcal B}{\sqrt{\sigma^2_\mathcal B + \epsilon}}, \quad \text{BN}(a) = \gamma_c \hat a + \beta_c .$$

During training, batch statistics are used and running estimates are updated: $\hat\mu \leftarrow \rho\hat\mu + (1-\rho)\mu_\mathcal B$ and $\hat\sigma^2 \leftarrow \rho\hat\sigma^2 + (1-\rho)\sigma^2_\mathcal B$, with $\rho = 0.99$ and $\epsilon = 10^{-3}$ (Keras defaults). At inference, $\hat\mu, \hat\sigma^2$ replace the batch statistics, so the output does not depend on other images. Each BN layer has $4C$ parameters: $\gamma, \beta$ are trainable ($2C$); $\hat\mu, \hat\sigma^2$ are non-trainable ($2C$).

**Conv bias is redundant before BN:** $\text{BN}(Wx + b) = \text{BN}(Wx)$, because the batch mean absorbs $b$ and $\beta$ takes over its role. Hence `use_bias=False`. In configurations without BN (A, E3, E7) the bias is restored.

**Why BN helps: a debate.** Ioffe and Szegedy (2015) argued that BN reduces *internal covariate shift*, the change of layer-input distributions during training. Santurkar et al. (2018) found that BN's benefit persists even when distributional instability is injected deliberately, and attributed it to a smoother loss landscape (better-behaved gradients). We do not take sides. H1 tests only an observable consequence (convergence speed).

**Scale invariance.** For $\alpha > 0$ (ignoring $\epsilon$), $\text{BN}(\alpha W x) = \text{BN}(Wx)$. Consequently $\nabla_W \mathcal L(\alpha W) = \alpha^{-1}\nabla_W \mathcal L(W)$ and $\langle W, \nabla_W \mathcal L\rangle = 0$. See Section 7.6 for the consequence for L2.

## 7.5 Inverted Dropout

During training, each unit $h_j$ is kept with probability $1-p_d$ and rescaled: $\tilde h_j = m_j h_j / (1-p_d)$, $m_j \sim \text{Bernoulli}(1-p_d)$, so $\mathbb E[\tilde h_j] = h_j$. At inference Dropout is the identity. We apply it once, after GAP and behind all BN layers. This avoids the train/inference variance shift that arises when Dropout precedes BN (Li et al., 2019 `[VERIFY]`).

## 7.6 Loss, maximum likelihood, coupled L2

The Bernoulli likelihood $P(y\mid x;\theta) = p^{y}(1-p)^{1-y}$, $p = \sigma(z)$, gives the per-sample negative log-likelihood (binary cross-entropy):

$$\ell(z, y) = -\big[y\log\sigma(z) + (1-y)\log(1-\sigma(z))\big] = \max(z,0) - zy + \log\!\left(1 + e^{-|z|}\right),$$

where the right-hand form is numerically stable (used via `from_logits=True`). Since $\frac{d}{dz}\log\sigma(z) = 1-\sigma(z)$ and $\frac{d}{dz}\log(1-\sigma(z)) = -\sigma(z)$,

$$\frac{\partial \ell}{\partial z} = -\big[y(1-\sigma(z)) - (1-y)\sigma(z)\big] = \sigma(z) - y = p - y .$$

**Training objective (coupled L2).** $\mathcal K$ = all convolution and Dense kernels (not biases, not BN parameters):

$$J(\theta) = \frac{1}{N}\sum_{i=1}^{N} \ell\big(g_\theta(x_i), y_i\big) + \lambda \sum_{W \in \mathcal K} \|W\|_F^2, \qquad \lambda = 10^{-4},$$

since Keras' `L2(λ)` adds $\lambda\sum w^2$ (no factor ½), so $\nabla_W = 2\lambda W$. Minimising the first term is maximum-likelihood estimation. BCE is a *proper scoring rule*: its expectation is minimised by the true conditional probability. That does **not** guarantee calibrated outputs, because:
- the model class may not contain the true conditional;
- training stops at a finite optimum on finite data, with regularisation;
- the network can drive training logits to large magnitudes;
- the test distribution may differ.

Modern networks are often overconfident (Guo et al., 2017), which is why we measure calibration (Section 7.10).

**Consequence of BN scale invariance.** For a kernel $W$ followed by BN, the data term is invariant to $\|W\|$, so the penalty only shrinks $\|W\|$ without changing the function. Under plain SGD a smaller norm increases the *effective* step size, roughly $\eta_\text{eff} \propto \eta / \|W\|^2$ (van Laarhoven, 2017). Under Adam the per-coordinate normalisation changes the exact dynamics, but the qualitative conclusion still holds: L2 on pre-BN kernels does not restrict the function class (Zhang et al., 2019 `[VERIFY]`). In B, only the 257-parameter Dense head receives classical L2.

## 7.7 Adam and coupled L2 versus AdamW

With mini-batch gradient $g_t = \nabla_\theta J_t(\theta_{t-1})$ (which **includes** $2\lambda W$):

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,\quad \hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},$$
$$\theta_t = \theta_{t-1} - \eta_t\, \frac{\hat m_t}{\sqrt{\hat v_t} + \varepsilon},$$

with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-7}$. Keras adds $\varepsilon$ in the "$\hat\varepsilon$" form of Kingma and Ba (2015, Sec. 2) `[VERIFY]`; this is immaterial here.

**Coupled L2 is not weight decay under Adam.** In our objective the decay gradient $2\lambda W$ passes through $1/(\sqrt{\hat v_t}+\varepsilon)$, so weights with large historical gradients are decayed *less*. Decoupled weight decay (AdamW; Loshchilov & Hutter, 2019) applies the decay outside the adaptive normalisation:

$$\theta_t = \theta_{t-1} - \eta_t\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon} + w\,\theta_{t-1}\right).$$

For SGD the two are equivalent up to a rescaling of $\lambda$; for Adam they are not. **We deliberately use coupled L2**, the common Keras practice, and interpret E5 accordingly.

## 7.8 Learning-rate schedule

With $S = \lceil N_\text{train}/64 \rceil$ steps per epoch, warm-up $W_s = S$ (one epoch) and $T = E_\text{max} S$ total steps:

$$\eta(t) = \begin{cases} \eta_\text{max}\, \dfrac{t}{W_s}, & t < W_s,\\[6pt] \dfrac{\eta_\text{max}}{2}\left(1 + \cos\!\left(\pi\,\dfrac{t - W_s}{T - W_s}\right)\right), & W_s \le t \le T. \end{cases}$$

This is cosine decay (Loshchilov & Hutter, 2017) after a linear warm-up (Goyal et al., 2017). Unlike `ReduceLROnPlateau`, the schedule is identical for all configurations and does not depend on each run's noisy validation curve.

## 7.9 Model selection, implicit early stopping, gap, convergence

Each run trains for a fixed $E_\text{max}$ = [NOT YET MEASURED: e_max] epochs. With $\mathcal L_\text{val}(\theta_e)$ the mean validation BCE *without* the L2 term (F12),

$$e^\star = \arg\min_{e \le E_\text{max}} \mathcal L_\text{val}(\theta_e), \qquad \theta_\text{best} = \theta_{e^\star}, \qquad \theta_\text{last} = \theta_{E_\text{max}}.$$

Selecting $\theta_\text{best}$ is early stopping with unlimited patience, itself a regulariser. We therefore report both checkpoints.

**Generalisation gap** on a fixed stratified subset $S_\text{ct}$ of 3,000 training images, evaluated in *inference mode* (no Dropout, no augmentation):

$$\Delta_e = \text{Acc}_{S_\text{ct}}(\theta_e) - \text{Acc}_\text{val}(\theta_e).$$

Keras' logged training accuracy is *not* used: it is computed with Dropout and augmentation active and averaged over a changing model, which would bias the gap mechanically.

**Epochs to threshold:** $e_\tau = \min\{e : \text{Acc}_\text{val}(\theta_e) \ge \tau\}$, or $E_\text{max}+1$ if never reached (censored). Here $\tau$ = 0.95 × the best validation accuracy of the selected tuning run = [NOT YET MEASURED: tau] (F2).

## 7.10 Evaluation metrics

With TP, TN, FP, FN for the positive class Dog:

$$\text{Acc} = \frac{TP+TN}{N},\quad \text{Prec} = \frac{TP}{TP+FP},\quad \text{Rec} = \text{TPR} = \frac{TP}{TP+FN},\quad \text{Spec} = \text{TNR} = \frac{TN}{TN+FP},$$
$$F_1 = \frac{2\,\text{Prec}\cdot\text{Rec}}{\text{Prec}+\text{Rec}},\quad \text{macro-}F_1 = \tfrac12\big(F_{1,\text{Dog}} + F_{1,\text{Cat}}\big),\quad \text{BA} = \tfrac12(\text{TPR} + \text{TNR}).$$

**ROC-AUC** (Mann–Whitney form), with $n_+$ dogs and $n_-$ cats:

$$\text{AUC} = \frac{1}{n_+ n_-}\sum_{i:y_i=1}\sum_{j:y_j=0}\Big(\mathbb 1[p_i > p_j] + \tfrac12\mathbb 1[p_i = p_j]\Big) = \frac{R_+ - n_+(n_+ + 1)/2}{n_+ n_-},$$

where $R_+$ is the rank sum of the positives (Hanley & McNeil, 1982).

**Average precision** $\text{AP} = \sum_k (R_k - R_{k-1})P_k$ over decreasing thresholds; its chance level equals the prevalence.

**Brier score** $= \frac1N\sum_i (p_i - y_i)^2$. **NLL** $= \frac1N\sum_i \ell(z_i, y_i)$.

**Expected calibration error.** With confidence $c_i = \max(p_i, 1-p_i)$, prediction $\hat y_i$, and 15 equal-width bins $B_b = \{i : c_i \in (\tfrac{b-1}{15}, \tfrac{b}{15}]\}$:

$$\text{ECE} = \sum_{b=1}^{15} \frac{|B_b|}{N}\,\Big|\underbrace{\tfrac{1}{|B_b|}\textstyle\sum_{i\in B_b} \mathbb 1[\hat y_i = y_i]}_{\text{acc}(B_b)} - \underbrace{\tfrac{1}{|B_b|}\textstyle\sum_{i\in B_b} c_i}_{\text{conf}(B_b)}\Big|.$$

In the binary case $c_i \ge 0.5$, so only the upper ~8 bins are populated (F14).

**Temperature scaling** (Guo et al., 2017): $p_i^{(T)} = \sigma(z_i/T)$ with $T^\star = \arg\min_{T>0} \text{NLL}_\text{val}(T)$. $T$ preserves the sign and order of the logits, so accuracy, BA, AUC and AP are unchanged; only calibration metrics change.

## 7.11 Robustness

A corruption operator $c_{f,s}: \{0..255\}^{H\times W\times 3}\to\{0..255\}^{H\times W\times 3}$, for family $f$ and severity $s \in \{1,2,3\}$, acts on the canonical 160×160 image. With $u = x/255$:
- noise: $\text{clip}(u + \varepsilon)$, $\varepsilon \sim \mathcal N(0,\sigma^2)$, $\sigma \in \{0.04, 0.08, 0.16\}$;
- blur: $G_\sigma * u$, $\sigma \in \{1,2,3\}$ px;
- brightness: $\text{clip}(a\,u)$, $a \in \{0.7,0.5,0.3\}$ and $\{1.3,1.6,2.0\}$;
- JPEG: $\text{dec}(\text{enc}_q(x))$, $q \in \{50,20,10\}$;
- down-up resize: $\text{Up}(\text{Down}_r(x))$, $r \in \{0.5,0.33,0.25\}$.

Each result is re-quantised to uint8. Randomness is seeded per (image SHA-256, family, severity).

The metrics are:

$$\text{mCA} = \frac{1}{|F||S|}\sum_{f,s}\text{Acc}(c_{f,s}),\qquad RD_{f,s} = \frac{\text{Acc}_\text{clean} - \text{Acc}_{f,s}}{\text{Acc}_\text{clean}},\qquad \overline{RD}_f = \tfrac13\textstyle\sum_s RD_{f,s},$$
$$\Delta_{H4} = \Big[\overline{RD}_\text{seen} - \overline{RD}_\text{unseen}\Big]_{\text{E6}} - \Big[\overline{RD}_\text{seen} - \overline{RD}_\text{unseen}\Big]_{\text{E2}},$$

where $\overline{RD}_\text{seen}$ averages the brightness-down and brightness-up families and $\overline{RD}_\text{unseen}$ the other four. We also report the corruption error relative to model A, $\text{CE}_f(m) = \sum_s \text{Err}_{f,s}(m) / \sum_s \text{Err}_{f,s}(A)$, in the spirit of ImageNet-C's AlexNet normalisation (Hendrycks & Dietterich, 2019).

## 7.12 Grad-CAM and chance-corrected localisation

Let $A^k \in \mathbb R^{h\times w}$ be the feature maps of the chosen layer:
- B: `block4_relu`, $20\times 20\times 256$;
- C: MobileNetV2 `out_relu`, $5\times5\times1280$.

The target score is the logit of the explained class, $s = z$ for Dog and $s = -z$ for Cat. The logit is used rather than $\sigma(z)$ because the sigmoid saturates.

$$\alpha_k = \frac{1}{hw}\sum_{u,v}\frac{\partial s}{\partial A^k_{uv}},\qquad L = \text{ReLU}\Big(\sum_k \alpha_k A^k\Big),$$

upsampled bilinearly to $\tilde L \in \mathbb R^{H\times W}$. For the pet region $M$ (trimap ∈ {pet, border}; pet-only as sensitivity):

$$E = \frac{\sum_{(u,v)\in M}\tilde L_{uv}}{\sum_{u,v}\tilde L_{uv}}, \qquad E_\text{corr} = E - \frac{|M|}{HW}, \qquad \text{hit} = \mathbb 1\Big[\arg\max_{u,v}\tilde L_{uv} \in M\Big],\quad \text{chance}(\text{hit}) = \frac{|M|}{HW}.$$

A uniform heatmap gives $E = |M|/HW$. Because pets occupy a large fraction of Oxford images, the raw $E$ would look good even for a useless map; the chance correction removes this.

## 7.13 Statistical procedures

- **Percentile bootstrap** for a single model (Efron & Tibshirani, 1993): resample the $n$ test images with replacement $B = 2000$ times; the CI is the $[\alpha/2, 1-\alpha/2]$ quantile range.
- **Paired hierarchical bootstrap** for configurations $X, Y$ with seed sets $S_X, S_Y$ ($|S| = 3$) and per-image metric $m$. For $b = 1..B$:
  1. draw $S_X^*$ and $S_Y^*$ with replacement from $S_X$ and $S_Y$ (independently);
  2. draw image indices $I^*$ with replacement and use them for **both** configurations;
  3. compute $\Delta^*_b = \frac{1}{3}\sum_{s\in S_X^*} m(X_s; I^*) - \frac13\sum_{s\in S_Y^*} m(Y_s; I^*)$.

  Conditions on the same images (clean and corrupted test, `ctrain`/`val` at two checkpoints) share $I^*$. With 3 seeds there are only $\binom{5}{3} = 10$ distinct seed multisets, so intervals are approximate.
- **Multiplicity:** Bonferroni over the 6 hypotheses, $\alpha' = 0.05/6 = 0.00833$ → 99.17% CIs. Composite hypotheses (H1 = H1a ∧ H1b, H2 = DO ∧ L2, H6 = test ∧ Oxford) use the intersection–union principle, which requires no further correction.
- **Equivalence (H5):** TOST at $\alpha'$ (Schuirmann, 1987; Lakens, 2017). Supported iff the $(1-2\alpha') = 98.33\%$ CI lies within $(-\delta, +\delta)$, $\delta = 0.01$.
- **Complete separation:** all 3 runs of X beat all 3 runs of Y. Under exchangeability its probability is $1/\binom{6}{3} = 1/20 = 0.05$, the smallest attainable p-value, which can never reach $\alpha'$. It serves as a consistency check only.
- **McNemar** (paired errors of two single models on the same images), with $b = n_{01}$ (A wrong, B right) and $c = n_{10}$:
  - exact if $b + c < 25$: $p = \min\big(1, 2\sum_{k=0}^{\min(b,c)} \binom{b+c}{k} 2^{-(b+c)}\big)$;
  - otherwise $\chi^2 = \frac{(|b-c|-1)^2}{b+c} \sim \chi^2_1$.
- **Wilson interval** for $k$ successes in $n$ trials:
  $$\frac{\hat p + \frac{z^2}{2n}}{1+\frac{z^2}{n}} \pm \frac{z}{1+\frac{z^2}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}},\qquad \hat p = k/n.$$
- **Cohen's κ** $= (p_o - p_e)/(1-p_e)$ (Cohen, 1960).

# 8. CNN Architecture

## 8.1 Block design

Each block is Conv2D 3×3 (`same`, `use_bias = not use_bn`) → BatchNorm → ReLU → MaxPool 2×2. The head is GAP → Dropout → Dense(1) producing a float32 logit. Augmentation (training only) and Rescaling(1/255) precede the first block. The input is raw RGB 0–255 (float32).

*Why Conv→BN→ReLU.* BN normalises the pre-activation, so ReLU sees a zero-centred, unit-scale input and about half the units are active at initialisation. This is the ordering of Ioffe and Szegedy (2015) and of many reference implementations. Conv→ReLU→BN also appears in practice. We fix one ordering and do not tune it.

*Why GAP.* For B, Flatten→Dense(1) would need 25,601 head parameters instead of 257 and would tie the classifier to spatial positions. GAP aggregates evidence over the whole map and is required for Grad-CAM's interpretation.

*Augmentation values (applied before Rescaling, in the 0–255 range):*

| Layer | Value | Justification |
|---|---|---|
| horizontal flip | p = 0.5 | Animals are left–right symmetric in distribution |
| rotation | ±10° | Mild camera tilt |
| zoom | ±10% | Distance and framing variation |
| brightness (additive) | ±20% of range | Exposure variation |
| contrast | factor [0.8, 1.2] | Lighting variation |

No vertical flip: upside-down pets are rare and would teach an irrelevant invariance. The rotation and zoom fill mode is `reflect`.

## 8.2 Layer tables (160×160 input; checked by `sanity.check_architectures()`)

**Model B (E2): 4 blocks, filters 32-64-128-256, BN, Dropout, L2.**

| Layer | Output shape | Params (trainable / non-trainable) | RF (px) | MACs |
|---|---|---|---|---|
| input + augment + rescale | 160×160×3 | 0 | 1 | 0 |
| block1_conv | 160×160×32 | 864 | 3 | 22,118,400 |
| block1_bn / relu | 160×160×32 | 64 / 64 | 3 | – |
| block1_pool | 80×80×32 | 0 | 4 | – |
| block2_conv | 80×80×64 | 18,432 | 8 | 117,964,800 |
| block2_bn / relu | 80×80×64 | 128 / 128 | 8 | – |
| block2_pool | 40×40×64 | 0 | 10 | – |
| block3_conv | 40×40×128 | 73,728 | 18 | 117,964,800 |
| block3_bn / relu | 40×40×128 | 256 / 256 | 18 | – |
| block3_pool | 20×20×128 | 0 | 22 | – |
| block4_conv | 20×20×256 | 294,912 | **38** | 117,964,800 |
| block4_bn / **relu (Grad-CAM)** | **20×20×256** | 512 / 512 | 38 | – |
| block4_pool | 10×10×256 | 0 | 46 | – |
| gap → dropout | 256 | 0 | – | – |
| logit (Dense) | 1 | 257 | – | 256 |
| **Total** | | **390,113** (389,153 / 960) | | **≈ 0.376 G** |

**Other configurations** (same rules):

| Model | Blocks (filters) | BN | Total params | Non-trainable | Last conv map | RF last conv | MACs |
|---|---|---|---|---|---|---|---|
| A (E1) | 3 (32-64-128), bias | – | 93,377 | 0 | 40×40×128 | 18 px | ≈ 0.258 G |
| E8 | 3 (32-64-128) | ✓ | 94,049 | 448 | 40×40×128 | 18 px | ≈ 0.258 G |
| B (E2) | 4 (…-256) | ✓ | 390,113 | 960 | 20×20×256 | 38 px | ≈ 0.376 G |
| E3/E7 (no BN) | 4, bias | – | 388,673 | 0 | 20×20×256 | 38 px | ≈ 0.376 G |
| E9 | 5 (…-512) | ✓ | 1,572,065 | 1,984 | 10×10×512 | 78 px | ≈ 0.494 G |
| C (E10) | MobileNetV2 α=1.0 + head | frozen stats | 2,259,265 | 731,584 in phase 2 (frozen lower base + BN statistics; 1,527,681 trainable) | 5×5×1280 | – | ≈ 0.15 G `[VERIFY]` |

Example hand calculation (block 4 of B): conv $3\cdot3\cdot128\cdot256 = 294{,}912$; BN $4\cdot256 = 1{,}024$; MACs $20\cdot20\cdot9\cdot128\cdot256 = 117{,}964{,}800$. Blocks 2–4 cost the same MACs because the channels double while the area quarters.

## 8.3 Discussion: size and receptive field

B is small (0.39 M parameters), which is a strength under the Colab budget: fast epochs, three seeds per configuration, and low overfitting risk with ~[NOT YET MEASURED: data.split.train.total] training images. But "compact" refers to parameters, not compute: B needs ≈ 0.376 GMACs per image, more than MobileNetV2 at the same resolution (≈ 0.15 G `[VERIFY]`). We therefore report measured latency (Section 11).

More importantly, the theoretical receptive field of the last convolution is only **38 px**, about 24% of the image width, and the *effective* receptive field is smaller still (Luo et al., 2016 `[VERIFY]`). B therefore behaves like a "bag of local features" classifier (Brendel & Bethge, 2019 `[VERIFY]`) that combines local texture/part evidence through GAP. This predicts:
1. sensitivity to texture-destroying corruptions (blur, noise, down-up);
2. Grad-CAM maps that highlight fur or face patches rather than whole silhouettes.

Adding a 5th block (E9) raises the RF to 78 px but also quadruples the parameters, so depth, RF, width and size are confounded in H5. A VGG-style two-convolution block (RF 68 px at 4 blocks, about 2× the MACs) would be the cleaner way to enlarge the RF. It is listed as COULD and is not part of the pre-registered matrix.

*Whether B is over- or under-sized* is answered empirically by E8/E9 and by the gap measurements: [Fill from results: describe the E8 vs E2 vs E9 pattern and the gap curves without asserting a direction beyond the verdicts.]

## 8.4 Reference model C (MobileNetV2)

ImageNet weights, `include_top=False`, 160×160 input; `preprocess_input` ($x/127.5 - 1$) is implemented as an identical Rescaling layer (F11). Head: GAP → Dropout(0.2) → Dense(1).
- *Phase 1:* base frozen, 1-epoch warm-up + cosine from $10^{-3}$, 10 epochs.
- *Phase 2:* top 30 base layers unfrozen, cosine from $10^{-5}$, 10 epochs.

The base is always called with `training=False`, so its BN statistics stay frozen. **ImageNet contains many cat and dog breeds**, so C transfers directly relevant knowledge. It is an *upper reference*, not a fair competitor to a network trained from scratch on ~$10^4$ images.

# 9. Experimental Methodology

## 9.1 Experiment matrix (40 training runs)

| ID | Configuration | Seeds | Purpose |
|---|---|---|---|
| P0 | B-full pilot, 3 epochs | 7 | seconds/epoch → budget |
| T1–T6 | B-full, LR ∈ {3e-4, 1e-3, 3e-3} × Dropout ∈ {0.3, 0.5}, λ = 1e-4 | 7 | tuning on validation BCE only, then freeze |
| E1 | A: 3 blocks, bias, no BN/DO/L2/Aug | 42, 123, 2025 | baseline |
| E2 | B-full | ×3 | proposed model |
| E3 | B − BN (bias restored) | ×3 | H1 |
| E4 | B − Dropout | ×3 | H2 |
| E5 | B − L2 | ×3 | H2 |
| E6 | B − Augmentation | ×3 | H3, H4 |
| E7 | B − all | ×3 | combined effect |
| E8 | B, 3 blocks | ×3 | H5 context |
| E9 | B, 5 blocks | ×3 | H5 |
| E10 | MobileNetV2 (C) | ×3 | H6 |
| E3b, D1, D2 | E3, E1, E7 at LR/3 | 42 | BN–LR confound (diagnostic) |
| R | corruptions on best checkpoints of E1, E2, E6, E10 | – | H4 (no training) |

Training images: [NOT YET MEASURED: train.n_used] of the [NOT YET MEASURED: data.split.train.total] in the train split (a fixed class-stratified subset if fewer, chosen from the P0 budget before tuning and identical for every run; validation and test are never subsampled; CHANGELOG F32). Selected hyperparameters (validation only): LR = [NOT YET MEASURED: tuning.FROZEN_LR], Dropout = [NOT YET MEASURED: tuning.FROZEN_DROPOUT], λ = 1e-4, batch 64, $E_\text{max}$ = [NOT YET MEASURED: e_max]. All ablations reuse them; nothing is re-tuned per ablation. The tuning seed (7) is never reused for main runs, because the winning tuning run's validation score is a maximum over 6 runs and therefore optimistic.

## 9.2 Training protocol

Adam + coupled L2; BCE on logits; 1-epoch warm-up + cosine; fixed $E_\text{max}$; checkpoints *best* (min validation BCE without the penalty) and *last*; mixed precision (`mixed_float16`, float32 logit); seeds via `keras.utils.set_random_seed`. GPU training is not bit-exact even with fixed seeds, which is one reason for multi-seed reporting. Runs are resumable: the full model and optimizer state are saved to Drive every epoch. Each run logs its configuration, seed, manifest hash, epochs, best epoch, per-epoch curves, wall-clock time, parameter count, GPU name and library versions.

## 9.3 Compute budget

The pilot measured [NOT YET MEASURED: pilot.s_per_epoch] s/epoch for B on [NOT YET MEASURED: pilot.gpu] (epochs 2+, so graph tracing is excluded). Estimated total: [NOT YET MEASURED: budget.total_gpu_h] GPU-h. Per member:
- Member 1: [NOT YET MEASURED: budget.member1_gpu_h] h;
- Member 2: [NOT YET MEASURED: budget.member2_gpu_h] h;
- Member 3: [NOT YET MEASURED: budget.member3_gpu_h] h.

Formula: $\text{GPU-h} = \sum_\text{runs} n_\text{seeds}\cdot E\cdot \bar t_\text{epoch}\cdot \kappa_\text{model} / 3600$, with $\kappa$ = MACs relative to B (a planning approximation). Reductions applied: [none / list from CHANGELOG].

## 9.4 Confounders and how they are handled

| Confounder | Handling |
|---|---|
| Early stopping hides regularisation | Fixed budget; gaps at **best** and **last** checkpoints; full learning curves |
| Logged train accuracy includes Dropout/augmentation | Gap measured on a clean-train subset in inference mode |
| Removing BN changes the optimal LR | E3b, D1, D2 at LR/3 (diagnostic); H1 reported for both LRs |
| Depth changes parameters, RF and MACs | Parameters, RF and MACs reported next to every depth result |
| HPs tuned for B-full | Estimand = effect of removing a factor *at B-full's HPs* |
| Seed variance | 3 seeds; hierarchical bootstrap; per-seed values shown |
| Validation reused (tuning, selection, temperature) | Hypotheses on test/Oxford except H1b (validation, as locked; test reported as secondary) |
| Pretraining overlap for C | Stated; C is an upper reference only |
| Hardware differences across accounts | GPU logged per run; H1 uses epochs, not seconds |

## 9.5 Data used for what

| Data | Training | Tuning / selection / τ / temperature | Hypothesis tests | Demo |
|---|---|---|---|---|
| train | ✓ | – | clean-train gap only | – |
| validation | – | ✓ | H1a, H1b, gaps | model choice |
| test | – | **never** | ✓ | – |
| Oxford-IIIT Pet | – | **never** | ✓ | – |
| in-the-wild | – | **never** | qualitative only | examples |

## 9.6 Decision rules

For a predicted direction, let $\hat\Delta$ be the point estimate, CI$_{95}$ and CI$_{\text{Bonf}}$ (99.17%) its bootstrap intervals, and *sep* complete separation across seeds.
- **Supported:** CI$_{\text{Bonf}}$ excludes 0 on the predicted side, $\hat\Delta \ge \delta$, and *sep*.
- **Weak:** CI$_{95}$ excludes 0 on the predicted side, or *sep*.
- **Not supported:** otherwise. Two refinements (F5):
  - "practically equivalent" if CI$_{\text{Bonf}} \subset (-\delta, \delta)$;
  - "significant opposite effect" if CI$_{95}$ lies entirely on the other side.
- **Non-inferiority (H1b):** Supported if the lower Bonferroni bound $> -\delta$; Weak if the lower 95% bound $> -\delta$.
- **Equivalence (H5):** Supported if the 98.33% CI $\subset (-\delta, \delta)$; Weak if only the 90% CI is.

$\delta$ = 1 pp, except H1a (2 epochs; F7).

# 10. Results

*[Ours] Everything in Sections 10–15 is our measurement. Mean ± sample std over 3 seeds unless stated otherwise. Proportions are on a 0–1 scale.*

## 10.1 Main results (best checkpoint)

| Config | Test acc | Test F1 | Test ROC-AUC | Test ECE | Oxford BA | Oxford macro-F1 | Params | s/epoch |
|---|---|---|---|---|---|---|---|---|
| E1 A | [NOT YET MEASURED: E1.test.accuracy] | [NOT YET MEASURED: E1.test.f1] | [NOT YET MEASURED: E1.test.roc_auc] | [NOT YET MEASURED: E1.test.ece] | [NOT YET MEASURED: E1.oxford.balanced_accuracy] | [NOT YET MEASURED: E1.oxford.macro_f1] | [NOT YET MEASURED: E1.params] | [NOT YET MEASURED: E1.mean_epoch_seconds] |
| E2 B-full | [NOT YET MEASURED: E2.test.accuracy] | [NOT YET MEASURED: E2.test.f1] | [NOT YET MEASURED: E2.test.roc_auc] | [NOT YET MEASURED: E2.test.ece] | [NOT YET MEASURED: E2.oxford.balanced_accuracy] | [NOT YET MEASURED: E2.oxford.macro_f1] | [NOT YET MEASURED: E2.params] | [NOT YET MEASURED: E2.mean_epoch_seconds] |
| E3 B−BN | [NOT YET MEASURED: E3.test.accuracy] | [NOT YET MEASURED: E3.test.f1] | [NOT YET MEASURED: E3.test.roc_auc] | [NOT YET MEASURED: E3.test.ece] | [NOT YET MEASURED: E3.oxford.balanced_accuracy] | [NOT YET MEASURED: E3.oxford.macro_f1] | [NOT YET MEASURED: E3.params] | [NOT YET MEASURED: E3.mean_epoch_seconds] |
| E4 B−DO | [NOT YET MEASURED: E4.test.accuracy] | [NOT YET MEASURED: E4.test.f1] | [NOT YET MEASURED: E4.test.roc_auc] | [NOT YET MEASURED: E4.test.ece] | [NOT YET MEASURED: E4.oxford.balanced_accuracy] | [NOT YET MEASURED: E4.oxford.macro_f1] | [NOT YET MEASURED: E4.params] | [NOT YET MEASURED: E4.mean_epoch_seconds] |
| E5 B−L2 | [NOT YET MEASURED: E5.test.accuracy] | [NOT YET MEASURED: E5.test.f1] | [NOT YET MEASURED: E5.test.roc_auc] | [NOT YET MEASURED: E5.test.ece] | [NOT YET MEASURED: E5.oxford.balanced_accuracy] | [NOT YET MEASURED: E5.oxford.macro_f1] | [NOT YET MEASURED: E5.params] | [NOT YET MEASURED: E5.mean_epoch_seconds] |
| E6 B−Aug | [NOT YET MEASURED: E6.test.accuracy] | [NOT YET MEASURED: E6.test.f1] | [NOT YET MEASURED: E6.test.roc_auc] | [NOT YET MEASURED: E6.test.ece] | [NOT YET MEASURED: E6.oxford.balanced_accuracy] | [NOT YET MEASURED: E6.oxford.macro_f1] | [NOT YET MEASURED: E6.params] | [NOT YET MEASURED: E6.mean_epoch_seconds] |
| E7 B−all | [NOT YET MEASURED: E7.test.accuracy] | [NOT YET MEASURED: E7.test.f1] | [NOT YET MEASURED: E7.test.roc_auc] | [NOT YET MEASURED: E7.test.ece] | [NOT YET MEASURED: E7.oxford.balanced_accuracy] | [NOT YET MEASURED: E7.oxford.macro_f1] | [NOT YET MEASURED: E7.params] | [NOT YET MEASURED: E7.mean_epoch_seconds] |
| E8 3 blocks | [NOT YET MEASURED: E8.test.accuracy] | [NOT YET MEASURED: E8.test.f1] | [NOT YET MEASURED: E8.test.roc_auc] | [NOT YET MEASURED: E8.test.ece] | [NOT YET MEASURED: E8.oxford.balanced_accuracy] | [NOT YET MEASURED: E8.oxford.macro_f1] | [NOT YET MEASURED: E8.params] | [NOT YET MEASURED: E8.mean_epoch_seconds] |
| E9 5 blocks | [NOT YET MEASURED: E9.test.accuracy] | [NOT YET MEASURED: E9.test.f1] | [NOT YET MEASURED: E9.test.roc_auc] | [NOT YET MEASURED: E9.test.ece] | [NOT YET MEASURED: E9.oxford.balanced_accuracy] | [NOT YET MEASURED: E9.oxford.macro_f1] | [NOT YET MEASURED: E9.params] | [NOT YET MEASURED: E9.mean_epoch_seconds] |
| E10 C | [NOT YET MEASURED: E10.test.accuracy] | [NOT YET MEASURED: E10.test.f1] | [NOT YET MEASURED: E10.test.roc_auc] | [NOT YET MEASURED: E10.test.ece] | [NOT YET MEASURED: E10.oxford.balanced_accuracy] | [NOT YET MEASURED: E10.oxford.macro_f1] | [NOT YET MEASURED: E10.params] | [NOT YET MEASURED: E10.mean_epoch_seconds] |

Figures: `results/figures/evaluation/bars_accuracy_test_best.png`, `bars_balanced_accuracy_oxford_best.png` (bars = mean ± std, dots = seeds); `learning_curves.png`. Full per-seed tables: Appendix B.

Single models (validation-selected seed; 95% percentile bootstrap CI over test images):
- B: [NOT YET MEASURED: E2.sel.test.accuracy] (accuracy), [NOT YET MEASURED: E2.sel.test.f1] (F1).
- A: [NOT YET MEASURED: E1.sel.test.accuracy].
- C: [NOT YET MEASURED: E10.sel.test.accuracy].

McNemar on test:
- B vs A: [NOT YET MEASURED: mcnemar.B_vs_A.test];
- B vs C: [NOT YET MEASURED: mcnemar.B_vs_C.test].

These tests capture test-set variability only, not training variability (Dietterich, 1998).

## 10.2 Hypothesis verdicts

Full table: `results/tables/hypothesis_verdicts.md` (estimate, 95% CI, 99.17% Bonferroni CI, TOST CI for H5, per-seed values, separation, verdict).

| H | Estimate (Δ) | 95% CI | 99.17% CI | Separation | Verdict |
|---|---|---|---|---|---|
| H1a | [NOT YET MEASURED: H1a.estimate] | [NOT YET MEASURED: H1a.ci95] | [NOT YET MEASURED: H1a.ci_bonf] | [NOT YET MEASURED: H1a.separation] | [NOT YET MEASURED: H1a.verdict] |
| H1b | [NOT YET MEASURED: H1b.estimate] | [NOT YET MEASURED: H1b.ci95] | [NOT YET MEASURED: H1b.ci_bonf] | – | [NOT YET MEASURED: H1b.verdict] |
| H2-DO (last) | [NOT YET MEASURED: H2-DO.estimate] | [NOT YET MEASURED: H2-DO.ci95] | [NOT YET MEASURED: H2-DO.ci_bonf] | [NOT YET MEASURED: H2-DO.separation] | [NOT YET MEASURED: H2-DO.verdict] |
| H2-L2 (last) | [NOT YET MEASURED: H2-L2.estimate] | [NOT YET MEASURED: H2-L2.ci95] | [NOT YET MEASURED: H2-L2.ci_bonf] | [NOT YET MEASURED: H2-L2.separation] | [NOT YET MEASURED: H2-L2.verdict] |
| H3 | [NOT YET MEASURED: H3.estimate] | [NOT YET MEASURED: H3.ci95] | [NOT YET MEASURED: H3.ci_bonf] | [NOT YET MEASURED: H3.separation] | [NOT YET MEASURED: H3.verdict] |
| H4 | [NOT YET MEASURED: H4.estimate] | [NOT YET MEASURED: H4.ci95] | [NOT YET MEASURED: H4.ci_bonf] | [NOT YET MEASURED: H4.separation] | [NOT YET MEASURED: H4.verdict] |
| H5 | [NOT YET MEASURED: H5.estimate] | [NOT YET MEASURED: H5.ci95] | TOST 98.33%: [NOT YET MEASURED: H5.ci_tost] | – | [NOT YET MEASURED: H5.verdict] |
| H6-test | [NOT YET MEASURED: H6-test.estimate] | [NOT YET MEASURED: H6-test.ci95] | [NOT YET MEASURED: H6-test.ci_bonf] | [NOT YET MEASURED: H6-test.separation] | [NOT YET MEASURED: H6-test.verdict] |
| H6-oxford | [NOT YET MEASURED: H6-oxford.estimate] | [NOT YET MEASURED: H6-oxford.ci95] | [NOT YET MEASURED: H6-oxford.ci_bonf] | [NOT YET MEASURED: H6-oxford.separation] | [NOT YET MEASURED: H6-oxford.verdict] |

Composite verdicts: H1 [NOT YET MEASURED: H1.verdict], H2 [NOT YET MEASURED: H2.verdict], H6 [NOT YET MEASURED: H6.verdict].

> **Verdict templates.** For each hypothesis keep the ONE sentence matching its verdict.
> - *Supported:* "The difference [metric] of [Δ] (99.17% CI [...]) exceeds the 1-pp margin, survives the Bonferroni correction, and holds for every seed pair; H[k] is supported."
> - *Weak:* "We observe [Δ] (95% CI [...]) in the predicted direction, but the evidence does not meet the pre-registered Bonferroni criterion [and/or is not consistent across all seeds]; H[k] is only weakly supported."
> - *Not supported (practically equivalent):* "The 99.17% CI [...] lies inside ±1 pp: within our resolution the factor makes no practically relevant difference to [metric]; H[k] is not supported."
> - *Not supported (significant opposite effect):* "Contrary to H[k], [Δ] (95% CI [...]) lies entirely in the opposite direction."
> - *Not supported (inconclusive):* "The CI [...] includes both zero and differences larger than 1 pp; with three seeds the data cannot distinguish an effect from no effect."
> - *H5 Supported:* "The 98.33% CI [...] lies within ±1 pp: the 5-block network is practically equivalent to the 4-block network in test accuracy, despite ≈4× more parameters."

## 10.3 Diagnostics (BN–learning-rate confound)

E3b (B−BN at LR/3) reached validation accuracy [NOT YET MEASURED: E3b.val.accuracy] and $e_\tau$ = [see e_tau.csv]; D1/D2 likewise. [Describe whether the H1 conclusion depends on the learning rate. Single seed: descriptive only.]

# 11. Comparative Analysis

**Ablation pattern.** The Δ from E2 for each leave-one-out configuration is in `results/tables/summary_test.csv` and the bar charts. [Describe which removals changed test accuracy, Oxford BA, ECE and the gap. Use only the verdicts and CIs. Without an H-verdict, a difference is described as "observed", not "effect".]

**Interaction.** Compare E7's drop with the sum of the individual drops (E3–E6): [NOT YET MEASURED: interaction]. [If the sum differs from E7's drop beyond the seed std, describe it as non-additive, exploratory only.]

**Cost.** Latency per image (median of 7 repeats, warm-up excluded):

| Model | Batch 1 | Batch 64 |
|---|---|---|
| A | [NOT YET MEASURED: E1.latency_ms_bs1] | [NOT YET MEASURED: E1.latency_ms_bs64] |
| B | [NOT YET MEASURED: E2.latency_ms_bs1] | [NOT YET MEASURED: E2.latency_ms_bs64] |
| E9 | [NOT YET MEASURED: E9.latency_ms_bs1] | [NOT YET MEASURED: E9.latency_ms_bs64] |
| C | [NOT YET MEASURED: E10.latency_ms_bs1] | [NOT YET MEASURED: E10.latency_ms_bs64] |

**B versus C (H6).** The gap is the finding, not a failure. C starts from ImageNet features that include many cat and dog breeds; B learns from ~$10^4$ images. Possible overlap between ImageNet and Oxford (both partly web/Flickr-sourced) could inflate C's cross-dataset advantage and cannot be checked.

# 12. Robustness Evaluation

Corruptions follow the ImageNet-C idea (Hendrycks & Dietterich, 2019) on our 160×160 test images (Section 7.11). **Synthetic corruptions do not prove real-world robustness.**

| Model | Clean acc | mCA (18 conditions) | RD seen (brightness) | RD unseen | CE rel. A |
|---|---|---|---|---|---|
| E1 A | [NOT YET MEASURED: E1.clean] | [NOT YET MEASURED: E1.mca] | [NOT YET MEASURED: E1.rd_seen] | [NOT YET MEASURED: E1.rd_unseen] | 1.000 |
| E2 B | [NOT YET MEASURED: E2.clean] | [NOT YET MEASURED: E2.mca] | [NOT YET MEASURED: E2.rd_seen] | [NOT YET MEASURED: E2.rd_unseen] | [NOT YET MEASURED: E2.mce_rel_E1] |
| E6 B−Aug | [NOT YET MEASURED: E6.clean] | [NOT YET MEASURED: E6.mca] | [NOT YET MEASURED: E6.rd_seen] | [NOT YET MEASURED: E6.rd_unseen] | [NOT YET MEASURED: E6.mce_rel_E1] |
| E10 C | [NOT YET MEASURED: E10.clean] | [NOT YET MEASURED: E10.mca] | [NOT YET MEASURED: E10.rd_seen] | [NOT YET MEASURED: E10.rd_unseen] | [NOT YET MEASURED: E10.mce_rel_E1] |

Figures: `results/figures/robustness/severity_locked.png` (accuracy vs severity per family, all models) and `severity_exploratory.png`. The per-condition table (accuracy, F1, absolute and relative drop) is in `results/tables/robustness_long.csv`.

**Important caveat for H4 (F1).** Training augmentation shifts brightness *additively* by at most ±20% of the range, while the locked brightness corruptions are *multiplicative* and all lie outside that range. They are therefore "seen family, larger magnitude", not truly seen conditions. The exploratory additive-brightness and contrast families, parameterised exactly like the augmentation with severities inside / at the edge / beyond the training range, show [describe without over-interpretation; exploratory]. Zoom augmentation with bilinear resampling partly smooths images, so "unseen" blur and down-up resize are only approximately unseen.

# 13. OOD Generalization

*Cross-dataset (covariate shift): Oxford-IIIT Pet.*

| Model | Test acc | Oxford acc | Oxford BA | Oxford macro-F1 | Oxford ROC-AUC |
|---|---|---|---|---|---|
| E1 | [NOT YET MEASURED: E1.test.accuracy] | [NOT YET MEASURED: E1.oxford.accuracy] | [NOT YET MEASURED: E1.oxford.balanced_accuracy] | [NOT YET MEASURED: E1.oxford.macro_f1] | [NOT YET MEASURED: E1.oxford.roc_auc] |
| E2 | [NOT YET MEASURED: E2.test.accuracy] | [NOT YET MEASURED: E2.oxford.accuracy] | [NOT YET MEASURED: E2.oxford.balanced_accuracy] | [NOT YET MEASURED: E2.oxford.macro_f1] | [NOT YET MEASURED: E2.oxford.roc_auc] |
| E6 | [NOT YET MEASURED: E6.test.accuracy] | [NOT YET MEASURED: E6.oxford.accuracy] | [NOT YET MEASURED: E6.oxford.balanced_accuracy] | [NOT YET MEASURED: E6.oxford.macro_f1] | [NOT YET MEASURED: E6.oxford.roc_auc] |
| E10 | [NOT YET MEASURED: E10.test.accuracy] | [NOT YET MEASURED: E10.oxford.accuracy] | [NOT YET MEASURED: E10.oxford.balanced_accuracy] | [NOT YET MEASURED: E10.oxford.macro_f1] | [NOT YET MEASURED: E10.oxford.roc_auc] |

Figures: `roc_oxford.png`, `pr_oxford.png` (PR with the prevalence baseline), `confusion_E2_oxford.png`. Per-breed accuracy (exploratory) is in `gradcam_oxford_<run>.csv` (breed column).

Oxford images are mostly well-framed single-animal breed photographs, so the shift may be *mild*, and Oxford could even be easier than Asirra. A smaller drop on Oxford is therefore not by itself evidence of robustness to arbitrary new sources.

*Semantic OOD: in-the-wild non-pet photos.* The model must output cat or dog. The mean max-score on non-pet images was [NOT YET MEASURED: wild.E2.nonpet_mean_max_score]. In-the-wild pet accuracy: [NOT YET MEASURED: wild.E2.accuracy]. A high score on a non-pet image illustrates that the score is not a probability that the image contains a pet.

# 14. Calibration

| Model | Test ECE (raw) | Test ECE (temperature-scaled) | Brier (raw) | NLL (raw) | NLL (scaled) |
|---|---|---|---|---|---|
| E1 | [NOT YET MEASURED: E1.test.ece] | [NOT YET MEASURED: E1.test.ece_ts] | [NOT YET MEASURED: E1.test.brier] | [NOT YET MEASURED: E1.test.nll] | [NOT YET MEASURED: E1.test.nll_ts] |
| E2 | [NOT YET MEASURED: E2.test.ece] | [NOT YET MEASURED: E2.test.ece_ts] | [NOT YET MEASURED: E2.test.brier] | [NOT YET MEASURED: E2.test.nll] | [NOT YET MEASURED: E2.test.nll_ts] |
| E6 | [NOT YET MEASURED: E6.test.ece] | [NOT YET MEASURED: E6.test.ece_ts] | [NOT YET MEASURED: E6.test.brier] | [NOT YET MEASURED: E6.test.nll] | [NOT YET MEASURED: E6.test.nll_ts] |
| E10 | [NOT YET MEASURED: E10.test.ece] | [NOT YET MEASURED: E10.test.ece_ts] | [NOT YET MEASURED: E10.test.brier] | [NOT YET MEASURED: E10.test.nll] | [NOT YET MEASURED: E10.test.nll_ts] |

$T$ is fitted on validation logits only. Reliability diagrams: `reliability_E2_test.png`, `reliability_E10_test.png`. On Oxford (shifted data), ECE is [NOT YET MEASURED: E2.oxford.ece] for B vs [NOT YET MEASURED: E2.test.ece] in-distribution. A temperature fitted in-distribution need not transfer under shift.

# 15. Interpretability

**Qualitative.** `results/figures/interpretability/gradcam_E2_test.png` and `gradcam_E10_test.png` show the most confident correct and wrong test predictions with Grad-CAM for the predicted class. [Describe what the maps highlight. Do not claim the maps prove the model "looks at the animal".]

**Quantitative (Oxford trimaps, true class, chance-corrected).**

| Model | $E - \lvert M\rvert/HW$ (pet+border) | Pointing hit − chance | $E$ − chance (pet only) |
|---|---|---|---|
| B (E2) | [NOT YET MEASURED: E2.gradcam.energy_minus_chance] | [NOT YET MEASURED: E2.gradcam.pointing_minus_chance] | [NOT YET MEASURED: E2.gradcam.energy_minus_chance_petonly] |
| C (E10) | [NOT YET MEASURED: E10.gradcam.energy_minus_chance] | [NOT YET MEASURED: E10.gradcam.pointing_minus_chance] | [NOT YET MEASURED: E10.gradcam.energy_minus_chance_petonly] |

C − B (exploratory): [NOT YET MEASURED: gradcam.energy_minus_chance.E10_minus_E2].

**Limitations.**
1. The maps are coarse: 20×20 for B and 5×5 for C, upsampled. Their difference in resolution confounds the B vs C comparison.
2. Saliency maps are not proof of reasoning (Adebayo et al., 2018). We did not run parameter-randomisation sanity checks ourselves (COULD).
3. High in-mask energy does not exclude shortcut learning (Geirhos et al., 2020): fur texture inside the mask can be a "shortcut" too.

**Error analysis** (`results/figures/evaluation/confident_errors_E2_test.png` with categories in `confident_errors_E2_test.csv`): [counts per category: label noise / multiple animals / occlusion / unusual pose / non-animal / image quality / other]. Inspection only; nothing was removed or relabelled.

# 16. Discussion

For each hypothesis: verdict, then [Literature] expectation, then [Ours] interpretation within the limits of the evidence.

- **H1 (BN).** Verdict [NOT YET MEASURED: H1.verdict]. [Literature] BN is reported to speed up training (Ioffe & Szegedy, 2015), and why it does so is debated (Santurkar et al., 2018). [Ours: interpret with the E3b diagnostic: does the conclusion depend on the LR?]
- **H2 (Dropout, L2).** Verdict [NOT YET MEASURED: H2.verdict]. [Ours: relate E5 to the pre-registered effective-LR mechanism; relate E4 to the single Dropout after GAP; compare best vs last.]
- **H3 (augmentation, cross-dataset).** Verdict [NOT YET MEASURED: H3.verdict]. [Ours: remember Oxford may be a mild shift.]
- **H4 (seen vs unseen corruptions).** Verdict [NOT YET MEASURED: H4.verdict]. [Ours: the "seen" families are larger-magnitude multiplicative versions of an additive augmentation (F1); use the exploratory families only as supporting context.]
- **H5 (depth).** Verdict [NOT YET MEASURED: H5.verdict]. [Ours: depth is confounded with parameters, RF and MACs.]
- **H6 (transfer).** Verdict [NOT YET MEASURED: H6.verdict]. [Ours: the size of the gap; B's value as a small, auditable, from-scratch model; possible pretraining overlap.]

**What a reader should and should not conclude.** Test accuracy on a held-out split of the same source is not real-world reliability: the data has label noise, only one source, possible identity leakage, and no abstention option. Synthetic-corruption robustness is not real-world robustness.

# 17. Limitations

1. Three seeds: approximate CIs; complete separation can never pass Bonferroni; small effects are undetectable.
2. One training source (Asirra/Petfinder) and possible same-animal leakage that pHash cannot detect.
3. Estimated label noise [NOT YET MEASURED: data.audit.noise]; the test set was not cleaned.
4. Hyperparameters were tuned only for B-full (1 seed); ablations are evaluated at B's optimum.
5. Validation is reused for tuning, checkpoint selection and temperature fitting; H1b is evaluated on validation.
6. The corruption protocol is synthetic, small, and does not match the augmentation parameterisation for the "seen" families (F1).
7. Oxford is a mild covariate shift and may overlap with ImageNet (relevant to C).
8. Grad-CAM resolution differs between models; no saliency sanity checks were run.
9. The in-the-wild set is tiny and non-independent.
10. Colab hardware differs across accounts, and GPU training is not bit-exact.

# 18. Conclusion

[Write after the verdict table is final: 4–6 sentences. (1) What we did. (2) Which hypotheses were supported, weakly supported, or not supported. (3) What this means for building small CNNs under a compute budget. (4) The main limitation. (5) One concrete next step, e.g. a cleaner receptive-field ablation or real-world shift data.]

# References

Entries marked `[VERIFY]` must be checked (authors, venue, pages) before submission. "Saravanan et al. (2020)" from the candidate list could not be identified and is not cited (CHANGELOG F22).

- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity checks for saliency maps. *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*.
- Brendel, W., & Bethge, M. (2019). Approximating CNNs with bag-of-local-features models works surprisingly well on ImageNet. *International Conference on Learning Representations (ICLR)*. `[VERIFY]`
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1–3.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37–46.
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation, 10*(7), 1895–1923.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.
- Elson, J., Douceur, J. R., Howell, J., & Saul, J. (2007). Asirra: A CAPTCHA that exploits interest-aligned manual image categorization. *Proceedings of the 14th ACM Conference on Computer and Communications Security (CCS)*, 366–374. `[VERIFY pages]`
- Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence, 2*(11), 665–673.
- Goyal, P., Dollár, P., Girshick, R., Noordhuis, P., Wesolowski, L., Kyrola, A., Tulloch, A., Jia, Y., & He, K. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. *arXiv:1706.02677*.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70, 1321–1330.
- Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology, 143*(1), 29–36.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.
- Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *International Conference on Learning Representations (ICLR)*.
- Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *International Conference on Learning Representations (ICLR)*.
- Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, PMLR 37, 448–456.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*. arXiv:1412.6980.
- Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *Advances in Neural Information Processing Systems 25 (NIPS 2012)*, 1097–1105.
- Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science, 8*(4), 355–362.
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324.
- Li, X., Chen, S., Hu, X., & Yang, J. (2019). Understanding the disharmony between dropout and batch normalization by variance shift. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*. `[VERIFY]`
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *International Conference on Learning Representations (ICLR)*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR)*.
- Luo, W., Li, Y., Urtasun, R., & Zemel, R. (2016). Understanding the effective receptive field in deep convolutional neural networks. *Advances in Neural Information Processing Systems 29 (NIPS 2016)*. `[VERIFY]`
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157.
- Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. *Proceedings of the AAAI Conference on Artificial Intelligence, 29*(1). `[VERIFY]`
- Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). Cats and dogs. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 3498–3505.
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4510–4520.
- Santurkar, S., Tsipras, D., Ilyas, A., & Madry, A. (2018). How does batch normalization help optimization? *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*.
- Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics, 15*(6), 657–680.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
- Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*, Article 60.
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *International Conference on Learning Representations (ICLR)*. arXiv:1409.1556.
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958.
- van Laarhoven, T. (2017). L2 regularization versus batch and weight normalization. *arXiv:1706.05350*.
- Zhang, G., Wang, C., Xu, B., & Grosse, R. (2019). Three mechanisms of weight decay regularization. *International Conference on Learning Representations (ICLR)*. `[VERIFY]`
- Zhang, J., Bargal, S. A., Lin, Z., Brandt, J., Shen, X., & Sclaroff, S. (2018). Top-down neural attention by excitation backprop. *International Journal of Computer Vision, 126*(10), 1084–1102. `[VERIFY volume/pages]`

# Appendix A. CHANGELOG

See `CHANGELOG.md`: pre-registered flags F1–F31 and all post-start changes with their validation evidence.

# Appendix B. Per-seed tables

Paste from `results/tables/metrics_long.csv` (filter `ckpt == best`, `variant == raw`), `e_tau.csv`, `robustness_long.csv`, `gradcam_summary.csv`, and the full `hypothesis_verdicts.md`.

# Appendix C. Team contributions

| Member | Responsibilities | Report sections written |
|---|---|---|
| Member 1 [NAME] | Data acquisition, integrity, dedup, split, label audit, Oxford and in-the-wild sets, mathematical formulation | 5, 6, 7 |
| Member 2 [NAME] | Architecture, training pipeline, tuning, budget, Colab resilience, demo | 8, 9.1–9.3 |
| Member 3 [NAME] | Ablation runs, robustness, cross-dataset evaluation, calibration, statistics, Grad-CAM, figures | 9.4–9.6, 12–15 |
| All | Results, Discussion, Conclusion; every member can explain the full pipeline | 10, 11, 16–18 |

# Appendix D. Reproducibility

Repository `[INSERT URL]` at commit `[INSERT HASH]`; `requirements.txt` + `requirements-lock.txt`; manifest SHA-256 `[NOT YET MEASURED: data.manifest_sha256]`; seeds 1337 (split), 7 (tuning), 42/123/2025 (training). The notebook `notebooks/research_experiments.py` runs top to bottom in a fresh Colab runtime. `QUICK_MODE=True` is a < 10-minute smoke test.
