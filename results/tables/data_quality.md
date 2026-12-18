# Data quality report

Generated automatically. preprocess=v1, img_size=160, QUICK_MODE=False.

## Drop funnel per class

| class | files | - non_image_file | - zero_bytes | - verify_failed | - load_failed | - convert_failed | - min_side | - cross_class_duplicate_group | kept |
|---|---|---|---|---|---|---|---|---|---|
| Cat | 12501 | 1 | 1 | 0 | 0 | 0 | 1 | 2 | 12496 |
| Dog | 12501 | 1 | 1 | 0 | 0 | 0 | 0 | 4 | 12495 |
| All | 25002 | 2 | 2 | 0 | 0 | 0 | 1 | 6 | 24991 |

## True format and PIL mode

| format | mode | n |
|---|---|---|
| JPEG | RGB | 24761 |
| BMP | RGB | 168 |
| GIF | P | 51 |
| BMP | P | 5 |
| JPEG | L | 5 |
| JPEG | CMYK | 3 |
| PNG | RGBA | 2 |
| PNG | P | 1 |
| PNG | RGB | 1 |
| PSD | RGB | 1 |

## Comparison with the Keras example (reference 23,410)

| quantity | count |
|---|---|
| Keras example reported valid images (reference) | 23410 |
| Our image files (non-image files excluded) | 25000 |
| Pass our PIL integrity rules | 24997 |
| Pass Keras 'JFIF in first bytes' rule (approximation) | 0 |
| tf.io.decode_image succeeds | 0 |
| PIL-kept but fail JFIF rule | 0 |
| PIL-kept but tf.io.decode_image fails | 0 |
| PIL-dropped but tf.io.decode_image succeeds | 0 |
| EXIF orientation != 1 (kept) | 24997 |
| Grayscale source (kept) | 0 |

## Image size and aspect ratio

![eda_w_hist](../figures/eda/eda_w_hist.png)

![eda_h_hist](../figures/eda/eda_h_hist.png)

![eda_aspect_hist](../figures/eda/eda_aspect_hist.png)

## Deduplication inspection (per distance)

| d | n_inspected | precision | within_tau |
|---|---|---|---|
| 0 | 20 | 1.0000 | True |
| 8 | 20 | 0.0000 | False |
| 10 | 20 | 0.0000 | False |
| 12 | 20 | 0.0000 | False |

## Duplicate groups

| quantity | value |
|---|---|
| tau (Hamming, mirror-aware) | 0 |
| images entering dedup | 24997 |
| exact duplicate sets (SHA-256, size > 1) | 28 |
| near-duplicate pairs with d <= tau | 39 |
| groups total | 24961 |
| singleton groups | 24927 |
| groups of size >= 2 | 34 |
| images in groups of size >= 2 | 70 |
| largest group size | 4 |
| groups larger than 20 (inspect for chaining) | 0 |
| cross-class groups dropped | 2 |
| images dropped in cross-class groups | 6 |

## Split

| split | Cat | Dog | total | dog_ratio | share_of_kept | groups |
|---|---|---|---|---|---|---|
| train | 8746 | 8745 | 17491 | 0.5000 | 0.6999 | 17471 |
| val | 1875 | 1875 | 3750 | 0.5000 | 0.1501 | 3744 |
| test | 1875 | 1875 | 3750 | 0.5000 | 0.1501 | 3744 |

| check | passed | detail |
|---|---|---|
| no group_id in two splits | True | 0 groups violate |
| no SHA-256 in two splits | True | 0 hashes violate |
| dog ratio train within +-1.0% of overall | True | train=0.5000 overall=0.5000 |
| dog ratio val within +-1.0% of overall | True | val=0.5000 overall=0.5000 |
| dog ratio test within +-1.0% of overall | True | test=0.5000 overall=0.5000 |
| row counts match | True | kept=24991 assigned=24991 |

## Sample grid

![samples_train](../figures/eda/samples_train.png)

## Per-channel pixel intensity

![pixel_histograms](../figures/eda/pixel_histograms.png)

| cls | channel | mean | std |
|---|---|---|---|
| Cat | R | 123.9634 | 66.8854 |
| Cat | G | 115.2995 | 65.9753 |
| Cat | B | 107.0935 | 66.8990 |
| Dog | R | 125.0743 | 64.6899 |
| Dog | G | 117.9800 | 62.4382 |
| Dog | B | 106.2118 | 63.4930 |

## Metadata shortcut check (logistic regression, grouped 5-fold CV)

- **cv_auc_mean**: 0.6091150119551169
- **cv_auc_std**: 0.007608729062149456
- **fold_aucs**: [0.6182656211712816, 0.6156555685990295, 0.6077709683651624, 0.6023489367934172, 0.6015339648466934]

| feature | univariate_auc | direction_free_auc |
|---|---|---|
| w | 0.4642 | 0.5358 |
| h | 0.5215 | 0.5215 |
| aspect | 0.4403 | 0.5597 |
| log_bytes | 0.5974 | 0.5974 |
| grayscale_source | 0.4997 | 0.5003 |

## Label audit

[NOT YET MEASURED] (Both raters must rate every image.)

## Oxford-IIIT Pet

- **n_total**: 7349
- **n_dropped_duplicates**: 0
- **n_kept**: 7349
- **n_cat**: 2371
- **n_dog**: 4978
- **n_mask_shape_mismatch**: 0
- **n_exif_rotated**: 4
**breeds**

| breed | species | n |
|---|---|---|
| Abyssinian | cat | 198 |
| Bengal | cat | 200 |
| Birman | cat | 200 |
| Bombay | cat | 184 |
| British_Shorthair | cat | 200 |
| Egyptian_Mau | cat | 190 |
| Maine_Coon | cat | 200 |
| Persian | cat | 200 |
| Ragdoll | cat | 200 |
| Russian_Blue | cat | 200 |
| Siamese | cat | 199 |
| Sphynx | cat | 200 |
| american_bulldog | dog | 200 |
| american_pit_bull_terrier | dog | 200 |
| basset_hound | dog | 200 |
| beagle | dog | 200 |
| boxer | dog | 199 |
| chihuahua | dog | 200 |
| english_cocker_spaniel | dog | 196 |
| english_setter | dog | 200 |
| german_shorthaired | dog | 200 |
| great_pyrenees | dog | 200 |
| havanese | dog | 200 |
| japanese_chin | dog | 200 |
| keeshond | dog | 199 |
| leonberger | dog | 200 |
| miniature_pinscher | dog | 200 |
| newfoundland | dog | 196 |
| pomeranian | dog | 200 |
| pug | dog | 200 |
| saint_bernard | dog | 200 |
| samoyed | dog | 200 |
| scottish_terrier | dog | 199 |
| shiba_inu | dog | 200 |
| staffordshire_bull_terrier | dog | 189 |
| wheaten_terrier | dog | 200 |
| yorkshire_terrier | dog | 200 |
- **border_pixel_share**: {1: 0.05601931385222479, 2: 0.8837537420057151, 3: 0.060226944142060146}

![oxford_trimap_check](../figures/eda/oxford_trimap_check.png)

## In-the-wild set

[NOT YET MEASURED] (set not collected yet)
