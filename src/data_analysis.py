"""Exploratory data analysis and the automatically generated data-quality report
(``results/tables/data_quality.md``).

All counts come from the manifest and caches; nothing is assumed. The Keras
example's 23,410 is used only as an external reference for comparison.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import plotting as P
from src.stats import wilson_ci

FUNNEL_ORDER = ["non_image_file", "zero_bytes", "verify_failed", "load_failed",
                "convert_failed", "min_side", "cross_class_duplicate_group"]


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------
def drop_funnel(full: pd.DataFrame) -> pd.DataFrame:
    """Per-class funnel: files -> each drop reason (in order) -> final kept."""
    rows = []
    for cls in C.CLASS_NAMES + ("All",):
        sub = full if cls == "All" else full[full.label_name == cls]
        row = {"class": cls, "files": len(sub)}
        remaining = len(sub)
        for reason in FUNNEL_ORDER:
            n = int((sub.drop_reason == reason).sum())
            row[f"- {reason}"] = n
            remaining -= n
        row["kept"] = int((sub.status == "kept").sum())
        assert row["kept"] == remaining, "funnel does not add up"
        rows.append(row)
    return pd.DataFrame(rows)


def mode_format_table(full: pd.DataFrame) -> pd.DataFrame:
    """Counts of (true format, PIL mode) among decodable files."""
    sub = full[full["format"] != ""]
    return (sub.groupby(["format", "mode"]).size().rename("n").reset_index()
            .sort_values("n", ascending=False))


def _as_bool(s: pd.Series) -> pd.Series:
    """True/False whether the column holds bools or their CSV text ("True",
    "False", "1.0", ...); unknown/empty -> NaN. Re-read CSVs store text."""
    m = {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False}
    return s.astype(str).str.strip().str.lower().map(m)


def keras_comparison(full: pd.DataFrame) -> pd.DataFrame:
    """Our PIL-based funnel vs the Keras example's JFIF rule and TF decoding."""
    img = full[full.status != "excluded"]
    kept_integrity = img.drop_reason.fillna("").isin(["", "cross_class_duplicate_group"])
    jfif, tfd, gray = (_as_bool(img[c]) for c in ("keras_jfif_rule", "tf_decodable",
                                                  "grayscale_source"))
    tf_known = tfd.notna().any()
    # EXIF orientation: missing tag is stored as 1; 0 is an invalid value that
    # exif_transpose ignores, so only 2..8 mean "rotated or mirrored".
    orient = pd.to_numeric(img.exif_orientation, errors="coerce").fillna(1)
    rows = [
        ("Keras example reported valid images (reference)", C.KERAS_EXAMPLE_REFERENCE_COUNT),
        ("Our image files (non-image files excluded)", len(img)),
        ("Pass our PIL integrity rules", int(kept_integrity.sum())),
        ("Pass Keras 'JFIF in first bytes' rule (approximation)", int((jfif == True).sum())),  # noqa: E712
        ("tf.io.decode_image succeeds", int((tfd == True).sum())),  # noqa: E712
        ("PIL-kept but fail JFIF rule", int((kept_integrity & (jfif == False)).sum())),  # noqa: E712
        ("PIL-kept but tf.io.decode_image fails", int((kept_integrity & (tfd == False)).sum())),  # noqa: E712
        ("PIL-dropped but tf.io.decode_image succeeds",
         int((~kept_integrity & (tfd == True)).sum())),  # noqa: E712
        ("EXIF orientation 2-8 (rotated/mirrored, kept)",
         int((kept_integrity & ~orient.isin([0, 1])).sum())),
        ("EXIF orientation 0 (invalid, treated as upright, kept)",
         int((kept_integrity & (orient == 0)).sum())),
        ("Grayscale source (kept)", int((kept_integrity & (gray == True)).sum())),  # noqa: E712
    ]
    out = pd.DataFrame(rows, columns=["quantity", "count"]).astype({"count": object})
    if not tf_known:   # TensorFlow was not available during inspection
        out.loc[out.quantity.str.contains("tf.io"), "count"] = "n/a (TF not available)"
    return out


def plot_sizes(kept: pd.DataFrame) -> list[Path]:
    """Histograms of width, height and aspect ratio per class."""
    paths = []
    for col, xlabel, bins in (("w", "Width (px)", 50), ("h", "Height (px)", 50),
                              ("aspect", "Aspect ratio w/h (unitless)", 60)):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        data = kept.assign(aspect=kept.w / kept.h)
        for k, cls in enumerate(C.CLASS_NAMES):
            ax.hist(data.loc[data.label_name == cls, col], bins=bins, alpha=0.55,
                    color=C.PALETTE[k], label=cls)
        if col == "aspect":
            ax.axvline(1.0, color=C.TEXT_SECONDARY, lw=1, ls="--", label="1:1 (model input)")
        ax.set(title=f"{xlabel.split(' (')[0]} distribution of kept images",
               xlabel=xlabel, ylabel="Number of images")
        ax.legend()
        paths.append(P.save(fig, f"eda_{col}_hist", "eda"))
    return paths


# ---------------------------------------------------------------------------
# Deduplication summary
# ---------------------------------------------------------------------------
def group_stats(grouped: pd.DataFrame, pairs: pd.DataFrame, tau: int) -> pd.DataFrame:
    """Summary statistics of duplicate groups after union-find."""
    sizes = grouped.groupby("group_id").size()
    exact = grouped.groupby("sha256").size()
    cross = grouped[grouped.drop_reason == "cross_class_duplicate_group"]
    rows = [
        ("tau (Hamming, mirror-aware)", tau),
        ("images entering dedup", len(grouped)),
        ("exact duplicate sets (SHA-256, size > 1)", int((exact > 1).sum())),
        ("near-duplicate pairs with d <= tau", int((pairs.d <= tau).sum())),
        ("groups total", len(sizes)),
        ("singleton groups", int((sizes == 1).sum())),
        ("groups of size >= 2", int((sizes >= 2).sum())),
        ("images in groups of size >= 2", int(sizes[sizes >= 2].sum())),
        ("largest group size", int(sizes.max()) if len(sizes) else 0),
        (f"groups larger than {C.LARGE_GROUP_INSPECT} (inspect for chaining)",
         int((sizes > C.LARGE_GROUP_INSPECT).sum())),
        ("cross-class groups dropped", int(cross.group_id.nunique())),
        ("images dropped in cross-class groups", len(cross)),
    ]
    return pd.DataFrame(rows, columns=["quantity", "value"])


# ---------------------------------------------------------------------------
# Label audit (measurement only; nothing is relabelled or removed)
# ---------------------------------------------------------------------------
def make_label_audit_sheets(manifest: pd.DataFrame, raw_root: Path | None = None) -> Path:
    """Sample 100 kept images per folder, render numbered contact sheets, and
    write one blank CSV per rater (raters must work independently).
    """
    from src.data_preprocessing import preprocess
    raw_root = Path(raw_root or C.RAW_DIR)
    kept = manifest[manifest.status == "kept"]
    parts = [kept[kept.label == lab].sample(
        n=min(C.LABEL_AUDIT_PER_CLASS, int((kept.label == lab).sum())),
        random_state=C.LABEL_AUDIT_SEED) for lab in (0, 1)]
    sample = pd.concat(parts).sample(frac=1.0, random_state=C.LABEL_AUDIT_SEED)
    sample = sample.reset_index(drop=True)
    sample.insert(0, "audit_id", np.arange(len(sample)))
    out = C.TAB_DIR / "label_audit"
    out.mkdir(parents=True, exist_ok=True)
    # Raters see only the audit id (rel_path contains the folder = the label).
    sheet = sample[["audit_id"]].assign(rating="")
    for r in (1, 2):
        path = out / f"rater{r}.csv"
        if not path.exists():
            sheet.to_csv(path, index=False)
    sample[["audit_id", "rel_path", "label"]].to_csv(out / "key_do_not_open_before_rating.csv",
                                                     index=False)
    per = 25
    for s in range(0, len(sample), per):
        chunk = sample.iloc[s:s + per]
        fig, axes = plt.subplots(5, 5, figsize=(12, 12))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, row in zip(axes.ravel(), chunk.itertuples()):
            ax.imshow(preprocess(raw_root / row.rel_path, 128))
            ax.set_title(f"#{row.audit_id}", fontsize=9)
        fig.suptitle("Label audit sheet (rate: Cat / Dog / Both / Neither / Unclear; "
                     "folder label hidden)")
        P.save(fig, f"label_audit_sheet_{s // per:02d}", "label_audit")
    return out


def summarize_label_audit() -> tuple[pd.DataFrame, dict]:
    """Cohen's kappa, agreement, and noise rates with Wilson CIs.

    Definitions (pre-registered):
      consensus   = the rating when both raters agree, else 'Disagree'.
      noisy       = consensus is the OPPOSITE class or 'Neither'.
      ambiguous   = consensus 'Both' (reported separately, not counted as noise).
      denominator = images with a consensus other than 'Unclear'.
    """
    from sklearn.metrics import cohen_kappa_score
    out = C.TAB_DIR / "label_audit"
    r1 = pd.read_csv(out / "rater1.csv")
    r2 = pd.read_csv(out / "rater2.csv")
    key = pd.read_csv(out / "key_do_not_open_before_rating.csv")
    df = key.merge(r1[["audit_id", "rating"]].rename(columns={"rating": "r1"}), on="audit_id")
    df = df.merge(r2[["audit_id", "rating"]].rename(columns={"rating": "r2"}), on="audit_id")
    if df[["r1", "r2"]].isna().any().any():
        raise ValueError("Both raters must rate every image.")
    valid = set(C.LABEL_AUDIT_CATEGORIES)
    if not (set(df.r1) | set(df.r2)) <= valid:
        raise ValueError(f"Ratings must be one of {sorted(valid)}")
    kappa = cohen_kappa_score(df.r1, df.r2, labels=list(C.LABEL_AUDIT_CATEGORIES))
    df["consensus"] = np.where(df.r1 == df.r2, df.r1, "Disagree")
    folder = df.label.map({0: "Cat", 1: "Dog"})
    opposite = df.label.map({0: "Dog", 1: "Cat"})
    base = df[~df.consensus.isin(["Unclear", "Disagree"])]
    n = len(base)
    noisy = int(((base.consensus == opposite[base.index]) | (base.consensus == "Neither")).sum())
    both = int((base.consensus == "Both").sum())
    correct = int((base.consensus == folder[base.index]).sum())
    summary = dict(n_rated=len(df), kappa=float(kappa),
                   raw_agreement=float((df.r1 == df.r2).mean()),
                   n_disagree=int((df.consensus == "Disagree").sum()),
                   n_unclear=int((df.consensus == "Unclear").sum()),
                   n_denominator=n, n_correct=correct, n_noisy=noisy, n_both=both,
                   noise_rate=noisy / n if n else float("nan"),
                   noise_ci95=wilson_ci(noisy, n) if n else (np.nan, np.nan),
                   both_rate=both / n if n else float("nan"))
    df.to_csv(out / "label_audit_merged.csv", index=False)
    return df, summary


# ---------------------------------------------------------------------------
# Shortcut check: can metadata alone predict the label?
# ---------------------------------------------------------------------------
def shortcut_check(manifest: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """5-fold grouped CV logistic regression on metadata features (train only)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr = manifest[(manifest.status == "kept") & (manifest.split == "train")].copy()
    feats = pd.DataFrame({
        "w": tr.w.astype(float), "h": tr.h.astype(float),
        "aspect": tr.w.astype(float) / tr.h.astype(float),
        "log_bytes": np.log(tr.size_bytes.astype(float)),
        "grayscale_source": tr.grayscale_source.astype(str).str.lower().eq("true").astype(float),
    })
    y = tr.label.values
    cv = StratifiedGroupKFold(n_splits=C.SHORTCUT_CV_FOLDS, shuffle=True,
                              random_state=C.SPLIT_SEED)
    aucs = []
    for tr_idx, te_idx in cv.split(feats, y, tr.group_id.values):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(feats.iloc[tr_idx], y[tr_idx])
        aucs.append(roc_auc_score(y[te_idx], clf.predict_proba(feats.iloc[te_idx])[:, 1]))
    uni = []
    for col in feats.columns:
        a = roc_auc_score(y, feats[col]) if feats[col].nunique() > 1 else 0.5
        uni.append(dict(feature=col, univariate_auc=a, direction_free_auc=max(a, 1 - a)))
    return (dict(cv_auc_mean=float(np.mean(aucs)), cv_auc_std=float(np.std(aucs, ddof=1)),
                 fold_aucs=[float(a) for a in aucs]), pd.DataFrame(uni))


# ---------------------------------------------------------------------------
# Split, samples, pixels, external sets
# ---------------------------------------------------------------------------
def split_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Counts and class ratio per split."""
    act = manifest[manifest.status == "kept"]
    t = act.pivot_table(index="split", columns="label", values="rel_path",
                        aggfunc="count", fill_value=0)
    t.columns = [C.CLASS_NAMES[c] for c in t.columns]
    t["total"] = t.sum(axis=1)
    t["dog_ratio"] = t["Dog"] / t["total"]
    t["share_of_kept"] = t["total"] / t["total"].sum()
    t["groups"] = act.groupby("split")["group_id"].nunique()
    return t.reindex(["train", "val", "test"]).reset_index()


def sample_grid(X: np.ndarray, y: np.ndarray, name: str, n_per_class: int = 8,
                seed: int = 0) -> Path:
    """Grid of random images per class from a cached split."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, n_per_class, figsize=(1.6 * n_per_class, 3.6))
    for r, lab in enumerate((0, 1)):
        idx = np.flatnonzero(y == lab)
        pick = rng.choice(idx, size=min(n_per_class, len(idx)), replace=False)
        for c in range(n_per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(pick):
                ax.imshow(X[pick[c]])
        axes[r, 0].set_title(C.CLASS_NAMES[lab], loc="left", fontsize=10)
    fig.suptitle(f"Random samples per class ({name}, after preprocess v1, 160x160)")
    return P.save(fig, f"samples_{name}", "eda")


def pixel_histograms(X: np.ndarray, y: np.ndarray, max_images: int = 2000,
                     seed: int = 0) -> tuple[Path, pd.DataFrame]:
    """Per-channel intensity histograms (training subsample) + channel stats."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(max_images, len(X)), replace=False)
    sub, ys = np.asarray(X[np.sort(idx)]), y[np.sort(idx)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    stats = []
    for ax, lab in zip(axes, (0, 1)):
        part = sub[ys == lab]
        for ch, (name, col) in enumerate(zip("RGB", ("#ec4647", "#008a17", "#257de0"))):
            vals = part[..., ch].ravel()
            ax.hist(vals, bins=64, range=(0, 255), histtype="step", color=col,
                    label=name, density=True)
            stats.append(dict(cls=C.CLASS_NAMES[lab], channel=name,
                              mean=float(vals.mean()), std=float(vals.std())))
        ax.set(title=f"{C.CLASS_NAMES[lab]}: per-channel intensity",
               xlabel="Pixel intensity (0-255)", ylabel="Density")
        ax.legend()
    return P.save(fig, "pixel_histograms", "eda"), pd.DataFrame(stats)


def oxford_summary(index_full: pd.DataFrame, masks: np.ndarray | None = None) -> dict:
    """Counts, class balance, breed table and a trimap sanity statistic.

    Sanity statistic: share of image-border pixels per trimap value. If the
    encoding is {1 pet, 2 background, 3 border}, value 2 should dominate the
    image border. Visual check: ``oxford_mask_grid``.
    """
    kept = index_full[index_full.status == "kept"]
    out = dict(
        n_total=len(index_full), n_dropped_duplicates=int((index_full.status != "kept").sum()),
        n_kept=len(kept), n_cat=int((kept.label == 0).sum()), n_dog=int((kept.label == 1).sum()),
        n_mask_shape_mismatch=int((~index_full.mask_shape_ok.astype(bool)).sum()),
        n_exif_rotated=int((index_full.exif_orientation.fillna(1) != 1).sum()),
        breeds=kept.groupby(["breed", "species"]).size().rename("n").reset_index(),
    )
    if masks is not None and len(masks):
        edge = np.concatenate([masks[:, 0, :], masks[:, -1, :], masks[:, :, 0],
                               masks[:, :, -1]], axis=1).ravel()
        out["border_pixel_share"] = {int(v): float((edge == v).mean()) for v in (1, 2, 3)}
    return out


def oxford_mask_grid(X: np.ndarray, M: np.ndarray, n: int = 8, seed: int = 0) -> Path:
    """Images next to their trimaps (visual verification of the encoding)."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(X), size=min(n, len(X)), replace=False)
    fig, axes = plt.subplots(2, len(pick), figsize=(1.8 * len(pick), 3.8))
    cmap = matplotlib_listed()
    for c, k in enumerate(pick):
        axes[0, c].imshow(X[k])
        axes[1, c].imshow(M[k], cmap=cmap, vmin=1, vmax=3, interpolation="nearest")
        axes[0, c].axis("off")
        axes[1, c].axis("off")
    axes[1, 0].set_title("trimap: 1 pet / 2 bg / 3 border", loc="left", fontsize=8)
    fig.suptitle("Oxford-IIIT Pet: images and resized trimaps (NEAREST)")
    return P.save(fig, "oxford_trimap_check", "eda")


def matplotlib_listed():
    """Three-step colormap for trimap values 1/2/3 (pet / background / border)."""
    from matplotlib.colors import ListedColormap
    return ListedColormap([C.PALETTE[1], "#d9d9d9", C.PALETTE[0]])


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------
def write_data_quality_report(sections: dict) -> Path:
    """Assemble ``results/tables/data_quality.md`` from computed sections.

    ``sections`` maps a heading to either a DataFrame, a dict, a string, or a
    Path to a figure (rendered as an image link).
    """
    lines = ["# Data quality report", "",
             f"Generated automatically. preprocess={C.PREPROCESS_VERSION}, "
             f"img_size={C.IMG_SIZE}, QUICK_MODE={C.QUICK_MODE}.", ""]
    for heading, content in sections.items():
        lines += [f"## {heading}", ""]
        items = content if isinstance(content, list) else [content]
        for item in items:
            if isinstance(item, pd.DataFrame):
                lines.append(P.md_table(item))
            elif isinstance(item, Path):
                rel = item.relative_to(C.RESULTS_DIR) if C.RESULTS_DIR in item.parents else item
                lines.append(f"![{item.stem}](../{Path(rel).as_posix()})")
            elif isinstance(item, dict):
                for k, v in item.items():
                    if isinstance(v, pd.DataFrame):
                        lines += [f"**{k}**", "", P.md_table(v)]
                    else:
                        lines.append(f"- **{k}**: {v}")
            else:
                lines.append(str(item))
            lines.append("")
    path = C.TAB_DIR / "data_quality.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
