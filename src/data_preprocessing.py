"""Data acquisition, integrity filtering, canonical preprocessing, deduplication,
leakage-safe splitting, array caches, and the two external evaluation sets.

Pipeline (each step is a function called from the notebook):

1. ``download_asirra``            canonical zip on Drive (+ SHA-256) -> local extract
2. ``inspect_all``                integrity funnel + metadata + pHash (PIL decoder)
3. ``near_duplicate_pairs``       brute-force Hamming distances (with mirrors)
4. ``dedup_inspection_sample``    human inspection table -> ``choose_dedup_tau``
5. ``assign_groups``              SHA-256 + pHash union-find -> group_id
6. ``make_split``/``assert_split`` StratifiedGroupKFold -> train/val/test
7. ``write_manifest``             data/splits/manifest_v1.csv (+ SHA-256)
8. ``build_cache``                X_{split}.npy uint8 N x 160 x 160 x 3
9. ``build_oxford_cache``         Oxford-IIIT Pet (evaluation only) + cross-dedup
10. ``prepare_in_the_wild``       team photos -> EXIF-stripped JPEG + hash list

``preprocess()`` is the single source of truth used by training, evaluation,
robustness, interpretability, and the demo.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageOps

from src import config as C

# Truncated files must FAIL to load (integrity rule), never be silently padded.
ImageFile.LOAD_TRUNCATED_IMAGES = False

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".heic", ".heif")
GRAY_MODES = {"1", "L", "LA", "I", "I;16", "I;16B", "I;16L", "I;16N", "F"}
_EXIF_ORIENTATION_TAG = 0x0112
_ORIENTATION_TO_METHOD = {
    2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


# ===========================================================================
# Hashing helpers
# ===========================================================================
def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 of a bytes object."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Return the hex SHA-256 of a file, streamed in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def enable_heic() -> bool:
    """Register the HEIC/HEIF opener for PIL if pillow-heif is installed."""
    try:
        import pillow_heif  # type: ignore
        pillow_heif.register_heif_opener()
        return True
    except ImportError:
        return False


# ===========================================================================
# preprocess() v1 -- the single source of truth
# ===========================================================================
def _open_pil(source) -> Image.Image:
    if isinstance(source, Image.Image):
        return source
    if isinstance(source, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(source)))
    if isinstance(source, (str, Path)):
        return Image.open(Path(source))
    raise TypeError(f"Unsupported image source type: {type(source)!r}")


def _high_bit_depth_to_l(img: Image.Image) -> Image.Image:
    """Map 16/32-bit integer or float grayscale to 8-bit 'L'."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.max(initial=0) > 255:
        arr = arr / 257.0
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "L")


def _composite_to_rgb(img: Image.Image) -> Image.Image:
    """Composite transparency on white, then convert to RGB."""
    if img.mode == "P" and "transparency" in img.info:
        img = img.convert("RGBA")
    if img.mode in ("PA", "LA", "RGBa", "La"):
        img = img.convert("RGBA")
    if img.mode == "RGBA":
        background = Image.new("RGBA", img.size, C.BACKGROUND_RGB + (255,))
        img = Image.alpha_composite(background, img)
    if img.mode.startswith("I") or img.mode == "F":
        img = _high_bit_depth_to_l(img)
    return img.convert("RGB") if img.mode != "RGB" else img


def _array_to_pil(arr: np.ndarray) -> Image.Image:
    """Arrays (e.g. from TFDS) enter preprocess v1 at the resize step."""
    if arr.dtype != np.uint8:
        raise ValueError(f"Array input must be uint8, got {arr.dtype}")
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim == 2:
        return Image.fromarray(arr, "L").convert("RGB")
    if arr.ndim == 3 and arr.shape[-1] == 4:
        return _composite_to_rgb(Image.fromarray(arr, "RGBA"))
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return Image.fromarray(arr, "RGB")
    raise ValueError(f"Unsupported array shape {arr.shape}")


def canonical_image(source) -> Image.Image:
    """Steps 1-5 of preprocess v1 (everything except the resize).

    bytes/path/PIL -> PIL -> exif_transpose -> first frame -> transparency
    composited on white -> RGB. The canonical image is also what pHash sees.
    """
    if isinstance(source, np.ndarray):
        return _array_to_pil(source)
    img = _open_pil(source)
    img = ImageOps.exif_transpose(img)          # freshly opened -> frame 0
    if getattr(img, "n_frames", 1) > 1:
        img.seek(0)
    img.load()
    return _composite_to_rgb(img)


def preprocess(source, size: int | None = None) -> np.ndarray:
    """Canonical preprocessing v1 (``C.PREPROCESS_VERSION``).

    Args:
        source: raw bytes, a file path, a PIL image, or a uint8 array
            (arrays skip decoding/EXIF and enter at the resize step).
        size: output side length; defaults to ``C.IMG_SIZE``.

    Returns:
        uint8 array of shape (size, size, 3), RGB, values 0-255. Rescaling to
        [0, 1] happens *inside* the model, so this is also the demo's input.
    """
    size = size or C.IMG_SIZE
    img = canonical_image(source)
    img = img.resize((size, size), Image.Resampling.BILINEAR)   # stretch
    out = np.asarray(img, dtype=np.uint8)
    if out.shape != (size, size, 3):
        raise AssertionError(f"preprocess produced {out.shape}")
    return out


def resize_mask(mask: np.ndarray, orientation: int | None = None,
                size: int | None = None) -> np.ndarray:
    """Resize a trimap with NEAREST, after applying the image's EXIF transpose.

    The same stretch policy as ``preprocess`` keeps mask and image aligned.
    """
    size = size or C.IMG_SIZE
    m = Image.fromarray(np.asarray(mask).squeeze().astype(np.uint8), "L")
    if orientation in _ORIENTATION_TO_METHOD:
        m = m.transpose(_ORIENTATION_TO_METHOD[orientation])
    return np.asarray(m.resize((size, size), Image.Resampling.NEAREST), np.uint8)


# ===========================================================================
# 1. Download
# ===========================================================================
def download_asirra(force_extract: bool = False) -> Path:
    """Fetch the canonical zip to Drive (once), verify SHA-256, extract locally.

    Returns the local root that contains ``PetImages/``.
    """
    src_dir = C.DRIVE_ROOT / "source"
    src_dir.mkdir(parents=True, exist_ok=True)
    zip_path = src_dir / C.ASIRRA_ZIP_NAME
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".part")
        req = urllib.request.Request(C.ASIRRA_URL,
                                     headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 22)
        tmp.rename(zip_path)
    digest = sha256_file(zip_path)
    print(f"[download] {zip_path.name} sha256={digest}")
    if C.ASIRRA_ZIP_SHA256 is None:
        print("[download] ASIRRA_ZIP_SHA256 is not set: paste the value above "
              "into config.py so later downloads are verified.")
    elif digest != C.ASIRRA_ZIP_SHA256:
        raise RuntimeError("Zip SHA-256 mismatch: the source changed. Stop and "
                           "document before continuing.")
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    # A marker records WHAT was extracted: a QUICK subset must never be mistaken
    # for the full archive (and vice versa) just because PetImages/ exists.
    marker = C.RAW_DIR / (".extracted_quick" if C.QUICK_MODE else ".extracted_full")
    other = C.RAW_DIR / (".extracted_full" if C.QUICK_MODE else ".extracted_quick")
    full_done = (C.RAW_DIR / ".extracted_full").exists()
    if force_extract or not (marker.exists() or (C.QUICK_MODE and full_done)):
        if (C.RAW_DIR / "PetImages").exists():
            shutil.rmtree(C.RAW_DIR / "PetImages")   # partial/unknown extraction
        with zipfile.ZipFile(zip_path) as z:
            members = z.namelist()
            if C.QUICK_MODE:   # smoke test: only the numerically first files per class
                limit = int(C.QUICK_FILES_PER_CLASS * 1.2)
                members = [m for m in members if not Path(m).stem.isdigit()
                           or int(Path(m).stem) < limit]
            print(f"[download] extracting {len(members)} archive members ...")
            z.extractall(C.RAW_DIR, members=members)
        other.unlink(missing_ok=True)
        marker.write_text(f"{len(members)} members\n")
    return C.RAW_DIR


def materialize_tfds_cats_vs_dogs() -> Path:
    """Fallback source: write TFDS ``cats_vs_dogs`` raw bytes to PetImages/.

    Document its use in the report: the TFDS builder already skips files it
    cannot decode, so the drop funnel is not comparable to the zip's.
    """
    import tensorflow_datasets as tfds  # noqa: WPS433 (optional dependency)
    ds = tfds.load("cats_vs_dogs", split="train",
                   decoders={"image": tfds.decode.SkipDecoding()})
    root = C.RAW_DIR / "PetImages"
    for i, ex in enumerate(tfds.as_numpy(ds)):
        cls = C.CLASS_NAMES[int(ex["label"])]
        name = ex.get("image/filename", f"{i}.jpg")
        name = Path(name.decode() if isinstance(name, bytes) else str(name)).name
        out = root / cls / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(ex["image"])
    return C.RAW_DIR


# ===========================================================================
# 2. Integrity inspection (PIL is the canonical decoder)
# ===========================================================================
def list_raw_files(raw_root: Path | None = None) -> list[tuple[Path, str]]:
    """List every file in PetImages/{Cat,Dog}, sorted numerically by name."""
    pet = Path(raw_root or C.RAW_DIR) / "PetImages"

    def key(p: Path):
        return (0, int(p.stem)) if p.stem.isdigit() else (1, p.name)

    files: list[tuple[Path, str]] = []
    for cls in C.CLASS_NAMES:
        paths = sorted((p for p in (pet / cls).iterdir() if p.is_file()), key=key)
        if C.QUICK_MODE:
            paths = paths[: C.QUICK_FILES_PER_CLASS]
        files.extend((p, cls) for p in paths)
    return files


def _tf_decodable(data: bytes) -> bool | None:
    try:
        import tensorflow as tf
    except ImportError:
        return None
    try:
        tf.io.decode_image(data, channels=3, expand_animations=False)
        return True
    except Exception:  # noqa: BLE001 -- any decode error counts
        return False


def _phash_int(img: Image.Image) -> tuple[str, str]:
    import imagehash
    h = imagehash.phash(img, hash_size=C.PHASH_SIZE)
    m = imagehash.phash(ImageOps.mirror(img), hash_size=C.PHASH_SIZE)
    return str(h), str(m)


def inspect_file(path: Path, label_name: str, raw_root: Path,
                 with_tf: bool = True, with_hash: bool = True) -> dict:
    """Run the integrity funnel on one file and collect its metadata.

    Drop order (first failing rule wins): non-image file -> zero bytes ->
    ``verify()`` fails -> ``load()`` fails (truncation not tolerated) ->
    conversion fails -> min side < ``C.MIN_SIDE``.
    """
    rec = dict(rel_path=path.relative_to(raw_root).as_posix(),
               label=C.LABEL_OF[label_name], label_name=label_name,
               size_bytes=None, sha256="", format="", mode="", w=np.nan,
               h=np.nan, exif_orientation=np.nan, n_frames=np.nan,
               grayscale_source=np.nan, keras_jfif_rule=np.nan,
               tf_decodable=np.nan, phash="", phash_mirror="",
               status="kept", drop_reason="")

    def drop(reason: str) -> dict:
        rec.update(status="dropped", drop_reason=reason)
        return rec

    if path.name in C.NON_IMAGE_NAMES or path.suffix.lower() not in IMAGE_SUFFIXES:
        rec.update(status="excluded", drop_reason="non_image_file")
        return rec
    data = path.read_bytes()
    rec["size_bytes"] = len(data)
    rec["sha256"] = sha256_bytes(data)
    rec["keras_jfif_rule"] = b"JFIF" in data[:10]   # report-only comparison
    if with_tf:
        rec["tf_decodable"] = _tf_decodable(data)
    if len(data) == 0:
        return drop("zero_bytes")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Exception:  # noqa: BLE001
        return drop("verify_failed")
    try:
        img = Image.open(io.BytesIO(data))
        rec["format"], rec["mode"] = img.format or "", img.mode
        rec["n_frames"] = getattr(img, "n_frames", 1)
        rec["exif_orientation"] = img.getexif().get(_EXIF_ORIENTATION_TAG, 1)
        img.load()
    except Exception:  # noqa: BLE001
        return drop("load_failed")
    try:
        canon = canonical_image(img)
    except Exception:  # noqa: BLE001
        return drop("convert_failed")
    rec["w"], rec["h"] = canon.size
    arr = np.asarray(canon)
    rec["grayscale_source"] = bool(
        rec["mode"] in GRAY_MODES
        or (np.array_equal(arr[..., 0], arr[..., 1])
            and np.array_equal(arr[..., 1], arr[..., 2])))
    if min(canon.size) < C.MIN_SIDE:
        return drop("min_side")
    if with_hash:
        rec["phash"], rec["phash_mirror"] = _phash_int(canon)
    return rec


def inspect_all(files: Sequence[tuple[Path, str]], raw_root: Path | None = None,
                with_tf: bool | None = None) -> pd.DataFrame:
    """Inspect all files in parallel threads; returns one row per file."""
    raw_root = Path(raw_root or C.RAW_DIR)
    if with_tf is None:
        try:
            import tensorflow  # noqa: F401
            with_tf = True
        except ImportError:
            with_tf = False
    with ThreadPoolExecutor(C.IO_WORKERS) as ex:
        rows = list(ex.map(lambda f: inspect_file(f[0], f[1], raw_root, with_tf),
                           files))
    return pd.DataFrame(rows)


# ===========================================================================
# 3-5. Deduplication
# ===========================================================================
def hex_to_u64(hex_strings: Iterable[str]) -> np.ndarray:
    """Convert 16-char hex pHash strings to a uint64 array."""
    return np.array([int(s, 16) for s in hex_strings], dtype=np.uint64)


_POP_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x: np.ndarray) -> np.ndarray:
    """Population count of a uint64 array (``np.bitwise_count`` if available)."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.uint8)
    b = np.ascontiguousarray(x).view(np.uint8).reshape(*x.shape, 8)
    return _POP_LUT[b].sum(axis=-1, dtype=np.uint8)


def near_duplicate_pairs(h: np.ndarray, m: np.ndarray, max_d: int,
                         h2: np.ndarray | None = None,
                         m2: np.ndarray | None = None) -> pd.DataFrame:
    """All pairs with mirror-aware Hamming distance <= ``max_d``.

    distance(i, j) = min(d(h_i, h_j), d(h_i, m_j), d(m_i, h_j)), where m is the
    hash of the horizontally mirrored image. Within one set (h2 is None) only
    pairs i < j are returned; across sets, i indexes the first set.
    """
    within = h2 is None
    if within:
        h2, m2 = h, m
    rows_i, rows_j, rows_d = [], [], []
    for start in range(0, len(h), C.HAMMING_CHUNK):
        a, am = h[start:start + C.HAMMING_CHUNK, None], m[start:start + C.HAMMING_CHUNK, None]
        d = np.minimum(popcount64(a ^ h2[None, :]), popcount64(a ^ m2[None, :]))
        d = np.minimum(d, popcount64(am ^ h2[None, :]))
        ii, jj = np.nonzero(d <= max_d)
        ii = ii + start
        if within:
            keep = jj > ii
            ii, jj = ii[keep], jj[keep]
        rows_i.append(ii)
        rows_j.append(jj)
        rows_d.append(d[ii - start, jj])
    cat = (lambda xs: np.concatenate(xs) if xs else np.array([], int))
    return pd.DataFrame({"i": cat(rows_i), "j": cat(rows_j),
                         "d": cat(rows_d).astype(int)})


def dedup_inspection_sample(kept: pd.DataFrame, pairs: pd.DataFrame,
                            raw_root: Path | None = None,
                            out_csv: Path | None = None) -> pd.DataFrame:
    """Sample up to ``C.DEDUP_PAIRS_PER_DISTANCE`` pairs per distance 0..12,
    save side-by-side figures and a CSV with an empty ``is_true_duplicate``
    column for the human raters (1 = same photo / near-duplicate, 0 = not).
    """
    import matplotlib.pyplot as plt
    raw_root = Path(raw_root or C.RAW_DIR)
    out_csv = Path(out_csv or C.TAB_DIR / "dedup_inspection.csv")
    fig_dir = C.FIG_DIR / "dedup_inspection"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.DEDUP_INSPECT_SEED)
    sample = []
    offset = 0   # CSV data-row offset: titles show the CSV LINE number (header = line 1)
    for d in range(C.DEDUP_INSPECT_MAX_DISTANCE + 1):
        sub = pairs[pairs.d == d]
        if len(sub) == 0:
            continue
        take = sub.iloc[rng.permutation(len(sub))[: C.DEDUP_PAIRS_PER_DISTANCE]]
        sample.append(take)
        first_line = offset + 2
        offset += len(take)
        n = len(take)
        cols = 4
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.2 * rows),
                                 squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for k, (ax, (_, r)) in enumerate(zip(axes.ravel(), take.iterrows())):
            a = preprocess(raw_root / kept.rel_path.iloc[r.i], 128)
            b = preprocess(raw_root / kept.rel_path.iloc[r.j], 128)
            ax.imshow(np.concatenate([a, b], axis=1))
            ax.set_title(f"CSV line {first_line + k}  (pair {r.i}-{r.j})", fontsize=9)
        fig.suptitle(f"Near-duplicate candidates at Hamming distance {d} (left/right = "
                     f"pair). Same photo -> 1, different photo -> 0 in is_true_duplicate")
        fig.tight_layout()
        fig.savefig(fig_dir / f"distance_{d:02d}.png", dpi=C.FIG_DPI)
        plt.close(fig)
    if not sample:
        table = pd.DataFrame(columns=["i", "j", "d", "path_i", "path_j",
                                      "is_true_duplicate"])
    else:
        table = pd.concat(sample, ignore_index=True)
        table["path_i"] = kept.rel_path.values[table.i]
        table["path_j"] = kept.rel_path.values[table.j]
        table["is_true_duplicate"] = ""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        print(f"[dedup] {out_csv} exists; not overwriting human labels.")
    else:
        table.to_csv(out_csv, index=False)
    return table


def choose_dedup_tau(inspection_csv: Path | None = None) -> tuple[int, pd.DataFrame]:
    """Pick tau from the labelled inspection table.

    Rule (pre-registered, CHANGELOG F8): tau is the largest distance d such
    that EVERY inspected distance d' <= d has precision >= 95% (fraction of
    inspected pairs judged true near-duplicates). Distances without any
    candidate pair are skipped. Returns (tau, per-distance table).
    """
    df = pd.read_csv(inspection_csv or C.TAB_DIR / "dedup_inspection.csv")
    if df["is_true_duplicate"].isna().any() or (df["is_true_duplicate"] == "").any():
        raise ValueError("Inspection table is not fully labelled.")
    df["is_true_duplicate"] = df["is_true_duplicate"].astype(int)
    per_d = (df.groupby("d")["is_true_duplicate"].agg(["count", "mean"])
             .rename(columns={"count": "n_inspected", "mean": "precision"})
             .reset_index())
    tau = -1
    for _, r in per_d.sort_values("d").iterrows():
        if r.precision >= C.DEDUP_PRECISION_TARGET:
            tau = int(r.d)
        else:
            break
    per_d["within_tau"] = per_d.d <= tau
    return tau, per_d


class UnionFind:
    """Minimal union-find with path halving and union by size."""

    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)
        self.size = np.ones(n, dtype=int)

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return int(x)

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def assign_groups(kept: pd.DataFrame, pairs: pd.DataFrame, tau: int) -> pd.DataFrame:
    """Group exact (SHA-256) and near (pHash <= tau) duplicates; flag chaining
    and cross-class groups. Cross-class groups are dropped entirely.
    """
    kept = kept.reset_index(drop=True).copy()
    uf = UnionFind(len(kept))
    for _, idx in kept.groupby("sha256").indices.items():
        for k in idx[1:]:
            uf.union(idx[0], k)
    for i, j in pairs.loc[pairs.d <= tau, ["i", "j"]].itertuples(index=False):
        uf.union(int(i), int(j))
    roots = np.array([uf.find(i) for i in range(len(kept))])
    _, group_id = np.unique(roots, return_inverse=True)
    kept["group_id"] = group_id
    gsize = kept.groupby("group_id")["rel_path"].transform("size")
    kept["group_size"] = gsize
    n_classes = kept.groupby("group_id")["label"].transform("nunique")
    cross = n_classes > 1
    kept.loc[cross, "status"] = "dropped"
    kept.loc[cross, "drop_reason"] = "cross_class_duplicate_group"
    return kept


def large_groups(kept: pd.DataFrame) -> pd.DataFrame:
    """Groups larger than ``C.LARGE_GROUP_INSPECT`` (possible chaining)."""
    sizes = kept.groupby("group_id").size()
    big = sizes[sizes > C.LARGE_GROUP_INSPECT].index
    return kept[kept.group_id.isin(big)].sort_values("group_id")


# ===========================================================================
# 6-7. Split and manifest
# ===========================================================================
def make_split(kept: pd.DataFrame) -> pd.DataFrame:
    """Assign fold (0..19) and split with StratifiedGroupKFold on group_id."""
    from sklearn.model_selection import StratifiedGroupKFold
    df = kept.copy()
    active = df.status == "kept"
    sub = df[active]
    sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True,
                                random_state=C.SPLIT_SEED)
    fold = np.full(len(sub), -1)
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(sub)),
                                                 sub.label.values,
                                                 sub.group_id.values)):
        fold[test_idx] = k
    df["fold"] = -1
    df.loc[active, "fold"] = fold
    df["split"] = ""
    df.loc[active & df.fold.isin(C.TEST_FOLDS), "split"] = "test"
    df.loc[active & df.fold.isin(C.VAL_FOLDS), "split"] = "val"
    df.loc[active & ~df.fold.isin(C.TEST_FOLDS + C.VAL_FOLDS), "split"] = "train"
    return df


def assert_split(df: pd.DataFrame) -> pd.DataFrame:
    """Hard leakage and balance assertions; returns a table of check results."""
    act = df[df.status == "kept"]
    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append(dict(check=name, passed=bool(ok), detail=detail))

    g_splits = act.groupby("group_id")["split"].nunique()
    check("no group_id in two splits", (g_splits == 1).all(),
          f"{int((g_splits > 1).sum())} groups violate")
    s_splits = act.groupby("sha256")["split"].nunique()
    check("no SHA-256 in two splits", (s_splits == 1).all(),
          f"{int((s_splits > 1).sum())} hashes violate")
    overall = act.label.mean()
    for s in ("train", "val", "test"):
        part = act.loc[act.split == s, "label"]
        r = part.mean()
        # QUICK_MODE splits have ~100 images, where one image moves the ratio by
        # ~1 pp; the locked +-1 pp tolerance applies unchanged to real data.
        tol = max(C.CLASS_RATIO_TOL, 2.0 / max(len(part), 1)) if C.QUICK_MODE else C.CLASS_RATIO_TOL
        check(f"dog ratio {s} within +-{tol:.1%} of overall",
              abs(r - overall) <= tol, f"{s}={r:.4f} overall={overall:.4f}")
    n_split = act.split.isin(["train", "val", "test"]).sum()
    check("row counts match", n_split == len(act) and (act.fold >= 0).all(),
          f"kept={len(act)} assigned={int(n_split)}")
    out = pd.DataFrame(checks)
    if not out.passed.all():
        print(out.to_string())
        raise AssertionError("Split assertions failed (see table above).")
    return out


MANIFEST_COLUMNS = ["rel_path", "sha256", "label", "group_id", "fold", "split",
                    "w", "h", "mode", "format", "phash", "phash_mirror",
                    "status", "drop_reason"]
REPORT_COLUMNS = ["label_name", "size_bytes", "exif_orientation", "n_frames",
                  "grayscale_source", "keras_jfif_rule", "tf_decodable",
                  "group_size"]


def write_manifest(full: pd.DataFrame) -> tuple[Path, str]:
    """Write the manifest (locked columns first) and return (path, sha256)."""
    C.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.SPLITS_DIR / C.MANIFEST_NAME
    cols = MANIFEST_COLUMNS + [c for c in REPORT_COLUMNS if c in full.columns]
    full = full.copy()
    for c in ("group_id", "fold"):
        full[c] = full[c].fillna(-1).astype(int)
    full[cols].to_csv(path, index=False, lineterminator="\n")
    digest = sha256_file(path)
    print(f"[manifest] {path} sha256={digest} -> paste into config.MANIFEST_SHA256")
    return path, digest


def load_manifest(verify: bool = True) -> pd.DataFrame:
    """Load the manifest; verify its SHA-256 against config when set."""
    path = C.SPLITS_DIR / C.MANIFEST_NAME
    if verify and C.MANIFEST_SHA256 is not None and not C.QUICK_MODE:
        digest = sha256_file(path)
        if digest != C.MANIFEST_SHA256:
            raise RuntimeError(f"Manifest hash {digest} != config.MANIFEST_SHA256")
    return pd.read_csv(path, keep_default_na=False,
                       dtype={"phash": str, "phash_mirror": str})


def manifest_hash() -> str:
    """SHA-256 of the manifest file on disk (logged by every run)."""
    return sha256_file(C.SPLITS_DIR / C.MANIFEST_NAME)


# ===========================================================================
# 8. Array caches
# ===========================================================================
def _fill_array(paths: Sequence[Path], out: np.ndarray) -> None:
    def work(k: int) -> None:
        out[k] = preprocess(paths[k])
    with ThreadPoolExecutor(C.IO_WORKERS) as ex:
        list(ex.map(work, range(len(paths))))


def build_cache(manifest: pd.DataFrame, raw_root: Path | None = None) -> dict:
    """Write X_{split}.npy / y_{split}.npy / index_{split}.csv to the local
    cache and copy them to Drive. Row order = manifest order within a split.
    """
    raw_root = Path(raw_root or C.RAW_DIR)
    C.CACHE_DIR_LOCAL.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "val", "test"):
        sub = manifest[(manifest.status == "kept") & (manifest.split == split)]
        n, s = len(sub), C.IMG_SIZE
        X = np.lib.format.open_memmap(C.CACHE_DIR_LOCAL / f"X_{split}.npy",
                                      mode="w+", dtype=np.uint8, shape=(n, s, s, 3))
        _fill_array([raw_root / p for p in sub.rel_path], X)
        X.flush()
        del X
        np.save(C.CACHE_DIR_LOCAL / f"y_{split}.npy", sub.label.values.astype(np.int8))
        sub[["rel_path", "sha256", "label", "group_id"]].to_csv(
            C.CACHE_DIR_LOCAL / f"index_{split}.csv", index=False)
        counts[split] = n
    meta = dict(manifest_sha256=manifest_hash(), preprocess_version=C.PREPROCESS_VERSION,
                img_size=C.IMG_SIZE, counts=counts, quick_mode=C.QUICK_MODE)
    (C.CACHE_DIR_LOCAL / "cache_meta.json").write_text(json.dumps(meta, indent=2))
    sync_cache(to_drive=True)
    return meta


def sync_cache(to_drive: bool) -> None:
    """Copy cache files local -> Drive (to_drive) or Drive -> local."""
    src, dst = ((C.CACHE_DIR_LOCAL, C.CACHE_DIR_DRIVE) if to_drive
                else (C.CACHE_DIR_DRIVE, C.CACHE_DIR_LOCAL))
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        target = dst / f.name
        if not target.exists() or target.stat().st_size != f.stat().st_size:
            shutil.copy2(f, target)


def load_split(split: str, mmap: bool = False) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load (X uint8, y int8, index DataFrame) for train/val/test/oxford.

    Verifies that the cache was built with the current preprocess version and
    manifest; copies from Drive first if the local copy is missing.
    """
    if not (C.CACHE_DIR_LOCAL / f"X_{split}.npy").exists():
        sync_cache(to_drive=False)
    meta = json.loads((C.CACHE_DIR_LOCAL / "cache_meta.json").read_text())
    if meta["preprocess_version"] != C.PREPROCESS_VERSION or meta["img_size"] != C.IMG_SIZE:
        raise RuntimeError("Cache was built with a different preprocess version/size.")
    if split in ("train", "val", "test") and not C.QUICK_MODE:
        if meta["manifest_sha256"] != manifest_hash():
            raise RuntimeError("Cache does not match the current manifest.")
    X = np.load(C.CACHE_DIR_LOCAL / f"X_{split}.npy", mmap_mode="r" if mmap else None)
    y = np.load(C.CACHE_DIR_LOCAL / f"y_{split}.npy")
    index = pd.read_csv(C.CACHE_DIR_LOCAL / f"index_{split}.csv", keep_default_na=False)
    return X, y, index


def train_subset_indices(y_train: np.ndarray) -> np.ndarray:
    """Images of the train split that are actually trained on.

    ``C.TRAIN_SUBSET_N = None`` -> the whole split. Otherwise a fixed, class-
    stratified subset (seed ``C.TRAIN_SUBSET_SEED``), identical for every run.
    Validation and test are never subsampled. Indices refer to the full split.
    """
    from sklearn.model_selection import train_test_split
    n = C.TRAIN_SUBSET_N
    if n is None or n >= len(y_train):
        return np.arange(len(y_train))
    idx, _ = train_test_split(np.arange(len(y_train)), train_size=n,
                              stratify=y_train, random_state=C.TRAIN_SUBSET_SEED)
    return np.sort(idx)


def clean_train_indices(y_train: np.ndarray, n: int | None = None) -> np.ndarray:
    """Fixed stratified subset of the TRAINED-ON images for the clean-train
    monitor (indices into the full train split)."""
    from sklearn.model_selection import train_test_split
    sub = train_subset_indices(y_train)
    n = min(n or C.CLEAN_TRAIN_N, len(sub))
    if n >= len(sub):
        return sub
    idx, _ = train_test_split(np.arange(len(sub)), train_size=n,
                              stratify=y_train[sub], random_state=C.CLEAN_TRAIN_SEED)
    return np.sort(sub[idx])


# ===========================================================================
# 9. Oxford-IIIT Pet (evaluation only)
# ===========================================================================
def _is_cat_breed(breed: str) -> bool:
    cats = {b.lower() for b in C.OXFORD_CAT_BREEDS}
    return breed.replace(" ", "_").lower() in cats


def build_oxford_cache(asirra_kept: pd.DataFrame, tau: int) -> pd.DataFrame:
    """Download Oxford-IIIT Pet via TFDS, verify the species encoding against
    breed names, preprocess images (same function), resize trimaps with
    NEAREST, drop images that duplicate any Asirra image (mirror-aware pHash
    <= tau), and write X/y/M_oxford.npy + index_oxford.csv to the cache.
    """
    import tensorflow_datasets as tfds
    split = C.QUICK_OXFORD_SPLIT if C.QUICK_MODE else C.OXFORD_TFDS_SPLIT
    ds, info = tfds.load(C.OXFORD_TFDS_NAME, split=split, with_info=True,
                         decoders={"image": tfds.decode.SkipDecoding()})
    species_names = [s.lower() for s in info.features["species"].names]
    breed_names = list(info.features["label"].names)

    rows, images, masks, mask_values = [], [], [], set()
    for ex in tfds.as_numpy(ds):
        breed = breed_names[int(ex["label"])]
        species = species_names[int(ex["species"])]
        fname = ex["file_name"].decode() if isinstance(ex["file_name"], bytes) else str(ex["file_name"])
        cat_by_breed = _is_cat_breed(breed)
        if (species == "cat") != cat_by_breed:
            raise AssertionError(f"Species encoding mismatch: {fname} breed={breed} "
                                 f"species={species}")
        if fname[:1].isupper() != cat_by_breed:   # dataset convention: cats capitalised
            raise AssertionError(f"Filename capitalisation contradicts breed: {fname}")
        data = bytes(ex["image"])
        img = Image.open(io.BytesIO(data))
        orientation = img.getexif().get(_EXIF_ORIENTATION_TAG, 1)
        raw_size = img.size
        canon = canonical_image(data)
        mask = np.asarray(ex["segmentation_mask"]).squeeze()
        mask_values |= set(np.unique(mask).tolist())
        mask_ok = tuple(mask.shape[::-1]) == raw_size
        ph, pm = _phash_int(canon)
        images.append(preprocess(canon))
        masks.append(resize_mask(mask, orientation) if mask_ok
                     else np.zeros((C.IMG_SIZE, C.IMG_SIZE), np.uint8))
        rows.append(dict(file_name=fname, breed=breed, species=species,
                         label=0 if cat_by_breed else 1, exif_orientation=orientation,
                         mask_shape_ok=mask_ok, phash=ph, phash_mirror=pm,
                         sha256=sha256_bytes(data)))
    index = pd.DataFrame(rows)
    if not mask_values <= {C.TRIMAP_PET, C.TRIMAP_BACKGROUND, C.TRIMAP_BORDER}:
        raise AssertionError(f"Unexpected trimap values {sorted(mask_values)}")

    # Cross-dataset dedup against every kept Asirra image (all splits).
    ka = asirra_kept[asirra_kept.status == "kept"]
    pairs = near_duplicate_pairs(hex_to_u64(index.phash), hex_to_u64(index.phash_mirror),
                                 tau, hex_to_u64(ka.phash), hex_to_u64(ka.phash_mirror))
    sha_dup = index.sha256.isin(set(ka.sha256))
    index["dup_of_asirra"] = sha_dup | index.index.isin(pairs.i.unique())
    index["status"] = np.where(index.dup_of_asirra, "dropped", "kept")
    keep = (index.status == "kept").values
    X = np.stack(images)[keep]
    M = np.stack(masks)[keep]
    y = index.label.values[keep].astype(np.int8)
    C.CACHE_DIR_LOCAL.mkdir(parents=True, exist_ok=True)
    np.save(C.CACHE_DIR_LOCAL / "X_oxford.npy", X)
    np.save(C.CACHE_DIR_LOCAL / "M_oxford.npy", M)
    np.save(C.CACHE_DIR_LOCAL / "y_oxford.npy", y)
    index[keep].to_csv(C.CACHE_DIR_LOCAL / "index_oxford.csv", index=False)
    index.to_csv(C.TAB_DIR / "oxford_index_full.csv", index=False)
    sync_cache(to_drive=True)
    print(f"[oxford] kept={keep.sum()} dropped_as_duplicate={(~keep).sum()} "
          f"trimap values={sorted(mask_values)}")
    return index


def load_oxford_masks() -> np.ndarray:
    """Return the resized trimaps aligned with X_oxford.npy."""
    if not (C.CACHE_DIR_LOCAL / "M_oxford.npy").exists():
        sync_cache(to_drive=False)
    return np.load(C.CACHE_DIR_LOCAL / "M_oxford.npy")


# ===========================================================================
# 10. In-the-wild set
# ===========================================================================
def prepare_in_the_wild(src_dir: Path, out_dir: Path | None = None) -> pd.DataFrame:
    """Convert raw team photos (folders cat/, dog/, non_pet/) into the frozen set.

    Each photo is decoded (HEIC supported), EXIF-transposed, composited to RGB,
    and re-saved as JPEG (quality 95) WITHOUT any EXIF/GPS metadata. The
    SHA-256 list of the outputs freezes the set.
    """
    enable_heic()
    out_dir = Path(out_dir or C.WILD_DIR)
    rows = []
    for cls in C.WILD_CLASSES:
        for p in sorted((Path(src_dir) / cls).glob("*")):
            if p.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            canon = canonical_image(p)
            if min(canon.size) < C.MIN_SIDE:
                continue
            buf = io.BytesIO()
            canon.save(buf, format="JPEG", quality=95)   # no exif= -> stripped
            digest = sha256_bytes(buf.getvalue())
            target = out_dir / cls / f"{digest[:16]}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(buf.getvalue())
            rows.append(dict(rel_path=target.relative_to(out_dir).as_posix(),
                             cls=cls, sha256=digest))
    table = pd.DataFrame(rows)
    C.WILD_HASH_LIST.write_text("\n".join(f"{r.sha256}  {r.rel_path}"
                                          for r in table.itertuples()) + "\n")
    return table


def load_in_the_wild(verify: bool = True) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load the frozen in-the-wild set. Labels: cat 0, dog 1, non_pet -1."""
    if not C.WILD_HASH_LIST.exists():
        return (np.zeros((0, C.IMG_SIZE, C.IMG_SIZE, 3), np.uint8),
                np.zeros(0, np.int8), pd.DataFrame(columns=["rel_path", "cls"]))
    rows, X = [], []
    for line in C.WILD_HASH_LIST.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        data = (C.WILD_DIR / rel).read_bytes()
        if verify and sha256_bytes(data) != digest:
            raise RuntimeError(f"In-the-wild file changed after freezing: {rel}")
        cls = rel.split("/")[0]
        X.append(preprocess(data))
        rows.append(dict(rel_path=rel, cls=cls,
                         label={"cat": 0, "dog": 1}.get(cls, -1)))
    index = pd.DataFrame(rows)
    return np.stack(X), index.label.values.astype(np.int8), index
