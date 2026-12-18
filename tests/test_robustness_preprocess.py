"""Tests for corruptions and preprocess v1 (PIL/NumPy/SciPy only)."""
import io

import numpy as np
import pytest
from PIL import Image

from src import config as C
from src import data_preprocessing as D
from src import robustness as R


def _img(seed=0, h=160, w=160):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_corruptions_shape_dtype_and_determinism():
    x = _img()
    for cond in R.conditions(include_exploratory=True):
        a = R.corrupt_set(x[None], ["abc"], cond)[0]
        b = R.corrupt_set(x[None], ["abc"], cond)[0]
        assert a.shape == x.shape and a.dtype == np.uint8
        assert np.array_equal(a, b), cond.key


def test_noise_depends_on_image_id():
    x = _img()
    cond = next(c for c in R.conditions() if c.family == "gaussian_noise" and c.level == 1)
    a = R.corrupt_set(x[None], ["id1"], cond)[0]
    b = R.corrupt_set(x[None], ["id2"], cond)[0]
    assert not np.array_equal(a, b)


def test_brightness_and_contrast_semantics():
    x = np.full((4, 4, 3), 100, np.uint8)
    assert R.brightness_mult(x, 0.5)[0, 0, 0] == 50
    assert R.brightness_mult(x, 3.0)[0, 0, 0] == 255           # clipped
    assert R.brightness_add(x, 0.2)[0, 0, 0] == 151            # 100 + 51
    y = x.copy()
    y[0, 0] = 200
    c = R.contrast(y, 0.5)
    assert c[0, 0, 0] < 200 and c[1, 1, 0] > 100               # pulled to mean


def test_magnitude_labels_flag_locked_brightness():
    labels = {(c.family, c.level): c.magnitude for c in R.conditions(True)}
    assert labels[("brightness_down", 1)] == "seen family, larger magnitude"   # x0.7
    assert labels[("brightness_add_up", 2)] == "seen, within training range"   # +0.2
    assert labels[("contrast_down", 3)] == "seen family, larger magnitude"     # 0.5
    assert labels[("jpeg", 1)] == "unseen family"


def test_preprocess_shape_dtype_and_modes():
    for mode in ("RGB", "L", "RGBA", "P", "CMYK", "LA"):
        img = Image.new(mode, (300, 200))
        buf = io.BytesIO()
        img.save(buf, format="PNG" if mode not in ("CMYK",) else "JPEG")
        out = D.preprocess(buf.getvalue())
        assert out.shape == (C.IMG_SIZE, C.IMG_SIZE, 3) and out.dtype == np.uint8


def test_transparent_pixels_become_white():
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    out = D.preprocess(img)
    assert out.min() == 255


def test_exif_orientation_is_applied():
    img = Image.new("RGB", (200, 100), (255, 0, 0))
    img.paste((0, 0, 255), (0, 0, 100, 100))                   # left half blue
    exif = Image.Exif()
    exif[0x0112] = 6                                          # rotate 90 CW on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
    canon = D.canonical_image(buf.getvalue())
    assert canon.size == (100, 200)                           # portrait after transpose
    top = np.asarray(canon)[:20].mean(axis=(0, 1))
    assert top[2] > top[0]                                    # blue now on top


def test_preprocess_array_entry_matches_pil():
    x = _img(1, 240, 320)
    a = D.preprocess(x)
    b = D.preprocess(Image.fromarray(x))
    assert np.array_equal(a, b)


def test_popcount_and_pairs():
    h = np.array([0, 0b1011, 2 ** 63], dtype=np.uint64)
    assert list(D.popcount64(h)) == [0, 3, 1]
    pairs = D.near_duplicate_pairs(h, h, max_d=3)
    assert set(map(tuple, pairs[["i", "j"]].values)) == {(0, 1), (0, 2)}


def test_union_find_groups_and_cross_class():
    import pandas as pd
    kept = pd.DataFrame(dict(rel_path=list("abcd"), sha256=["x", "x", "y", "z"],
                             label=[0, 0, 1, 0], status="kept", drop_reason=""))
    pairs = pd.DataFrame(dict(i=[2], j=[3], d=[1]))
    g = D.assign_groups(kept, pairs, tau=2)
    assert g.group_id[0] == g.group_id[1]
    assert g.group_id[2] == g.group_id[3]
    assert (g.loc[[2, 3], "drop_reason"] == "cross_class_duplicate_group").all()
    assert (g.loc[[0, 1], "status"] == "kept").all()


def test_wilson_used_in_audit_is_consistent():
    from src.stats import wilson_ci
    lo, hi = wilson_ci(0, 50)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.05 < hi < 0.09
