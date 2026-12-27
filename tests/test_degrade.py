"""Checks for lib/degrade.py and lib/synthetic.py (Member 3)."""

import numpy as np
import pytest

from lib import degrade as dg
from lib.synthetic import make_phantom, make_phantom_set


@pytest.fixture
def clean():
    return make_phantom(seed=0, size=(128, 160))


# ---------- synthetic.py ----------

def test_phantom_is_uint8_2d_with_requested_size():
    img = make_phantom(seed=1, size=(100, 120))
    assert img.dtype == np.uint8
    assert img.shape == (100, 120)
    assert make_phantom(seed=1, size=64).shape == (64, 64)


def test_phantom_same_seed_same_image_different_seed_different_image():
    assert np.array_equal(make_phantom(5, 64), make_phantom(5, 64))
    assert not np.array_equal(make_phantom(5, 64), make_phantom(6, 64))


def test_phantom_has_dark_lungs_and_bright_spine():
    img = make_phantom(seed=0, size=256).astype(float)
    lung = img[100:140, 60:90].mean()      # left lung field
    spine = img[100:140, 124:132].mean()   # middle column
    assert spine > lung + 50


def test_phantom_set_is_dict_of_distinct_images():
    images = make_phantom_set(3, size=32, seed=10)
    assert list(images) == ["phantom_000", "phantom_001", "phantom_002"]
    assert all(v.dtype == np.uint8 and v.shape == (32, 32) for v in images.values())
    assert not np.array_equal(images["phantom_000"], images["phantom_001"])
    assert np.array_equal(images["phantom_002"], make_phantom(12, 32))


# ---------- degrade.py: contract ----------

FUNCTIONS = [
    lambda im: dg.reduce_contrast(im, 0.5),
    lambda im: dg.underexpose(im, 0.5),
    lambda im: dg.overexpose(im, 0.5),
    lambda im: dg.add_gaussian_noise(im, 10, seed=1),
    lambda im: dg.add_haze(im, 0.5, 200),
]


@pytest.mark.parametrize("fn", FUNCTIONS)
def test_functions_return_uint8_same_shape(fn, clean):
    out = fn(clean)
    assert out.dtype == np.uint8
    assert out.shape == clean.shape


@pytest.mark.parametrize("kind", dg.KINDS)
def test_degrade_kinds_return_uint8_same_shape_and_repeatable(kind, clean):
    a = dg.degrade(clean, kind, seed=3)
    b = dg.degrade(clean, kind, seed=3)
    assert a.dtype == np.uint8 and a.shape == clean.shape
    assert np.array_equal(a, b)
    assert not np.array_equal(a, clean)      # it really is damaged


@pytest.mark.parametrize("kind", dg.KINDS)
def test_flat_image_does_not_crash(kind):
    flat = np.full((32, 32), 128, dtype=np.uint8)
    assert dg.degrade(flat, kind).shape == flat.shape


def test_rejects_wrong_input():
    with pytest.raises(TypeError):
        dg.underexpose(np.zeros((8, 8), dtype=np.float32), 0.5)
    with pytest.raises(ValueError):
        dg.underexpose(np.zeros((8, 8, 3), dtype=np.uint8), 0.5)
    with pytest.raises(ValueError):
        dg.degrade(np.zeros((8, 8), dtype=np.uint8), "blurry")
    with pytest.raises(ValueError):
        dg.reduce_contrast(np.zeros((8, 8), dtype=np.uint8), 1.5)


def test_input_is_not_modified(clean):
    copy = clean.copy()
    for kind in dg.KINDS:
        dg.degrade(clean, kind)
    assert np.array_equal(clean, copy)


# ---------- degrade.py: each damage does what it says ----------

def test_low_contrast_keeps_mean_and_shrinks_spread(clean):
    out = dg.degrade(clean, "low_contrast")
    assert abs(out.mean() - clean.mean()) < 1.0
    assert out.std() < 0.5 * clean.std()


def test_dark_is_darker(clean):
    assert dg.degrade(clean, "dark").mean() < 0.5 * clean.mean()


def test_bright_is_brighter_and_flatter(clean):
    out = dg.degrade(clean, "bright")
    assert out.mean() > clean.mean() + 50
    assert out.std() < clean.std()


def test_hazy_noisy_is_brighter_and_noisy(clean):
    hazy = dg.add_haze(clean, 0.5, 200)
    out = dg.degrade(clean, "hazy_noisy")
    assert out.mean() > clean.mean()
    residual = out.astype(float) - hazy.astype(float)
    assert 5 < residual.std() < 11           # sigma = 8


def test_parameter_one_is_identity(clean):
    assert np.array_equal(dg.reduce_contrast(clean, 1.0), clean)
    assert np.array_equal(dg.underexpose(clean, 1.0), clean)
    assert np.array_equal(dg.overexpose(clean, 1.0), clean)
    assert np.array_equal(dg.add_haze(clean, 0.0, 200), clean)
    assert np.array_equal(dg.add_gaussian_noise(clean, 0.0), clean)


def test_noise_seed_controls_result(clean):
    a = dg.add_gaussian_noise(clean, 10, seed=1)
    assert np.array_equal(a, dg.add_gaussian_noise(clean, 10, seed=1))
    assert not np.array_equal(a, dg.add_gaussian_noise(clean, 10, seed=2))


def test_not_gamma_damage_dark_is_linear():
    """The dark damage is a straight line (out = gain * in), not a gamma curve."""
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
    out = dg.degrade(ramp, "dark").astype(float).ravel()
    expected = np.rint(0.35 * np.arange(256))
    assert np.array_equal(out, expected)


def test_washed_out_alias(clean):
    assert np.array_equal(dg.degrade(clean, "washed_out"), dg.degrade(clean, "low_contrast"))


def test_degrade_all_returns_every_kind(clean):
    out = dg.degrade_all(clean)
    assert tuple(out) == dg.KINDS
