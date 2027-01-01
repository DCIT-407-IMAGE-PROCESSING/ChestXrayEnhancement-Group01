import cv2
import numpy as np
import pytest

from lib.methods.hist_eq import equalization_lut, hist_eq_cv2, hist_equalization
from lib.registry import METHODS


def detail_image(seed=0):
    rng = np.random.default_rng(seed)
    rows, columns = np.mgrid[0:128, 0:128]
    base = 90 + 45 * np.sin(rows / 7.0) + 35 * np.cos(columns / 11.0)
    return np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8)


def low_contrast_image(seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(60, 101, size=(128, 128), dtype=np.uint8)


def test_returns_uint8_with_same_shape():
    image = detail_image()
    result = hist_equalization(image)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == image.shape


def test_is_registered_as_hist_eq():
    assert METHODS["hist_eq"] is hist_equalization


def test_equalization_lut_has_256_uint8_entries():
    lut = equalization_lut(detail_image())

    assert isinstance(lut, np.ndarray)
    assert lut.shape == (256,)
    assert lut.dtype == np.uint8


def test_equalization_lut_uses_full_range_and_is_monotonic():
    image = low_contrast_image()
    lut = equalization_lut(image)

    assert lut[image.min()] == 0
    assert lut[image.max()] == 255
    assert np.all(np.diff(lut.astype(int)) >= 0)


def test_equalization_lut_applied_to_image_matches_hist_equalization():
    image = detail_image()
    lut = equalization_lut(image)

    assert np.array_equal(lut[image], hist_equalization(image))


def test_matches_opencv_reference_within_one_grey_level():
    image = detail_image()
    expected = cv2.equalizeHist(image)
    result = hist_equalization(image)

    assert np.max(np.abs(result.astype(int) - expected.astype(int))) <= 1


def test_matches_opencv_reference_on_low_contrast_image():
    image = low_contrast_image()
    expected = cv2.equalizeHist(image)
    result = hist_equalization(image)

    assert np.max(np.abs(result.astype(int) - expected.astype(int))) <= 1


def test_hist_eq_cv2_wraps_opencv():
    image = detail_image()

    assert np.array_equal(hist_eq_cv2(image), cv2.equalizeHist(image))


def test_flat_image_stays_flat_without_crashing():
    flat = np.full((64, 64), 120, dtype=np.uint8)
    result = hist_equalization(flat)

    assert result.shape == flat.shape
    assert result.dtype == np.uint8
    assert np.array_equal(result, flat)


def test_flat_image_lut_is_identity():
    flat = np.full((64, 64), 120, dtype=np.uint8)
    lut = equalization_lut(flat)

    assert np.array_equal(lut, np.arange(256, dtype=np.uint8))


def test_low_contrast_image_is_spread():
    image = low_contrast_image()
    result = hist_equalization(image)

    assert result.min() == 0
    assert result.max() == 255
    assert result.std() > image.std()


def test_colour_image_is_converted_to_grayscale():
    base = detail_image()
    colour = np.dstack([base, base[::-1, :], base[:, ::-1]])
    result = hist_equalization(colour)

    assert result.shape == base.shape
    assert result.dtype == np.uint8
    assert np.array_equal(result, hist_equalization(cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)))


def test_float_image_is_rescaled_to_uint8():
    image = detail_image().astype(np.float32) / 255.0
    result = hist_equalization(image)

    assert result.dtype == np.uint8
    assert result.shape == image.shape


def test_empty_image_raises():
    with pytest.raises(ValueError):
        hist_equalization(np.zeros((0, 0), dtype=np.uint8))
