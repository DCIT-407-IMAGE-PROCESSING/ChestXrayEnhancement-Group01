import cv2
import numpy as np
import pytest

from lib.methods.clahe import clahe
from lib.registry import METHODS


def detail_image(seed=0):
    rng = np.random.default_rng(seed)
    rows, columns = np.mgrid[0:128, 0:128]
    base = 90 + 45 * np.sin(rows / 7.0) + 35 * np.cos(columns / 11.0)
    return np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8)


def sharpness(image):
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def test_returns_uint8_with_same_shape():
    image = detail_image()
    result = clahe(image)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == image.shape


def test_is_registered_as_clahe():
    assert METHODS["clahe"] is clahe


def test_matches_opencv_reference():
    image = detail_image()
    expected = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    result = clahe(image, clip_limit=2.0, tile_grid=(8, 8))

    assert np.array_equal(result, expected)


def test_scalar_tile_grid_means_square_grid():
    image = detail_image()

    assert np.array_equal(clahe(image, tile_grid=8), clahe(image, tile_grid=(8, 8)))


def test_higher_clip_limit_increases_local_contrast():
    image = detail_image()
    gentle = clahe(image, clip_limit=1.0, tile_grid=8)
    strong = clahe(image, clip_limit=8.0, tile_grid=8)

    assert sharpness(gentle) < sharpness(strong)


def test_more_tiles_increase_local_contrast():
    image = detail_image()
    coarse = clahe(image, clip_limit=2.0, tile_grid=2)
    fine = clahe(image, clip_limit=2.0, tile_grid=16)

    assert sharpness(coarse) < sharpness(fine)


def test_flat_image_stays_flat():
    flat = np.full((64, 64), 120, dtype=np.uint8)
    result = clahe(flat, clip_limit=4.0, tile_grid=8)

    assert result.shape == flat.shape
    assert result.dtype == np.uint8
    assert np.unique(result).size == 1


def test_colour_image_is_converted_to_grayscale():
    base = detail_image()
    colour = np.dstack([base, base[::-1, :], base[:, ::-1]])
    result = clahe(colour)

    assert result.shape == base.shape
    assert result.dtype == np.uint8


def test_float_image_is_rescaled_to_uint8():
    image = detail_image().astype(np.float32) / 255.0
    result = clahe(image)

    assert result.dtype == np.uint8
    assert result.shape == image.shape


@pytest.mark.parametrize("clip_limit", [-1.0, None, "2", True, float("nan")])
def test_invalid_clip_limit_raises(clip_limit):
    with pytest.raises((TypeError, ValueError)):
        clahe(detail_image(), clip_limit=clip_limit)


@pytest.mark.parametrize("tile_grid", [(0, 8), (8, 8, 8), -2, "8"])
def test_invalid_tile_grid_raises(tile_grid):
    with pytest.raises((TypeError, ValueError)):
        clahe(detail_image(), tile_grid=tile_grid)


def test_empty_image_raises():
    with pytest.raises(ValueError):
        clahe(np.zeros((0, 0), dtype=np.uint8))


def test_is_deterministic():
    image = detail_image()

    assert np.array_equal(clahe(image, 4.0, 16), clahe(image, 4.0, 16))


def test_tile_grid_larger_than_image_does_not_crash():
    small = detail_image()[:16, :16]
    result = clahe(small, clip_limit=2.0, tile_grid=32)

    assert result.shape == small.shape
    assert result.dtype == np.uint8
