import numpy as np
import pytest

from lib.metrics.reference import IDENTICAL_PSNR, evaluate, mse, psnr, ssim
from lib.registry import REF_METRICS


def texture_image(seed=0):
    rng = np.random.default_rng(seed)
    rows, columns = np.mgrid[0:64, 0:64]
    base = 110 + 40 * np.sin(rows / 6.0) + 30 * np.cos(columns / 9.0)
    return np.clip(base + rng.normal(0, 2, base.shape), 0, 255).astype(np.uint8)


def test_registered_names():
    assert REF_METRICS["PSNR"] is psnr
    assert REF_METRICS["SSIM"] is ssim


def test_identical_images_are_perfect():
    image = texture_image()

    assert psnr(image, image) == IDENTICAL_PSNR
    assert ssim(image, image) == 1.0


def test_psnr_uses_the_255_scale():
    image = texture_image().astype(np.float64)
    brighter = np.clip(image + 10.0, 0, 255)

    expected = 10.0 * np.log10(255.0**2 / np.mean((image - brighter) ** 2))

    assert psnr(brighter, image) == pytest.approx(expected)


def test_more_noise_lowers_both_scores():
    image = texture_image()
    rng = np.random.default_rng(1)
    slight = np.clip(image + rng.normal(0, 2, image.shape), 0, 255).astype(np.uint8)
    heavy = np.clip(image + rng.normal(0, 12, image.shape), 0, 255).astype(np.uint8)

    assert psnr(heavy, image) < psnr(slight, image)
    assert ssim(heavy, image) < ssim(slight, image)


def test_psnr_never_exceeds_the_identical_score():
    image = texture_image()
    almost = image.copy()
    almost[0, 0] = (int(almost[0, 0]) + 1) % 256

    assert psnr(almost, image) <= IDENTICAL_PSNR


def test_psnr_and_ssim_disagree_about_a_brightness_shift():
    image = texture_image()
    brighter = np.clip(image.astype(np.int32) + 25, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(2)
    noisy = np.clip(image + rng.normal(0, 12, image.shape), 0, 255).astype(np.uint8)

    assert psnr(noisy, image) > psnr(brighter, image)
    assert ssim(noisy, image) < ssim(brighter, image)


def test_ssim_scores_colour_images_per_channel():
    base = texture_image()
    colour = np.dstack([base, base, base])

    assert ssim(colour, colour) == pytest.approx(1.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        psnr(np.zeros((8, 8), dtype=np.uint8), np.zeros((8, 9), dtype=np.uint8))


def test_window_larger_than_image_raises():
    with pytest.raises(ValueError):
        ssim(np.zeros((8, 8), dtype=np.uint8), np.zeros((8, 8), dtype=np.uint8))


def test_mse_is_zero_for_identical_images():
    image = texture_image()

    assert mse(image, image) == 0.0


def test_evaluate_returns_both_scores():
    image = texture_image()
    scores = evaluate(image, image)

    assert set(scores) == {"PSNR", "SSIM"}
    assert scores["PSNR"] == IDENTICAL_PSNR


def test_scores_are_symmetric():
    first = texture_image()
    second = np.clip(first.astype(np.int32) + 8, 0, 255).astype(np.uint8)

    assert psnr(first, second) == pytest.approx(psnr(second, first))
    assert ssim(first, second) == pytest.approx(ssim(second, first))


def test_float_images_can_use_data_range_one():
    image = texture_image().astype(np.float64) / 255.0
    shifted = np.clip(image + 0.1, 0.0, 1.0)
    expected = 10.0 * np.log10(1.0 / np.mean((image - shifted) ** 2))

    assert ssim(image, image) == pytest.approx(1.0)
    assert psnr(shifted, image, data_range=1.0) == pytest.approx(expected)
