from __future__ import annotations

from numbers import Real

import cv2
import numpy as np

from ..registry import register_ref_metric

IDENTICAL_PSNR = 100.0
DEFAULT_DATA_RANGE = 255.0
SSIM_WINDOW = 11
SSIM_SIGMA = 1.5
SSIM_K1 = 0.01
SSIM_K2 = 0.03

__all__ = [
    "psnr",
    "ssim",
    "mse",
    "evaluate",
    "IDENTICAL_PSNR",
    "DEFAULT_DATA_RANGE",
]


def _as_pair(enhanced, reference) -> tuple[np.ndarray, np.ndarray]:
    enhanced_array = np.asarray(enhanced, dtype=np.float64)
    reference_array = np.asarray(reference, dtype=np.float64)
    if enhanced_array.shape != reference_array.shape:
        raise ValueError(
            "enhanced and reference images must have the same shape, "
            f"got {enhanced_array.shape} and {reference_array.shape}"
        )
    if enhanced_array.size == 0:
        raise ValueError("images must not be empty")
    return enhanced_array, reference_array


def _check_data_range(data_range: Real) -> float:
    if isinstance(data_range, bool) or not isinstance(data_range, Real):
        raise TypeError("data_range must be a number")
    value = float(data_range)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("data_range must be a positive number")
    return value


def mse(enhanced, reference) -> float:
    enhanced_array, reference_array = _as_pair(enhanced, reference)
    return float(np.mean((enhanced_array - reference_array) ** 2))


@register_ref_metric("PSNR")
def psnr(enhanced, reference, data_range: Real = DEFAULT_DATA_RANGE) -> float:
    peak = _check_data_range(data_range)
    error = mse(enhanced, reference)
    if error == 0.0:
        return IDENTICAL_PSNR
    return float(min(10.0 * np.log10(peak**2 / error), IDENTICAL_PSNR))


def _gaussian_window(size: int, sigma: float) -> np.ndarray:
    coordinates = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    gaussian = np.exp(-(coordinates**2) / (2.0 * sigma**2))
    gaussian /= gaussian.sum()
    return np.outer(gaussian, gaussian)


def _window_ssim(
    reference: np.ndarray,
    enhanced: np.ndarray,
    window: np.ndarray,
    data_range: float,
) -> float:
    c1 = (SSIM_K1 * data_range) ** 2
    c2 = (SSIM_K2 * data_range) ** 2

    def smooth(image: np.ndarray) -> np.ndarray:
        return cv2.filter2D(image, cv2.CV_64F, window, borderType=cv2.BORDER_REFLECT)

    mu_reference = smooth(reference)
    mu_enhanced = smooth(enhanced)
    mu_reference_sq = mu_reference * mu_reference
    mu_enhanced_sq = mu_enhanced * mu_enhanced
    mu_cross = mu_reference * mu_enhanced

    var_reference = smooth(reference * reference) - mu_reference_sq
    var_enhanced = smooth(enhanced * enhanced) - mu_enhanced_sq
    covariance = smooth(reference * enhanced) - mu_cross

    numerator = (2.0 * mu_cross + c1) * (2.0 * covariance + c2)
    denominator = (mu_reference_sq + mu_enhanced_sq + c1) * (var_reference + var_enhanced + c2)
    return float(np.mean(numerator / denominator))


def _builtin_ssim(
    enhanced: np.ndarray,
    reference: np.ndarray,
    data_range: float,
    win_size: int,
) -> float:
    if win_size < 3 or win_size % 2 == 0:
        raise ValueError("win_size must be an odd integer >= 3")

    if reference.ndim == 2:
        pairs = [(reference, enhanced)]
    elif reference.ndim == 3:
        pairs = [
            (reference[:, :, index], enhanced[:, :, index])
            for index in range(reference.shape[2])
        ]
    else:
        raise ValueError(f"unsupported image shape {reference.shape}")

    smallest_side = min(min(reference.shape) for reference, _ in pairs)
    if smallest_side < win_size:
        raise ValueError(
            f"images are smaller than the SSIM window: {smallest_side} < {win_size}"
        )

    window = _gaussian_window(win_size, SSIM_SIGMA)
    scores = [
        _window_ssim(reference, enhanced, window, data_range)
        for reference, enhanced in pairs
    ]
    return float(np.clip(np.mean(scores), -1.0, 1.0))


@register_ref_metric("SSIM")
def ssim(enhanced, reference, data_range: Real = DEFAULT_DATA_RANGE) -> float:
    peak = _check_data_range(data_range)
    enhanced_array, reference_array = _as_pair(enhanced, reference)
    return _builtin_ssim(enhanced_array, reference_array, peak, SSIM_WINDOW)


def evaluate(enhanced, reference) -> dict[str, float]:
    return {
        "PSNR": psnr(enhanced, reference),
        "SSIM": ssim(enhanced, reference),
    }
