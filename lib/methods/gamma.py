from __future__ import annotations

from numbers import Real

import cv2
import numpy as np

from ..data import to_uint8_gray
from ..registry import register_method

DEFAULT_GAMMA = 1.5
TUNABLE = {
    "gamma": [round(0.4 + 0.1 * index, 1) for index in range(17)],
}

__all__ = ["gamma_correction", "gamma", "DEFAULT_GAMMA", "TUNABLE"]


def _check_gamma(value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("gamma must be a positive real number")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError("gamma must be a positive finite number")
    return result


@register_method("gamma")
def gamma_correction(image, gamma: Real = DEFAULT_GAMMA) -> np.ndarray:
    """Apply power-law (gamma) intensity correction to a grayscale image."""
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")

    g = _check_gamma(gamma)
    gray = to_uint8_gray(array)
    lut = np.clip(
        np.round(((np.arange(256, dtype=np.float32) / 255.0) ** g) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    return cv2.LUT(gray, lut)


gamma = gamma_correction
