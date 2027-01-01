from __future__ import annotations

import cv2
import numpy as np

from ..data import to_uint8_gray
from ..registry import register_method

__all__ = ["histogram_equalization"]


@register_method("histogram_equalization")
def histogram_equalization(image) -> np.ndarray:
    """Apply global histogram equalization to a grayscale image."""
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")

    gray = to_uint8_gray(array)
    return cv2.equalizeHist(gray)
