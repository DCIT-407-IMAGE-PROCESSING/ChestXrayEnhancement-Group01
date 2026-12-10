"""Global histogram equalization for 8-bit grayscale images."""

from __future__ import annotations

import cv2
import numpy as np

from ..registry import register_method

__all__ = ["equalization_lut", "hist_equalization", "hist_eq_cv2"]


def _rescale_uint8(array: np.ndarray) -> np.ndarray:
    data = np.nan_to_num(np.asarray(array, dtype=np.float32))
    minimum = float(data.min())
    maximum = float(data.max())
    if maximum <= minimum:
        return np.zeros(data.shape, dtype=np.uint8)
    data = (data - minimum) * (255.0 / (maximum - minimum))
    return np.clip(data, 0.0, 255.0).astype(np.uint8)


def _to_uint8_gray(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.size == 0:
        raise ValueError("image is empty")
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim not in (2, 3):
        raise ValueError(f"unsupported image shape {array.shape}")

    if array.dtype != np.uint8:
        array = _rescale_uint8(array)

    if array.ndim == 2:
        return array

    channels = array.shape[2]
    if channels == 3:
        return cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"unsupported number of channels: {channels}")


def _build_lut(plane: np.ndarray) -> np.ndarray:
    hist = np.bincount(plane.ravel(), minlength=256)
    used = np.flatnonzero(hist)
    if used.size <= 1:
        return np.arange(256, dtype=np.uint8)

    first = int(used[0])
    cdf = np.cumsum(hist)
    scale = 255.0 / float(plane.size - cdf[first])
    lut = np.zeros(256, dtype=np.float64)
    lut[first:] = (cdf[first:] - cdf[first]) * scale
    return np.clip(np.rint(lut), 0, 255).astype(np.uint8)


def equalization_lut(img: np.ndarray) -> np.ndarray:
    """Return the 256-entry uint8 equalization LUT for ``img``."""
    return _build_lut(_to_uint8_gray(np.asarray(img)))


@register_method("hist_eq")
def hist_equalization(img: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization to ``img``."""
    plane = _to_uint8_gray(np.asarray(img))
    return _build_lut(plane)[plane]


def hist_eq_cv2(img: np.ndarray) -> np.ndarray:
    """OpenCV reference implementation, used only to check our version."""
    return cv2.equalizeHist(_to_uint8_gray(np.asarray(img)))
