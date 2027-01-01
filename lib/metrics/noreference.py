"""No-reference image quality scores.

Each score takes (enhanced, original=None) and returns a float. Images use the
0-255 brightness scale; colour (BGR) images are converted to grayscale.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..registry import register_noref_metric

EME_BLOCK_SIZE = 32

__all__ = [
    "rms_contrast",
    "entropy",
    "dynamic_range",
    "sharpness",
    "eme",
    "brightness_shift",
]


def _as_gray(image) -> np.ndarray:
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("images must not be empty")
    if array.ndim == 3 and array.shape[2] == 3:
        array = cv2.cvtColor(array.astype(np.float32), cv2.COLOR_BGR2GRAY)
    if array.ndim != 2:
        raise ValueError(f"unsupported image shape {array.shape}")
    return array.astype(np.float64)


@register_noref_metric("rms_contrast")
def rms_contrast(enhanced, original=None) -> float:
    """Standard deviation of brightness."""
    return float(np.std(_as_gray(enhanced)))


@register_noref_metric("entropy")
def entropy(enhanced, original=None) -> float:
    """Shannon entropy of the 256-level histogram, in bits (0 to 8)."""
    levels = np.clip(np.rint(_as_gray(enhanced)), 0, 255).astype(np.uint8)
    counts = np.bincount(levels.ravel(), minlength=256)
    probabilities = counts[counts > 0] / levels.size
    return float(-np.sum(probabilities * np.log2(probabilities)))


@register_noref_metric("dynamic_range")
def dynamic_range(enhanced, original=None) -> float:
    """99th minus 1st percentile of brightness."""
    low, high = np.percentile(_as_gray(enhanced), (1, 99))
    return float(high - low)


@register_noref_metric("sharpness")
def sharpness(enhanced, original=None) -> float:
    """Mean Sobel gradient magnitude. Noise raises this score too."""
    gray = _as_gray(enhanced)
    gradient_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(gradient_x, gradient_y)))


@register_noref_metric("eme")
def eme(enhanced, original=None) -> float:
    """Mean of 20*log10(max/min) over 32x32 blocks.

    Values below 1 are raised to 1 to avoid dividing by zero. Leftover pixels
    that do not fill a block are ignored; an image smaller than one block along
    a side uses that whole side.
    """
    gray = np.maximum(_as_gray(enhanced), 1.0)
    height, width = gray.shape
    block_height = min(EME_BLOCK_SIZE, height)
    block_width = min(EME_BLOCK_SIZE, width)

    scores = []
    for top in range(0, height - block_height + 1, block_height):
        for left in range(0, width - block_width + 1, block_width):
            block = gray[top:top + block_height, left:left + block_width]
            scores.append(20.0 * np.log10(block.max() / block.min()))
    return float(np.mean(scores))


@register_noref_metric("brightness_shift")
def brightness_shift(enhanced, original=None) -> float:
    """Mean brightness of enhanced minus original (positive means brighter)."""
    if original is None:
        return 0.0
    return float(np.mean(_as_gray(enhanced)) - np.mean(_as_gray(original)))
