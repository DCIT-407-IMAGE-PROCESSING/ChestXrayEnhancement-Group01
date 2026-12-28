"""Additional enhancement methods built from the project's core methods."""

from __future__ import annotations

from numbers import Real

import cv2
import numpy as np

from ..registry import register_method
from .clahe import DEFAULT_CLIP_LIMIT, DEFAULT_TILE_GRID, clahe

__all__ = ["clahe_sharpen"]


@register_method("clahe_sharpen")
def clahe_sharpen(
    img: np.ndarray,
    clip_limit: float = DEFAULT_CLIP_LIMIT,
    tile_grid: tuple[int, int] = DEFAULT_TILE_GRID,
    amount: float = 1.0,
) -> np.ndarray:
    """Apply CLAHE, then add a scaled high-frequency detail layer.

    The image follows :func:`clahe`'s input contract and is returned as an
    8-bit grayscale plane. A 3x3 Gaussian blur supplies the low-frequency
    layer; subtracting it leaves fine detail for unsharp masking.
    """
    if isinstance(amount, bool) or not isinstance(amount, Real):
        raise TypeError("amount must be a number")
    amount = float(amount)
    if not np.isfinite(amount) or amount < 0.0:
        raise ValueError("amount must be finite and >= 0")

    enhanced = clahe(img, clip_limit=clip_limit, tile_grid=tile_grid)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), sigmaX=0)
    detail = enhanced.astype(np.float32) - blurred.astype(np.float32)
    sharpened = enhanced.astype(np.float32) + amount * detail
    return np.clip(sharpened, 0.0, 255.0).astype(np.uint8)
