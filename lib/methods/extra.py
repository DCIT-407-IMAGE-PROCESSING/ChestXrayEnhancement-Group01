from __future__ import annotations

from numbers import Real

import cv2
import numpy as np

from ..data import to_uint8_gray
from ..registry import register_method
from .clahe import DEFAULT_CLIP_LIMIT, DEFAULT_TILE_GRID, clahe

DEFAULT_BILATERAL_D = 5
DEFAULT_SIGMA_COLOR = 25.0
DEFAULT_SIGMA_SPACE = 25.0
DEFAULT_UNSHARP_AMOUNT = 0.35
DEFAULT_UNSHARP_SIGMA = 1.5

__all__ = ["denoise_clahe"]


@register_method("denoise_clahe")
def denoise_clahe(
    image,
    clip_limit: Real = DEFAULT_CLIP_LIMIT,
    tile_grid=DEFAULT_TILE_GRID,
    bilateral_d: int = DEFAULT_BILATERAL_D,
    sigma_color: Real = DEFAULT_SIGMA_COLOR,
    sigma_space: Real = DEFAULT_SIGMA_SPACE,
    unsharp_amount: Real = DEFAULT_UNSHARP_AMOUNT,
    unsharp_sigma: Real = DEFAULT_UNSHARP_SIGMA,
) -> np.ndarray:
    """Edge-preserving bilateral denoise followed by CLAHE and mild unsharp masking.

    Designed to raise local lung/rib detail while suppressing the high-frequency
    grain amplification seen with plain CLAHE at stronger clip limits.
    """
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")
    if isinstance(unsharp_amount, bool) or not isinstance(unsharp_amount, Real) or float(unsharp_amount) < 0.0:
        raise ValueError("unsharp_amount must be a non-negative number")
    if isinstance(unsharp_sigma, bool) or not isinstance(unsharp_sigma, Real) or float(unsharp_sigma) <= 0.0:
        raise ValueError("unsharp_sigma must be a positive number")

    gray = to_uint8_gray(array)
    denoised = cv2.bilateralFilter(
        gray,
        d=int(bilateral_d),
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )
    enhanced = clahe(denoised, clip_limit=clip_limit, tile_grid=tile_grid)

    amount = float(unsharp_amount)
    if amount == 0.0:
        return enhanced

    blurred = cv2.GaussianBlur(enhanced.astype(np.float32), (0, 0), float(unsharp_sigma))
    sharpened = enhanced.astype(np.float32) + amount * (enhanced.astype(np.float32) - blurred)
    return np.clip(np.round(sharpened), 0, 255).astype(np.uint8)
