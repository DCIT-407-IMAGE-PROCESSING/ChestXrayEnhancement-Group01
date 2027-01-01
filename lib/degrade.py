from __future__ import annotations

import numpy as np

from .data import to_uint8_gray

__all__ = [
    "KINDS",
    "dark",
    "washed_out",
    "low_contrast",
    "degrade",
    "apply_degradation",
    "DEGRADATION_FUNCS",
]

KINDS = ("dark", "washed_out", "low_contrast")


def _prepare(image) -> np.ndarray:
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")
    return to_uint8_gray(array).astype(np.float32)


def dark(image, gamma: float = 2.2, scale: float = 0.65) -> np.ndarray:
    """Simulate an underexposed (dark) chest X-ray."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if scale <= 0:
        raise ValueError("scale must be positive")
    norm = _prepare(image) / 255.0
    out = np.power(norm, float(gamma)) * float(scale) * 255.0
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def washed_out(image, gamma: float = 0.55, offset: float = 35.0) -> np.ndarray:
    """Simulate an overexposed / washed-out chest X-ray with lifted shadows."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    norm = _prepare(image) / 255.0
    out = np.power(norm, float(gamma)) * (255.0 - float(offset)) + float(offset)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def low_contrast(image, alpha: float = 0.45, midpoint: float = 128.0) -> np.ndarray:
    """Compress dynamic range around a midpoint to simulate low contrast."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    gray = _prepare(image)
    out = float(midpoint) + float(alpha) * (gray - float(midpoint))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


DEGRADATION_FUNCS = {
    "dark": dark,
    "washed_out": washed_out,
    "low_contrast": low_contrast,
}


def apply_degradation(image, kind: str, **kwargs) -> np.ndarray:
    """Apply a named degradation ('dark', 'washed_out', 'low_contrast')."""
    if kind not in DEGRADATION_FUNCS:
        valid = ", ".join(sorted(DEGRADATION_FUNCS))
        raise ValueError(f"Unknown degradation '{kind}'. Expected one of: {valid}")
    return DEGRADATION_FUNCS[kind](image, **kwargs)


degrade = apply_degradation
