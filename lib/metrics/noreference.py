from __future__ import annotations

import cv2
import numpy as np

from ..data import to_uint8_gray
from ..registry import register_noref_metric

__all__ = [
    "body_mask",
    "entropy",
    "sharpness",
    "noise",
    "contrast",
    "clipped_fraction",
    "evaluate",
]


def _prepare(image) -> np.ndarray:
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")
    return to_uint8_gray(array)


def body_mask(image, min_intensity: int = 5) -> np.ndarray:
    """Return a boolean foreground mask excluding the pure-black X-ray border.

    Uses a low intensity threshold combined with morphological closing so
    dark lung interior pixels remain inside the mask while dark borders outside
    the thorax are excluded. Falls back to all-True if fewer than 1% of pixels
    exceed ``min_intensity``.
    """
    gray = _prepare(image)
    raw = (gray > int(min_intensity)).astype(np.uint8)
    if raw.mean() < 0.01:
        return np.ones(gray.shape, dtype=bool)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return closed.astype(bool)

    # Keep the largest non-background component (the torso)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = labels == largest
    if mask.mean() < 0.01:
        return np.ones(gray.shape, dtype=bool)
    return mask


def _resolve_mask(gray: np.ndarray, mask=None, use_body_mask: bool = False) -> np.ndarray | None:
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != gray.shape:
            raise ValueError(f"mask shape {m.shape} does not match image shape {gray.shape}")
        return m if m.any() else None
    if use_body_mask:
        return body_mask(gray)
    return None


@register_noref_metric("entropy")
def entropy(image, mask=None, use_body_mask: bool = False) -> float:
    """8-bit grayscale Shannon entropy in bits per pixel."""
    gray = _prepare(image)
    m = _resolve_mask(gray, mask=mask, use_body_mask=use_body_mask)
    pixels = gray[m] if m is not None else gray.ravel()
    counts = np.bincount(pixels, minlength=256).astype(np.float64)
    probs = counts[counts > 0] / pixels.size
    return float(-np.sum(probs * np.log2(probs)))


@register_noref_metric("sharpness")
def sharpness(image, mask=None, use_body_mask: bool = False) -> float:
    """Local detail / sharpness measured as variance of the Laplacian."""
    gray = _prepare(image)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    m = _resolve_mask(gray, mask=mask, use_body_mask=use_body_mask)
    values = lap[m] if m is not None else lap.ravel()
    return float(np.var(values))


@register_noref_metric("noise")
def noise(image, mask=None, use_body_mask: bool = False) -> float:
    """High-pass noise estimate: std dev of (image - 5x5 Gaussian blur)."""
    gray = _prepare(image).astype(np.float64)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0.0)
    residual = gray - blurred
    m = _resolve_mask(gray, mask=mask, use_body_mask=use_body_mask)
    values = residual[m] if m is not None else residual.ravel()
    return float(np.std(values))


@register_noref_metric("contrast")
def contrast(image, mask=None, use_body_mask: bool = False) -> float:
    """RMS contrast (standard deviation of pixel intensities)."""
    gray = _prepare(image).astype(np.float64)
    m = _resolve_mask(gray, mask=mask, use_body_mask=use_body_mask)
    values = gray[m] if m is not None else gray.ravel()
    return float(np.std(values))


@register_noref_metric("clipped_fraction")
def clipped_fraction(
    image,
    low: int = 2,
    high: int = 253,
    mask=None,
    use_body_mask: bool = False,
) -> float:
    """Fraction of pixels at or near the 8-bit intensity limits (<=low or >=high)."""
    gray = _prepare(image)
    m = _resolve_mask(gray, mask=mask, use_body_mask=use_body_mask)
    pixels = gray[m] if m is not None else gray.ravel()
    clipped = (pixels <= int(low)) | (pixels >= int(high))
    return float(np.count_nonzero(clipped) / pixels.size)


def evaluate(image, mask=None, use_body_mask: bool = False) -> dict[str, float]:
    """Compute all no-reference metrics for an image."""
    gray = _prepare(image)
    m = _resolve_mask(gray, mask=mask, use_body_mask=use_body_mask)
    return {
        "entropy": entropy(gray, mask=m),
        "sharpness": sharpness(gray, mask=m),
        "noise": noise(gray, mask=m),
        "contrast": contrast(gray, mask=m),
        "clipped_fraction": clipped_fraction(gray, mask=m),
    }
