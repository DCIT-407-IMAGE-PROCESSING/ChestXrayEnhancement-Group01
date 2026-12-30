"""Gamma correction: output = 255 * (r / 255) ** gamma."""

import numpy as np

from ..registry import register_method

# Limits for auto_gamma, so very dark or very bright images are not pushed too far.
AUTO_GAMMA_MIN = 0.4
AUTO_GAMMA_MAX = 2.5


def gamma_lut(gamma):
    """Return a 256-entry uint8 lookup table for the given gamma (> 0)."""
    if gamma <= 0:
        raise ValueError("gamma must be greater than 0")
    r = np.arange(256) / 255.0
    return np.round(255.0 * r ** gamma).astype(np.uint8)


@register_method("gamma")
def gamma_correction(img, gamma=1.0):
    """Apply gamma correction to a uint8 image (grayscale or colour)."""
    if img.dtype != np.uint8:
        raise TypeError("img must be uint8")
    # Each pixel value is used as an index into the table.
    return gamma_lut(gamma)[img]


@register_method("auto_gamma")
def auto_gamma(img):
    """Choose gamma so that mean brightness moves towards 0.5."""
    mean = img.mean() / 255.0
    # log(0) and division by log(1) = 0 are undefined, so stay just inside (0, 1).
    mean = np.clip(mean, 1e-6, 1 - 1e-6)
    # Solve mean ** gamma = 0.5 for gamma.
    gamma = np.log(0.5) / np.log(mean)
    gamma = float(np.clip(gamma, AUTO_GAMMA_MIN, AUTO_GAMMA_MAX))
    return gamma_correction(img, gamma)