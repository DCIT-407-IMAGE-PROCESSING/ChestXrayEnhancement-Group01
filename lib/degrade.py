"""Controlled damage for clean X-rays: the "reference" trick (Member 3).

We take a good X-ray, damage it on purpose, enhance the damaged copy, and
compare the result with the clean original (the reference). Because we
know exactly what the damage was, PSNR/SSIM against the original tell us
how well each method undid it.

Rules followed by every function here:
    - input and output are 2-D uint8 images of the same shape;
    - the same seed always gives the same result;
    - no gamma-based damage: gamma correction could undo it exactly and
      win unfairly. All damages are linear brightness changes (plus noise),
      which none of the methods can invert exactly.
"""

import numpy as np

from . import config


def _check(img):
    """Make sure ``img`` is a 2-D uint8 image and return it as an array."""
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {img.shape}")
    if img.dtype != np.uint8:
        raise TypeError(f"expected a uint8 image, got {img.dtype}")
    return img


def _to_uint8(values):
    """Round floats to the nearest grey level and clip to 0-255."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _check_fraction(name, value):
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


def reduce_contrast(img, factor=0.4):
    """Squeeze brightness toward the image's average (flat, washed-out).

    out = mean + factor * (img - mean)

    factor = 1 leaves the image unchanged, factor = 0 makes it one flat
    grey. Mimics a low-contrast exposure (wrong kVp, scatter, poor film).
    """
    img = _check(img)
    _check_fraction("factor", factor)
    x = img.astype(np.float64)
    mean = x.mean()
    return _to_uint8(mean + factor * (x - mean))


def underexpose(img, gain=0.4):
    """Multiply by a number below 1 (dark image).

    out = gain * img

    Mimics too little radiation reaching the detector: everything is
    darker and the bright range is squeezed toward black.
    """
    img = _check(img)
    _check_fraction("gain", gain)
    return _to_uint8(gain * img.astype(np.float64))


def overexpose(img, gain=0.4):
    """Move toward white (too bright). The mirror image of ``underexpose``.

    out = 255 - gain * (255 - img)

    ``gain`` is the fraction of the distance to white that is kept:
    gain = 1 leaves the image unchanged, gain = 0 makes it pure white.
    Mimics an over-bright, burnt-looking image where the dark lung detail
    is lifted toward white.
    """
    img = _check(img)
    _check_fraction("gain", gain)
    return _to_uint8(255.0 - gain * (255.0 - img.astype(np.float64)))


def add_gaussian_noise(img, sigma=10.0, seed=None):
    """Add random Gaussian noise with standard deviation ``sigma`` grey levels.

    Mimics detector / quantum noise from a low radiation dose.
    Uses ``config.SEED`` when no seed is given, so it is repeatable.
    """
    img = _check(img)
    if sigma < 0:
        raise ValueError(f"sigma must be zero or positive, got {sigma}")
    if seed is None:
        seed = config.SEED
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=img.shape)
    return _to_uint8(img.astype(np.float64) + noise)


def add_haze(img, strength=0.5, level=200):
    """Blend the image toward a bright, flat veil.

    out = (1 - strength) * img + strength * level

    Mimics scattered radiation or a foggy film: a light grey veil sits
    over the whole picture and hides contrast. Unlike ``overexpose`` the
    veil is grey (``level``), not pure white.
    """
    img = _check(img)
    _check_fraction("strength", strength)
    if not 0 <= level <= 255:
        raise ValueError(f"level must be between 0 and 255, got {level}")
    x = img.astype(np.float64)
    return _to_uint8((1.0 - strength) * x + strength * float(level))


# Settings for each named damage. Chosen so each image is clearly damaged
# but the anatomy is still there to recover.
DEGRADATION_PRESETS = {
    "low_contrast": {"factor": 0.4},                        # keep 40% of the contrast
    "dark": {"gain": 0.35},                                 # 35% of the original brightness
    "bright": {"gain": 0.4},                                # keep 40% of the distance to white
    "hazy_noisy": {"strength": 0.5, "level": 200, "sigma": 8.0},
}

# The four agreed damage names, in a fixed order.
KINDS = tuple(DEGRADATION_PRESETS)

# Other names that mean the same damage.
ALIASES = {"washed_out": "low_contrast"}


def degrade(img, kind, seed=None):
    """Apply one named damage to a clean image.

    kind is one of: "low_contrast", "dark", "bright", "hazy_noisy"
    ("washed_out" is accepted as another name for "low_contrast").
    ``seed`` is only used by the noisy damage; defaults to ``config.SEED``.
    """
    img = _check(img)
    name = ALIASES.get(kind, kind)
    if name not in DEGRADATION_PRESETS:
        raise ValueError(f"unknown degradation {kind!r}; choose from {list(KINDS)}")
    p = DEGRADATION_PRESETS[name]

    if name == "low_contrast":
        return reduce_contrast(img, p["factor"])
    if name == "dark":
        return underexpose(img, p["gain"])
    if name == "bright":
        return overexpose(img, p["gain"])
    # hazy_noisy: a grey veil first, then detector noise on top.
    hazy = add_haze(img, p["strength"], p["level"])
    return add_gaussian_noise(hazy, p["sigma"], seed)


def degrade_all(img, seed=None):
    """Return ``{kind: degraded image}`` for all four damages (handy for plots)."""
    return {kind: degrade(img, kind, seed) for kind in KINDS}
