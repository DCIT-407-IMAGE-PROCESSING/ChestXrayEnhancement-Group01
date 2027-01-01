"""Synthetic chest-like "phantom" images (Member 3).

These pictures let the team test their code before the real X-rays arrive.
They are NOT real anatomy: never use them for reported results.

A phantom is drawn in floating point (0-255) from soft-edged shapes:
    - a mid-grey body (torso) on a dark background
    - two dark lung fields
    - a bright vertical spine
    - a heart shadow overlapping the left lung (image right)
    - faint curved ribs over the lungs
    - a little Gaussian noise
and finally rounded to a 2-D uint8 image. The same seed always gives the
same picture.
"""

import numpy as np

from . import config


def _as_size(size):
    """Accept an int (square) or a (height, width) pair."""
    if size is None:
        size = config.IMAGE_SIZE
    if isinstance(size, (int, np.integer)):
        return int(size), int(size)
    height, width = size
    return int(height), int(width)


def _soft_ellipse(yy, xx, cy, cx, ry, rx, edge=0.04):
    """Ellipse mask in [0, 1] with a smooth edge (1 inside, 0 outside).

    yy, xx are normalised coordinates in [0, 1]. ``edge`` sets how blurry
    the border is, so the shapes look like X-ray shadows rather than
    cut-out stickers.
    """
    r = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
    return 1.0 / (1.0 + np.exp((r - 1.0) / edge))


def make_phantom(seed=None, size=None):
    """Draw one fake chest-like picture as a 2-D uint8 array.

    Parameters
    ----------
    seed : int, optional
        Random seed for the small shape variations and noise.
        Defaults to ``config.SEED``. Same seed = same image.
    size : int or (height, width), optional
        Output size. Defaults to ``config.IMAGE_SIZE``.
    """
    if seed is None:
        seed = config.SEED
    height, width = _as_size(size)
    rng = np.random.default_rng(seed)

    # Normalised pixel coordinates in [0, 1].
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    yy /= max(height - 1, 1)
    xx /= max(width - 1, 1)

    # Small random variations so each phantom is a bit different.
    jitter = lambda scale: rng.uniform(-scale, scale)
    lung_dx = 0.20 + jitter(0.02)          # half distance between lungs
    lung_cy = 0.47 + jitter(0.03)
    lung_ry = 0.30 + jitter(0.03)
    lung_rx = 0.15 + jitter(0.015)
    heart_cy = 0.62 + jitter(0.03)
    heart_cx = 0.57 + jitter(0.02)
    rib_phase = rng.uniform(0, 2 * np.pi)

    img = np.full((height, width), 15.0)   # dark background (air outside body)

    # Torso: mid-grey soft tissue.
    body = _soft_ellipse(yy, xx, 0.55, 0.5, 0.55, 0.43, edge=0.03)
    img += 140.0 * body

    # Lungs: air-filled, so darker than soft tissue.
    left = _soft_ellipse(yy, xx, lung_cy, 0.5 - lung_dx, lung_ry, lung_rx)
    right = _soft_ellipse(yy, xx, lung_cy, 0.5 + lung_dx, lung_ry, lung_rx)
    lungs = np.clip(left + right, 0, 1)
    img -= 90.0 * lungs

    # Faint ribs: curved bands, visible only over the lungs.
    curve = yy + 0.12 * ((xx - 0.5) / 0.4) ** 2     # bands bend downwards at the sides
    ribs = np.clip(np.sin(2 * np.pi * 9 * curve + rib_phase), 0, 1) ** 4
    img += 25.0 * ribs * lungs

    # Heart: soft-tissue shadow overlapping the left lung (image right).
    heart = _soft_ellipse(yy, xx, heart_cy, heart_cx, 0.15, 0.13, edge=0.05)
    img = img * (1 - heart) + 150.0 * heart

    # Spine: bright bone column down the middle.
    spine = _soft_ellipse(yy, xx, 0.55, 0.5, 0.60, 0.035, edge=0.06)
    img = img * (1 - spine) + 225.0 * spine

    # A little noise, like a real detector.
    img += rng.normal(0.0, 3.0, size=img.shape)

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def make_phantom_set(n, size=None, seed=None):
    """Make ``n`` phantoms as a dictionary ``{name: image}``.

    The dictionary has the same shape as ``data.get_dataset()`` so the
    phantoms can be dropped into any code that expects the real dataset.
    Image ``i`` uses seed ``seed + i``, so the whole set is repeatable.
    """
    if seed is None:
        seed = config.SEED
    if n < 0:
        raise ValueError("n must be zero or positive")
    return {f"phantom_{i:03d}": make_phantom(seed + i, size) for i in range(int(n))}
