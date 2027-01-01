from __future__ import annotations

import cv2
import numpy as np

__all__ = ["make_synthetic_xray", "make_synthetic_dataset"]


def make_synthetic_xray(
    size: tuple[int, int] = (512, 512),
    seed: int = 42,
    abnormal: bool = False,
) -> np.ndarray:
    """Generate a deterministic synthetic chest-X-ray-like uint8 grayscale phantom.

    Includes a black border, bright torso silhouette, darker left/right lung fields,
    subtle rib bands, central spine/mediastinum, fine parenchymal texture, and an
    optional focal opacity when ``abnormal=True``.
    """
    height, width = int(size[0]), int(size[1])
    if height < 32 or width < 32:
        raise ValueError("size must be at least (32, 32)")

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = (yy / (height - 1)) * 2.0 - 1.0
    xn = (xx / (width - 1)) * 2.0 - 1.0

    # Dark background outside the body
    img = np.full((height, width), 2.0, dtype=np.float32)

    # Torso silhouette
    torso = ((xn / 0.78) ** 2 + ((yn - 0.06) / 0.86) ** 2) <= 1.0
    img[torso] = 165.0 - 25.0 * (xn[torso] ** 2)

    # Left and right lung fields (darker air-filled regions)
    left_lung = (((xn + 0.30) / 0.24) ** 2 + ((yn + 0.04) / 0.56) ** 2) <= 1.0
    right_lung = (((xn - 0.30) / 0.24) ** 2 + ((yn + 0.04) / 0.56) ** 2) <= 1.0
    lungs = left_lung | right_lung
    img[lungs] = 68.0 + 18.0 * np.cos(yn[lungs] * np.pi)

    # Central spine and mediastinum
    spine = (np.abs(xn) < 0.09) & (np.abs(yn) < 0.78)
    img[spine] = np.maximum(img[spine], 200.0)

    # Rib arcs across the lung fields
    rib_wave = np.sin((yn + 0.12 * (xn ** 2)) * 22.0)
    img[lungs] += 14.0 * rib_wave[lungs]

    # Subtle vascular/parenchymal texture inside the torso
    texture = rng.normal(0.0, 4.0, size=(height, width)).astype(np.float32)
    img[torso] += texture[torso]

    # Optional focal lung opacity for abnormal samples
    if abnormal:
        cx = float(rng.uniform(0.18, 0.38)) * (1.0 if rng.random() > 0.5 else -1.0)
        cy = float(rng.uniform(-0.25, 0.25))
        radius = float(rng.uniform(0.08, 0.14))
        blob = np.exp(-(((xn - cx) ** 2 + (yn - cy) ** 2) / (2.0 * (radius ** 2))))
        img += 55.0 * blob * lungs.astype(np.float32)

    img = cv2.GaussianBlur(img, (5, 5), 1.0)
    img[~torso] = np.clip(rng.normal(1.0, 0.5, size=int((~torso).sum())), 0.0, 2.0)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def make_synthetic_dataset(
    n: int = 10,
    size: tuple[int, int] = (512, 512),
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a balanced dict of synthetic X-rays named with _0.png / _1.png labels."""
    if n < 1:
        raise ValueError("n must be >= 1")
    dataset: dict[str, np.ndarray] = {}
    for idx in range(n):
        abnormal = (idx % 2) == 1
        label = 1 if abnormal else 0
        name = f"SYNTH_{idx + 1:04d}_{label}.png"
        dataset[name] = make_synthetic_xray(size=size, seed=seed + idx, abnormal=abnormal)
    return dataset
