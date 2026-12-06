"""CLAHE - Contrast Limited Adaptive Histogram Equalization."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import cv2
import numpy as np

from ..registry import register_method

DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_GRID = (8, 8)

TUNABLE = {
    "clip_limit": [1.0, 2.0, 4.0, 8.0],
    "tile_grid": [(2, 2), (4, 4), (8, 8), (16, 16)],
}

__all__ = ["clahe", "DEFAULT_CLIP_LIMIT", "DEFAULT_TILE_GRID", "TUNABLE"]


def _check_clip_limit(clip_limit: Real) -> float:
    if isinstance(clip_limit, bool) or not isinstance(clip_limit, Real):
        raise TypeError("clip_limit must be a number")
    value = float(clip_limit)
    if not np.isfinite(value):
        raise ValueError("clip_limit must be finite")
    if value < 0.0:
        raise ValueError("clip_limit must be >= 0")
    return value


def _check_tile_grid(tile_grid) -> tuple[int, int]:
    if isinstance(tile_grid, bool):
        raise TypeError("tile_grid must be an integer or an (rows, cols) pair")
    if isinstance(tile_grid, (int, np.integer)):
        grid = (int(tile_grid), int(tile_grid))
    elif isinstance(tile_grid, Sequence) and not isinstance(tile_grid, (str, bytes)):
        if len(tile_grid) == 1:
            grid = (int(tile_grid[0]), int(tile_grid[0]))
        elif len(tile_grid) == 2:
            grid = (int(tile_grid[0]), int(tile_grid[1]))
        else:
            raise ValueError("tile_grid must contain one or two values")
    else:
        raise TypeError("tile_grid must be an integer or an (rows, cols) pair")

    if any(size < 1 for size in grid):
        raise ValueError("tile_grid sizes must be >= 1")
    return grid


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


@register_method("clahe")
def clahe(
    img: np.ndarray,
    clip_limit: float = DEFAULT_CLIP_LIMIT,
    tile_grid: tuple[int, int] | int = DEFAULT_TILE_GRID,
) -> np.ndarray:
    """Enhance a chest X-ray with CLAHE.

    Parameters
    ----------
    img:
        Grayscale image.  Non-uint8 input is min-max rescaled to 0-255, colour
        input is converted to grayscale first.
    clip_limit:
        Histogram clipping threshold.  ``1`` is gentle, ``8`` is aggressive,
        ``0`` disables clipping.
    tile_grid:
        Tiles per image as ``(rows, cols)``, or one integer ``n`` for ``(n, n)``.

    Returns
    -------
    numpy.ndarray
        ``uint8`` image with the same shape as a 2-D input.

    Raises
    ------
    TypeError
        If ``clip_limit`` or ``tile_grid`` has the wrong type.
    ValueError
        If the image is empty, has an unsupported shape, or a setting is out
        of range.
    """
    clip_limit = _check_clip_limit(clip_limit)
    grid = _check_tile_grid(tile_grid)

    array = np.asarray(img)
    if array.size == 0:
        raise ValueError("image is empty")

    plane = _to_uint8_gray(array)
    equalizer = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    return equalizer.apply(plane)
