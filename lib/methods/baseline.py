from __future__ import annotations

import numpy as np

from ..data import to_uint8_gray
from ..registry import register_method

__all__ = ["baseline"]


@register_method("baseline")
def baseline(image) -> np.ndarray:
    """Return a 2-D uint8 grayscale copy of the input image unchanged."""
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")
    return to_uint8_gray(array).copy()
