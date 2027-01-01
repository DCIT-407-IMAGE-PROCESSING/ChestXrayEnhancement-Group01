from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import config
from ..metrics.noreference import body_mask

__all__ = ["plot_histogram_comparison", "plot_multi_histograms"]


def _pixels(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    arr = np.asarray(image)
    return arr[mask] if mask is not None else arr.ravel()


def plot_histogram_comparison(
    original: np.ndarray,
    enhanced: np.ndarray,
    method_name: str = "Enhanced",
    use_body_mask: bool = True,
    save_path: str | Path | None = None,
):
    """Plot original & enhanced images alongside their overlaid intensity histograms."""
    mask = body_mask(original) if use_body_mask else None
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))

    axes[0].imshow(original, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    axes[0].set_axis_off()

    axes[1].imshow(enhanced, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(method_name)
    axes[1].set_axis_off()

    orig_color = config.PLOT_COLORS.get("original", "blue")
    enh_color = config.PLOT_COLORS.get("enhanced", "green")
    axes[2].hist(_pixels(original, mask), bins=64, range=(0, 255), density=True, alpha=0.5, color=orig_color, label="Original")
    axes[2].hist(_pixels(enhanced, mask), bins=64, range=(0, 255), density=True, alpha=0.5, color=enh_color, label=method_name)
    axes[2].set_xlabel("Intensity (0-255)")
    axes[2].set_ylabel("Density")
    axes[2].set_title("Body-Masked Histogram" if use_body_mask else "Intensity Histogram")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_multi_histograms(
    original: np.ndarray,
    enhanced_dict: Mapping[str, np.ndarray],
    use_body_mask: bool = True,
    save_path: str | Path | None = None,
):
    """Plot overlaid intensity histograms comparing multiple enhancement methods."""
    mask = body_mask(original) if use_body_mask else None
    n = len(enhanced_dict)
    fig, axes = plt.subplots(1, max(1, n), figsize=(4.0 * max(1, n), 3.2), sharey=True)
    if n <= 1:
        axes = [axes]

    orig_pixels = _pixels(original, mask)
    orig_color = config.PLOT_COLORS.get("original", "blue")
    enh_color = config.PLOT_COLORS.get("enhanced", "green")

    for ax, (name, img) in zip(axes, enhanced_dict.items()):
        ax.hist(orig_pixels, bins=64, range=(0, 255), density=True, alpha=0.45, color=orig_color, label="Original")
        ax.hist(_pixels(img, mask), bins=64, range=(0, 255), density=True, alpha=0.55, color=enh_color, label=name)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Intensity")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Density")
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
