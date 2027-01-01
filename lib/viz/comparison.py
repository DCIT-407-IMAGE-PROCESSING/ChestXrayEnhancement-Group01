"""Pictures for comparing enhancement methods. Images use the 0-255 grey scale."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from ..config import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
GREY = {"cmap": "gray", "vmin": 0, "vmax": 255}

__all__ = ["plot_grid", "plot_zoom", "plot_difference", "plot_metric_bars", "save_fig"]


def _axes(rows, columns):
    figure, axes = plt.subplots(
        rows, columns, figsize=(3.5 * columns, 3.8 * rows),
        squeeze=False, layout="constrained",
    )
    return figure, axes


def plot_grid(images_dict):
    """Show images side by side, titled by their dictionary keys."""
    if not images_dict:
        raise ValueError("images_dict is empty")
    figure, axes = _axes(1, len(images_dict))
    for axis, (title, image) in zip(axes[0], images_dict.items()):
        axis.imshow(image, **GREY)
        axis.set_title(title)
        axis.axis("off")
    return figure


def plot_zoom(images_dict, box):
    """Show full images with a red box, and the boxed region magnified below.

    box is (x, y, width, height) in pixels, with (0, 0) at the top left.
    """
    if not images_dict:
        raise ValueError("images_dict is empty")
    x, y, width, height = box
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("box must be (x, y, width, height) inside the image")

    figure, axes = _axes(2, len(images_dict))
    for column, (title, image) in enumerate(images_dict.items()):
        image = np.asarray(image)
        if x + width > image.shape[1] or y + height > image.shape[0]:
            plt.close(figure)
            raise ValueError(f"box {box} does not fit inside image '{title}'")

        full, zoom = axes[0, column], axes[1, column]
        full.imshow(image, **GREY)
        full.add_patch(Rectangle((x - 0.5, y - 0.5), width, height,
                                 edgecolor="red", facecolor="none", linewidth=1.5))
        full.set_title(title)
        zoom.imshow(image[y:y + height, x:x + width], interpolation="nearest", **GREY)
        full.axis("off")
        zoom.axis("off")
    return figure


def plot_difference(reference, enhanced_dict):
    """Show |enhanced - reference| for each image on one shared colour scale."""
    if not enhanced_dict:
        raise ValueError("enhanced_dict is empty")
    reference = np.asarray(reference, dtype=np.float64)
    errors = {}
    for title, image in enhanced_dict.items():
        image = np.asarray(image, dtype=np.float64)
        if image.shape != reference.shape:
            raise ValueError(f"'{title}' is not the same shape as the reference")
        errors[title] = np.abs(image - reference)

    highest = max(max(error.max() for error in errors.values()), 1.0)
    figure, axes = _axes(1, len(errors))
    for axis, (title, error) in zip(axes[0], errors.items()):
        picture = axis.imshow(error, cmap="inferno", vmin=0, vmax=highest)
        axis.set_title(title)
        axis.axis("off")
    figure.colorbar(picture, ax=axes[0].tolist(), label="Absolute error (grey levels)",
                    shrink=0.8)
    return figure


def _mean_and_spread(summary, metric):
    """Return (names, means, standard deviations) from a dict or DataFrame."""
    if hasattr(summary, "columns"):
        if f"{metric}_mean" in summary.columns:
            spread = summary.get(f"{metric}_std", [0.0] * len(summary))
            return (list(summary["method"]), list(summary[f"{metric}_mean"]),
                    list(spread))
        grouped = summary.groupby("method", sort=False)[metric]
        means = grouped.mean()
        return list(means.index), list(means), list(grouped.std(ddof=0))

    names = list(summary)
    values = [np.asarray(summary[name][metric], dtype=np.float64) for name in names]
    return names, [v.mean() for v in values], [v.std() for v in values]


def plot_metric_bars(summary, metric):
    """Bar chart of the mean of one metric per method, with +/- 1 standard deviation.

    summary can be:
    - a dict: {method: {metric: [one score per image]}}
    - a DataFrame with a "method" column and either one row per image with a
      column named after the metric, or "<metric>_mean" and "<metric>_std".
    """
    names, means, spreads = _mean_and_spread(summary, metric)
    if not names:
        raise ValueError("summary is empty")
    figure, axis = plt.subplots(figsize=(max(5, 1.5 * len(names)), 4),
                                layout="constrained")
    axis.bar(names, means, yerr=spreads, capsize=5)
    axis.set_ylabel(metric)
    axis.set_title(f"{metric} by method (mean +/- standard deviation)")
    return figure


def save_fig(fig, name):
    """Save a figure into results/ as a PNG and return its path."""
    path = RESULTS_DIR / Path(name).with_suffix(".png").name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path