from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..metrics import noreference, reference

__all__ = [
    "plot_method_comparison",
    "plot_degradation_recovery",
    "plot_benchmark_bars",
]


def plot_method_comparison(
    original: np.ndarray,
    enhanced_dict: Mapping[str, np.ndarray],
    title: str | None = None,
    use_body_mask: bool = True,
    save_path: str | Path | None = None,
):
    """Plot the original X-ray alongside enhanced outputs with metric annotations."""
    panels = [("Original", original)] + list(enhanced_dict.items())
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 4.0))
    if n == 1:
        axes = [axes]

    mask = noreference.body_mask(original) if use_body_mask else None
    for ax, (name, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_axis_off()
        sharp = noreference.sharpness(img, mask=mask)
        n_val = noreference.noise(img, mask=mask)
        if name == "Original":
            subtitle = f"sharp={sharp:.0f} | noise={n_val:.2f}"
        else:
            ssim_val = reference.ssim(img, original)
            subtitle = f"sharp={sharp:.0f} | noise={n_val:.2f}\nSSIM={ssim_val:.3f}"
        ax.set_title(f"{name}\n{subtitle}", fontsize=9)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_degradation_recovery(
    original: np.ndarray,
    degraded: np.ndarray,
    recovered_dict: Mapping[str, np.ndarray],
    degradation_name: str = "",
    save_path: str | Path | None = None,
):
    """Plot Original -> Degraded -> Recovered outputs with recovery PSNR/SSIM."""
    panels = [("Original", original), (f"Degraded ({degradation_name})", degraded)] + list(
        recovered_dict.items()
    )
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.8))
    if n == 1:
        axes = [axes]

    for ax, (name, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_axis_off()
        if name == "Original":
            ax.set_title("Original", fontsize=9)
        else:
            p = reference.psnr(img, original)
            s = reference.ssim(img, original)
            ax.set_title(f"{name}\nPSNR={p:.2f} dB | SSIM={s:.3f}", fontsize=9)

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_benchmark_bars(
    summary_df: pd.DataFrame,
    metrics: Sequence[str] = ("sharpness", "noise", "contrast"),
    group_col: str = "method",
    save_path: str | Path | None = None,
):
    """Plot mean (+/- std) bar charts from ``summarize_benchmark`` output."""
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.6))
    if n == 1:
        axes = [axes]

    labels = summary_df[group_col].astype(str).tolist()
    x = np.arange(len(labels))

    for ax, metric in zip(axes, metrics):
        mean_col = f"{metric}_mean" if f"{metric}_mean" in summary_df.columns else metric
        std_col = f"{metric}_std"
        means = summary_df[mean_col].to_numpy(dtype=float)
        stds = summary_df[std_col].to_numpy(dtype=float) if std_col in summary_df.columns else None

        ax.bar(x, means, yerr=stds, capsize=4, color="#3b82f6", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_title(metric.replace("_", " ").title(), fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
