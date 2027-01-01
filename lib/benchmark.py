from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import pandas as pd

from . import config
from . import methods as _methods  # noqa: F401 - ensures methods are registered
from .degrade import apply_degradation
from .gpu import enhance_gpu, evaluate_noref_gpu, evaluate_ref_gpu, gpu_available
from .metrics import noreference, reference
from .registry import METHODS

__all__ = [
    "image_label",
    "run_benchmark",
    "run_degradation_benchmark",
    "summarize_benchmark",
    "select_best_constrained",
]


def image_label(filename: str) -> str:
    """Infer 'normal' (_0) or 'abnormal' (_1) class label from Montgomery filenames."""
    stem = str(filename).rsplit(".", 1)[0]
    if stem.endswith("_0"):
        return "normal"
    if stem.endswith("_1"):
        return "abnormal"
    return "unknown"


def _resolve_methods(methods: Mapping[str, dict] | None) -> dict[str, dict]:
    configs = dict(config.METHOD_CONFIGS if methods is None else methods)
    for name in configs:
        if name not in METHODS:
            valid = ", ".join(sorted(METHODS))
            raise KeyError(f"Unknown method '{name}'. Registered: {valid}")
    return configs


def run_benchmark(
    images: Mapping[str, object],
    methods: Mapping[str, dict] | None = None,
    use_body_mask: bool = True,
    use_gpu: bool = True,
) -> pd.DataFrame:
    """Benchmark registered enhancement methods across a dataset of images.

    Computes no-reference metrics (inside the body mask by default to exclude
    the black X-ray border), reference similarity (PSNR/SSIM vs original),
    runtime in milliseconds, and Normal/Abnormal label. Automatically uses
    OpenCV OpenCL GPU acceleration when ``use_gpu=True`` and a GPU is available.
    """
    method_configs = _resolve_methods(methods)
    accel = bool(use_gpu and gpu_available())
    rows: list[dict] = []

    for name, original in images.items():
        label = image_label(name)
        mask = noreference.body_mask(original) if use_body_mask else None

        for method_name, kwargs in method_configs.items():
            t0 = time.perf_counter()
            if accel:
                enhanced = enhance_gpu(method_name, original, **kwargs)
            else:
                enhanced = METHODS[method_name](original, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if accel:
                noref_scores = evaluate_noref_gpu(enhanced, mask=mask)
                ref_scores = evaluate_ref_gpu(enhanced, original)
            else:
                noref_scores = noreference.evaluate(enhanced, mask=mask)
                ref_scores = reference.evaluate(enhanced, original)

            rows.append(
                {
                    "image": name,
                    "label": label,
                    "method": method_name,
                    "ms": elapsed_ms,
                    **noref_scores,
                    **ref_scores,
                }
            )

    return pd.DataFrame(rows)


def run_degradation_benchmark(
    images: Mapping[str, object],
    degradations: Sequence[str] | None = None,
    methods: Mapping[str, dict] | None = None,
    use_body_mask: bool = True,
    use_gpu: bool = True,
) -> pd.DataFrame:
    """Evaluate restoration quality by degrading clean X-rays and measuring recovery.

    Reference metrics (PSNR/SSIM) compare the enhanced degraded image back
    against the clean, undegraded original.
    """
    method_configs = _resolve_methods(methods)
    deg_list = list(config.DEGRADATIONS if degradations is None else degradations)
    accel = bool(use_gpu and gpu_available())
    rows: list[dict] = []

    for name, original in images.items():
        label = image_label(name)
        mask = noreference.body_mask(original) if use_body_mask else None

        for deg_name in deg_list:
            degraded = apply_degradation(original, deg_name)

            for method_name, kwargs in method_configs.items():
                t0 = time.perf_counter()
                if accel:
                    recovered = enhance_gpu(method_name, degraded, **kwargs)
                else:
                    recovered = METHODS[method_name](degraded, **kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if accel:
                    noref_scores = evaluate_noref_gpu(recovered, mask=mask)
                    ref_scores = evaluate_ref_gpu(recovered, original)
                else:
                    noref_scores = noreference.evaluate(recovered, mask=mask)
                    ref_scores = reference.evaluate(recovered, original)

                rows.append(
                    {
                        "image": name,
                        "label": label,
                        "degradation": deg_name,
                        "method": method_name,
                        "ms": elapsed_ms,
                        **noref_scores,
                        **ref_scores,
                    }
                )

    return pd.DataFrame(rows)


def summarize_benchmark(
    df: pd.DataFrame,
    group_by: Sequence[str] = ("method",),
) -> pd.DataFrame:
    """Aggregate benchmark metrics by mean and std for the requested grouping."""
    metric_cols = [
        col
        for col in ("sharpness", "noise", "contrast", "entropy", "clipped_fraction", "PSNR", "SSIM", "ms")
        if col in df.columns
    ]
    grouped = df.groupby(list(group_by), sort=False)[metric_cols].agg(["mean", "std"])
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()


def select_best_constrained(
    df: pd.DataFrame,
    param_col: str,
    sharpness_col: str = "sharpness",
    noise_col: str = "noise",
    baseline_noise: float | None = None,
    max_noise_ratio: float = 1.15,
):
    """Select the parameter value maximizing sharpness within a noise ceiling.

    If no candidate satisfies ``noise <= baseline_noise * max_noise_ratio``,
    falls back to the candidate with the lowest noise.
    """
    if df.empty:
        raise ValueError("df must not be empty")
    if baseline_noise is None:
        baseline_noise = float(df[noise_col].min())

    ceiling = float(baseline_noise) * float(max_noise_ratio)
    feasible = df[df[noise_col] <= ceiling]
    if feasible.empty:
        best_idx = df[noise_col].idxmin()
    else:
        best_idx = feasible[sharpness_col].idxmax()
    return df.loc[best_idx, param_col]
