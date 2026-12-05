"""Utilities for tuning image enhancement methods."""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Callable


def split_images(
    images: Iterable[Any],
    tune_fraction: float,
    seed: int = 42,
) -> tuple[list[Any], list[Any]]:
    """Split images reproducibly into tuning and test sets."""
    if isinstance(tune_fraction, bool) or not isinstance(tune_fraction, (int, float)):
        raise TypeError("tune_fraction must be a number")
    if not 0.0 <= float(tune_fraction) <= 1.0:
        raise ValueError("tune_fraction must be between 0 and 1")

    items = list(images)
    indices = list(range(len(items)))
    random.Random(seed).shuffle(indices)
    tuning_count = int(round(len(items) * float(tune_fraction)))
    tuning_indices = set(indices[:tuning_count])
    tuning = [item for index, item in enumerate(items) if index in tuning_indices]
    test = [item for index, item in enumerate(items) if index not in tuning_indices]
    return tuning, test


def _call_method(method: Any, degraded: Any, param: str, value: Any) -> Any:
    if isinstance(method, Mapping):
        for name in (param, "apply", "enhance"):
            candidate = method.get(name)
            if callable(candidate):
                return candidate(degraded, **{param: value})
        if callable(method.get("method")):
            return method["method"](degraded, **{param: value})
    if callable(method):
        try:
            return method(degraded, **{param: value})
        except TypeError:
            try:
                return method(degraded, value)
            except TypeError:
                return method(degraded, **{param: value})
    raise TypeError("method must be callable or a mapping containing a callable")


def _reference_and_degraded(item: Any) -> tuple[Any, Any]:
    if isinstance(item, Mapping):
        for reference_key in ("reference", "clean", "original"):
            if reference_key in item:
                reference = item[reference_key]
                degraded = item.get("degraded", item.get("degraded_image", reference))
                return reference, degraded
    if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        if len(item) == 2:
            return item[1], item[0]
    return item, item


def _as_numpy(value: Any):
    try:
        import numpy as np
        return np.asarray(value)
    except Exception as exc:
        raise TypeError("images must be NumPy-compatible arrays") from exc


def _basic_reference_scores(enhanced: Any, reference: Any) -> dict[str, float]:
    import numpy as np

    actual = _as_numpy(enhanced).astype(np.float64)
    target = _as_numpy(reference).astype(np.float64)
    if actual.shape != target.shape:
        raise ValueError("enhanced and reference images must have the same shape")
    mse = float(np.mean((actual - target) ** 2))
    if mse == 0:
        psnr = float("inf")
    else:
        peak = max(float(np.max(np.abs(target))), 1.0)
        psnr = float(10.0 * np.log10((peak * peak) / mse))
    mae = float(np.mean(np.abs(actual - target)))
    return {"mse": mse, "mae": mae, "psnr": psnr}


def _scores(enhanced: Any, reference: Any) -> dict[str, float]:
    if isinstance(enhanced, Mapping):
        numeric = {
            str(key): float(value)
            for key, value in enhanced.items()
            if isinstance(value, (int, float))
        }
        if numeric:
            return numeric
    scores = _basic_reference_scores(enhanced, reference)

    try:
        from skimage.metrics import structural_similarity

        actual = _as_numpy(enhanced)
        target = _as_numpy(reference)
        if actual.shape == target.shape:
            data_range = float(max(float(target.max()), 1.0) - min(float(target.min()), 0.0))
            if actual.ndim == 2:
                scores["ssim"] = float(structural_similarity(target, actual, data_range=data_range))
            elif actual.ndim == 3:
                scores["ssim"] = float(
                    structural_similarity(target, actual, data_range=data_range, channel_axis=-1)
                )
    except (ImportError, ValueError, TypeError):
        pass
    return scores


def _degrade(degradation: Any, reference: Any) -> Any:
    if callable(degradation):
        return degradation(reference)
    if degradation is None:
        return reference
    if isinstance(degradation, Mapping) and "function" in degradation:
        function = degradation["function"]
        if callable(function):
            return function(reference)
    return degradation


def sweep(
    images: Iterable[Any],
    method: Any,
    param: str,
    values: Iterable[Any],
    degradation: Any,
) -> Any:
    """Run a parameter sweep and average reference scores per setting."""
    rows: list[dict[str, Any]] = []
    for value in values:
        score_totals: dict[str, float] = {}
        count = 0
        for item in images:
            reference, supplied_degraded = _reference_and_degraded(item)
            if supplied_degraded is reference or supplied_degraded is None:
                supplied_degraded = _degrade(degradation, reference)
            enhanced = _call_method(method, supplied_degraded, param, value)
            scores = _scores(enhanced, reference)
            for name, score in scores.items():
                score_totals[name] = score_totals.get(name, 0.0) + score
            count += 1
        if count == 0:
            continue
        row: dict[str, Any] = {param: value}
        for name, total in score_totals.items():
            row[name] = total / count
        if "score" in row:
            score_name = "score"
        elif "psnr" in row:
            score_name = "psnr"
        else:
            score_name = next(iter(score_totals), None)
        if score_name is not None:
            row["mean_score"] = row[score_name]
        rows.append(row)

    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except ImportError:
        return rows


def _metric_direction(metric: str) -> str:
    lower_is_better = (
        "mse",
        "mae",
        "rmse",
        "error",
        "loss",
        "distance",
        "lpips",
        "niqe",
    )
    normalized = metric.lower()
    return "min" if any(name in normalized for name in lower_is_better) else "max"


def best_value(sweep_table: Any, param: str, metric: str) -> Any:
    """Return the parameter setting with the best average metric score."""
    if hasattr(sweep_table, "columns") and hasattr(sweep_table, "loc"):
        if param not in sweep_table.columns or metric not in sweep_table.columns:
            raise KeyError("sweep table must contain param and metric columns")
        frame = sweep_table.dropna(subset=[metric])
        if frame.empty:
            raise ValueError("metric has no values")
        index = frame[metric].idxmin() if _metric_direction(metric) == "min" else frame[metric].idxmax()
        return frame.loc[index, param]

    if not isinstance(sweep_table, Sequence):
        raise TypeError("sweep_table must be a table")
    if not sweep_table:
        raise ValueError("sweep table is empty")
    candidates = [row for row in sweep_table if param in row and metric in row]
    if not candidates:
        raise KeyError("sweep table must contain param and metric columns")
    key = lambda row: row[metric]
    return (min(candidates, key=key) if _metric_direction(metric) == "min" else max(candidates, key=key))[param]


def plot_sweep(sweep_table: Any, param: str, metric: str | None = None) -> Any:
    """Plot sweep scores against parameter settings."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for plot_sweep") from exc

    if hasattr(sweep_table, "columns"):
        if metric is None:
            for candidate in ("mean_score", "score", "psnr", "ssim", "mse", "mae"):
                if candidate in sweep_table.columns:
                    metric = candidate
                    break
        if metric is None or param not in sweep_table.columns or metric not in sweep_table.columns:
            raise KeyError("sweep table must contain param and a score column")
        x = sweep_table[param].tolist()
        y = sweep_table[metric].tolist()
        axis_label = metric
    else:
        if not sweep_table:
            raise ValueError("sweep table is empty")
        if metric is None:
            for candidate in ("mean_score", "score", "psnr", "ssim", "mse", "mae"):
                if candidate in sweep_table[0]:
                    metric = candidate
                    break
        if metric is None or param not in sweep_table[0] or metric not in sweep_table[0]:
            raise KeyError("sweep table must contain param and a score column")
        x = [row[param] for row in sweep_table]
        y = [row[metric] for row in sweep_table]
        axis_label = metric

    figure, axis = plt.subplots()
    axis.plot(x, y, marker="o")
    axis.set_xlabel(param)
    axis.set_ylabel(axis_label)
    axis.set_title(f"{axis_label} vs {param}")
    figure.tight_layout()
    return axis