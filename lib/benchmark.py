"""Run image enhancement benchmarks and summarize their results."""

from __future__ import annotations

import importlib
import pkgutil
import statistics
import time
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd
from scipy.stats import wilcoxon

from . import config, degrade, methods, metrics
from .registry import METHODS, NOREF_METRICS, REF_METRICS
from .tuning import _metric_direction

TIMING_REPEATS = 3
_IMAGE_COLUMN = "image"
_METHOD_COLUMN = "method"
_TIME_COLUMN = "time_ms"


def _load_plugins() -> None:
    """Import method and metric modules so their registration decorators run."""
    for package in (methods, metrics):
        for module in pkgutil.iter_modules(package.__path__):
            importlib.import_module(f"{package.__name__}.{module.name}")


def _image_items(images: Mapping[Any, Any] | Iterable[Any]):
    if isinstance(images, Mapping):
        return images.items()
    return enumerate(images)


def _configured_methods() -> list[tuple[str, Any, dict[str, Any]]]:
    _load_plugins()
    if not config.METHOD_CONFIGS:
        raise ValueError("config.METHOD_CONFIGS must contain at least one method")
    configured = []
    for name, kwargs in config.METHOD_CONFIGS.items():
        if name not in METHODS:
            registered = ", ".join(sorted(METHODS)) or "(none)"
            raise KeyError(
                f"Configured method '{name}' is not registered. "
                f"Registered methods: {registered}"
            )
        configured.append((name, METHODS[name], dict(kwargs)))
    return configured


def _time_method(method, image, kwargs) -> tuple[Any, float]:
    """Run an enhancement repeatedly and report the median elapsed milliseconds."""
    elapsed_ms = []
    enhanced = None
    for _ in range(TIMING_REPEATS):
        started = time.perf_counter()
        enhanced = method(image, **kwargs)
        elapsed_ms.append((time.perf_counter() - started) * 1000.0)
    return enhanced, statistics.median(elapsed_ms)


def _table(rows: list[dict[str, Any]], score_names) -> pd.DataFrame:
    columns = [_IMAGE_COLUMN, _METHOD_COLUMN, _TIME_COLUMN, *score_names]
    return pd.DataFrame(rows, columns=columns)


def run_reference_benchmark(
    images: Mapping[Any, Any] | Iterable[Any],
    degradation: str,
) -> pd.DataFrame:
    """Enhance degraded images and score each result against its clean image."""
    configured_methods = _configured_methods()
    _load_plugins()
    if not REF_METRICS:
        raise RuntimeError("no reference metrics are registered")
    degrade_image = getattr(degrade, "degrade", None)
    if not callable(degrade_image):
        raise RuntimeError("lib.degrade.degrade is not available")
    rows = []

    for image_name, reference in _image_items(images):
        damaged = degrade_image(reference, degradation)
        for method_name, method, kwargs in configured_methods:
            enhanced, elapsed_ms = _time_method(method, damaged, kwargs)
            row = {
                _IMAGE_COLUMN: image_name,
                _METHOD_COLUMN: method_name,
                _TIME_COLUMN: elapsed_ms,
            }
            row.update(
                (metric_name, float(metric(enhanced, reference)))
                for metric_name, metric in REF_METRICS.items()
            )
            rows.append(row)

    return _table(rows, REF_METRICS)


def run_noref_benchmark(images: Mapping[Any, Any] | Iterable[Any]) -> pd.DataFrame:
    """Enhance real images and compute registered no-reference quality scores."""
    configured_methods = _configured_methods()
    _load_plugins()
    if not NOREF_METRICS:
        raise RuntimeError("no no-reference metrics are registered")
    rows = []

    for image_name, image in _image_items(images):
        for method_name, method, kwargs in configured_methods:
            enhanced, elapsed_ms = _time_method(method, image, kwargs)
            row = {
                _IMAGE_COLUMN: image_name,
                _METHOD_COLUMN: method_name,
                _TIME_COLUMN: elapsed_ms,
            }
            for metric_name, metric in NOREF_METRICS.items():
                if metric_name == "brightness_shift":
                    row[metric_name] = float(metric(enhanced, image))
                else:
                    row[metric_name] = float(metric(enhanced))
            rows.append(row)

    return _table(rows, NOREF_METRICS)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Return each method's mean and sample standard deviation per numeric score."""
    _require_columns(table, (_METHOD_COLUMN,))
    numeric_columns = [
        column
        for column in table.select_dtypes(include="number").columns
        if column != _IMAGE_COLUMN
    ]
    if not numeric_columns:
        raise ValueError("table must contain at least one numeric score column")
    return table.groupby(_METHOD_COLUMN, sort=False)[numeric_columns].agg(["mean", "std"])


def flat_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Format a summary as one row per method with ``mean +/- spread`` cells."""
    if not isinstance(summary.columns, pd.MultiIndex):
        raise TypeError("summary must be the grouped output of summarize()")

    flat = pd.DataFrame(index=summary.index)
    metrics_found = summary.columns.get_level_values(0).unique()
    for metric_name in metrics_found:
        if (metric_name, "mean") not in summary.columns or (
            metric_name,
            "std",
        ) not in summary.columns:
            raise ValueError("summary columns must contain mean and std for each score")
        means = summary[(metric_name, "mean")]
        spreads = summary[(metric_name, "std")]
        flat[metric_name] = [
            f"{mean:.3f} +/- {spread:.3f}"
            if pd.notna(spread)
            else f"{mean:.3f} +/- NA"
            for mean, spread in zip(means, spreads)
        ]
    flat.index.name = _METHOD_COLUMN
    return flat.reset_index()


def paired_test(
    table: pd.DataFrame,
    metric: str,
    method_a: str,
    method_b: str,
):
    """Run a two-sided paired Wilcoxon signed-rank test across matched images."""
    if method_a == method_b:
        raise ValueError("method_a and method_b must be different methods")
    _require_columns(table, (_IMAGE_COLUMN, _METHOD_COLUMN, metric))
    selected = table.loc[
        table[_METHOD_COLUMN].isin((method_a, method_b)),
        [_IMAGE_COLUMN, _METHOD_COLUMN, metric],
    ]
    if selected.duplicated([_IMAGE_COLUMN, _METHOD_COLUMN]).any():
        raise ValueError("table must have at most one row per image and method")

    paired = selected.pivot(index=_IMAGE_COLUMN, columns=_METHOD_COLUMN, values=metric)
    missing_methods = {method_a, method_b} - set(paired.columns)
    if missing_methods:
        raise ValueError(f"method(s) not found in table: {', '.join(sorted(missing_methods))}")
    paired = paired[[method_a, method_b]].dropna()
    if paired.empty:
        raise ValueError("no images have scores for both methods")
    differences = paired[method_a] - paired[method_b]
    zero_method = "zsplit" if (differences == 0).all() else "wilcox"
    return wilcoxon(
        paired[method_a],
        paired[method_b],
        alternative="two-sided",
        zero_method=zero_method,
    )


def winner_counts(table: pd.DataFrame, metric: str) -> pd.Series:
    """Count per-image best scores for every method; exact ties count for each."""
    _require_columns(table, (_IMAGE_COLUMN, _METHOD_COLUMN, metric))
    methods_in_table = table[_METHOD_COLUMN].drop_duplicates().tolist()
    counts = pd.Series(0, index=methods_in_table, dtype="int64", name="wins")
    direction = _metric_direction(metric)

    for _, image_scores in table.groupby(_IMAGE_COLUMN, sort=False):
        scores = image_scores.dropna(subset=[metric])
        if scores.empty:
            continue
        if "brightness_shift" in metric.lower():
            ranked_scores = scores[metric].abs()
            best_score = ranked_scores.min()
        else:
            ranked_scores = scores[metric]
            best_score = ranked_scores.min() if direction == "min" else ranked_scores.max()
        winners = scores.loc[ranked_scores == best_score, _METHOD_COLUMN].unique()
        counts.loc[winners] += 1
    counts.index.name = _METHOD_COLUMN
    return counts


def _require_columns(table: pd.DataFrame, required) -> None:
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise KeyError(f"table is missing required column(s): {', '.join(missing)}")