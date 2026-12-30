import numpy as np
import pandas as pd
import pytest

from lib import benchmark
from lib.registry import METHODS


def _configure_identity(monkeypatch):
    monkeypatch.setattr(benchmark.config, "METHOD_CONFIGS", {"identity": {}})
    monkeypatch.setitem(METHODS, "identity", lambda image: image.copy())
    monkeypatch.setattr(benchmark, "TIMING_REPEATS", 3)


def test_reference_benchmark_records_one_row_per_image_and_method(monkeypatch):
    _configure_identity(monkeypatch)
    monkeypatch.setattr(
        benchmark.degrade,
        "degrade",
        lambda image, kind: image // 2 if kind == "dark" else image,
        raising=False,
    )
    clean = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)

    table = benchmark.run_reference_benchmark({"case.png": clean}, "dark")

    assert len(table) == 1
    assert table.loc[0, "image"] == "case.png"
    assert table.loc[0, "method"] == "identity"
    assert table.loc[0, "PSNR"] < 100
    assert "SSIM" in table.columns
    assert table.loc[0, "time_ms"] >= 0


def test_noref_benchmark_scores_enhanced_real_images(monkeypatch):
    _configure_identity(monkeypatch)
    monkeypatch.setitem(
        METHODS,
        "identity",
        lambda image: np.clip(image.astype(np.int16) + 4, 0, 255).astype(np.uint8),
    )
    image = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)

    table = benchmark.run_noref_benchmark([image])

    assert len(table) == 1
    assert table.loc[0, "image"] == 0
    assert "entropy" in table.columns
    assert "rms_contrast" in table.columns
    assert table.loc[0, "brightness_shift"] == pytest.approx(4.0, abs=0.05)


def test_summary_flat_table_and_winner_counts():
    table = pd.DataFrame(
        [
            {"image": "one", "method": "a", "mse": 1.0, "PSNR": 20.0, "brightness_shift": 1.0},
            {"image": "one", "method": "b", "mse": 2.0, "PSNR": 22.0, "brightness_shift": -2.0},
            {"image": "two", "method": "a", "mse": 3.0, "PSNR": 24.0, "brightness_shift": -5.0},
            {"image": "two", "method": "b", "mse": 3.0, "PSNR": 23.0, "brightness_shift": 4.0},
        ]
    )

    summary = benchmark.summarize(table)
    flat = benchmark.flat_table(summary)

    assert flat.columns.tolist() == ["method", "mse", "PSNR", "brightness_shift"]
    assert flat.loc[flat["method"] == "a", "mse"].item() == "2.000 +/- 1.414"
    assert benchmark.winner_counts(table, "mse").to_dict() == {"a": 2, "b": 1}
    assert benchmark.winner_counts(table, "PSNR").to_dict() == {"a": 1, "b": 1}
    assert benchmark.winner_counts(table, "brightness_shift").to_dict() == {"a": 1, "b": 1}


def test_paired_test_compares_only_matched_images():
    table = pd.DataFrame(
        [
            {"image": "one", "method": "a", "score": 3.0},
            {"image": "one", "method": "b", "score": 1.0},
            {"image": "two", "method": "a", "score": 4.0},
            {"image": "two", "method": "b", "score": 2.0},
            {"image": "unpaired", "method": "a", "score": 8.0},
        ]
    )

    result = benchmark.paired_test(table, "score", "a", "b")

    assert result.pvalue >= 0
    assert result.pvalue <= 1


def test_paired_test_reports_no_difference_when_all_pairs_are_equal():
    table = pd.DataFrame(
        [
            {"image": "one", "method": "a", "score": 3.0},
            {"image": "one", "method": "b", "score": 3.0},
            {"image": "two", "method": "a", "score": 4.0},
            {"image": "two", "method": "b", "score": 4.0},
        ]
    )

    assert benchmark.paired_test(table, "score", "a", "b").pvalue == 1.0
