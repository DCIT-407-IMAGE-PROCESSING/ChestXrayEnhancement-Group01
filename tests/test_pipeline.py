import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from lib import config
from lib import methods  # noqa: F401 - registers all methods
from lib.benchmark import (
    image_label,
    run_benchmark,
    run_degradation_benchmark,
    select_best_constrained,
    summarize_benchmark,
)
from lib.degrade import apply_degradation, dark, low_contrast, washed_out
from lib.metrics import noreference
from lib.registry import METHODS, NOREF_METRICS
from lib.synthetic import make_synthetic_dataset, make_synthetic_xray
from lib.viz import (
    plot_benchmark_bars,
    plot_degradation_recovery,
    plot_histogram_comparison,
    plot_method_comparison,
    plot_multi_histograms,
)


def test_all_config_methods_are_registered_and_unpackable():
    img = make_synthetic_xray(size=(128, 128), seed=1)
    for name, kwargs in config.METHOD_CONFIGS.items():
        assert name in METHODS
        out = METHODS[name](img, **kwargs)
        assert isinstance(out, np.ndarray)
        assert out.dtype == np.uint8
        assert out.shape == img.shape


def test_gamma_and_baseline_behaviour():
    img = make_synthetic_xray(size=(128, 128), seed=2)
    assert np.array_equal(METHODS["baseline"](img), img)
    assert np.array_equal(METHODS["gamma"](img, gamma=1.0), img)
    assert METHODS["gamma"](img, gamma=2.0).mean() < img.mean()
    assert METHODS["gamma"](img, gamma=0.5).mean() > img.mean()


def test_degradations_have_expected_directional_effects():
    img = make_synthetic_xray(size=(128, 128), seed=3)
    d_dark = dark(img)
    d_washed = washed_out(img)
    d_low = low_contrast(img)

    assert d_dark.mean() < img.mean()
    assert d_washed.mean() > img.mean()
    assert d_low.std() < img.std()
    assert np.array_equal(apply_degradation(img, "dark"), d_dark)

    with pytest.raises(ValueError):
        apply_degradation(img, "unknown_kind")


def test_body_mask_excludes_black_border_and_noref_metrics_registered():
    img = make_synthetic_xray(size=(128, 128), seed=4)
    mask = noreference.body_mask(img)
    assert mask.shape == img.shape
    assert mask.dtype == bool
    # Corners of synthetic X-ray are pure-black border and should be excluded
    assert not mask[0, 0]
    assert mask[64, 64]

    for metric_name in ("entropy", "sharpness", "noise", "contrast", "clipped_fraction"):
        assert metric_name in NOREF_METRICS

    unmasked_clip = noreference.clipped_fraction(img, use_body_mask=False)
    masked_clip = noreference.clipped_fraction(img, use_body_mask=True)
    assert masked_clip < unmasked_clip


def test_benchmark_and_degradation_recovery_pipeline():
    dataset = make_synthetic_dataset(n=4, size=(128, 128), seed=10)
    assert image_label("MCUCXR_0001_0.png") == "normal"
    assert image_label("MCUCXR_0002_1.png") == "abnormal"
    assert image_label("other.png") == "unknown"

    direct = run_benchmark(dataset, use_body_mask=True)
    assert len(direct) == len(dataset) * len(config.METHOD_CONFIGS)
    assert set(direct["label"]) == {"normal", "abnormal"}

    summary = summarize_benchmark(direct, group_by=("method",))
    assert len(summary) == len(config.METHOD_CONFIGS)

    deg = run_degradation_benchmark(dataset, degradations=("dark", "low_contrast"), use_body_mask=True)
    assert len(deg) == len(dataset) * 2 * len(config.METHOD_CONFIGS)
    deg_summary = summarize_benchmark(deg, group_by=("degradation", "method"))
    assert "PSNR_mean" in deg_summary.columns and "SSIM_mean" in deg_summary.columns


def test_select_best_constrained_respects_noise_ceiling():
    df = pd.DataFrame(
        [
            {"clip_limit": 1.0, "sharpness": 380.0, "noise": 7.8},
            {"clip_limit": 2.0, "sharpness": 430.0, "noise": 8.2},
            {"clip_limit": 8.0, "sharpness": 600.0, "noise": 11.5},
        ]
    )
    best = select_best_constrained(df, "clip_limit", baseline_noise=7.4, max_noise_ratio=1.15)
    assert best == 2.0


def test_visualizations_render_without_error(tmp_path):
    img = make_synthetic_xray(size=(128, 128), seed=5)
    enhanced = {
        "clahe": METHODS["clahe"](img),
        "gamma": METHODS["gamma"](img),
    }
    degraded = dark(img)

    figs = [
        plot_method_comparison(img, enhanced, save_path=tmp_path / "cmp.png"),
        plot_degradation_recovery(img, degraded, enhanced, degradation_name="dark", save_path=tmp_path / "rec.png"),
        plot_histogram_comparison(img, enhanced["clahe"], method_name="CLAHE", save_path=tmp_path / "hist.png"),
        plot_multi_histograms(img, enhanced, save_path=tmp_path / "mhist.png"),
    ]
    summary = pd.DataFrame(
        [
            {"method": "clahe", "sharpness_mean": 400.0, "sharpness_std": 20.0, "noise_mean": 8.0, "noise_std": 0.5, "contrast_mean": 50.0, "contrast_std": 3.0},
            {"method": "gamma", "sharpness_mean": 300.0, "sharpness_std": 15.0, "noise_mean": 7.0, "noise_std": 0.4, "contrast_mean": 45.0, "contrast_std": 2.5},
        ]
    )
    figs.append(plot_benchmark_bars(summary, save_path=tmp_path / "bars.png"))

    for fig in figs:
        plt.close(fig)
    assert (tmp_path / "cmp.png").exists()
    assert (tmp_path / "bars.png").exists()
