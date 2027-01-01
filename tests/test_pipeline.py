from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from lib import config
from lib import methods as _methods  # noqa: F401
from lib.benchmark import flat_table, run_noref_benchmark, run_reference_benchmark, summarize
from lib.degrade import KINDS, degrade, overexpose, reduce_contrast, underexpose
from lib.gpu import enhance_gpu, gpu_info, ssim_gpu
from lib.metrics.reference import ssim as ssim_cpu
from lib.registry import METHODS
from lib.synthetic import make_phantom, make_phantom_set
from lib.viz import (
    plot_difference,
    plot_grid,
    plot_histogram_comparison,
    plot_metric_bars,
    plot_multi_histograms,
    plot_zoom,
)


def test_all_config_methods_are_registered_and_unpackable():
    img = make_phantom(seed=1, size=(128, 128))
    for name, kwargs in config.METHOD_CONFIGS.items():
        assert name in METHODS
        out = METHODS[name](img, **kwargs)
        assert isinstance(out, np.ndarray)
        assert out.dtype == np.uint8
        assert out.shape == img.shape


def test_degradations_have_expected_directional_effects():
    img = make_phantom(seed=3, size=(128, 128))
    assert set(KINDS) == {"low_contrast", "dark", "bright", "hazy_noisy"}
    assert underexpose(img).mean() < img.mean()
    assert overexpose(img).mean() > img.mean()
    assert reduce_contrast(img).std() < img.std()
    assert np.array_equal(degrade(img, "dark"), underexpose(img, 0.35))
    assert np.array_equal(degrade(img, "washed_out"), degrade(img, "low_contrast"))

    with pytest.raises(ValueError):
        degrade(img, "unknown_kind")


def test_main_benchmarks_work_end_to_end_on_synthetic_dataset():
    dataset = make_phantom_set(4, size=(128, 128), seed=10)
    noref_df = run_noref_benchmark(dataset)
    assert len(noref_df) == len(dataset) * len(config.METHOD_CONFIGS)
    flat = flat_table(summarize(noref_df))
    assert len(flat) == len(config.METHOD_CONFIGS)

    ref_df = run_reference_benchmark(dataset, "dark")
    assert len(ref_df) == len(dataset) * len(config.METHOD_CONFIGS)
    assert {"PSNR", "SSIM"}.issubset(ref_df.columns)


def test_visualizations_render_without_error(tmp_path):
    img = make_phantom(seed=5, size=(128, 128))
    enhanced = {
        "clahe": METHODS["clahe"](img),
        "clahe_sharpen": METHODS["clahe_sharpen"](img),
    }

    figs = [
        plot_grid({"orig": img, **enhanced}),
        plot_zoom({"orig": img, **enhanced}, box=(16, 16, 48, 48)),
        plot_difference(img, enhanced),
        plot_histogram_comparison(img, enhanced["clahe"], method_name="CLAHE", save_path=tmp_path / "hist.png"),
        plot_multi_histograms(img, enhanced, save_path=tmp_path / "mhist.png"),
        plot_metric_bars({"clahe": {"sharpness": [10.0, 12.0]}, "gamma": {"sharpness": [8.0, 9.0]}}, "sharpness"),
    ]
    for fig in figs:
        plt.close(fig)
    assert (tmp_path / "hist.png").exists()


def test_ui_bridge_dispatch_list_process_and_benchmark():
    from scripts.ui_bridge import dispatch

    listed = dispatch({"cmd": "list_images"})
    assert listed["ok"] is True
    assert len(listed["images"]) >= 6

    processed = dispatch(
        {
            "cmd": "process",
            "image_id": "synth:0",
            "degradation": "dark",
            "method": "clahe_sharpen",
            "clip_limit": 2.0,
            "tile_grid": 8,
            "amount": 1.0,
        }
    )
    assert processed["ok"] is True
    assert len(processed["original_hist"]) == 64
    assert "rms_contrast" in processed["enhanced_metrics"]
    assert "eme" in processed["enhanced_metrics"]
    assert "PSNR" in processed["reference_metrics"]


def test_gpu_acceleration_and_cpu_fallback(monkeypatch):
    import lib.gpu as gpu_mod

    info = gpu_info()
    assert "device" in info and "backend" in info

    img = make_phantom(seed=7, size=(128, 128))
    enh_gpu = enhance_gpu("clahe_sharpen", img, clip_limit=2.0, tile_grid=(8, 8), amount=1.0)
    enh_cpu = METHODS["clahe_sharpen"](img, clip_limit=2.0, tile_grid=(8, 8), amount=1.0)
    assert enh_gpu.shape == enh_cpu.shape
    assert enh_gpu.dtype == np.uint8
    assert ssim_gpu(enh_cpu, img) == pytest.approx(ssim_cpu(enh_cpu, img), abs=1e-3)

    monkeypatch.setattr(gpu_mod, "gpu_available", lambda: False)
    assert gpu_mod.gpu_info()["device"] == "CPU"
    out_fallback = enhance_gpu("clahe", img)
    assert np.array_equal(out_fallback, METHODS["clahe"](img))


def test_ui_bridge_reads_embedded_bundle_when_data_dir_missing(monkeypatch):
    import scripts.ui_bridge as bridge

    bundle = Path("ui-shell/assets/dataset_512.zip")
    if not bundle.exists():
        pytest.skip("Embedded dataset bundle not present")

    monkeypatch.setenv("CHEST_XRAY_BUNDLE", str(bundle.resolve()))
    monkeypatch.setattr(bridge, "_has_real_dir", lambda: False)

    listed = bridge.dispatch({"cmd": "list_images"})
    assert listed["ok"] is True
    embedded = [item for item in listed["images"] if item["source"] == "embedded"]
    assert len(embedded) == 50

    res = bridge.dispatch({"cmd": "process", "image_id": embedded[0]["id"], "method": "clahe"})
    assert res["ok"] is True
    assert res["enhanced_png"]
