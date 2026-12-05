import numpy as np

from lib.tuning import sweep
from scripts.run_real_data_sweeps import _gamma_metrics, _image_metrics


def test_image_metrics_report_entropy_and_near_limit_fraction():
    metrics = _image_metrics(np.array([[0, 0, 255, 255]], dtype=np.uint8))

    assert metrics["entropy"] == 1.0
    assert metrics["clipped_fraction"] == 1.0


def test_gamma_one_preserves_image_metrics():
    image = np.array([[0, 32, 127, 255]], dtype=np.uint8)

    assert _gamma_metrics(image, 1.0) == _image_metrics(image)


def test_sweep_mean_score_uses_first_returned_metric():
    image = np.array([[0, 255]], dtype=np.uint8)
    table = sweep(
        [image],
        lambda _image, strength: {"entropy": strength},
        "strength",
        [0.75],
        None,
    )
    row = table[0] if isinstance(table, list) else table.iloc[0]

    assert row["mean_score"] == row["entropy"] == 0.75
