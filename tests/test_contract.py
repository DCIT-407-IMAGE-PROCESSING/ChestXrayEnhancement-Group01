import importlib
import pkgutil

import cv2
import numpy as np
import pytest

import lib.degrade
import lib.methods
import lib.metrics
from lib.registry import METHODS, NOREF_METRICS, REF_METRICS
from lib.tuning import best_value, split_images, sweep


# Import every module so that everyone's methods and scores get registered.
for package in (lib.methods, lib.metrics):
    for module in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{package.__name__}.{module.name}")


def _project_names(registry):
    """Names registered by the project, not by other test files."""
    return sorted(n for n, f in registry.items() if f.__module__.startswith("lib."))


METHOD_NAMES = _project_names(METHODS)
REF_NAMES = _project_names(REF_METRICS)
NOREF_NAMES = _project_names(NOREF_METRICS)
DEGRADATION_KINDS = tuple(getattr(lib.degrade, "KINDS", ()))


def _sample_image():
    """A repeatable low-contrast image, not square so shape mix-ups show."""
    rng = np.random.default_rng(42)
    return rng.integers(60, 190, size=(96, 128), dtype=np.uint8)


def test_split_images_is_disjoint_and_repeatable():
    images = list(range(10))
    tuning_a, test_a = split_images(images, 0.6, seed=7)
    tuning_b, test_b = split_images(images, 0.6, seed=7)
    assert tuning_a == tuning_b
    assert test_a == test_b
    assert set(tuning_a).isdisjoint(test_a)
    assert set(tuning_a) | set(test_a) == set(images)


def test_sweep_and_best_value():
    reference = np.ones((4, 4), dtype=np.float32)
    table = sweep(
        [reference],
        lambda image, strength: image * strength,
        "strength",
        [0.5, 1.0],
        lambda image: image,
    )
    assert best_value(table, "strength", "mse") == 1.0


@pytest.mark.parametrize("name", METHOD_NAMES)
def test_method_returns_uint8_same_shape_and_repeats(name):
    image = _sample_image()
    before = image.copy()

    first = METHODS[name](image)
    second = METHODS[name](image)

    assert first.dtype == np.uint8
    assert first.shape == image.shape
    assert np.array_equal(first, second)
    assert np.array_equal(image, before), "method changed its input"


@pytest.mark.parametrize("name", METHOD_NAMES)
def test_method_handles_flat_grey_image(name):
    flat = np.full((96, 128), 128, dtype=np.uint8)

    result = METHODS[name](flat)

    assert result.dtype == np.uint8
    assert result.shape == flat.shape


@pytest.mark.parametrize("name", REF_NAMES)
def test_reference_score_is_finite(name):
    image = _sample_image()
    for enhanced in (image, 255 - image):
        assert np.isfinite(REF_METRICS[name](enhanced, image))


@pytest.mark.parametrize("name", NOREF_NAMES)
def test_noreference_score_is_finite(name):
    image = _sample_image()
    flat = np.zeros_like(image)
    for enhanced in (image, flat):
        assert np.isfinite(NOREF_METRICS[name](enhanced, image))
        assert np.isfinite(NOREF_METRICS[name](enhanced))


def test_hist_eq_matches_opencv():
    image = _sample_image()

    ours = METHODS["hist_eq"](image)
    opencv = cv2.equalizeHist(image)

    # Allow one grey level for rounding differences.
    assert np.max(np.abs(ours.astype(int) - opencv.astype(int))) <= 1


@pytest.mark.skipif("gamma" not in METHOD_NAMES, reason="gamma is not written yet")
def test_gamma_one_is_identity():
    image = _sample_image()

    assert np.array_equal(METHODS["gamma"](image, gamma=1.0), image)


@pytest.mark.skipif(not DEGRADATION_KINDS, reason="degradations are not merged yet")
@pytest.mark.parametrize("kind", DEGRADATION_KINDS or ["none"])
def test_degradation_returns_uint8_same_shape(kind):
    image = _sample_image()

    result = lib.degrade.degrade(image, kind)

    assert result.dtype == np.uint8
    assert result.shape == image.shape