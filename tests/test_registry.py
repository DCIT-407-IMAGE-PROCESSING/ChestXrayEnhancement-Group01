import pytest

from lib.registry import (
    METHODS,
    NOREF_METRICS,
    REF_METRICS,
    register_method,
    register_noref_metric,
    register_ref_metric,
)


def test_registry_registers_and_rejects_duplicates():
    method_name = "_test_dummy_method"
    ref_name = "_test_dummy_ref"
    noref_name = "_test_dummy_noref"

    try:
        @register_method(method_name)
        def _dummy_method(image):
            return image

        @register_ref_metric(ref_name)
        def _dummy_ref(enhanced, reference):
            return 30.0

        @register_noref_metric(noref_name)
        def _dummy_noref(image):
            return 50.0

        assert METHODS[method_name] is _dummy_method
        assert REF_METRICS[ref_name] is _dummy_ref
        assert NOREF_METRICS[noref_name] is _dummy_noref

        with pytest.raises(ValueError):
            register_method(method_name)(lambda image: image)
        with pytest.raises(ValueError):
            register_ref_metric(ref_name)(lambda enhanced, reference: 0.0)
        with pytest.raises(ValueError):
            register_noref_metric(noref_name)(lambda image: 0.0)
    finally:
        METHODS.pop(method_name, None)
        REF_METRICS.pop(ref_name, None)
        NOREF_METRICS.pop(noref_name, None)
