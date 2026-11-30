
from cxr.registry import (
    METHODS,
    REF_METRICS,
    NOREF_METRICS,
    register_method,
    register_ref_metric,
    register_noref_metric
)

# Register a sample enhancement method
@register_method("gamma")
def gamma_test(image):
    return image

# Register a sample reference metric
@register_ref_metric("psnr")
def psnr_test(original, enhanced):
    return 30

# Register a sample no-reference metric
@register_noref_metric("brisque")
def brisque_test(image):
    return 50

print("Methods:", list(METHODS.keys()))
print("Reference metrics:", list(REF_METRICS.keys()))
print("No-reference metrics:", list(NOREF_METRICS.keys()))
