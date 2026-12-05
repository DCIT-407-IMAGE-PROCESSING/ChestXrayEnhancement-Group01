
# Dictionaries for storing registered functions

METHODS = {}
REF_METRICS = {}
NOREF_METRICS = {}


# Register image enhancement methods
def register_method(name):
    def decorator(function):
        if name in METHODS:
            raise ValueError(f"Method '{name}' is already registered")

        METHODS[name] = function
        return function

    return decorator


# Register reference-based image quality metrics
def register_ref_metric(name):
    def decorator(function):
        if name in REF_METRICS:
            raise ValueError(f"Reference metric '{name}' is already registered")

        REF_METRICS[name] = function
        return function

    return decorator


# Register no-reference image quality metrics
def register_noref_metric(name):
    def decorator(function):
        if name in NOREF_METRICS:
            raise ValueError(f"No-reference metric '{name}' is already registered")

        NOREF_METRICS[name] = function
        return function

    return decorator
