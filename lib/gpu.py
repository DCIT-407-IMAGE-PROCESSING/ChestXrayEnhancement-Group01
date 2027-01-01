"""GPU acceleration helpers using OpenCV OpenCL (cv2.UMat) with safe CPU fallback."""

from __future__ import annotations

import cv2
import numpy as np

from .data import to_uint8_gray
from .metrics.noreference import (
    brightness_shift,
    dynamic_range,
    eme,
    entropy,
    rms_contrast,
    sharpness as sharpness_cpu,
)
from .metrics.reference import (
    DEFAULT_DATA_RANGE,
    IDENTICAL_PSNR,
    SSIM_K1,
    SSIM_K2,
    SSIM_SIGMA,
    SSIM_WINDOW,
    _gaussian_window,
    psnr,
    ssim as ssim_cpu,
)
from .registry import METHODS

__all__ = [
    "gpu_available",
    "gpu_info",
    "enhance_gpu",
    "ssim_gpu",
    "evaluate_ref_gpu",
    "evaluate_noref_gpu",
]

_KERNEL_CACHE: dict[tuple[int, float], cv2.UMat] = {}
_GPU_PROBED: bool | None = None


def gpu_available() -> bool:
    """Return True if an OpenCV OpenCL GPU device is available and verified working."""
    global _GPU_PROBED
    if _GPU_PROBED is not None:
        return _GPU_PROBED

    try:
        if not cv2.ocl.haveOpenCL():
            _GPU_PROBED = False
            return False
        cv2.ocl.setUseOpenCL(True)
        dev = cv2.ocl.Device.getDefault()
        if not (dev.available() and cv2.ocl.useOpenCL()):
            _GPU_PROBED = False
            return False
        probe = cv2.UMat(np.zeros((16, 16), dtype=np.uint8))
        _ = cv2.GaussianBlur(probe, (3, 3), 0.0).get()
        _GPU_PROBED = True
        return True
    except Exception:
        try:
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass
        _GPU_PROBED = False
        return False


def gpu_info() -> dict[str, object]:
    """Return active compute backend and device name."""
    if gpu_available():
        dev = cv2.ocl.Device.getDefault()
        return {
            "available": True,
            "backend": "OpenCL (cv2.UMat)",
            "device": str(dev.name()),
            "vendor": str(dev.vendorName()),
        }
    return {
        "available": False,
        "backend": "CPU (NumPy/OpenCV)",
        "device": "CPU",
        "vendor": "CPU",
    }


def _ssim_kernel_umat() -> cv2.UMat:
    key = (SSIM_WINDOW, SSIM_SIGMA)
    if key not in _KERNEL_CACHE:
        w = _gaussian_window(SSIM_WINDOW, SSIM_SIGMA).astype(np.float32)
        _KERNEL_CACHE[key] = cv2.UMat(w)
    return _KERNEL_CACHE[key]


def enhance_gpu(method_name: str, image, **kwargs) -> np.ndarray:
    """Run a registered enhancement method on GPU via cv2.UMat, falling back to CPU."""
    if not gpu_available():
        return METHODS[method_name](image, **kwargs)
    try:
        return _enhance_gpu_impl(method_name, image, **kwargs)
    except cv2.error:
        return METHODS[method_name](image, **kwargs)


def _enhance_gpu_impl(method_name: str, image, **kwargs) -> np.ndarray:
    gray = to_uint8_gray(np.asarray(image))

    # Fast 1-pass LUT methods run sub-millisecond on CPU (faster than PCIe upload)
    if method_name in ("baseline", "gamma", "auto_gamma", "hist_eq"):
        return METHODS[method_name](gray, **kwargs)

    if method_name == "clahe":
        clip_limit = float(kwargs.get("clip_limit", 2.0))
        tile_grid = kwargs.get("tile_grid", (8, 8))
        if isinstance(tile_grid, int):
            tile_grid = (tile_grid, tile_grid)
        u_img = cv2.UMat(gray)
        engine = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(int(tile_grid[0]), int(tile_grid[1])),
        )
        return engine.apply(u_img).get()

    if method_name == "clahe_sharpen":
        clip_limit = float(kwargs.get("clip_limit", 2.0))
        tile_grid = kwargs.get("tile_grid", (8, 8))
        if isinstance(tile_grid, int):
            tile_grid = (tile_grid, tile_grid)
        amount = float(kwargs.get("amount", 1.0))

        u_img = cv2.UMat(gray)
        engine = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(int(tile_grid[0]), int(tile_grid[1])),
        )
        u_enh = engine.apply(u_img)
        if amount == 0.0:
            return u_enh.get()
        u_blur = cv2.GaussianBlur(u_enh, (3, 3), sigmaX=0)
        u_sharp = cv2.addWeighted(u_enh, 1.0 + amount, u_blur, -amount, 0.0)
        return u_sharp.get()

    return METHODS[method_name](image, **kwargs)


def ssim_gpu(enhanced, reference, data_range: float = DEFAULT_DATA_RANGE) -> float:
    """Compute SSIM on GPU via OpenCL cv2.UMat float32 convolutions, falling back to CPU."""
    if not gpu_available():
        return ssim_cpu(enhanced, reference, data_range=data_range)
    try:
        return _ssim_gpu_impl(enhanced, reference, data_range=data_range)
    except cv2.error:
        return ssim_cpu(enhanced, reference, data_range=data_range)


def _ssim_gpu_impl(enhanced, reference, data_range: float = DEFAULT_DATA_RANGE) -> float:
    enh = np.asarray(enhanced, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    if enh.shape != ref.shape or enh.ndim != 2 or min(enh.shape) < SSIM_WINDOW:
        return ssim_cpu(enhanced, reference, data_range=data_range)

    kernel = _ssim_kernel_umat()
    c1 = float((SSIM_K1 * data_range) ** 2)
    c2 = float((SSIM_K2 * data_range) ** 2)

    u_ref = cv2.UMat(ref)
    u_enh = cv2.UMat(enh)

    mu_r = cv2.filter2D(u_ref, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
    mu_e = cv2.filter2D(u_enh, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)

    mu_r_sq = cv2.multiply(mu_r, mu_r)
    mu_e_sq = cv2.multiply(mu_e, mu_e)
    mu_re = cv2.multiply(mu_r, mu_e)

    var_r = cv2.subtract(
        cv2.filter2D(cv2.multiply(u_ref, u_ref), cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT),
        mu_r_sq,
    )
    var_e = cv2.subtract(
        cv2.filter2D(cv2.multiply(u_enh, u_enh), cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT),
        mu_e_sq,
    )
    cov_re = cv2.subtract(
        cv2.filter2D(cv2.multiply(u_ref, u_enh), cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT),
        mu_re,
    )

    num1 = cv2.add(cv2.multiply(mu_re, 2.0), c1)
    num2 = cv2.add(cv2.multiply(cov_re, 2.0), c2)
    den1 = cv2.add(cv2.add(mu_r_sq, mu_e_sq), c1)
    den2 = cv2.add(cv2.add(var_r, var_e), c2)
    ssim_map = cv2.divide(cv2.multiply(num1, num2), cv2.multiply(den1, den2))
    mean_val = float(cv2.mean(ssim_map)[0])
    return float(np.clip(mean_val, -1.0, 1.0))


def evaluate_ref_gpu(enhanced, reference) -> dict[str, float]:
    """Compute PSNR and GPU-accelerated SSIM."""
    p = psnr(enhanced, reference)
    s = 1.0 if p == IDENTICAL_PSNR else ssim_gpu(enhanced, reference)
    return {"PSNR": p, "SSIM": s}


def evaluate_noref_gpu(enhanced, original=None) -> dict[str, float]:
    """Compute all canonical no-reference metrics with GPU-accelerated Sobel sharpness."""
    gray = to_uint8_gray(np.asarray(enhanced))
    if gpu_available():
        try:
            u_f = cv2.UMat(gray.astype(np.float32))
            gx = cv2.Sobel(u_f, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(u_f, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(gx, gy)
            sharp_val = float(cv2.mean(mag)[0])
        except cv2.error:
            sharp_val = sharpness_cpu(gray)
    else:
        sharp_val = sharpness_cpu(gray)

    return {
        "rms_contrast": rms_contrast(gray),
        "entropy": entropy(gray),
        "dynamic_range": dynamic_range(gray),
        "sharpness": sharp_val,
        "eme": eme(gray),
        "brightness_shift": brightness_shift(gray, original),
    }
