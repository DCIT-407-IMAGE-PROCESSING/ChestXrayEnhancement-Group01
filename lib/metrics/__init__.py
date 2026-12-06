"""Image quality metrics.

Importing this package registers the reference and no-reference metrics in
``lib.registry``.
"""

from .reference import IDENTICAL_PSNR, evaluate, mse, psnr, ssim

__all__ = ["psnr", "ssim", "mse", "evaluate", "IDENTICAL_PSNR"]
