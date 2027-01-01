"""Run the full enhancement and degradation-recovery benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from lib import config
from lib.benchmark import (
    run_benchmark,
    run_degradation_benchmark,
    summarize_benchmark,
)
from lib.data import get_dataset
from lib.gpu import gpu_info
from lib.synthetic import make_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.PROJECT_ROOT / "results",
        help="Directory where benchmark CSV tables will be written.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=config.N_IMAGES,
        help="Maximum number of images to evaluate.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic X-ray phantoms instead of data/images/.",
    )
    parser.add_argument(
        "--no-body-mask",
        action="store_true",
        help="Compute no-reference metrics on full images including black borders.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution instead of OpenCV OpenCL GPU acceleration.",
    )
    args = parser.parse_args()

    if args.synthetic or not config.IMAGE_DIR.exists():
        images = make_synthetic_dataset(n=args.n, size=config.IMAGE_SIZE, seed=config.SEED)
        source = "synthetic"
    else:
        images = get_dataset(n=args.n)
        source = str(config.IMAGE_DIR)

    use_body_mask = not args.no_body_mask
    use_gpu = not args.cpu
    dev_info = gpu_info() if use_gpu else {"device": "CPU (forced)", "backend": "CPU"}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loaded {len(images)} images from {source} "
        f"(body_mask={use_body_mask}, device={dev_info['device']} [{dev_info['backend']}])"
    )

    # 1. Direct enhancement benchmark (overall + stratified by Normal / Abnormal)
    direct_df = run_benchmark(images, use_body_mask=use_body_mask, use_gpu=use_gpu)
    direct_summary = summarize_benchmark(direct_df, group_by=("method",))
    stratified_summary = summarize_benchmark(direct_df, group_by=("method", "label"))

    direct_df.to_csv(args.output_dir / "benchmark_per_image.csv", index=False)
    direct_summary.to_csv(args.output_dir / "benchmark_summary.csv", index=False)
    stratified_summary.to_csv(args.output_dir / "benchmark_by_label.csv", index=False)

    print("\n=== Direct Enhancement Summary ===")
    print(direct_summary[["method", "sharpness_mean", "noise_mean", "contrast_mean", "SSIM_mean", "ms_mean"]].to_string(index=False))

    print("\n=== Normal vs. Abnormal Summary ===")
    print(stratified_summary[["method", "label", "sharpness_mean", "noise_mean", "contrast_mean"]].to_string(index=False))

    # 2. Degradation-recovery benchmark (PSNR/SSIM vs clean original)
    deg_df = run_degradation_benchmark(images, use_body_mask=use_body_mask, use_gpu=use_gpu)
    deg_summary = summarize_benchmark(deg_df, group_by=("degradation", "method"))

    deg_df.to_csv(args.output_dir / "degradation_recovery_per_image.csv", index=False)
    deg_summary.to_csv(args.output_dir / "degradation_recovery_summary.csv", index=False)

    print("\n=== Degradation Recovery Summary (vs. clean original) ===")
    print(deg_summary[["degradation", "method", "PSNR_mean", "SSIM_mean", "sharpness_mean", "noise_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
