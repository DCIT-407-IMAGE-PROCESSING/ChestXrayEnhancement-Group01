"""Run the project's no-reference and degradation-recovery benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

from lib import config
from lib.benchmark import (
    flat_table,
    run_noref_benchmark,
    run_reference_benchmark,
    summarize,
    winner_counts,
)
from lib.data import get_dataset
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
    args = parser.parse_args()

    if args.synthetic or not config.IMAGE_DIR.exists() or not any(config.IMAGE_DIR.glob("*.png")):
        images = make_synthetic_dataset(n=args.n, size=config.IMAGE_SIZE, seed=config.SEED)
        source = "synthetic"
    else:
        images = get_dataset(n=args.n)
        source = str(config.IMAGE_DIR)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(images)} images from {source}")

    # 1. No-reference benchmark
    noref_df = run_noref_benchmark(images)
    noref_summary = flat_table(summarize(noref_df))
    noref_df.to_csv(args.output_dir / "benchmark_noref_per_image.csv", index=False)
    noref_summary.to_csv(args.output_dir / "benchmark_noref_summary.csv", index=False)

    print("\n=== No-Reference Benchmark (mean +/- std) ===")
    print(noref_summary.to_string(index=False))
    print("\nSharpness wins:", winner_counts(noref_df, "sharpness").to_dict())

    # 2. Degradation-recovery reference benchmarks
    for deg_name in config.DEGRADATIONS:
        ref_df = run_reference_benchmark(images, deg_name)
        ref_summary = flat_table(summarize(ref_df))
        ref_df.to_csv(args.output_dir / f"benchmark_ref_{deg_name}.csv", index=False)
        print(f"\n=== Degradation Recovery: {deg_name} ===")
        print(ref_summary.to_string(index=False))


if __name__ == "__main__":
    main()
