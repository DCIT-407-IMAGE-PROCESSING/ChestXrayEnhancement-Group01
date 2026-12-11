from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lib.methods.clahe import TUNABLE, clahe
from lib.metrics.reference import psnr, ssim

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_CLIPS = (1.0, 2.0, 4.0, 8.0)
DEFAULT_TILES = ((2, 2), (4, 4), (8, 8), (16, 16))
METRIC_KEYS = ("sharpness", "noise", "clipped", "entropy", "ssim", "psnr")


def _sharpness(image):
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def _noise(image):
    blurred = cv2.GaussianBlur(image, (0, 0), 1.5)
    return float(np.std(image.astype(np.float64) - blurred.astype(np.float64)))


def _clipped(image):
    return float(((image <= 2) | (image >= 253)).mean())


def _entropy(image):
    counts = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / image.size
    return float(-(probabilities * np.log2(probabilities)).sum())


def _load_images(folder, size, limit):
    paths = sorted(
        path for path in Path(folder).iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"no images in {folder}")
    if limit:
        paths = paths[:limit]

    images = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"could not read {path}")
        if size and max(image.shape) != size:
            image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        images.append((path.name, np.ascontiguousarray(image, dtype=np.uint8)))
    return images


def _measure(original, enhanced):
    return {
        "sharpness": _sharpness(enhanced),
        "noise": _noise(enhanced),
        "clipped": _clipped(enhanced),
        "entropy": _entropy(enhanced),
        "ssim": float(ssim(enhanced, original)),
        "psnr": float(psnr(enhanced, original)),
    }


def _summarise(rows, clips, tiles):
    summary = []
    for tile in tiles:
        label = f"{tile[0]}x{tile[1]}"
        for clip in clips:
            group = [
                row
                for row in rows
                if row["clip_limit"] == clip and row["tile_grid"] == label
            ]
            entry = {"clip_limit": clip, "tile_grid": f"{tile[0]}x{tile[1]}", "images": len(group)}
            for key in METRIC_KEYS:
                values = [row[key] for row in group]
                entry[f"{key}_mean"] = float(np.mean(values))
                entry[f"{key}_std"] = float(np.std(values))
                entry[f"{key}_median"] = float(np.median(values))
            entry["ms_per_image"] = float(np.median([row["ms"] for row in group]))
            summary.append(entry)
    return summary


def _write_csv(rows, path):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(summary, tiles, path, baseline):
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), layout="constrained")
    colours = plt.get_cmap("viridis")(np.linspace(0.1, 0.85, len(tiles)))

    def series(axis, key):
        for colour, tile in zip(colours, tiles):
            entries = [row for row in summary if row["tile_grid"] == f"{tile[0]}x{tile[1]}"]
            x = [row["clip_limit"] for row in entries]
            y = [row[f"{key}_mean"] for row in entries]
            spread = [row[f"{key}_std"] for row in entries]
            line, = axis.plot(x, y, marker="o", color=colour, label=f"tiles {tile[0]}x{tile[1]}")
            axis.fill_between(
                np.array(x), np.array(y) - np.array(spread), np.array(y) + np.array(spread),
                color=colour, alpha=0.15, linewidth=0,
            )

    panels = (
        (axes[0, 0], "sharpness", "Fine detail (Laplacian variance)"),
        (axes[0, 1], "noise", "High-pass noise (sigma)"),
        (axes[1, 0], "ssim", "SSIM against the clean original"),
        (axes[1, 1], "clipped", "Pixels pinned to 0-2 or 253-255"),
    )
    for axis, key, title in panels:
        series(axis, key)
        if key in baseline:
            axis.axhline(
                baseline[key], color="black", linestyle="--", linewidth=1.2,
                label="original (no CLAHE)",
            )
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("clip limit")
        axis.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=9)
    figure.suptitle(
        "CLAHE on the full Montgomery set (50 images): mean with +/-1 standard deviation band",
        fontsize=12,
    )
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _print_summary(summary):
    header = (
        f"{'clip':>5} {'tiles':>6} {'sharp':>9} {'noise':>7} {'clip%':>6} "
        f"{'SSIM':>7} {'PSNR':>7} {'ms':>6}"
    )
    print(header)
    for row in summary:
        print(
            f"{row['clip_limit']:>5g} {row['tile_grid']:>6} "
            f"{row['sharpness_mean']:>9.0f} {row['noise_mean']:>7.2f} "
            f"{100 * row['clipped_mean']:>6.2f} {row['ssim_mean']:>7.4f} "
            f"{row['psnr_mean']:>7.2f} {row['ms_per_image']:>6.1f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Run the CLAHE settings grid on the whole dataset")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "images")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clips", default="1,2,4,8")
    parser.add_argument("--tiles", default="2,4,8,16")
    args = parser.parse_args()

    clips = tuple(float(part) for part in args.clips.split(","))
    tiles = tuple((int(part), int(part)) for part in args.tiles.split(","))

    images = _load_images(args.data_dir, args.size, args.limit)
    print(f"images: {len(images)}")
    baseline = {
        "sharpness": float(np.mean([_sharpness(image) for _, image in images])),
        "noise": float(np.mean([_noise(image) for _, image in images])),
        "clipped": float(np.mean([_clipped(image) for _, image in images])),
        "entropy": float(np.mean([_entropy(image) for _, image in images])),
    }
    print(
        "original: sharpness {:.0f}, noise {:.2f}, clipped {:.2f}%, entropy {:.3f}".format(
            baseline["sharpness"], baseline["noise"],
            100 * baseline["clipped"], baseline["entropy"],
        )
    )

    rows = []
    for index, (name, original) in enumerate(images, start=1):
        for tile in tiles:
            for clip in clips:
                start = time.perf_counter()
                enhanced = clahe(original, clip_limit=clip, tile_grid=tile)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                row = {
                    "image": name,
                    "clip_limit": clip,
                    "tile_grid": f"{tile[0]}x{tile[1]}",
                    "ms": elapsed_ms,
                }
                row.update(_measure(original, enhanced))
                rows.append(row)
        print(f"  {index}/{len(images)} {name}", end="\r")
    print()

    summary = _summarise(rows, clips, tiles)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, output_dir / "clahe_dataset_per_image.csv")
    _write_csv(summary, output_dir / "clahe_dataset_sweep.csv")
    _plot(summary, tiles, output_dir / "clahe_dataset_trends.png", baseline)
    _print_summary(summary)

    best_ssim = max(summary, key=lambda row: row["ssim_mean"])
    best_detail = max(summary, key=lambda row: row["sharpness_mean"] * (row["noise_mean"] <= 9.0))
    print(
        f"highest mean SSIM: clip {best_ssim['clip_limit']:g} tiles {best_ssim['tile_grid']} "
        f"(SSIM {best_ssim['ssim_mean']:.4f}, sharpness {best_ssim['sharpness_mean']:.0f})"
    )
    print(
        f"most detail under noise<=9: clip {best_detail['clip_limit']:g} tiles {best_detail['tile_grid']} "
        f"(sharpness {best_detail['sharpness_mean']:.0f}, noise {best_detail['noise_mean']:.2f})"
    )
    print(f"saved: {output_dir / 'clahe_dataset_sweep.csv'}")
    print(f"saved: {output_dir / 'clahe_dataset_per_image.csv'}")
    print(f"saved: {output_dir / 'clahe_dataset_trends.png'}")


if __name__ == "__main__":
    main()
