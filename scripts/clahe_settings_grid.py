"""Build the CLAHE settings grid on one chest X-ray and export the numbers."""

from __future__ import annotations

import argparse
import csv
import sys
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

DEFAULT_CLIP_LIMITS = (1.0, 2.0, 4.0, 8.0)
DEFAULT_TILE_GRIDS = ((2, 2), (4, 4), (8, 8), (16, 16))
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CROP_SIZE = 192


def _entropy(image: np.ndarray) -> float:
    counts = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / image.size
    return float(-(probabilities * np.log2(probabilities)).sum())


def _sharpness(image: np.ndarray) -> float:
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def _hf_noise(image: np.ndarray) -> float:
    blurred = cv2.GaussianBlur(image, (0, 0), 1.5)
    return float(np.std(image.astype(np.float64) - blurred.astype(np.float64)))


def _clipped_fraction(image: np.ndarray) -> float:
    return float(((image <= 2) | (image >= 253)).mean())


def _find_image(explicit: Path | None) -> tuple[np.ndarray, str]:
    if explicit is not None:
        image = cv2.imread(str(explicit), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"could not read image: {explicit}")
        return image, explicit.name

    for folder in (PROJECT_ROOT / "data" / "images", PROJECT_ROOT / "data" / "demo"):
        if not folder.is_dir():
            continue
        candidates = sorted(
            path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        )
        if candidates:
            image = cv2.imread(str(candidates[0]), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                return image, candidates[0].name

    try:
        from skimage import data

        return np.asarray(data.chest(), dtype=np.uint8), "skimage.data.chest"
    except Exception:
        return _synthetic_xray(), "synthetic phantom"


def _synthetic_xray(side: int = 512) -> np.ndarray:
    rng = np.random.default_rng(0)
    rows = np.linspace(0.0, 1.0, side)[:, None]
    columns = np.linspace(0.0, 1.0, side)[None, :]
    image = 40.0 + 90.0 * (1.0 - rows) + 25.0 * (1.0 - np.abs(columns - 0.5) * 2.0)
    for center_x, center_y, radius_x, radius_y in (
        (0.28, 0.50, 0.16, 0.30),
        (0.72, 0.50, 0.16, 0.30),
    ):
        mask = ((columns - center_x) / radius_x) ** 2 + ((rows - center_y) / radius_y) ** 2 <= 1.0
        image[mask] += 55.0
    for rib in range(9):
        curve = np.abs(rows - (0.15 + 0.08 * rib))
        band = (curve < 0.012) & (columns > 0.14) & (columns < 0.86)
        image[band] -= 35.0
    image += rng.normal(0.0, 4.0, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def _detail_crop(image: np.ndarray, size: int = CROP_SIZE) -> tuple[int, int, int, int]:
    horizontal = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3) ** 2
    vertical = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3) ** 2
    integral = cv2.integral(horizontal + vertical)

    corner_sum = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )
    top, left = np.unravel_index(int(np.argmax(corner_sum)), corner_sum.shape)
    top, left = int(top), int(left)
    return top, top + size, left, left + size


def _measure(original: np.ndarray, enhanced: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(enhanced.mean()),
        "std": float(enhanced.std()),
        "entropy": _entropy(enhanced),
        "sharpness": _sharpness(enhanced),
        "hf_noise": _hf_noise(enhanced),
        "clipped_fraction": _clipped_fraction(enhanced),
        "psnr": float(psnr(enhanced, original)),
        "ssim": float(ssim(enhanced, original)),
    }


def _build_grid(
    panels: dict,
    clip_limits: tuple[float, ...],
    tile_grids: tuple[tuple[int, int], ...],
    source: str,
    path: Path,
) -> None:
    figure, axes = plt.subplots(
        len(tile_grids),
        len(clip_limits),
        figsize=(3.1 * len(clip_limits), 3.35 * len(tile_grids)),
        squeeze=False,
        layout="constrained",
    )
    for row, tiles in enumerate(tile_grids):
        for column, clip in enumerate(clip_limits):
            panel = panels[(clip, tiles)]
            axis = axes[row, column]
            axis.imshow(panel["image"], cmap="gray", vmin=0, vmax=255)
            axis.set_title(
                f"clip {clip:g}, tiles {tiles[0]}x{tiles[1]}\n"
                f"sharp {panel['sharpness']:.0f}  noise {panel['hf_noise']:.2f}  "
                f"clip% {100 * panel['clipped_fraction']:.1f}",
                fontsize=8,
            )
            axis.set_xticks([])
            axis.set_yticks([])
    for row, tiles in enumerate(tile_grids):
        axes[row, 0].set_ylabel(f"tiles\n{tiles[0]}x{tiles[1]}", fontsize=10)
    figure.suptitle(
        f"CLAHE settings grid - {source}\n"
        "columns: clip limit (strength), rows: tile grid (locality), "
        "sharp = Laplacian variance, noise = high-pass std, clip% = pixels at 0-2 or 253-255",
        fontsize=10,
    )
    figure.get_layout_engine().set(h_pad=0.02, w_pad=0.02)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _build_zoom(
    original: np.ndarray,
    panels: dict,
    crop: tuple[int, int, int, int],
    path: Path,
) -> None:
    top, bottom, left, right = crop
    clip_row = [(1.0, "clip 1"), (4.0, "clip 4"), (8.0, "clip 8")]
    tile_row = [(2, "tiles 2x2"), (4, "tiles 4x4"), (8, "tiles 8x8"), (16, "tiles 16x16")]

    figure, axes = plt.subplots(2, 4, figsize=(13.2, 7.4), layout="constrained")

    original_axis = axes[0, 0]
    original_axis.imshow(original[top:bottom, left:right], cmap="gray", vmin=0, vmax=255)
    original_axis.set_title(
        f"original\nsharp {_sharpness(original):.0f}  noise {_hf_noise(original):.2f}", fontsize=9
    )
    original_axis.set_xticks([])
    original_axis.set_yticks([])

    for column, (clip, label) in enumerate(clip_row, start=1):
        panel = panels[(clip, (8, 8))]
        axis = axes[0, column]
        axis.imshow(panel["image"][top:bottom, left:right], cmap="gray", vmin=0, vmax=255)
        axis.set_title(
            f"{label}, tiles 8x8\nsharp {panel['sharpness']:.0f}  noise {panel['hf_noise']:.2f}",
            fontsize=9,
        )
        axis.set_xticks([])
        axis.set_yticks([])

    for column, (tiles, label) in enumerate(tile_row):
        panel = panels[(2.0, (tiles, tiles))]
        axis = axes[1, column]
        axis.imshow(panel["image"][top:bottom, left:right], cmap="gray", vmin=0, vmax=255)
        axis.set_title(
            f"{label}, clip 2\nsharp {panel['sharpness']:.0f}  noise {panel['hf_noise']:.2f}",
            fontsize=9,
        )
        axis.set_xticks([])
        axis.set_yticks([])

    axes[0, 0].set_ylabel("clip limit\n(8x8 tiles)", fontsize=10)
    axes[1, 0].set_ylabel("tile grid\n(clip 2)", fontsize=10)
    figure.suptitle(
        "Zoom on the busiest region: grain and halo edges grow with clip limit "
        "and with smaller tiles",
        fontsize=11,
    )
    figure.get_layout_engine().set(h_pad=0.02, w_pad=0.02)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _print_table(rows: list[dict]) -> None:
    print(
        f"{'clip':>5} {'tiles':>6} {'mean':>7} {'std':>7} {'entropy':>8} "
        f"{'sharp':>8} {'noise':>7} {'clip%':>6} {'PSNR':>7} {'SSIM':>7}"
    )
    for row in rows:
        tiles = row["tile_grid"]
        print(
            f"{row['clip_limit']:>5g} {tiles:>6} {row['mean']:>7.1f} {row['std']:>7.1f} "
            f"{row['entropy']:>8.3f} {row['sharpness']:>8.0f} {row['hf_noise']:>7.2f} "
            f"{100 * row['clipped_fraction']:>6.1f} {row['psnr']:>7.2f} {row['ssim']:>7.4f}"
        )


def _parse_clip_limits(raw: str) -> tuple[float, ...]:
    return tuple(float(part) for part in raw.split(","))


def _parse_tile_grids(raw: str) -> tuple[tuple[int, int], ...]:
    grids = []
    for part in raw.split(","):
        size = int(part)
        grids.append((size, size))
    return tuple(grids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--clip-limits", default="1,2,4,8")
    parser.add_argument("--tile-grids", default="2,4,8,16")
    args = parser.parse_args()

    clip_limits = _parse_clip_limits(args.clip_limits)
    tile_grids = _parse_tile_grids(args.tile_grids)

    original, source = _find_image(args.image)
    if args.size > 0 and max(original.shape) != args.size:
        original = cv2.resize(original, (args.size, args.size), interpolation=cv2.INTER_AREA)
    original = np.ascontiguousarray(original, dtype=np.uint8)

    panels: dict = {}
    rows: list[dict] = []
    for tiles in tile_grids:
        for clip in clip_limits:
            enhanced = clahe(original, clip_limit=clip, tile_grid=tiles)
            panels[(clip, tiles)] = {"image": enhanced, **_measure(original, enhanced)}
            rows.append(
                {
                    "clip_limit": clip,
                    "tile_grid": f"{tiles[0]}x{tiles[1]}",
                    **{key: value for key, value in panels[(clip, tiles)].items() if key != "image"},
                }
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid_path = output_dir / "clahe_settings_grid.png"
    zoom_path = output_dir / "clahe_zoom.png"
    csv_path = output_dir / "clahe_settings_grid.csv"

    _build_grid(panels, clip_limits, tile_grids, source, grid_path)
    _build_zoom(original, panels, _detail_crop(original), zoom_path)
    _write_csv(rows, csv_path)

    print(f"source: {source}  shape: {original.shape}  dtype: {original.dtype}")
    _print_table(rows)
    print(f"saved: {grid_path}")
    print(f"saved: {zoom_path}")
    print(f"saved: {csv_path}")
    print(
        "original sharpness %.0f, noise %.2f, entropy %.3f"
        % (_sharpness(original), _hf_noise(original), _entropy(original))
    )


if __name__ == "__main__":
    main()
