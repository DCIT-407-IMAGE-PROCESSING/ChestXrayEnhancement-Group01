"""Run gamma and CLAHE parameter sweeps on the real chest X-ray dataset."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lib.tuning import best_value, plot_sweep, sweep


GAMMA_VALUES = [round(0.4 + 0.1 * index, 1) for index in range(17)]
CLAHE_CLIP_LIMITS = list(range(1, 9))
CLAHE_TILE_GRIDS = list(range(2, 17))
MAX_IMAGE_SIDE = 1024
CLIP_SWEEP_TILE_GRID = 8
TILE_SWEEP_CLIP_LIMIT = 2.0


def _read_images(data_dir: Path) -> list[np.ndarray]:
    paths = sorted(data_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG images found in {data_dir}")

    images = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"Could not read image: {path}")
        scale = MAX_IMAGE_SIDE / max(image.shape)
        if scale < 1:
            size = (
                max(1, round(image.shape[1] * scale)),
                max(1, round(image.shape[0] * scale)),
            )
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        images.append(image)
    return images


def _image_metrics(image: np.ndarray) -> dict[str, float]:
    counts = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / image.size
    entropy = float(-np.sum(probabilities * np.log2(probabilities)))
    clipped_fraction = float(np.count_nonzero((image <= 2) | (image >= 253)) / image.size)
    return {"entropy": entropy, "clipped_fraction": clipped_fraction}


def _gamma_metrics(image: np.ndarray, gamma: float) -> dict[str, float]:
    lookup = np.array(
        [round(((value / 255.0) ** gamma) * 255) for value in range(256)],
        dtype=np.uint8,
    )
    return _image_metrics(cv2.LUT(image, lookup))


def _clip_metrics(image: np.ndarray, clip_limit: int) -> dict[str, float]:
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(CLIP_SWEEP_TILE_GRID, CLIP_SWEEP_TILE_GRID),
    )
    return _image_metrics(clahe.apply(image))


def _tile_metrics(image: np.ndarray, tile_grid: int) -> dict[str, float]:
    clahe = cv2.createCLAHE(
        clipLimit=TILE_SWEEP_CLIP_LIMIT,
        tileGridSize=(tile_grid, tile_grid),
    )
    return _image_metrics(clahe.apply(image))


def _records(table: Any) -> list[dict[str, Any]]:
    if hasattr(table, "to_dict"):
        return table.to_dict(orient="records")
    return list(table)


def _write_csv(table: Any, path: Path) -> list[dict[str, Any]]:
    rows = _records(table)
    if not rows:
        raise ValueError(f"Sweep produced no rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _save_plot(table: Any, param: str, title: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    axis = plot_sweep(table, param, metric="entropy")
    axis.set_title(title)
    secondary_axis = axis.twinx()
    rows = _records(table)
    secondary_axis.plot(
        [row[param] for row in rows],
        [row["clipped_fraction"] for row in rows],
        color="tab:red",
        marker="x",
        label="Near-black/white pixel fraction",
    )
    secondary_axis.set_ylabel("Near-black/white pixel fraction")
    lines, labels = axis.get_legend_handles_labels()
    secondary_lines, secondary_labels = secondary_axis.get_legend_handles_labels()
    axis.legend(lines + secondary_lines, labels + secondary_labels, loc="best")
    axis.figure.savefig(path, dpi=160)
    plt.close(axis.figure)


def _best_row(rows: list[dict[str, Any]], param: str, value: Any) -> dict[str, Any]:
    return next(row for row in rows if row[param] == value)


def run(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    images = _read_images(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gamma_table = sweep(images, _gamma_metrics, "gamma", GAMMA_VALUES, None)
    clip_table = sweep(images, _clip_metrics, "clip_limit", CLAHE_CLIP_LIMITS, None)
    tile_table = sweep(images, _tile_metrics, "tile_grid", CLAHE_TILE_GRIDS, None)

    tables = (
        (gamma_table, "gamma", "gamma_entropy.png", "Gamma sweep"),
        (
            clip_table,
            "clip_limit",
            "clahe_clip_limit_entropy.png",
            f"CLAHE clip-limit sweep (tile grid {CLIP_SWEEP_TILE_GRID}x{CLIP_SWEEP_TILE_GRID})",
        ),
        (
            tile_table,
            "tile_grid",
            "clahe_tile_grid_entropy.png",
            f"CLAHE tile-grid sweep (clip limit {TILE_SWEEP_CLIP_LIMIT:g})",
        ),
    )
    result_rows = {}
    for table, param, filename, title in tables:
        rows = _write_csv(table, output_dir / filename.replace(".png", ".csv"))
        _save_plot(table, param, title, output_dir / filename)
        result_rows[param] = rows

    selected = {
        "gamma": best_value(gamma_table, "gamma", "entropy"),
        "clip_limit": best_value(clip_table, "clip_limit", "entropy"),
        "tile_grid": best_value(tile_table, "tile_grid", "entropy"),
    }
    summary = [
        f"Images: {len(images)}",
        f"Gamma: {selected['gamma']} (highest mean entropy)",
        (
            f"CLAHE clip limit: {selected['clip_limit']} (highest mean entropy; "
            f"tile grid fixed at {CLIP_SWEEP_TILE_GRID}x{CLIP_SWEEP_TILE_GRID})"
        ),
        (
            f"CLAHE tile grid: {selected['tile_grid']}x{selected['tile_grid']} "
            f"(highest mean entropy; clip limit fixed at {TILE_SWEEP_CLIP_LIMIT:g})"
        ),
        "Metric: mean 8-bit grayscale histogram entropy in bits per pixel.",
        (
            "The red plot line is the fraction of pixels at or near the intensity "
            "limits (<=2 or >=253); it is an artifact warning, not a quality score."
        ),
        (
            "Entropy is an information/contrast proxy, not a validated clinical "
            "image-quality metric. Review the selected images before adopting them."
        ),
    ]
    for param, value in selected.items():
        row = _best_row(result_rows[param], param, value)
        summary.append(
            f"{param} peak: entropy={row['entropy']:.6f}, "
            f"near-limit fraction={row['clipped_fraction']:.6f}"
        )

    (output_dir / "tuning_recommendations.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )
    print("\n".join(summary))
    return selected


def main() -> None:
    from lib import config

    project_dir = Path(__file__).resolve().parents[1]
    default_data_dir = config.IMAGE_DIR if config.IMAGE_DIR.exists() else project_dir / "images-dataset"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir)
    parser.add_argument("--output-dir", type=Path, default=project_dir / "results")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
