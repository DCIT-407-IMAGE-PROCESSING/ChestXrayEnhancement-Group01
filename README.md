# Chest X-Ray Enhancement (Group 01)

Contrast and detail enhancement benchmark for the Montgomery County Chest X-ray
Dataset (50 images: 25 Normal `_0.png`, 25 Abnormal `_1.png`).

## Setup

```powershell
pip install -r requirements.txt
```

Place the PNG dataset images in `data/images/` (see `data/README.md`). Both
`data/images/` and `Chest_Xray_Dataset.zip` are git-ignored.

## Project Structure

- `lib/config.py` — dataset paths, seeds, image size (`512x512`), `METHOD_CONFIGS`, and degradations.
- `lib/data.py` — grayscale `uint8` image loading (`get_dataset`, `load_folder`, `dataset_summary`).
- `lib/registry.py` — `@register_method`, `@register_ref_metric`, `@register_noref_metric`.
- `lib/methods/` — `baseline`, `gamma`, `histogram_equalization`, `clahe`, and `denoise_clahe` (bilateral denoise + CLAHE + mild unsharp mask).
- `lib/metrics/` — reference metrics (`PSNR`, `SSIM`, `mse`) and no-reference metrics (`entropy`, `sharpness`, `noise`, `contrast`, `clipped_fraction`, plus `body_mask` to exclude black borders).
- `lib/degrade.py` — synthetic degradations (`dark`, `washed_out`, `low_contrast`) for restoration testing.
- `lib/synthetic.py` — deterministic synthetic chest X-ray phantoms for offline testing.
- `lib/benchmark.py` — direct enhancement benchmark, Normal/Abnormal stratification, degradation-recovery benchmark, and constrained sharpness-vs-noise selection.
- `lib/viz/` — side-by-side method comparisons, degradation recovery strips, benchmark bar charts, and body-masked histograms.
- `ui-shell/` — native Rust (`eframe`/`egui`) desktop UI shell communicating with `scripts/ui_bridge.py` for live parameter tuning, difference heatmaps, overlaid histograms, and one-click benchmarking.
- `chest_xray_enhancement.ipynb` — interactive end-to-end walkthrough notebook.

## Running the Interactive Rust Desktop UI

Requires Rust (`cargo`) and the Python environment above:

```powershell
cargo run --manifest-path ui-shell/Cargo.toml
```

Features:
- Browse all 50 real Montgomery X-rays (Normal/Abnormal badges) + synthetic phantoms.
- Switch between all 5 enhancement methods with live sliders (`gamma`, `clip_limit`, `tile_grid`, `unsharp_amount`) and built-in method explanations.
- Simulate exposure degradations (`dark`, `washed_out`, `low_contrast`) and inspect recovery PSNR/SSIM, 3× difference heatmaps, and live overlaid intensity histograms.
- Run the multi-method dataset benchmark directly from the **Dataset Benchmark** tab.

## Running Scripts

### Full Enhancement & Degradation-Recovery Benchmark

```powershell
python -m scripts.run_benchmark
# Or run offline with synthetic phantoms:
python -m scripts.run_benchmark --synthetic --n 10
```

Writes per-image and aggregated CSVs (`benchmark_summary.csv`,
`benchmark_by_label.csv`, `degradation_recovery_summary.csv`) to `results/`.

### CLAHE Settings Study

```powershell
python scripts/clahe_dataset_sweep.py
python scripts/clahe_settings_grid.py
```

See `results/clahe_trends.md` for detailed findings.

### Real-Data Parameter Sweeps

Run the gamma and CLAHE sweeps against the PNG images in `data/images/` (or pass
`--data-dir`):

```powershell
python -m scripts.run_real_data_sweeps
```

The script tests gamma values from 0.4 to 2.0 in 0.1 increments, CLAHE clip
limits from 1 to 8, and square tile grids from 2x2 to 16x16. The clip-limit
sweep holds the tile grid at 8x8; the tile-grid sweep holds the clip limit at
2.0. Images are resized to a maximum side of 1024 pixels for the sweep.

CSV tables, entropy curves, and `tuning_recommendations.txt` are written to
`results/`. Entropy is only an information/contrast proxy, not a validated
clinical quality measure; pair it with sharpness, noise, and visual inspection
before adopting settings in `METHOD_CONFIGS`.

## Running Tests

```powershell
pytest
```
