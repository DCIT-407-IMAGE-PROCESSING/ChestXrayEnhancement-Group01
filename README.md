## Interactive Desktop UI (`ChestXrayExplorer.exe`)

A lightweight native Windows desktop explorer (`ui-shell/`) is included so team
members can visually compare enhancement methods, tune parameters live, and run
the multi-method benchmark without writing code or installing Rust.

![Chest X-Ray Enhancement Explorer](docs/ui_explorer.png)

### Quick Start (Windows)

1. Install the Python dependencies once:
   ```powershell
   pip install -r requirements.txt
   ```
2. Double-click **`ChestXrayExplorer.exe`** in the repository root (all 50
   `512x512` Montgomery X-rays are embedded inside the executable, so no manual
   dataset download is required).

- **No Rust required** to run `ChestXrayExplorer.exe` (only needed if you edit
  `ui-shell/src/main.rs` and rebuild via `cargo build --release --manifest-path ui-shell/Cargo.toml`).
- **Automatic GPU / CPU support**: uses OpenCV OpenCL GPU acceleration when
  available and automatically falls back to CPU on machines without a GPU.
- **Tabs**: **Interactive Compare** (side-by-side Original vs. Enhanced,
  exposure degradation simulator, 3× difference heatmap, live sliders, and
  overlaid histogram) and **Dataset Benchmark** (all registered methods + visual
  comparison strip).

# Real-data parameter sweeps

Run the gamma and CLAHE sweeps against the PNG images in `images-dataset`:

```powershell
python -m scripts.run_real_data_sweeps
```

The script tests gamma values from 0.4 to 2.0 in 0.1 increments, CLAHE clip
limits from 1 to 8, and square tile grids from 2x2 to 16x16. The clip-limit
sweep holds the tile grid at 8x8; the tile-grid sweep holds the clip limit at
2.0. Images are resized to a maximum side of 1024 pixels for the sweep.

CSV tables, entropy curves, and `tuning_recommendations.txt` are written to
`results/`. The selected setting is the one with the highest mean grayscale
histogram entropy. The plots also show the fraction of pixels near intensity
limits as an artifact warning. Entropy is only an information/contrast proxy,
not a validated clinical quality measure; inspect the enhanced images before
using the settings in `METHOD_CONFIGS`.

## Benchmarking

The benchmark functions in `lib.benchmark` return one row per image and
enhancement method. Rows include the image identifier, method name, median
`time_ms`, and one column for each registered score. Reference benchmarks
degrade clean images before enhancement; no-reference benchmarks enhance the
provided real images directly.

```python
from lib.benchmark import (
    flat_table,
    paired_test,
    run_reference_benchmark,
    summarize,
    winner_counts,
)

scores = run_reference_benchmark(images, degradation="dark")
print(flat_table(summarize(scores)).to_string(index=False))
print(paired_test(scores, "PSNR", "clahe", "hist_eq"))
print(winner_counts(scores, "PSNR"))
```

The summary reports each score's mean and sample standard deviation across
images. This shows both typical performance and how much it varies by image;
the spread is not a confidence interval. Enhancement time is measured over
three repeats and reported as the median, which is less sensitive to an
occasional scheduling or background-load spike than the mean. `paired_test`
uses a two-sided Wilcoxon signed-rank test on images scored by both methods:
its p-value is the probability, under the test's no-systematic-difference
assumption, of seeing a difference at least this extreme. It is not the
probability that the methods are truly equal. `winner_counts` uses lower-is-
better ordering for error metrics and absolute brightness shift, higher-is-
better for other metrics, and counts exact ties for each tied method.
