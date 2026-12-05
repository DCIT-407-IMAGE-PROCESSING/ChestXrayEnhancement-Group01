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
