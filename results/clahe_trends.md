# CLAHE (Member 6) — settings study on the real dataset

Everything below is measured on the project's Montgomery County set: **50 chest
X-rays**, loaded from `data/images/`, resized to 512x512 `uint8`, tested at
**16 settings** (clip limit 1, 2, 4, 8 x tile grid 2x2, 4x4, 8x8, 16x16).

| Output | Content |
|---|---|
| `results/clahe_dataset_sweep.csv` | mean / std / median of every measure, per setting |
| `results/clahe_dataset_per_image.csv` | 800 rows, one per (image, setting) — paired comparisons |
| `results/clahe_dataset_trends.png` | the four trend charts with the unenhanced baseline |
| `results/clahe_settings_grid.png` | 4x4 picture grid on one representative image |
| `results/clahe_zoom.png` | magnified crop showing grain and halo edges |

Reproduce:

```bash
python scripts/clahe_dataset_sweep.py          # all 50 images, ~4 min
python scripts/clahe_settings_grid.py          # single-image grid, seconds
```

## Baseline (no CLAHE)

| sharpness | high-pass noise | pixels at 0-2 / 253-255 | entropy |
|---|---|---|---|
| 330 (std 73) | 7.39 (std 0.90) | 15.8% | 7.260 bits |

## Results

| clip | tiles | sharpness | noise | at limits | SSIM | PSNR | ms/image |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 2x2 | 372 | 7.64 | 15.85% | 0.947 | 28.42 | 5 |
| 2 | 2x2 | 392 | 7.74 | 9.41% | 0.903 | 24.56 | 4 |
| 4 | 2x2 | 385 | 7.68 | 2.37% | 0.857 | 23.53 | 3 |
| 8 | 2x2 | 380 | 7.61 | 2.50% | 0.825 | 22.67 | 8 |
| 1 | 4x4 | 377 | 7.73 | 14.03% | 0.935 | 26.59 | 7 |
| 2 | 4x4 | 422 | 8.06 | 3.82% | 0.871 | 22.02 | 11 |
| 4 | 4x4 | 451 | 8.26 | 1.51% | 0.802 | 19.59 | 7 |
| 8 | 4x4 | 456 | 8.27 | 1.91% | 0.761 | 18.46 | 6 |
| 1 | 8x8 | 381 | 7.79 | 13.79% | 0.922 | 26.87 | 4 |
| 2 | 8x8 | 431 | 8.20 | 1.90% | 0.843 | 22.11 | 8 |
| 4 | 8x8 | 511 | 8.85 | 0.62% | 0.732 | 18.53 | 6 |
| 8 | 8x8 | 593 | 9.40 | 1.01% | 0.652 | 16.37 | 7 |
| 1 | 16x16 | 396 | 8.00 | 13.28% | 0.906 | 27.56 | 7 |
| 2 | 16x16 | 471 | 8.65 | 0.91% | 0.811 | 22.83 | 10 |
| 4 | 16x16 | 630 | 9.86 | 0.46% | 0.667 | 18.58 | 6 |
| 8 | 16x16 | 869 | 11.36 | 0.59% | 0.541 | 15.57 | 8 |

## What the numbers say

**1. The clip limit buys detail and grain at the same time.** At 8x8 tiles,
clip 1 gives 381 sharpness and 7.79 noise; clip 8 gives 593 and 9.40. Detail
rises 56% while noise rises 21%, and SSIM falls from 0.922 to 0.652. The first
doubling (1 to 2) is the efficient one; from 4 to 8 the extra sharpness comes
with visibly more grain in the lung fields.

**2. Finer tiles amplify local texture, and the effect grows with the clip
limit.** At clip 2 the spread from 2x2 to 16x16 is 392 to 471 sharpness; at clip
8 it is 380 to 869. Coarse grids behave like a mild global equalization, fine
grids like a local contrast boost. This is why 2x2 looks almost like plain HE
and 16x16 starts to look "sandy".

**3. SSIM always prefers the weakest setting.** The best SSIM is clip 1 / 2x2
(0.947) — essentially barely-enhanced. The strongest setting scores 0.541. That
is not a failure of CLAHE: any method that genuinely raises local contrast moves
pixels away from the original, and SSIM measures exactly that distance. Read
SSIM as "how much did we change the picture", and pair it with a no-reference
detail measure before declaring a winner.

**4. The "pixels at the limits" column is dominated by the black border.**
The untouched images already have 15.8% of their pixels at 0-2 (the dark border
around the chest). Coarse grids keep it (15.85% at 2x2 / clip 1); fine, strong
settings lift the background off black (0.46-1.0%). So this column shows
background lifting, not anatomy being clipped. If it is used in the report, say
so, or recompute it on a body mask.

**5. Entropy cannot rank these settings.** Across all 16 settings entropy moves
from 7.269 to 7.440 bits, against 7.260 for the originals — a range of 0.17
bits. Any tuning rule that maximises entropy is chasing noise, which is also
why `results/tuning_recommendations.txt` reports gamma = 1.0 (do nothing) as
the entropy winner.

**6. The cost is negligible.** Median run time is 3-8 ms per 512x512 image,
single-threaded, including the OpenCV call. CLAHE is not the bottleneck in this
pipeline; SSIM and disk I/O are.

## Recommended defaults

| Use case | Setting | Sharpness | Noise | SSIM |
|---|---|---|---|---|
| Balanced default | clip 2, 8x8 | 431 (+31%) | 8.20 | 0.843 |
| Dark / underexposed images | clip 4, 8x8 | 511 (+55%) | 8.85 | 0.732 |
| Demonstration of "too strong" | clip 8, 16x16 | 869 (+163%) | 11.36 | 0.541 |

Start with **clip 2 and an 8x8 grid**; it is the best detail-per-grain point in
the table and matches the visual grid below. Let Member 12 tune the final value
on the tuning split, but not with SSIM or entropy alone — a sensible objective
is "maximise sharpness while holding noise within ~15% of the baseline".

## Single-image illustration

`results/clahe_settings_grid.png` shows the 4x4 grid on `MCUCXR_0002_0.png` and
`results/clahe_zoom.png` the magnified crop. The per-panel annotations
(sharpness, noise, clipped %) let each cell be checked against the table above,
and the two failure modes are visible: 2x2 / clip 1 changes almost nothing,
while 16x16 / clip 8 turns ribs and lung markings into grain with bright halos.

## Why CLAHE is less noisy than plain HE

HE builds one cumulative curve from the whole image, so the darkest 1% of pixels
— noise in the lung bases and outside the body — can be stretched across a large
output range, and every small input difference becomes a large output
difference. CLAHE builds a separate curve per tile, so a noisy tile can only map
within its own brightness range, and the clip limit caps the tallest histogram
bins before the cumulative curve is built. That cap is a cap on the slope of the
mapping, which is exactly a cap on how much a small difference in input can be
amplified in the output. The tile curves are then blended bilinearly, so the
seams between tiles are not visible.

## Files

- `lib/methods/clahe.py` — `clahe(img, clip_limit=2.0, tile_grid=(8, 8))`, registered as `"clahe"`, returns `uint8` with the same shape.
- `scripts/clahe_dataset_sweep.py` — the 50-image study above.
- `scripts/clahe_settings_grid.py` — the single-image picture grid.
- `tests/test_clahe.py` — contract, OpenCV parity, parameter validation, determinism.
