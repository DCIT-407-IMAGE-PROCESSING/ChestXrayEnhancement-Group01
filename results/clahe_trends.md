# CLAHE settings grid (Member 6)

One chest X-ray, 16 settings: clip limit 1, 2, 4, 8 (columns) against tile grid
2x2, 4x4, 8x8, 16x16 (rows).

- `results/clahe_settings_grid.png` - the 4x4 picture grid, each panel labelled
  with its own measurements.
- `results/clahe_zoom.png` - the busiest 192x192 region, magnified, to show
  grain and halo edges that are hard to see at full size.
- `results/clahe_settings_grid.csv` - the same numbers as a table.

Test image: Montgomery County `MCUCXR_0002_0.png` (normal case), resized to
512x512 uint8. Re-run on any other image with:

```bash
python scripts/clahe_settings_grid.py --image data/images/MCUCXR_0001_0.png
```

Original image for reference: sharpness 268, high-pass noise 6.37, entropy 7.760.

The three numbers used below are: **sharp** = Laplacian variance (fine detail and
grain), **noise** = standard deviation of the high-pass residual (grain only),
**clip%** = percentage of pixels pinned at 0-2 or 253-255 (information destroyed).

## Trend 1 - raising the clip limit adds contrast, then mostly adds grain

At tiles 8x8: clip 1 gives sharp 330 and noise 6.86; clip 2 gives 395 / 7.35;
clip 4 gives 511 / 8.20; clip 8 gives 628 / 8.93.

Each doubling of the clip limit adds roughly 70-120 units of sharpness, but from
clip 4 to clip 8 the noise rises faster (+9%) than the sharpness gain (+23%),
and the clipped fraction stays near 1%. So clip 1-2 is the useful range on a
normal X-ray; clip 8 mostly buys visible grain in the lung fields and along the
ribs.

## Trend 2 - smaller tiles behave like global HE, larger tiles act locally

At clip 2: tiles 2x2 gives sharp 417, noise 7.27, clip 7.3%; 4x4 gives 411 /
7.30 / 3.0%; 8x8 gives 395 / 7.35 / 1.6%; 16x16 gives 445 / 7.90 / 0.7%.

Coarse grids (2x2, 4x4) treat each quarter as its own image, so the whole
brightness range gets stretched: 3-7% of pixels are pushed to pure black or
white, which is the washed-out look we are trying to avoid. Fine grids (16x16)
keep saturation below 1% but raise the grain (noise 7.90, sharp +12% over
8x8), because each tile stretches its own narrow range. The dip at 8x8 is the
gentlest setting of the four.

## Trend 3 - the strong corner is visibly too harsh

tiles 16x16 with clip 8: sharp 982 (3.7x the original), noise 11.05 (+73%),
clip 0.5%. The zoom figure shows the lung markings turning into a sandy texture
and bright edges around the ribs and mediastinum - that is the halo effect of
local equalization. Usable as a demonstration of "too strong", not as a setting
to report.

## Trend 4 - entropy cannot choose a setting

Across all 16 settings entropy moves only between 7.706 and 7.836, against 7.760
for the untouched image. CLAHE redistributes contrast inside regions but does
not change how many brightness levels the image uses overall, so an entropy-only
tuning rule would happily pick "almost no enhancement". Tuning should use a
reference score (PSNR/SSIM against the clean image) or the sharpness/noise pair
above, not entropy alone.

## Practical default

clip_limit 2.0 with an 8x8 grid: sharpness 395 (+47% over the original), noise
7.35, only 1.6% of pixels clipped. For very dark images clip 4 with 8x8 is the
upper sensible limit (sharp 511, noise 8.20). Final numbers should come from
Member 12's sweep on the tuning split.

## Why CLAHE is less noisy than plain HE

HE builds one cumulative curve from the whole image, so the darkest 1% of
pixels - noise in the lung bases and outside the body - can be stretched across
a large output range, and every small input difference becomes a large output
difference. CLAHE builds a separate curve per tile, so a noisy tile can only map
within its own brightness range, and the clip limit caps the tallest histogram
bins before the cumulative curve is built. That cap is a cap on the slope of the
mapping, which is exactly a cap on how much a small difference in input can be
amplified in the output. The tile curves are then blended bilinearly, so the
seams between tiles are not visible.
