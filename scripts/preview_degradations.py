"""Save a picture of every damage applied to one image (Member 3).

Usage (from the project folder):
    python -m scripts.preview_degradations            # uses a synthetic phantom
    python -m scripts.preview_degradations --real     # uses the first real X-ray in data/images/

Writes results/degradations_preview.png (images on top, histograms below).
"""

import argparse

import matplotlib

matplotlib.use("Agg")  # save to file, no window needed
import matplotlib.pyplot as plt
import numpy as np

from lib import config
from lib.degrade import degrade_all
from lib.synthetic import make_phantom


def load_clean(use_real):
    if not use_real:
        return "synthetic phantom", make_phantom(config.SEED)
    from lib.data import get_dataset

    images = get_dataset(n=1)
    name, img = next(iter(images.items()))
    return name, img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="use a real X-ray from data/images/")
    args = parser.parse_args()

    name, clean = load_clean(args.real)
    panels = {"clean (reference)": clean, **degrade_all(clean)}

    fig, axes = plt.subplots(2, len(panels), figsize=(4 * len(panels), 7))
    for col, (title, img) in enumerate(panels.items()):
        axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(f"{title}\nmean {img.mean():.0f}, std {img.std():.0f}")
        axes[0, col].axis("off")
        axes[1, col].hist(img.ravel(), bins=256, range=(0, 255), color="0.3")
        axes[1, col].set_xlim(0, 255)
        axes[1, col].set_xlabel("brightness")
    axes[1, 0].set_ylabel("pixel count")
    fig.suptitle(f"Controlled damages applied to: {name}")
    fig.tight_layout()

    out = config.PROJECT_ROOT / "results" / "degradations_preview.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
