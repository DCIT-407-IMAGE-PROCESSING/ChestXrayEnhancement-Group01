
from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset directory
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"

# Dataset settings
SEED = 42
IMAGE_SIZE = (512, 512)
N_IMAGES = 50

# Image enhancement method configurations
METHOD_CONFIGS = {
    "baseline": {},
    "gamma": {
        "gamma": 1.5
    },
    "histogram_equalization": {},
    "clahe": {
        "clip_limit": 2.0,
        "tile_grid": (8, 8)
    },
    "denoise_clahe": {
        "clip_limit": 2.0,
        "tile_grid": (8, 8),
        "unsharp_amount": 0.35
    }
}

# Image degradation types
DEGRADATIONS = [
    "dark",
    "washed_out",
    "low_contrast"
]

# Plot colours
PLOT_COLORS = {
    "original": "blue",
    "enhanced": "green"
}
