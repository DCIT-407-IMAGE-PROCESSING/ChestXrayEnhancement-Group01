
import cv2
import numpy as np
import random
from pathlib import Path
import pandas as pd
def to_uint8_gray(arr):
    """
    Convert an image into a 2-D grayscale image
    with pixel values between 0 and 255.
    """

    arr = np.asarray(arr)

    # Convert colour images to grayscale
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        elif arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            raise ValueError("Unsupported image format")

    elif arr.ndim != 2:
        raise ValueError("Image must be 2-D or 3-D")

    # If already 8-bit, return it
    if arr.dtype == np.uint8:
        return arr

    # Convert other image types to 8-bit
    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr)

    minimum = arr.min()
    maximum = arr.max()

    # Avoid division by zero for flat images
    if maximum == minimum:
        return np.zeros(arr.shape, dtype=np.uint8)

    arr = (arr - minimum) * 255 / (maximum - minimum)

    return np.clip(arr, 0, 255).astype(np.uint8)

def load_image(path, size):
    """
    Load one image, convert it to grayscale uint8,
    and resize it to the required dimensions.

    size should be (height, width).
    """

    # Read the image without changing its original bit depth
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    # Check whether the image was successfully loaded
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")

    # Convert the image to 2-D grayscale uint8
    image = to_uint8_gray(image)

    # Resize the image
    height, width = size
    image = cv2.resize(image, (width, height))

    return image


def load_folder(folder, n, size, seed):
    """
    Load up to n images from a folder.

    Returns a dictionary containing:
    {image_filename: image_array}
    """

    folder = Path(folder)

    # Find all supported image files
    image_files = sorted([
        path for path in folder.iterdir()
        if path.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
    ])

    # Check whether the folder contains images
    if not image_files:
        raise FileNotFoundError(f"No images found in {folder}")

    # Randomly select images using the fixed seed
    rng = random.Random(seed)
    selected_files = rng.sample(image_files, min(n, len(image_files)))

    # Load the selected images
    images = {}

    for path in selected_files:
        images[path.name] = load_image(path, size)

    return images


def get_dataset(folder=None, n=None, size=None, seed=None):
    """
    Load the project's X-ray dataset using settings from config.py.
    """

    from . import config

    # Use project settings when no custom values are provided
    if folder is None:
        folder = config.IMAGE_DIR

    if n is None:
        n = config.N_IMAGES

    if size is None:
        size = config.IMAGE_SIZE

    if seed is None:
        seed = config.SEED

    # Load and return the images
    images = load_folder(folder, n, size, seed)

    return images


def dataset_summary(images):
    """
    Create a summary table showing the properties
    of each X-ray image.
    """

    summary = []

    for name, image in images.items():

        summary.append({
            "Image": name,
            "Size": image.shape,
            "Minimum": int(image.min()),
            "Maximum": int(image.max()),
            "Mean": round(float(image.mean()), 2),
            "Standard Deviation": round(float(image.std()), 2)
        })

    return pd.DataFrame(summary)

