# Chest X-ray Enhancement

## 1. Project Overview

This project focuses on improving the visual quality of chest X-ray images, particularly images that appear too dark, dull, or have poor contrast.

The project implements and compares three image enhancement techniques:

- **Gamma Correction:** Adjusts image brightness.
- **Histogram Equalization (HE):** Improves overall image contrast.
- **Contrast Limited Adaptive Histogram Equalization (CLAHE):** Enhances local contrast while limiting excessive noise amplification.

The enhanced images are evaluated using image quality metrics.

## 2. Dataset

The project uses the **Montgomery County Chest X-ray Dataset**, obtained from the National Library of Medicine (NLM).

The selected dataset contains 50 chest X-ray images, including normal and abnormal cases.

- Image format: PNG
- Image dimensions after preprocessing: 512 × 512 pixels
- Image representation: Grayscale, 8-bit (`uint8`)
- Image location: `data/images/`

**Note:** The actual image files are not included in this repository. Refer to `data/README.md` for dataset information and instructions on obtaining and preparing the images.

## 3. Project Structure

```text
Chest-Xray-Enhancement/
│
├── data/
│   ├── images/
│   └── README.md
│
├── cxr/
│   ├── __init__.py
│   ├── data.py
│   ├── config.py
│   └── registry.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 4. Installation and Setup

### Prerequisites

- Python 3.11 or later
- pip
- Git

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd Chest-Xray-Enhancement
```

### Step 2: Create a virtual environment

```bash
python -m venv env
```

### Step 3: Activate the virtual environment

For Windows PowerShell:

```powershell
.\env\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Prepare the dataset

Follow the instructions in `data/README.md` and place the selected images in:

```text
data/images/
```

## 5. Dataset Loading

The project provides reusable functions for loading and preparing the chest X-ray images.

Example:

```python
from cxr.data import get_dataset, dataset_summary

# Load the dataset
images = get_dataset()

# Generate a summary
summary = dataset_summary(images)

print(summary)
```

The data-loading module provides:

- `to_uint8_gray()`: Converts images to grayscale and 8-bit format.
- `load_image()`: Loads and resizes an individual image.
- `load_folder()`: Loads a reproducible random selection of images from a folder.
- `get_dataset()`: Loads the dataset using the project configuration.
- `dataset_summary()`: Generates image statistics.

## 6. Configuration

Project settings are maintained in `cxr/config.py`, including:

- Dataset directory
- Random seed
- Image dimensions
- Number of images to load
- Enhancement method configurations
- Plot colours

A fixed random seed ensures reproducible dataset selection.

## 7. Function Registry

The `cxr/registry.py` module provides registries for:

- Image enhancement methods (`METHODS`)
- Reference-based metrics (`REF_METRICS`)
- No-reference metrics (`NOREF_METRICS`)

Decorators allow other modules to register their functions without modifying the registry directly.

## 8. Testing

Run the project's tests using:

```bash
python -m pytest
```

## 9. Team Contribution

**Member 2 – Dataset and Project Setup**

Responsibilities include:

- Dataset selection and preparation.
- Image loading and preprocessing.
- Dataset configuration.
- Function registry implementation.
- Project setup and documentation.

## 10. Project Deliverables

The final project deliverables include:

1. Jupyter Notebook containing the implementation and evaluation.
2. A short project report.
3. A 10-minute group presentation.