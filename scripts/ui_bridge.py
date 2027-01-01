"""Persistent JSON-over-stdio bridge connecting the Rust UI shell to `lib/`."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Ensure project root is importable when invoked as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib import config
from lib import methods as _methods  # noqa: F401 - registers all methods
from lib.benchmark import image_label, run_benchmark, summarize_benchmark
from lib.data import load_image
from lib.degrade import apply_degradation
from lib.gpu import enhance_gpu, gpu_info
from lib.metrics import noreference, reference
from lib.registry import METHODS
from lib.synthetic import make_synthetic_dataset, make_synthetic_xray


_IMAGE_CACHE: dict[str, np.ndarray] = {}


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _histogram_64(img: np.ndarray, mask: np.ndarray | None) -> list[float]:
    pixels = img[mask] if mask is not None else img.ravel()
    counts, _ = np.histogram(pixels, bins=64, range=(0, 256))
    total = float(counts.sum())
    if total <= 0:
        return [0.0] * 64
    return [float(c) / total for c in counts]


def _list_images() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    if config.IMAGE_DIR.exists():
        for path in sorted(config.IMAGE_DIR.glob("*.png")):
            items.append(
                {
                    "id": f"real:{path.name}",
                    "name": path.name,
                    "label": image_label(path.name),
                    "source": "real",
                }
            )
    # Always provide a few synthetic phantoms for offline/educational exploration
    for idx in range(6):
        label_num = idx % 2
        name = f"SYNTH_{idx + 1:04d}_{label_num}.png"
        items.append(
            {
                "id": f"synth:{idx}",
                "name": name,
                "label": "abnormal" if label_num == 1 else "normal",
                "source": "synthetic",
            }
        )
    return items


def _load_by_id(image_id: str) -> np.ndarray:
    if image_id in _IMAGE_CACHE:
        return _IMAGE_CACHE[image_id]

    if image_id.startswith("real:"):
        filename = image_id.split(":", 1)[1]
        img = load_image(config.IMAGE_DIR / filename, config.IMAGE_SIZE)
    elif image_id.startswith("synth:"):
        idx = int(image_id.split(":", 1)[1])
        img = make_synthetic_xray(
            size=config.IMAGE_SIZE,
            seed=config.SEED + idx,
            abnormal=(idx % 2 == 1),
        )
    else:
        raise ValueError(f"Unknown image id: {image_id}")

    _IMAGE_CACHE[image_id] = img
    return img


def _make_diff_heatmap(original: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
    diff = cv2.absdiff(enhanced, original)
    # Amplify subtle differences for visual clarity
    scaled = np.clip(diff.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return bgr


def _handle_process(req: dict[str, Any]) -> dict[str, Any]:
    image_id = str(req["image_id"])
    degradation = str(req.get("degradation", "none"))
    method_name = str(req.get("method", "clahe"))
    use_body_mask = bool(req.get("use_body_mask", True))

    original = _load_by_id(image_id)
    mask = noreference.body_mask(original) if use_body_mask else None

    if degradation != "none":
        working_input = apply_degradation(original, degradation)
    else:
        working_input = original

    kwargs: dict[str, Any] = {}
    if method_name == "gamma":
        kwargs["gamma"] = float(req.get("gamma", 1.5))
    elif method_name == "clahe":
        kwargs["clip_limit"] = float(req.get("clip_limit", 2.0))
        grid = int(req.get("tile_grid", 8))
        kwargs["tile_grid"] = (grid, grid)
    elif method_name == "denoise_clahe":
        kwargs["clip_limit"] = float(req.get("clip_limit", 2.0))
        grid = int(req.get("tile_grid", 8))
        kwargs["tile_grid"] = (grid, grid)
        kwargs["unsharp_amount"] = float(req.get("unsharp_amount", 0.35))

    fn = METHODS[method_name]
    t0 = time.perf_counter()
    enhanced = fn(working_input, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    orig_metrics = noreference.evaluate(original, mask=mask)
    enh_metrics = noreference.evaluate(enhanced, mask=mask)
    ref_metrics = reference.evaluate(enhanced, original)

    diff_bgr = _make_diff_heatmap(original, enhanced)

    return {
        "ok": True,
        "elapsed_ms": elapsed_ms,
        "original_metrics": orig_metrics,
        "enhanced_metrics": enh_metrics,
        "reference_metrics": ref_metrics,
        "original_hist": _histogram_64(original, mask),
        "enhanced_hist": _histogram_64(enhanced, mask),
        "original_png": _encode_png_b64(original),
        "input_png": _encode_png_b64(working_input),
        "enhanced_png": _encode_png_b64(enhanced),
        "diff_png": _encode_png_b64(diff_bgr),
    }


def _handle_benchmark(req: dict[str, Any]) -> dict[str, Any]:
    n = max(2, min(50, int(req.get("n", 10))))
    use_body_mask = bool(req.get("use_body_mask", True))
    use_gpu = bool(req.get("use_gpu", True))

    if config.IMAGE_DIR.exists():
        real_files = sorted(config.IMAGE_DIR.glob("*.png"))[:n]
        missing = [p for p in real_files if f"real:{p.name}" not in _IMAGE_CACHE]
        if missing:
            with ThreadPoolExecutor(max_workers=8) as pool:
                loaded = list(pool.map(lambda p: load_image(p, config.IMAGE_SIZE), missing))
            for p, img in zip(missing, loaded):
                _IMAGE_CACHE[f"real:{p.name}"] = img
        images = {p.name: _IMAGE_CACHE[f"real:{p.name}"] for p in real_files}
        source = f"real ({len(images)} images)"
    else:
        images = make_synthetic_dataset(n=n, size=config.IMAGE_SIZE, seed=config.SEED)
        source = f"synthetic ({len(images)} images)"

    info = gpu_info() if use_gpu else {"device": "CPU (forced)", "backend": "CPU"}
    t0 = time.perf_counter()
    df = run_benchmark(images, use_body_mask=use_body_mask, use_gpu=use_gpu)
    total_ms = (time.perf_counter() - t0) * 1000.0
    summary = summarize_benchmark(df, group_by=("method",))

    rows = []
    for _, row in summary.iterrows():
        rows.append(
            {
                "method": str(row["method"]),
                "sharpness": float(row["sharpness_mean"]),
                "noise": float(row["noise_mean"]),
                "contrast": float(row["contrast_mean"]),
                "entropy": float(row["entropy_mean"]),
                "clipped_fraction": float(row["clipped_fraction_mean"]),
                "psnr": float(row["PSNR_mean"]),
                "ssim": float(row["SSIM_mean"]),
                "ms": float(row["ms_mean"]),
            }
        )
    # Render a 5-method side-by-side visual preview strip on the first benchmarked image
    preview_name, preview_img = next(iter(images.items()))
    previews = []
    for method_name, kwargs in config.METHOD_CONFIGS.items():
        out = (
            enhance_gpu(method_name, preview_img, **kwargs)
            if use_gpu
            else METHODS[method_name](preview_img, **kwargs)
        )
        thumb = cv2.resize(out, (320, 320), interpolation=cv2.INTER_AREA)
        previews.append({"method": method_name, "png": _encode_png_b64(thumb)})

    return {
        "ok": True,
        "source": source,
        "device": f"{info['device']} [{info['backend']}]",
        "total_ms": total_ms,
        "rows": rows,
        "preview_name": preview_name,
        "previews": previews,
    }


def dispatch(req: dict[str, Any]) -> dict[str, Any]:
    cmd = req.get("cmd")
    if cmd == "list_images":
        info = gpu_info()
        return {
            "ok": True,
            "images": _list_images(),
            "device": f"{info['device']} [{info['backend']}]",
        }
    if cmd == "process":
        return _handle_process(req)
    if cmd == "benchmark":
        return _handle_benchmark(req)
    return {"ok": False, "error": f"Unknown command: {cmd}"}


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = dispatch(req)
        except Exception as exc:  # noqa: BLE001
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
