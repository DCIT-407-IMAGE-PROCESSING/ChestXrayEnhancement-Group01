"""Persistent JSON-over-stdio bridge connecting the Rust UI shell to `lib/`."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib import config
from lib import methods as _methods  # noqa: F401 - registers project methods
from lib.methods import baseline as _baseline  # noqa: F401 - registers baseline
from lib.data import load_image
from lib.degrade import degrade
from lib.gpu import enhance_gpu, evaluate_noref_gpu, evaluate_ref_gpu, gpu_available, gpu_info
from lib.metrics import noreference, reference
from lib.registry import METHODS
from lib.synthetic import make_synthetic_dataset, make_synthetic_xray


_IMAGE_CACHE: dict[str, np.ndarray] = {}


def _image_label(filename: str) -> str:
    stem = str(filename).rsplit(".", 1)[0]
    if stem.endswith("_0"):
        return "normal"
    if stem.endswith("_1"):
        return "abnormal"
    return "unknown"


def _bundle_path() -> Path | None:
    raw = os.environ.get("CHEST_XRAY_BUNDLE", "").strip()
    if raw:
        p = Path(raw)
        if p.exists():
            return p
    return None


def _has_real_dir() -> bool:
    return config.IMAGE_DIR.exists() and any(config.IMAGE_DIR.glob("*.png"))


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _histogram_64(img: np.ndarray, exclude_border: bool = True) -> list[float]:
    if exclude_border:
        fg = img > 5
        pixels = img[fg] if fg.mean() >= 0.01 else img.ravel()
    else:
        pixels = img.ravel()
    counts, _ = np.histogram(pixels, bins=64, range=(0, 256))
    total = float(counts.sum())
    if total <= 0:
        return [0.0] * 64
    return [float(c) / total for c in counts]


def _list_images() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    if _has_real_dir():
        for path in sorted(config.IMAGE_DIR.glob("*.png")):
            items.append(
                {
                    "id": f"real:{path.name}",
                    "name": path.name,
                    "label": _image_label(path.name),
                    "source": "real",
                }
            )
    elif (bundle := _bundle_path()) is not None:
        with zipfile.ZipFile(bundle, "r") as zf:
            for name in sorted(n for n in zf.namelist() if n.lower().endswith(".png")):
                items.append(
                    {
                        "id": f"bundle:{name}",
                        "name": name,
                        "label": _image_label(name),
                        "source": "embedded",
                    }
                )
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


def _load_from_bundle(bundle: Path, filename: str) -> np.ndarray:
    with zipfile.ZipFile(bundle, "r") as zf:
        raw = zf.read(filename)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to decode embedded image: {filename}")
    return img


def _load_by_id(image_id: str) -> np.ndarray:
    if image_id in _IMAGE_CACHE:
        return _IMAGE_CACHE[image_id]

    if image_id.startswith("real:"):
        filename = image_id.split(":", 1)[1]
        img = load_image(config.IMAGE_DIR / filename, config.IMAGE_SIZE)
    elif image_id.startswith("bundle:"):
        bundle = _bundle_path()
        if bundle is None:
            raise FileNotFoundError("Embedded dataset bundle not available")
        filename = image_id.split(":", 1)[1]
        img = _load_from_bundle(bundle, filename)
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
    scaled = np.clip(diff.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)


def _eval_noref_cpu(enhanced: np.ndarray, original: np.ndarray | None = None) -> dict[str, float]:
    return {
        "rms_contrast": float(noreference.rms_contrast(enhanced)),
        "entropy": float(noreference.entropy(enhanced)),
        "dynamic_range": float(noreference.dynamic_range(enhanced)),
        "sharpness": float(noreference.sharpness(enhanced)),
        "eme": float(noreference.eme(enhanced)),
        "brightness_shift": float(noreference.brightness_shift(enhanced, original)),
    }


def _handle_process(req: dict[str, Any]) -> dict[str, Any]:
    image_id = str(req["image_id"])
    degradation = str(req.get("degradation", "none"))
    method_name = str(req.get("method", "clahe"))
    exclude_border = bool(req.get("exclude_border", True))

    original = _load_by_id(image_id)
    working_input = degrade(original, degradation) if degradation != "none" else original

    kwargs: dict[str, Any] = {}
    if method_name == "gamma":
        kwargs["gamma"] = float(req.get("gamma", 1.5))
    elif method_name == "clahe":
        kwargs["clip_limit"] = float(req.get("clip_limit", 2.0))
        grid = int(req.get("tile_grid", 8))
        kwargs["tile_grid"] = (grid, grid)
    elif method_name == "clahe_sharpen":
        kwargs["clip_limit"] = float(req.get("clip_limit", 2.0))
        grid = int(req.get("tile_grid", 8))
        kwargs["tile_grid"] = (grid, grid)
        kwargs["amount"] = float(req.get("amount", 1.0))

    fn = METHODS[method_name]
    t0 = time.perf_counter()
    enhanced = fn(working_input, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    orig_metrics = _eval_noref_cpu(original, original)
    enh_metrics = _eval_noref_cpu(enhanced, original)
    ref_metrics = reference.evaluate(enhanced, original)

    return {
        "ok": True,
        "elapsed_ms": elapsed_ms,
        "original_metrics": orig_metrics,
        "enhanced_metrics": enh_metrics,
        "reference_metrics": ref_metrics,
        "original_hist": _histogram_64(original, exclude_border=exclude_border),
        "enhanced_hist": _histogram_64(enhanced, exclude_border=exclude_border),
        "original_png": _encode_png_b64(original),
        "input_png": _encode_png_b64(working_input),
        "enhanced_png": _encode_png_b64(enhanced),
        "diff_png": _encode_png_b64(_make_diff_heatmap(original, enhanced)),
    }


def _handle_benchmark(req: dict[str, Any]) -> dict[str, Any]:
    n = max(2, min(50, int(req.get("n", 10))))
    use_gpu = bool(req.get("use_gpu", True))

    if _has_real_dir():
        real_files = sorted(config.IMAGE_DIR.glob("*.png"))[:n]
        missing = [p for p in real_files if f"real:{p.name}" not in _IMAGE_CACHE]
        if missing:
            with ThreadPoolExecutor(max_workers=8) as pool:
                loaded = list(pool.map(lambda p: load_image(p, config.IMAGE_SIZE), missing))
            for p, img in zip(missing, loaded):
                _IMAGE_CACHE[f"real:{p.name}"] = img
        images = {p.name: _IMAGE_CACHE[f"real:{p.name}"] for p in real_files}
        source = f"real ({len(images)} images)"
    elif (bundle := _bundle_path()) is not None:
        with zipfile.ZipFile(bundle, "r") as zf:
            names = sorted(name for name in zf.namelist() if name.lower().endswith(".png"))[:n]
            images = {}
            for name in names:
                key = f"bundle:{name}"
                if key not in _IMAGE_CACHE:
                    raw = zf.read(name)
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    _IMAGE_CACHE[key] = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                images[name] = _IMAGE_CACHE[key]
        source = f"embedded ({len(images)} images)"
    else:
        images = make_synthetic_dataset(n=n, size=config.IMAGE_SIZE, seed=config.SEED)
        source = f"synthetic ({len(images)} images)"

    accel = bool(use_gpu and gpu_available())
    info = gpu_info() if accel else {"device": "CPU", "backend": "CPU (NumPy/OpenCV)"}

    # Canonical project methods from config.METHOD_CONFIGS plus baseline & auto_gamma
    bench_methods: dict[str, dict[str, Any]] = {"baseline": {}}
    bench_methods.update(config.METHOD_CONFIGS)
    if "auto_gamma" in METHODS and "auto_gamma" not in bench_methods:
        bench_methods["auto_gamma"] = {}

    t_all = time.perf_counter()
    accum: dict[str, list[dict[str, float]]] = {m: [] for m in bench_methods}

    for orig in images.values():
        for m_name, kwargs in bench_methods.items():
            t0 = time.perf_counter()
            enh = enhance_gpu(m_name, orig, **kwargs) if accel else METHODS[m_name](orig, **kwargs)
            ms = (time.perf_counter() - t0) * 1000.0

            nr = evaluate_noref_gpu(enh, orig) if accel else _eval_noref_cpu(enh, orig)
            rf = evaluate_ref_gpu(enh, orig) if accel else reference.evaluate(enh, orig)
            accum[m_name].append({"ms": ms, **nr, **rf})

    total_ms = (time.perf_counter() - t_all) * 1000.0

    rows = []
    for m_name, items in accum.items():
        def mean_of(key: str) -> float:
            return float(np.mean([it[key] for it in items]))

        rows.append(
            {
                "method": m_name,
                "rms_contrast": mean_of("rms_contrast"),
                "entropy": mean_of("entropy"),
                "dynamic_range": mean_of("dynamic_range"),
                "sharpness": mean_of("sharpness"),
                "eme": mean_of("eme"),
                "brightness_shift": mean_of("brightness_shift"),
                "psnr": mean_of("PSNR"),
                "ssim": mean_of("SSIM"),
                "ms": mean_of("ms"),
            }
        )

    preview_name, preview_img = next(iter(images.items()))
    previews = []
    for m_name, kwargs in bench_methods.items():
        out = enhance_gpu(m_name, preview_img, **kwargs) if accel else METHODS[m_name](preview_img, **kwargs)
        thumb = cv2.resize(out, (280, 280), interpolation=cv2.INTER_AREA)
        previews.append({"method": m_name, "png": _encode_png_b64(thumb)})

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
