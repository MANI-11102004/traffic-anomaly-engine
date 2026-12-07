from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

from src.data.ingest import load_config


def export_models(weights_pt: str, onnx_path: str, int8_path: str, imgsz: int = 640) -> tuple[str, str]:
    out_fp32 = Path(onnx_path)
    out_int8 = Path(int8_path)
    out_fp32.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(weights_pt)
    exported = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=False)
    exported_path = Path(exported)
    if exported_path.resolve() != out_fp32.resolve():
        out_fp32.write_bytes(exported_path.read_bytes())

    quantize_dynamic(
        model_input=str(out_fp32),
        model_output=str(out_int8),
        weight_type=QuantType.QUInt8,
    )
    return str(out_fp32), str(out_int8)


def benchmark_ultralytics_runtime(
    label: str,
    model_path: str,
    frame_paths: list[str],
    imgsz: int = 640,
    warmup: int = 5,
) -> dict[str, Any]:
    model = YOLO(model_path, task="detect")
    frames = [cv2.imread(p) for p in frame_paths if cv2.imread(p) is not None]
    if not frames:
        raise ValueError("No valid frames found for benchmark.")

    for f in frames[:warmup]:
        model.predict(source=f, imgsz=imgsz, device="cpu", verbose=False)

    latencies_ms: list[float] = []
    det_counts: list[int] = []
    for f in frames:
        t0 = time.perf_counter()
        res = model.predict(source=f, imgsz=imgsz, device="cpu", verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        count = len(res[0].boxes) if (res and res[0].boxes is not None) else 0
        det_counts.append(count)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    size_mb = round(Path(model_path).stat().st_size / (1024 * 1024), 2) if Path(model_path).exists() else 0.0

    return {
        "runtime": label,
        "model_file": model_path,
        "model_size_mb": size_mb,
        "num_frames": len(frames),
        "avg_detections_per_frame": round(float(np.mean(det_counts)), 2),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def run_export_and_benchmark(
    config_path: str | Path = "configs/config.yaml",
    manifest_path: str | Path = "data/processed/frames_manifest.json",
    out_path: str | Path = "data/processed/benchmark_cpu.json",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    m_cfg = cfg["model"]
    v_cfg = cfg["video"]

    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_file}. Run `python -m src.data.ingest` first."
        )

    with manifest_file.open("r", encoding="utf-8") as f:
        frames = json.load(f)

    frame_paths = [item["image_path"] for item in frames]
    imgsz = int(v_cfg.get("resize_width", 640))
    weights_pt = str(m_cfg.get("weights_pt", "models/yolov8n.pt"))
    onnx_path = str(m_cfg.get("onnx_path", "models/yolov8n.onnx"))
    int8_path = str(m_cfg.get("int8_onnx_path", "models/yolov8n_int8.onnx"))

    fp32_onnx, int8_onnx = export_models(weights_pt, onnx_path, int8_path, imgsz=imgsz)

    pt_bench = benchmark_ultralytics_runtime("pytorch_fp32_cpu", weights_pt, frame_paths, imgsz=imgsz)
    onnx_bench = benchmark_ultralytics_runtime("onnx_fp32_cpu", fp32_onnx, frame_paths, imgsz=imgsz)
    int8_bench = benchmark_ultralytics_runtime("onnx_int8_cpu", int8_onnx, frame_paths, imgsz=imgsz)

    result = {
        "imgsz": imgsz,
        "results": {
            "pytorch_fp32_cpu": pt_bench,
            "onnx_fp32_cpu": onnx_bench,
            "onnx_int8_cpu": int8_bench,
        },
    }

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    summary = run_export_and_benchmark()
    print(json.dumps(summary, indent=2))