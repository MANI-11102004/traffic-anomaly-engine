from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

from src.data.ingest import load_config


def export_to_onnx(weights_pt: str, onnx_path: str, imgsz: int = 640) -> str:
    out_file = Path(onnx_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights_pt)
    exported = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=False)
    exported_path = Path(exported)
    if exported_path.resolve() != out_file.resolve():
        out_file.write_bytes(exported_path.read_bytes())
    return str(out_file)


def benchmark_pytorch(
    weights_pt: str, frame_paths: list[str], imgsz: int = 640, warmup: int = 5
) -> dict[str, Any]:
    model = YOLO(weights_pt)
    frames = [cv2.imread(p) for p in frame_paths if cv2.imread(p) is not None]
    if not frames:
        raise ValueError("No valid frames found for benchmark.")

    for f in frames[:warmup]:
        model.predict(source=f, imgsz=imgsz, device="cpu", verbose=False)

    latencies_ms: list[float] = []
    for f in frames:
        t0 = time.perf_counter()
        model.predict(source=f, imgsz=imgsz, device="cpu", verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "runtime": "pytorch_cpu",
        "num_frames": len(frames),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _preprocess_for_onnx(img: np.ndarray, imgsz: int = 640) -> np.ndarray:
    resized = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def benchmark_onnx(
    onnx_path: str, frame_paths: list[str], imgsz: int = 640, warmup: int = 5
) -> dict[str, Any]:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    blobs = [
        _preprocess_for_onnx(img, imgsz)
        for p in frame_paths
        if (img := cv2.imread(p)) is not None
    ]
    if not blobs:
        raise ValueError("No valid frames found for ONNX benchmark.")

    for b in blobs[:warmup]:
        session.run(None, {input_name: b})

    latencies_ms: list[float] = []
    for b in blobs:
        t0 = time.perf_counter()
        session.run(None, {input_name: b})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "runtime": "onnxruntime_cpu",
        "num_frames": len(blobs),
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
    weights_pt = m_cfg.get("weights_pt", "models/yolov8n.pt")
    onnx_path = m_cfg.get("onnx_path", "models/yolov8n.onnx")

    exported_onnx = export_to_onnx(weights_pt=weights_pt, onnx_path=onnx_path, imgsz=imgsz)
    pt_bench = benchmark_pytorch(weights_pt=weights_pt, frame_paths=frame_paths, imgsz=imgsz)
    onnx_bench = benchmark_onnx(onnx_path=exported_onnx, frame_paths=frame_paths, imgsz=imgsz)

    result = {
        "imgsz": imgsz,
        "onnx_path": exported_onnx,
        "results": {
            "pytorch_cpu": pt_bench,
            "onnxruntime_cpu": onnx_bench,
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