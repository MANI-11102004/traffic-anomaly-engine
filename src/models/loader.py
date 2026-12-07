from __future__ import annotations

from pathlib import Path
from typing import Any

from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO


def resolve_and_load_model(m_cfg: dict[str, Any]) -> tuple[YOLO, str, str]:
    backend = str(m_cfg.get("backend", "onnx")).lower().strip()
    weights_pt = str(m_cfg.get("weights_pt", "models/yolov8n.pt"))
    onnx_path = str(m_cfg.get("onnx_path", "models/yolov8n.onnx"))
    int8_path = str(m_cfg.get("int8_onnx_path", "models/yolov8n_int8.onnx"))

    Path(weights_pt).parent.mkdir(parents=True, exist_ok=True)

    if backend == "pytorch":
        return YOLO(weights_pt), backend, weights_pt

    # Ensure FP32 ONNX exists first
    if not Path(onnx_path).exists():
        pt_model = YOLO(weights_pt)
        exported = pt_model.export(format="onnx", imgsz=640, opset=12, simplify=False)
        exported_path = Path(exported)
        if exported_path.resolve() != Path(onnx_path).resolve():
            Path(onnx_path).write_bytes(exported_path.read_bytes())

    if backend == "onnx":
        return YOLO(onnx_path, task="detect"), backend, onnx_path

    if backend == "onnx_int8":
        if not Path(int8_path).exists():
            quantize_dynamic(
                model_input=onnx_path,
                model_output=int8_path,
                weight_type=QuantType.QUInt8,
            )
        return YOLO(int8_path, task="detect"), backend, int8_path

    raise ValueError(f"Unsupported model backend: {backend}. Use 'pytorch', 'onnx', or 'onnx_int8'.")