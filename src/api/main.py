from __future__ import annotations

import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from ultralytics import YOLO

from src.api.schemas import HealthResponse, ImagePredictionResponse, VehicleDetection
from src.data.ingest import load_config


@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = os.getenv("APP_CONFIG_PATH", "configs/config.yaml")
    cfg = load_config(config_path)
    m_cfg = cfg["model"]

    weights_pt = str(m_cfg.get("weights_pt", "models/yolov8n.pt"))
    Path(weights_pt).parent.mkdir(parents=True, exist_ok=True)

    app.state.cfg = cfg
    app.state.weights_pt = weights_pt
    app.state.conf_threshold = float(m_cfg.get("conf_threshold", 0.35))
    app.state.iou_threshold = float(m_cfg.get("iou_threshold", 0.50))
    app.state.vehicle_classes = set(m_cfg.get("vehicle_classes", ["car", "motorcycle", "bus", "truck"]))
    app.state.model = YOLO(weights_pt)

    yield

    app.state.model = None


app = FastAPI(
    title="Traffic Anomaly Engine API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    weights_pt = getattr(app.state, "weights_pt", "models/yolov8n.pt")
    return HealthResponse(status="ok", model_weights=weights_pt, device="cpu")


@app.post("/predict/image", response_model=ImagePredictionResponse)
async def predict_image(file: UploadFile = File(...)) -> ImagePredictionResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image format.")

    h, w = frame.shape[:2]
    model: YOLO | None = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    conf_thresh = getattr(app.state, "conf_threshold", 0.35)
    iou_thresh = getattr(app.state, "iou_threshold", 0.50)
    allowed_classes = getattr(app.state, "vehicle_classes", {"car", "motorcycle", "bus", "truck"})

    t0 = time.perf_counter()
    results = model.predict(
        source=frame,
        conf=conf_thresh,
        iou=iou_thresh,
        device="cpu",
        verbose=False,
    )
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    detections: list[VehicleDetection] = []
    counts_by_class: dict[str, int] = defaultdict(int)

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        conf_arr = boxes.conf.cpu().numpy()
        names = results[0].names

        for box_xyxy, cls_idx, conf in zip(xyxy_arr, cls_arr, conf_arr):
            cls_name = names.get(int(cls_idx), str(cls_idx))
            if cls_name not in allowed_classes:
                continue

            x1, y1, x2, y2 = [round(float(v), 1) for v in box_xyxy]
            detections.append(
                VehicleDetection(
                    vehicle_class=cls_name,
                    confidence=round(float(conf), 3),
                    bbox_xyxy=[x1, y1, x2, y2],
                )
            )
            counts_by_class[cls_name] += 1

    return ImagePredictionResponse(
        filename=file.filename,
        image_width=w,
        image_height=h,
        inference_ms=inference_ms,
        total_vehicles=len(detections),
        counts_by_class=dict(counts_by_class),
        detections=detections,
    )