from __future__ import annotations

import copy
import json
import os
import re
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from ultralytics import YOLO

from src.api.schemas import (
    HealthResponse,
    ImagePredictionResponse,
    VehicleDetection,
    VideoAnalysisResponse,
)
from src.data.ingest import extract_sampled_frames, load_config, validate_video
from src.models.analyze import analyze_frames
from src.models.loader import resolve_and_load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = os.getenv("APP_CONFIG_PATH", "configs/config.yaml")
    cfg = load_config(config_path)
    m_cfg = cfg["model"]

    model, active_backend, active_artifact = resolve_and_load_model(m_cfg)

    app.state.cfg = cfg
    app.state.backend = active_backend
    app.state.model_weights = active_artifact
    app.state.conf_threshold = float(m_cfg.get("conf_threshold", 0.35))
    app.state.iou_threshold = float(m_cfg.get("iou_threshold", 0.50))
    app.state.vehicle_classes = set(
        m_cfg.get("vehicle_classes", ["car", "motorcycle", "bus", "truck"])
    )
    app.state.model = model

    yield

    app.state.model = None


app = FastAPI(
    title="Traffic Anomaly Engine API",
    version="0.3.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        backend=getattr(app.state, "backend", "onnx"),
        model_weights=getattr(app.state, "model_weights", "models/yolov8n.onnx"),
        device="cpu",
    )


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

    backend = getattr(app.state, "backend", "onnx")
    conf_thresh = getattr(app.state, "conf_threshold", 0.35)
    iou_thresh = getattr(app.state, "iou_threshold", 0.50)
    allowed_classes = getattr(
        app.state, "vehicle_classes", {"car", "motorcycle", "bus", "truck"}
    )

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
        backend=backend,
        image_width=w,
        image_height=h,
        inference_ms=inference_ms,
        total_vehicles=len(detections),
        counts_by_class=dict(counts_by_class),
        detections=detections,
    )


@app.post("/analyze/video", response_model=VideoAnalysisResponse)
async def analyze_video_upload(file: UploadFile = File(...)) -> VideoAnalysisResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")

    allowed_exts = {".mp4", ".avi", ".mov", ".mkv"}
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename).name)
    ext = Path(safe_name).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video extension '{ext}'. Allowed: {sorted(allowed_exts)}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    job_id = uuid.uuid4().hex[:10]
    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    video_path = upload_dir / f"{job_id}_{safe_name}"
    video_path.write_bytes(raw_bytes)

    base_cfg = copy.deepcopy(getattr(app.state, "cfg", load_config("configs/config.yaml")))
    v_cfg = base_cfg["video"]

    meta = validate_video(
        video_path,
        min_width=int(v_cfg.get("min_width", 320)),
        min_height=int(v_cfg.get("min_height", 240)),
    )
    if not meta.is_valid:
        raise HTTPException(status_code=400, detail=f"Invalid video: {meta.error}")

    job_out_dir = Path("data/processed/uploads") / job_id
    frames_dir = job_out_dir / "frames"
    manifest = extract_sampled_frames(
        video_path=video_path,
        output_dir=frames_dir,
        target_fps=int(v_cfg.get("target_fps", 10)),
        resize_width=int(v_cfg.get("resize_width", 640)),
        resize_height=int(v_cfg.get("resize_height", 640)),
    )
    if not manifest:
        raise HTTPException(status_code=400, detail="No frames could be extracted from video.")

    manifest_path = job_out_dir / "frames_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    base_cfg["video"]["source_path"] = str(video_path)
    job_cfg_path = job_out_dir / "config.yaml"
    job_cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")

    report_path = job_out_dir / "traffic_analytics.json"
    annotated_video_path = job_out_dir / "annotated_traffic.mp4"

    t0 = time.perf_counter()
    output = analyze_frames(
        config_path=job_cfg_path,
        manifest_path=manifest_path,
        report_out_path=report_path,
        video_out_path=annotated_video_path,
    )
    processing_sec = round(time.perf_counter() - t0, 2)

    return VideoAnalysisResponse(
        filename=file.filename,
        processing_sec=processing_sec,
        summary=output["summary"],
        anomalies=output["anomalies"],
        report_path=output["report_path"],
        annotated_video_path=output["annotated_video_path"],
    )