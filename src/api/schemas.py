from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_weights: str
    device: str


class VehicleDetection(BaseModel):
    vehicle_class: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(..., min_length=4, max_length=4)


class ImagePredictionResponse(BaseModel):
    filename: str
    backend: str
    image_width: int
    image_height: int
    inference_ms: float
    total_vehicles: int
    counts_by_class: dict[str, int]
    detections: list[VehicleDetection]


class VideoAnalysisResponse(BaseModel):
    filename: str
    processing_sec: float
    summary: dict[str, Any]
    anomalies: list[dict[str, Any]]
    report_path: str
    annotated_video_path: str