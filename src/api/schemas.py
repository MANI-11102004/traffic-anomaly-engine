from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_weights: str
    device: str


class VehicleDetection(BaseModel):
    vehicle_class: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(..., min_length=4, max_length=4)


class ImagePredictionResponse(BaseModel):
    filename: str
    image_width: int
    image_height: int
    inference_ms: float
    total_vehicles: int
    counts_by_class: dict[str, int]
    detections: list[VehicleDetection]