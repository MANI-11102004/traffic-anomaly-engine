from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api.main import app
from src.data.ingest import load_config, validate_video


def test_load_config() -> None:
    cfg = load_config("configs/config.yaml")
    assert cfg["project"]["name"] == "traffic-anomaly-engine"
    assert cfg["video"]["resize_width"] == 640


def test_validate_missing_video() -> None:
    meta = validate_video("data/raw/does_not_exist_12345.mp4")
    assert meta.is_valid is False
    assert meta.error == "File does not exist"


def test_health_and_predict_image() -> None:
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank)
    assert ok is True

    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        pred_res = client.post(
            "/predict/image",
            files={"file": ("sample.jpg", encoded.tobytes(), "image/jpeg")},
        )
        assert pred_res.status_code == 200
        body = pred_res.json()
        assert body["filename"] == "sample.jpg"
        assert body["image_width"] == 640
        assert body["image_height"] == 360
        assert isinstance(body["total_vehicles"], int)
        assert isinstance(body["detections"], list)
def test_analyze_video_upload(tmp_path) -> None:
    sample_mp4 = tmp_path / "tiny_traffic.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(sample_mp4), fourcc, 10.0, (640, 640))
    for _ in range(12):
        writer.write(np.zeros((640, 640, 3), dtype=np.uint8))
    writer.release()

    with TestClient(app) as client:
        with sample_mp4.open("rb") as f:
            res = client.post(
                "/analyze/video",
                files={"file": ("tiny_traffic.mp4", f, "video/mp4")},
            )
        assert res.status_code == 200
        body = res.json()
        assert body["filename"] == "tiny_traffic.mp4"
        assert "summary" in body
        assert body["summary"]["frames_processed"] >= 1