from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import httpx

API_BASE_URL = os.getenv("TRAFFIC_API_URL", "http://127.0.0.1:8000")


def check_api_health() -> str:
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{API_BASE_URL}/health")
            resp.raise_for_status()
            data = resp.json()
        return (
            f"Status: {data.get('status')} | Backend: {data.get('backend')} | "
            f"Model: {data.get('model_weights')} | Device: {data.get('device')}"
        )
    except Exception as exc:
        return f"API unreachable at {API_BASE_URL}: {exc}"


def predict_image_ui(image_path: str | None) -> tuple[Any, dict[str, Any], str]:
    if not image_path:
        return None, {"error": "No image provided."}, "Upload an image first."

    p = Path(image_path)
    if not p.exists():
        return None, {"error": "Image file not found."}, "Missing image file."

    with httpx.Client(timeout=60.0) as client:
        with p.open("rb") as f:
            resp = client.post(
                f"{API_BASE_URL}/predict/image",
                files={"file": (p.name, f, "image/jpeg")},
            )
        resp.raise_for_status()
        payload = resp.json()

    img = cv2.imread(str(p))
    if img is not None:
        for det in payload.get("detections", []):
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
            label = f"{det['vehicle_class']} {det['confidence']:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(
                img,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 0),
                2,
            )
        annotated_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        annotated_rgb = None

    summary_text = (
        f"Backend: {payload.get('backend')} | Inference: {payload.get('inference_ms')} ms | "
        f"Total Vehicles: {payload.get('total_vehicles')} | Counts: {payload.get('counts_by_class')}"
    )
    return annotated_rgb, payload, summary_text


def analyze_video_ui(video_path: str | None) -> tuple[str | None, dict[str, Any], list[list[Any]]]:
    if not video_path:
        return None, {"error": "No video uploaded."}, []

    p = Path(video_path)
    if not p.exists():
        return None, {"error": "Video file not found."}, []

    with httpx.Client(timeout=300.0) as client:
        with p.open("rb") as f:
            resp = client.post(
                f"{API_BASE_URL}/analyze/video",
                files={"file": (p.name, f, "video/mp4")},
            )
        resp.raise_for_status()
        payload = resp.json()

    rows: list[list[Any]] = []
    for ev in payload.get("anomalies", []):
        rows.append(
            [
                ev.get("timestamp_sec"),
                ev.get("frame_id"),
                ev.get("track_id"),
                ev.get("vehicle_class"),
                ev.get("event_type"),
                str(ev.get("details", {})),
            ]
        )

    out_video = payload.get("annotated_video_path")
    playable_video = str(out_video) if out_video and Path(out_video).exists() else None
    summary_with_time = {
        "processing_sec": payload.get("processing_sec"),
        **payload.get("summary", {}),
    }
    return playable_video, summary_with_time, rows


with gr.Blocks(title="Traffic Anomaly Engine Dashboard") as demo:
    gr.Markdown("# Traffic Anomaly Engine — Live Dashboard")
    status_box = gr.Textbox(label="API Status", value=check_api_health(), interactive=False)
    refresh_btn = gr.Button("Refresh API Status")
    refresh_btn.click(fn=check_api_health, outputs=[status_box])

    with gr.Tab("Image Detection"):
        with gr.Row():
            img_input = gr.Image(type="filepath", label="Upload Traffic Frame")
            img_output = gr.Image(label="Annotated Detections")
        img_btn = gr.Button("Run Image Prediction", variant="primary")
        img_summary = gr.Textbox(label="Summary", interactive=False)
        img_json = gr.JSON(label="Prediction Payload")
        img_btn.click(
            fn=predict_image_ui,
            inputs=[img_input],
            outputs=[img_output, img_json, img_summary],
        )

    with gr.Tab("Video Anomaly Analysis"):
        with gr.Row():
            vid_input = gr.Video(label="Upload Traffic Video (.mp4)")
            vid_output = gr.Video(label="Annotated Output Video")
        vid_btn = gr.Button("Analyze Video", variant="primary")
        vid_summary = gr.JSON(label="Run Summary")
        vid_anomalies = gr.Dataframe(
            headers=["Timestamp (s)", "Frame", "Track ID", "Class", "Event", "Details"],
            label="Detected Anomalies",
            interactive=False,
        )
        vid_btn.click(
            fn=analyze_video_ui,
            inputs=[vid_input],
            outputs=[vid_output, vid_summary, vid_anomalies],
        )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)