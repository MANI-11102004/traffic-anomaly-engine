from __future__ import annotations

import json
import math
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2

from src.data.ingest import load_config
from src.models.homography import HomographyCalibrator
from src.models.loader import resolve_and_load_model
from src.models.zones import ZoneRuleEvaluator


@dataclass
class AnomalyEvent:
    event_type: str
    track_id: int
    vehicle_class: str
    timestamp_sec: float
    frame_id: int
    bbox_xyxy: list[float]
    details: dict[str, Any]


@dataclass
class TrackState:
    track_id: int
    vehicle_class: str
    last_center: tuple[float, float]
    last_timestamp: float
    last_frame_id: int
    last_bbox: list[float]
    sample_count: int = 1
    smoothed_speed_kmh: float = 0.0
    counted: bool = False
    anchor_center: tuple[float, float] | None = None
    anchor_timestamp: float | None = None
    stopped_emitted: bool = False
    overspeed_emitted: bool = False
    wrong_way_emitted: bool = False


def _open_video_writer(
    out_path: Path, fps: float, width: int, height: int
) -> cv2.VideoWriter:
    for codec in ("mp4v", "avc1", "H264"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
    raise RuntimeError(f"Could not initialize VideoWriter for {out_path}")


def _transcode_to_h264(mp4_path: Path, fps: float) -> None:
    if not mp4_path.exists():
        return
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        temp_path = mp4_path.with_suffix(".h264.mp4")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(mp4_path),
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temp_path),
        ]
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if temp_path.exists() and temp_path.stat().st_size > 0:
            temp_path.replace(mp4_path)
    except Exception:
        pass


def analyze_frames(
    config_path: str | Path = "configs/config.yaml",
    manifest_path: str | Path = "data/processed/frames_manifest.json",
    report_out_path: str | Path = "data/processed/traffic_analytics.json",
    video_out_path: str | Path = "data/processed/annotated_traffic.mp4",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    m_cfg = cfg["model"]
    a_cfg = cfg["analytics"]
    v_cfg = cfg["video"]

    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_file}. Run `python -m src.data.ingest` first."
        )

    with manifest_file.open("r", encoding="utf-8") as f:
        frames: list[dict[str, Any]] = json.load(f)

    if not frames:
        raise ValueError("Manifest contains 0 frames.")

    model, active_backend, active_artifact = resolve_and_load_model(m_cfg)
    calibrator = HomographyCalibrator.from_analytics_config(a_cfg)
    zone_eval = ZoneRuleEvaluator.from_analytics_config(a_cfg)

    allowed_classes = set(
        m_cfg.get("vehicle_classes", ["car", "motorcycle", "bus", "truck"])
    )
    conf_thresh = float(m_cfg.get("conf_threshold", 0.35))
    iou_thresh = float(m_cfg.get("iou_threshold", 0.50))

    count_line_y = float(a_cfg.get("count_line_y", 360))
    overspeed_kmh = float(a_cfg.get("overspeed_kmh", 80.0))
    min_speed_samples = int(a_cfg.get("min_speed_samples", 3))
    stopped_max_move_px = float(a_cfg.get("stopped_max_move_px", 12.0))
    stopped_min_seconds = float(a_cfg.get("stopped_min_seconds", 8.0))

    target_fps = float(v_cfg.get("target_fps", 10))
    resize_w = int(v_cfg.get("resize_width", 640))
    resize_h = int(v_cfg.get("resize_height", 640))

    tracks: dict[int, TrackState] = {}
    counts_by_class: dict[str, int] = defaultdict(int)
    total_count = 0
    anomalies: list[AnomalyEvent] = []
    frame_records: list[dict[str, Any]] = []

    out_video_file = Path(video_out_path)
    out_video_file.parent.mkdir(parents=True, exist_ok=True)
    writer = _open_video_writer(out_video_file, target_fps, resize_w, resize_h)

    try:
        for item in frames:
            frame_id = int(item["frame_id"])
            timestamp_sec = float(item["timestamp_sec"])
            img_path = item["image_path"]

            frame = cv2.imread(img_path)
            if frame is None:
                continue

            results = model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=conf_thresh,
                iou=iou_thresh,
                device="cpu",
                verbose=False,
            )

            active_detections: list[dict[str, Any]] = []

            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes
                xyxy_arr = boxes.xyxy.cpu().numpy()
                ids_arr = boxes.id.cpu().numpy().astype(int)
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                conf_arr = boxes.conf.cpu().numpy()
                names = results[0].names

                for box_xyxy, track_id, cls_idx, conf in zip(
                    xyxy_arr, ids_arr, cls_arr, conf_arr
                ):
                    cls_name = names.get(int(cls_idx), str(cls_idx))
                    if cls_name not in allowed_classes:
                        continue

                    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

                    prev = tracks.get(int(track_id))
                    speed_kmh = 0.0

                    if prev is not None:
                        prev.sample_count += 1
                        dt = max(1e-3, timestamp_sec - prev.last_timestamp)
                        dist_m = calibrator.distance_meters(prev.last_center, (cx, cy))
                        inst_speed_kmh = (dist_m / dt) * 3.6

                        if prev.sample_count >= min_speed_samples and inst_speed_kmh <= 200.0:
                            speed_kmh = 0.6 * inst_speed_kmh + 0.4 * prev.smoothed_speed_kmh
                        else:
                            speed_kmh = prev.smoothed_speed_kmh

                        if not prev.counted:
                            crossed_down = prev.last_center[1] < count_line_y <= cy
                            crossed_up = prev.last_center[1] > count_line_y >= cy
                            if crossed_down or crossed_up:
                                prev.counted = True
                                total_count += 1
                                counts_by_class[cls_name] += 1

                        in_restricted = zone_eval.in_restricted_zone((cx, cy))
                        req_stop_sec = (
                            zone_eval.restricted_stop_min_seconds
                            if in_restricted
                            else stopped_min_seconds
                        )

                        if prev.anchor_center is None or prev.anchor_timestamp is None:
                            prev.anchor_center = (cx, cy)
                            prev.anchor_timestamp = timestamp_sec
                        else:
                            drift_from_anchor = math.hypot(
                                cx - prev.anchor_center[0], cy - prev.anchor_center[1]
                            )
                            if drift_from_anchor > stopped_max_move_px:
                                prev.anchor_center = (cx, cy)
                                prev.anchor_timestamp = timestamp_sec
                            else:
                                stopped_duration = timestamp_sec - prev.anchor_timestamp
                                if stopped_duration >= req_stop_sec and not prev.stopped_emitted:
                                    prev.stopped_emitted = True
                                    event_kind = (
                                        "restricted_zone_stop"
                                        if in_restricted
                                        else "stopped_vehicle"
                                    )
                                    anomalies.append(
                                        AnomalyEvent(
                                            event_type=event_kind,
                                            track_id=int(track_id),
                                            vehicle_class=cls_name,
                                            timestamp_sec=round(timestamp_sec, 3),
                                            frame_id=frame_id,
                                            bbox_xyxy=[round(v, 1) for v in [x1, y1, x2, y2]],
                                            details={
                                                "stopped_duration_sec": round(stopped_duration, 2),
                                                "restricted_zone": in_restricted,
                                            },
                                        )
                                    )

                        if (
                            prev.sample_count >= min_speed_samples
                            and speed_kmh > overspeed_kmh
                            and not prev.overspeed_emitted
                        ):
                            prev.overspeed_emitted = True
                            anomalies.append(
                                AnomalyEvent(
                                    event_type="overspeed",
                                    track_id=int(track_id),
                                    vehicle_class=cls_name,
                                    timestamp_sec=round(timestamp_sec, 3),
                                    frame_id=frame_id,
                                    bbox_xyxy=[round(v, 1) for v in [x1, y1, x2, y2]],
                                    details={
                                        "speed_kmh": round(speed_kmh, 1),
                                        "threshold_kmh": overspeed_kmh,
                                    },
                                )
                            )

                        if prev.sample_count >= min_speed_samples and not prev.wrong_way_emitted:
                            wrong_way, cos_sim = zone_eval.is_wrong_way(
                                prev.last_center, (cx, cy)
                            )
                            if wrong_way:
                                prev.wrong_way_emitted = True
                                anomalies.append(
                                    AnomalyEvent(
                                        event_type="wrong_way",
                                        track_id=int(track_id),
                                        vehicle_class=cls_name,
                                        timestamp_sec=round(timestamp_sec, 3),
                                        frame_id=frame_id,
                                        bbox_xyxy=[round(v, 1) for v in [x1, y1, x2, y2]],
                                        details={
                                            "direction_cosine": cos_sim,
                                            "threshold_cosine": zone_eval.wrong_way_min_cosine,
                                        },
                                    )
                                )

                        prev.last_center = (cx, cy)
                        prev.last_timestamp = timestamp_sec
                        prev.last_frame_id = frame_id
                        prev.last_bbox = [x1, y1, x2, y2]
                        prev.smoothed_speed_kmh = speed_kmh
                        state = prev
                    else:
                        state = TrackState(
                            track_id=int(track_id),
                            vehicle_class=cls_name,
                            last_center=(cx, cy),
                            last_timestamp=timestamp_sec,
                            last_frame_id=frame_id,
                            last_bbox=[x1, y1, x2, y2],
                            sample_count=1,
                            smoothed_speed_kmh=0.0,
                            anchor_center=(cx, cy),
                            anchor_timestamp=timestamp_sec,
                        )
                        tracks[int(track_id)] = state

                    det_info = {
                        "track_id": int(track_id),
                        "class": cls_name,
                        "confidence": round(float(conf), 3),
                        "bbox_xyxy": [round(v, 1) for v in [x1, y1, x2, y2]],
                        "speed_kmh": round(state.smoothed_speed_kmh, 1),
                        "stopped_alert": state.stopped_emitted,
                        "wrong_way_alert": state.wrong_way_emitted,
                    }
                    active_detections.append(det_info)

                    is_alert = state.stopped_emitted or state.wrong_way_emitted
                    color = (0, 0, 255) if is_alert else (0, 200, 0)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    label = f"ID:{track_id} {cls_name} {state.smoothed_speed_kmh:.0f}km/h"
                    if state.stopped_emitted:
                        label += " [STOPPED]"
                    if state.wrong_way_emitted:
                        label += " [WRONG-WAY]"
                    cv2.putText(
                        frame,
                        label,
                        (int(x1), max(18, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

            if zone_eval.restricted_polygon is not None:
                poly_pts = zone_eval.restricted_polygon.reshape((-1, 2)).astype(int)
                cv2.polylines(
                    frame, [poly_pts], isClosed=True, color=(0, 165, 255), thickness=2
                )

            line_y_int = int(count_line_y)
            cv2.line(frame, (0, line_y_int), (resize_w, line_y_int), (255, 200, 0), 2)
            cv2.putText(
                frame,
                f"[{active_backend}] Count: {total_count} | Anomalies: {len(anomalies)}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            writer.write(frame)
            frame_records.append(
                {
                    "frame_id": frame_id,
                    "timestamp_sec": timestamp_sec,
                    "detections": active_detections,
                }
            )
    finally:
        writer.release()
        _transcode_to_h264(out_video_file, target_fps)

    report: dict[str, Any] = {
        "summary": {
            "backend": active_backend,
            "model_artifact": active_artifact,
            "homography_enabled": calibrator.enabled,
            "zones_enabled": zone_eval.enabled,
            "frames_processed": len(frame_records),
            "total_line_crossings": total_count,
            "counts_by_class": dict(counts_by_class),
            "unique_tracked_vehicles": len(tracks),
            "anomaly_count": len(anomalies),
        },
        "anomalies": [asdict(a) for a in anomalies],
        "annotated_video_path": str(out_video_file),
    }

    report_file = Path(report_out_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "summary": report["summary"],
        "anomalies": report["anomalies"],
        "report_path": str(report_file),
        "annotated_video_path": str(out_video_file),
    }


if __name__ == "__main__":
    output = analyze_frames()
    print(json.dumps(output, indent=2))