from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml


@dataclass
class VideoMetadata:
    path: str
    is_valid: bool
    raw_fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float
    error: str | None = None


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid config format in {path}")
    return data


def validate_video(video_path: str | Path, min_width: int = 320, min_height: int = 240) -> VideoMetadata:
    path = Path(video_path)
    if not path.exists():
        return VideoMetadata(str(path), False, 0.0, 0, 0, 0, 0.0, "File does not exist")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return VideoMetadata(str(path), False, 0.0, 0, 0, 0, 0.0, "OpenCV could not open video")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    if width < min_width or height < min_height:
        return VideoMetadata(
            str(path),
            False,
            raw_fps,
            frame_count,
            width,
            height,
            0.0,
            f"Resolution {width}x{height} below minimum {min_width}x{min_height}",
        )

    duration_sec = (frame_count / raw_fps) if raw_fps > 0 else 0.0
    return VideoMetadata(
        str(path),
        True,
        raw_fps,
        frame_count,
        width,
        height,
        round(duration_sec, 3),
        None,
    )


def extract_sampled_frames(
    video_path: str | Path,
    output_dir: str | Path,
    target_fps: int = 10,
    resize_width: int = 640,
    resize_height: int = 640,
) -> list[dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {video_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    stride = max(1, round(raw_fps / max(1, target_fps)))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    raw_idx = 0
    saved_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if raw_idx % stride == 0:
            resized = cv2.resize(frame, (resize_width, resize_height), interpolation=cv2.INTER_AREA)
            timestamp_sec = (
                round(raw_idx / raw_fps, 3)
                if raw_fps > 0
                else round(saved_idx / max(1, target_fps), 3)
            )
            frame_name = f"frame_{saved_idx:06d}.jpg"
            frame_file = out_path / frame_name
            cv2.imwrite(str(frame_file), resized)

            manifest.append(
                {
                    "frame_id": saved_idx,
                    "source_frame_idx": raw_idx,
                    "timestamp_sec": timestamp_sec,
                    "image_path": str(frame_file),
                    "width": resize_width,
                    "height": resize_height,
                }
            )
            saved_idx += 1

        raw_idx += 1

    cap.release()
    return manifest


def run_ingestion(
    config_path: str | Path = "configs/config.yaml",
    frames_out_dir: str | Path = "data/processed/frames",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    v_cfg = cfg["video"]

    meta = validate_video(
        v_cfg["source_path"],
        min_width=int(v_cfg.get("min_width", 320)),
        min_height=int(v_cfg.get("min_height", 240)),
    )

    report: dict[str, Any] = {
        "metadata": asdict(meta),
        "extracted_frames": 0,
        "manifest_path": None,
    }

    if not meta.is_valid:
        return report

    manifest = extract_sampled_frames(
        video_path=v_cfg["source_path"],
        output_dir=frames_out_dir,
        target_fps=int(v_cfg.get("target_fps", 10)),
        resize_width=int(v_cfg.get("resize_width", 640)),
        resize_height=int(v_cfg.get("resize_height", 640)),
    )

    out_dir = Path(frames_out_dir).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = out_dir / "frames_manifest.json"
    with manifest_file.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    report["extracted_frames"] = len(manifest)
    report["manifest_path"] = str(manifest_file)
    return report


if __name__ == "__main__":
    result = run_ingestion()
    print(json.dumps(result, indent=2))