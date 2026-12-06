# Traffic Anomaly Engine

End-to-end computer vision pipeline for vehicle detection, multi-object tracking (ByteTrack), line-crossing counts, speed estimation, stopped-vehicle/overspeed anomaly detection, ONNX CPU benchmarking, and FastAPI/Docker deployment.

## Architecture & Pipeline

1. **Data Ingestion & Validation (`src/data/ingest.py`):** Validates video resolution/readability, samples frames at a configurable target FPS (`10 FPS`), resizes to `640x640`, and writes `data/processed/frames_manifest.json`.
2. **Tracking & Anomaly Analytics (`src/models/analyze.py`):** Runs `YOLOv8n` + `ByteTrack` on CPU to track vehicles (`car`, `motorcycle`, `bus`, `truck`), count line crossings, estimate smoothed speeds (`km/h`), and flag `stopped_vehicle` and `overspeed` anomalies into `data/processed/traffic_analytics.json` and `data/processed/annotated_traffic.mp4`.
3. **Runtime Optimization & Benchmarking (`src/models/export_and_bench.py`):** Exports `models/yolov8n.pt` to `models/yolov8n.onnx` and benchmarks PyTorch CPU vs. ONNX Runtime CPU latency and throughput.
4. **Inference API & Containerization (`src/api/`, `Dockerfile`):** Exposes `/health` and `/predict/image` endpoints via FastAPI with Pydantic validation and unit/API tests (`tests/test_api.py`).

## CPU Inference Benchmark

Measured on **Intel Core i5-1240P** at `640x640` resolution across `150` sampled video frames (`data/processed/benchmark_cpu.json`):

| Runtime | Input Size | Frames | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (FPS) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| PyTorch CPU | 640×640 | 150 | 47.05 | 46.32 | 52.40 | 21.25 |
| ONNX Runtime CPU | 640×640 | 150 | 30.09 | 29.68 | 32.55 | 33.23 |

- **Latency reduction:** ~36% faster mean inference (`47.05 ms` → `30.09 ms`) and ~38% lower p95 tail latency (`52.40 ms` → `32.55 ms`).
- **Throughput gain:** ~1.56× higher FPS (`21.25 FPS` → `33.23 FPS`).

## Project Structure

```text
traffic-anomaly-engine/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── ingest.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── analyze.py
│   │   └── export_and_bench.py
│   └── api/
│       ├── __init__.py
│       ├── schemas.py
│       └── main.py
└── tests/
    └── test_api.py