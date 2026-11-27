# Industrial Weld & Surface QA Station — `< 10 ms` ONNX NDT Vision System

A real-time **Non-Destructive Testing (NDT) & Industrial Quality Inspection Station** built for welding and metal surface inspection (`Welding_good`, `Welding_bad`, `Welding_defect`, `Surface_Crack`, `Surface_Damage`, `Surface_corrosion`). Designed with strict factory-floor latency budgets (**`7.74 ms` P50 local ONNX Runtime / `4.28 ms` cloud GPU**), physics-informed metal data augmentation, fail-safe PLC reject actuation, and a live **FastAPI + WebSockets + SQLite** Factory HMI dashboard.

> **Why I Built This:** As a **former welder turned Computer Vision Engineer**, I know two realities that generic CV demos miss: (1) standard ImageNet color augmentations destroy real metal/rust/HAZ oxide signatures, and (2) a 99% accurate model running at 1 FPS is useless on a moving weld line where **P99 latency** determines whether a cracked part misses the reject air-jet. This repo ships the complete, Dockerized edge inspection station — **trained ONNX weights (`9.9 MB`) + sample parts bundled**, zero PyTorch needed at runtime.

![Live ONNX Weld Inspection Demo — PASS, REJECT & CWI QUARANTINE Overlays](assets/weld_qa_demo.gif)

---

## Key Highlights

- **`< 10 ms` Local Edge Inference (`124.9 FPS`):** Exported `YOLO11n` (`416×416`) to **ONNX Runtime**, cutting local CPU P50 latency from `12.50 ms` (PyTorch) → **`7.74 ms`** (**1.6× speedup**, **`4.28 ms` / `233.6 FPS`** on Roboflow Cloud GPU).
- **Strong Unseen Defect Detection (`684` Real Industrial Test Images):** **`85.0%` mAP@50** (`83.8%` F1) on `Surface_Crack`, **`76.7%`** on `Welding_bad`, **`75.0%`** on `Welding_good`, trained on **`7,108`** CLAHE-enhanced weld & surface images via Roboflow.
- **Physics-Informed Metal Augmentation (`src/weld_augment.py`):** Avoids generic ImageNet hue jitter (which corrupts rust/HAZ oxide colors); implements **LAB-space CLAHE**, **anisotropic metallic specular shop-light glare**, **Poisson seamless defect copy-paste (`cv2.seamlessClone`)**, and **cobot motion blur + ISO noise**.
- **Fail-Safe PLC Reject & CWI Quarantine (`src/plc_conveyor.py`):** Computes exact downstream pneumatic solenoid delay (`offset_m / belt_speed_mps - latency_ms`), uses F2-weighted per-class thresholds, and automatically diverts borderline detections (`0.20–0.30`) or latency overruns (`> 10 ms`) to a **Human CWI Quarantine Bin** for Roboflow active learning.
- **Live Factory Floor HMI (`src/server.py` + `dashboard/index.html`):** Real-time WebSocket stream, P50/P99 latency monitor, Yield %, Six Sigma Defect Pareto chart, E-Stop / LAB CLAHE toggles, SQLite audit database, and 1-click CSV export.

---

## Architecture

```text
[Conveyor Camera Feed (0.5 m/s)]
        │
        ▼
[1. Physics-Informed Preprocessing]   src/weld_augment.py
    • LAB-Space CLAHE (L-channel contrast; preserves rust & HAZ oxide colors)
        │
        ▼
[2. <10 ms ONNX Runtime Detector]     runs/weld_yolo11n.onnx (7.74 ms P50 / 124.9 FPS)
    • 6 classes: Surface_Crack, Welding_defect, Welding_bad, Surface_Damage,
      Surface_corrosion, Welding_good
        │
        ▼
[3. Fail-Safe NDT & PLC Engine]       src/plc_conveyor.py
    • Confirmed defect  -> SOLENOID_REJECT (timed downstream delay)
    • Borderline / >10ms-> DIVERT_CWI_BIN  (quarantine + Roboflow active learning)
    • Clean weld        -> CONVEYOR_PASS
        │
        ├──▶ [SQLite Audit DB & CSV Export]   runs/weld_qa.db
        └──▶ [FastAPI WebSocket Stream]       dashboard/index.html (Live Factory HMI)
```

---

## Benchmarks & Visual Audits

### 1. Edge Inference Latency (`64` Real Test Weld Frames, `416×416`)

| Runtime | P50 Latency | P95 Latency | P99 Latency | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch (`416px, B=1`)** | `12.50 ms` | `14.71 ms` | `19.25 ms` | `77.7 FPS` |
| **ONNX Runtime (`416px, B=1`, Local CPU)** | **`7.74 ms`** | `10.19 ms` | `11.79 ms` | **`124.9 FPS`** |
| **Roboflow Cloud GPU (`YOLO11n`)** | **`4.28 ms`** | — | — | **`233.6 FPS`** |

| `< 10 ms` Latency Benchmark | Physics-Informed Metal Augmentation Audit |
| :---: | :---: |
| ![Edge Latency Benchmark](assets/edge_latency_benchmark.png) | ![Weld Augmentation Audit](assets/weld_augment_audit.png) |

---

### 2. Unseen Test Set Accuracy (`684` Real Industrial Images, Roboflow Eval)

| Class | mAP@50 | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| **`Surface_Crack`** | **`85.0%`** | **`89.9%`** | `78.5%` | **`83.8%`** |
| **`Welding_bad`** | **`76.7%`** | `81.9%` | `78.6%` | **`80.2%`** |
| **`Welding_good`** | **`75.0%`** | `84.9%` | `76.5%` | **`80.5%`** |
| **`Surface_Damage`** | `69.0%` | `80.6%` | `67.3%` | `73.4%` |
| **`Surface_corrosion`** | `67.4%` | `76.8%` | `64.7%` | `70.3%` |
| **`Welding_defect`** | `45.8%` | `68.0%` | `43.6%` | `53.1%` |

---

## Quickstart

### Option 1: One-Command Docker (Standalone — Trained ONNX Weights + Samples Bundled!)
```bash
docker build -t weld-qa-station .
docker run -p 8088:8088 weld-qa-station
# Open http://localhost:8088
```

### Option 2: Local Development (`uv`)
```bash
# 1. Install dependencies
uv sync

# 2. Run all 10 unit & API back-pressure tests
PYTHONPATH=. uv run pytest -v tests/

# 3. Launch the live Factory Floor HMI (FastAPI + WebSockets + SQLite)
PYTHONPATH=. uv run uvicorn src.server:app --host 127.0.0.1 --port 8088
# Open http://127.0.0.1:8088
```

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| `src/weld_augment.py` | Physics-informed LAB CLAHE, metallic specular glare, Poisson seamless defect copy-paste & motion blur |
| `src/plc_conveyor.py` | Fail-safe NDT decision engine, conveyor solenoid timing math & SQLite audit logger |
| `src/edge_benchmark.py` | ONNX export & P50/P95/P99 latency profiler (`PyTorch` vs `ONNX Runtime`) |
| `src/server.py` | FastAPI + WebSockets live inspection server, quarantine saver & CSV exporter |
| `dashboard/index.html` | Dark-mode Factory Floor HMI (live feed, latency gauges, Yield %, Defect Pareto, E-Stop) |
| `tests/` | `pytest` back-pressure tests for augmentations, PLC fail-safe logic, SQLite & FastAPI endpoints |
