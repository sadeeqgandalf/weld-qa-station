# Module 4: FastAPI + WebSockets + SQLite Live Industrial Weld QA Inspection Server
import asyncio
import base64
import csv
import io
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse

from src.plc_conveyor import Detection, InspectionDatabase, NDTDecisionEngine
from src.weld_augment import apply_lab_clahe

WEIGHTS_ONNX = Path("models/weld_yolo11n.onnx") if Path("models/weld_yolo11n.onnx").exists() else Path("runs/weld_yolo11n.onnx")
CLASS_NAMES_PATH = Path("models/class_names.json")
WEIGHTS_PT = Path("runs/weld_yolo11n.pt")
TEST_IMAGES_DIR = Path("data/weld_v6/test/images") if Path("data/weld_v6/test/images").exists() else Path("samples")
QUARANTINE_DIR = Path("runs/quarantine_cwi")
DASHBOARD_HTML = Path("dashboard/index.html")
IMGSZ = 416

VERDICT_COLORS = {
    "PASS": (16, 185, 129),       # Green (BGR -> set below)
    "REJECT": (68, 68, 239),      # Red
    "QUARANTINE": (11, 158, 245), # Amber
}

app = FastAPI(title="Industrial Weld & Surface QA Station")
db = InspectionDatabase(Path("runs/weld_qa.db"))
engine = NDTDecisionEngine(belt_speed_mps=0.50, rejector_offset_m=0.30, max_latency_ms=15.0)
lat_window: deque[float] = deque(maxlen=100)
state = {"running": True, "estop": False, "use_clahe": True, "belt_speed": 0.50, "part_seq": 0}


class FastWeldDetector:
    """Runs compiled ONNX Runtime (<10ms) standalone in Docker — zero PyTorch required."""

    def __init__(self) -> None:
        self.pt_model = None
        self.onnx_sess = None
        if CLASS_NAMES_PATH.exists():
            raw_map = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
            self.names = {int(k): v for k, v in raw_map.items()}
        else:
            self.names = {0: "Surface_Crack", 1: "Surface_Damage", 2: "Surface_corrosion", 3: "Welding_bad", 4: "Welding_defect", 5: "Welding_good"}

        if WEIGHTS_ONNX.exists():
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.onnx_sess = ort.InferenceSession(
                str(WEIGHTS_ONNX), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.in_name = self.onnx_sess.get_inputs()[0].name
        else:
            from ultralytics import YOLO
            pt = WEIGHTS_PT if WEIGHTS_PT.exists() else Path("yolo11n.pt")
            self.pt_model = YOLO(str(pt))
            self.names = self.pt_model.names

    def infer(self, img_bgr: np.ndarray, conf_floor: float = 0.20) -> tuple[list[Detection], float]:
        h0, w0 = img_bgr.shape[:2]
        if self.onnx_sess is not None:
            rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (IMGSZ, IMGSZ))
            inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
            t0 = time.perf_counter()
            raw = self.onnx_sess.run(None, {self.in_name: inp})[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            dets = self._decode_yolo_onnx(raw, w0, h0, conf_floor)
            return dets, lat_ms

        t0 = time.perf_counter()
        res = self.pt_model.predict(img_bgr, imgsz=IMGSZ, conf=conf_floor, verbose=False)[0]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        dets = [
            Detection(
                cls_name=str(self.names[int(b.cls[0])]),
                conf=float(b.conf[0]),
                xyxy=tuple(float(v) for v in b.xyxy[0].tolist()),
            )
            for b in res.boxes
        ]
        return dets, lat_ms

    def _decode_yolo_onnx(self, raw: np.ndarray, w0: int, h0: int, conf_floor: float) -> list[Detection]:
        # Ultralytics YOLOv8/11 ONNX output shape: (1, 4 + nc, num_anchors)
        preds = raw[0].T
        boxes_xywh = preds[:, :4]
        scores = preds[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(scores)), cls_ids]
        keep = confs >= conf_floor
        if not np.any(keep):
            return []

        boxes_xywh, cls_ids, confs = boxes_xywh[keep], cls_ids[keep], confs[keep]
        sx, sy = w0 / IMGSZ, h0 / IMGSZ
        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2) * sx
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2) * sy
        bw = boxes_xywh[:, 2] * sx
        bh = boxes_xywh[:, 3] * sy

        nms_boxes = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x1, y1, bw, bh)]
        idxs = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), conf_floor, 0.45)
        if len(idxs) == 0:
            return []

        dets: list[Detection] = []
        for idx in np.asarray(idxs).ravel():
            cid = int(cls_ids[idx])
            cname = str(self.names.get(cid, f"class_{cid}")) if isinstance(self.names, dict) else str(self.names[cid])
            dets.append(
                Detection(
                    cls_name=cname,
                    conf=float(confs[idx]),
                    xyxy=(float(x1[idx]), float(y1[idx]), float(x1[idx] + bw[idx]), float(y1[idx] + bh[idx])),
                )
            )
        return dets


detector = FastWeldDetector()


def annotate_frame(img_bgr: np.ndarray, res) -> np.ndarray:
    out = img_bgr.copy()
    for d in res.detections:
        x1, y1, x2, y2 = [int(v) for v in d.xyxy]
        color = (129, 185, 16) if d.cls_name == "Welding_good" else (68, 68, 239)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{d.cls_name} {d.conf:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    banner = (129, 185, 16) if res.verdict == "PASS" else ((68, 68, 239) if res.verdict == "REJECT" else (11, 158, 245))
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), banner, -1)
    cv2.putText(
        out,
        f"{res.part_id} | {res.verdict} ({res.primary_defect}) | {res.latency_ms:.1f}ms | {res.plc_action}",
        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2,
    )
    return out


@app.get("/")
def serve_dashboard() -> FileResponse:
    return FileResponse(DASHBOARD_HTML)


@app.get("/api/summary")
def get_summary() -> dict:
    s = db.summary()
    arr = np.asarray(lat_window) if lat_window else np.array([0.0])
    s.update({
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "fps": round(1000.0 / max(0.1, float(np.mean(arr))), 1) if lat_window else 0.0,
        "runtime": "ONNX Runtime" if detector.onnx_sess else "PyTorch",
        "estop": state["estop"],
        "belt_speed": state["belt_speed"],
    })
    return s


@app.post("/api/control")
def update_control(payload: dict) -> dict:
    if "estop" in payload:
        state["estop"] = bool(payload["estop"])
    if "use_clahe" in payload:
        state["use_clahe"] = bool(payload["use_clahe"])
    if "belt_speed" in payload:
        state["belt_speed"] = max(0.1, min(2.0, float(payload["belt_speed"])))
        engine.belt_speed_mps = state["belt_speed"]
    return state


@app.get("/api/export.csv")
def export_csv() -> PlainTextResponse:
    import sqlite3
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "part_id", "timestamp", "verdict", "primary_defect", "max_defect_conf", "latency_ms", "plc_action", "plc_fire_delay_ms"])
    with sqlite3.connect(db.db_path) as conn:
        for row in conn.execute("SELECT * FROM inspections ORDER BY id DESC LIMIT 1000"):
            writer.writerow(row)
    return PlainTextResponse(buf.getvalue(), media_type="text/csv")


@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket) -> None:
    await ws.accept()
    img_paths = sorted(TEST_IMAGES_DIR.glob("*.jpg"))
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
    idx = 0
    try:
        while True:
            if state["estop"] or not img_paths:
                await ws.send_json({"estop": True, "summary": get_summary()})
                await asyncio.sleep(0.35)
                continue

            img_path = img_paths[idx % len(img_paths)]
            idx += 1
            raw_img = cv2.imread(str(img_path))
            if raw_img is None:
                continue

            proc_img = apply_lab_clahe(raw_img) if state["use_clahe"] else raw_img
            dets, lat_ms = detector.infer(proc_img)
            lat_window.append(lat_ms)

            state["part_seq"] += 1
            part_id = f"WELD-{state['part_seq']:05d}"
            res = engine.evaluate(part_id, dets, lat_ms)
            db.log(res)

            if res.verdict == "QUARANTINE":
                cv2.imwrite(str(QUARANTINE_DIR / f"{part_id}_{img_path.name}"), raw_img)

            vis = annotate_frame(proc_img, res)
            _, jpg = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            b64 = base64.b64encode(jpg.tobytes()).decode("ascii")

            await ws.send_json({
                "estop": False,
                "frame_b64": b64,
                "part": {
                    "part_id": res.part_id,
                    "verdict": res.verdict,
                    "primary_defect": res.primary_defect,
                    "conf": res.max_defect_conf,
                    "latency_ms": res.latency_ms,
                    "plc_action": res.plc_action,
                    "plc_fire_delay_ms": res.plc_fire_delay_ms,
                },
                "summary": get_summary(),
            })
            await asyncio.sleep(0.35)
    except WebSocketDisconnect:
        pass
