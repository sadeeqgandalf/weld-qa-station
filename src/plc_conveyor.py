# Module 2: Factory Conveyor Kinematics, NDT Decision Engine & Timed PLC Rejector
from dataclasses import dataclass, field
import sqlite3
import time
from pathlib import Path

DEFECT_CLASSES = {
    "Surface_Crack",
    "Welding_defect",
    "Welding_bad",
    "Surface_Damage",
    "Surface_corrosion",
}

# F2-optimized per-class thresholds (strictest on structural cracks!)
CLASS_THRESHOLDS = {
    "Surface_Crack": 0.30,
    "Welding_defect": 0.35,
    "Welding_bad": 0.38,
    "Surface_Damage": 0.40,
    "Surface_corrosion": 0.42,
    "Welding_good": 0.45,
}


@dataclass
class Detection:
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]


@dataclass
class InspectionResult:
    part_id: str
    timestamp: float
    verdict: str                    # "PASS" | "REJECT" | "QUARANTINE"
    primary_defect: str             # "none" or worst defect class
    max_defect_conf: float
    latency_ms: float
    plc_action: str                 # "CONVEYOR_PASS" | "SOLENOID_REJECT" | "DIVERT_CWI_BIN"
    plc_fire_delay_ms: float
    detections: list[Detection] = field(default_factory=list)


class NDTDecisionEngine:
    """Translates raw detector outputs + latency into fail-safe factory PLC commands."""

    def __init__(
        self,
        belt_speed_mps: float = 0.50,
        rejector_offset_m: float = 0.30,
        max_latency_ms: float = 10.0,
        quarantine_floor: float = 0.20,
    ) -> None:
        self.belt_speed_mps = belt_speed_mps
        self.rejector_offset_m = rejector_offset_m
        self.max_latency_ms = max_latency_ms
        self.quarantine_floor = quarantine_floor

    def evaluate(
        self, part_id: str, detections: list[Detection], latency_ms: float
    ) -> InspectionResult:
        now = time.time()
        travel_ms = (self.rejector_offset_m / max(0.05, self.belt_speed_mps)) * 1000.0
        fire_delay_ms = max(0.0, travel_ms - latency_ms)

        if latency_ms > self.max_latency_ms:
            return InspectionResult(
                part_id=part_id, timestamp=now, verdict="QUARANTINE",
                primary_defect="latency_overrun", max_defect_conf=0.0,
                latency_ms=round(latency_ms, 2), plc_action="DIVERT_CWI_BIN",
                plc_fire_delay_ms=round(fire_delay_ms, 1), detections=detections,
            )

        defects = [d for d in detections if d.cls_name in DEFECT_CLASSES]
        confirmed = [d for d in defects if d.conf >= CLASS_THRESHOLDS.get(d.cls_name, 0.40)]
        if confirmed:
            worst = max(confirmed, key=lambda d: d.conf)
            return InspectionResult(
                part_id=part_id, timestamp=now, verdict="REJECT",
                primary_defect=worst.cls_name, max_defect_conf=round(worst.conf, 3),
                latency_ms=round(latency_ms, 2), plc_action="SOLENOID_REJECT",
                plc_fire_delay_ms=round(fire_delay_ms, 1), detections=detections,
            )

        ambiguous = [d for d in defects if d.conf >= self.quarantine_floor]
        if ambiguous:
            worst = max(ambiguous, key=lambda d: d.conf)
            return InspectionResult(
                part_id=part_id, timestamp=now, verdict="QUARANTINE",
                primary_defect=worst.cls_name, max_defect_conf=round(worst.conf, 3),
                latency_ms=round(latency_ms, 2), plc_action="DIVERT_CWI_BIN",
                plc_fire_delay_ms=round(fire_delay_ms, 1), detections=detections,
            )

        return InspectionResult(
            part_id=part_id, timestamp=now, verdict="PASS",
            primary_defect="none", max_defect_conf=0.0,
            latency_ms=round(latency_ms, 2), plc_action="CONVEYOR_PASS",
            plc_fire_delay_ms=0.0, detections=detections,
        )


class InspectionDatabase:
    """SQLite audit logger for AWS/ISO weld traceability & Six Sigma Pareto analytics."""

    def __init__(self, db_path: Path = Path("runs/weld_qa.db")) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    part_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    verdict TEXT NOT NULL,
                    primary_defect TEXT NOT NULL,
                    max_defect_conf REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    plc_action TEXT NOT NULL,
                    plc_fire_delay_ms REAL NOT NULL
                )
            """)

    def log(self, res: InspectionResult) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO inspections
                (part_id, timestamp, verdict, primary_defect, max_defect_conf, latency_ms, plc_action, plc_fire_delay_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (res.part_id, res.timestamp, res.verdict, res.primary_defect,
                 res.max_defect_conf, res.latency_ms, res.plc_action, res.plc_fire_delay_ms),
            )

    def summary(self) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
            passed = conn.execute("SELECT COUNT(*) FROM inspections WHERE verdict='PASS'").fetchone()[0]
            rejected = conn.execute("SELECT COUNT(*) FROM inspections WHERE verdict='REJECT'").fetchone()[0]
            quarantined = conn.execute("SELECT COUNT(*) FROM inspections WHERE verdict='QUARANTINE'").fetchone()[0]
            pareto = dict(conn.execute(
                "SELECT primary_defect, COUNT(*) FROM inspections WHERE verdict!='PASS' GROUP BY primary_defect"
            ).fetchall())
        return {
            "total": total, "pass": passed, "reject": rejected, "quarantine": quarantined,
            "yield_pct": round(100.0 * passed / max(1, total), 1),
            "defect_pareto": pareto,
        }
