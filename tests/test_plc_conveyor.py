# Back-Pressure Tests for Module 2: NDT Decision Engine, PLC Timing & SQLite Audit
from pathlib import Path

from src.plc_conveyor import Detection, InspectionDatabase, NDTDecisionEngine


def test_clean_weld_passes_conveyor() -> None:
    eng = NDTDecisionEngine(belt_speed_mps=0.5, rejector_offset_m=0.3, max_latency_ms=10.0)
    res = eng.evaluate("WELD-001", [Detection("Welding_good", 0.91, (10, 10, 200, 80))], latency_ms=6.2)
    assert res.verdict == "PASS"
    assert res.plc_action == "CONVEYOR_PASS"
    assert res.plc_fire_delay_ms == 0.0


def test_confirmed_crack_fires_solenoid_with_exact_delay() -> None:
    # 0.30m / 0.50 m/s = 600ms travel time; 600 - 7.5ms inference = 592.5ms solenoid delay
    eng = NDTDecisionEngine(belt_speed_mps=0.5, rejector_offset_m=0.3, max_latency_ms=10.0)
    res = eng.evaluate("WELD-002", [Detection("Surface_Crack", 0.62, (20, 20, 90, 60))], latency_ms=7.5)
    assert res.verdict == "REJECT"
    assert res.primary_defect == "Surface_Crack"
    assert res.plc_action == "SOLENOID_REJECT"
    assert res.plc_fire_delay_ms == 592.5


def test_borderline_defect_and_latency_overrun_both_quarantine() -> None:
    eng = NDTDecisionEngine(max_latency_ms=10.0, quarantine_floor=0.20)

    # Borderline crack (0.24 < 0.30 reject threshold, >= 0.20 quarantine floor) -> CWI Bin
    r1 = eng.evaluate("WELD-003", [Detection("Surface_Crack", 0.24, (5, 5, 50, 50))], latency_ms=5.0)
    assert r1.verdict == "QUARANTINE"
    assert r1.plc_action == "DIVERT_CWI_BIN"

    # Latency overrun (14.2ms > 10.0ms budget) -> Fail-safe Quarantine even if no defect seen
    r2 = eng.evaluate("WELD-004", [Detection("Welding_good", 0.95, (5, 5, 50, 50))], latency_ms=14.2)
    assert r2.verdict == "QUARANTINE"
    assert r2.primary_defect == "latency_overrun"


def test_sqlite_audit_logger_tracks_yield_and_pareto(tmp_path: Path) -> None:
    db = InspectionDatabase(tmp_path / "test_qa.db")
    eng = NDTDecisionEngine()
    db.log(eng.evaluate("P1", [Detection("Welding_good", 0.9, (0, 0, 10, 10))], 5.0))
    db.log(eng.evaluate("P2", [Detection("Welding_defect", 0.7, (0, 0, 10, 10))], 6.0))
    db.log(eng.evaluate("P3", [Detection("Surface_Crack", 0.25, (0, 0, 10, 10))], 6.0))

    s = db.summary()
    assert s["total"] == 3 and s["pass"] == 1 and s["reject"] == 1 and s["quarantine"] == 1
    assert s["yield_pct"] == 33.3
    assert s["defect_pareto"] == {"Welding_defect": 1, "Surface_Crack": 1}
