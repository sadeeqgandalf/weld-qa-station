# Back-Pressure Integration Tests for Module 4: FastAPI Factory HMI Server
from fastapi.testclient import TestClient

from src.server import app


def test_dashboard_and_summary_endpoints() -> None:
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Industrial Weld" in r_home.text

    r_sum = client.get("/api/summary")
    assert r_sum.status_code == 200
    body = r_sum.json()
    for key in ("total", "pass", "reject", "quarantine", "yield_pct", "runtime", "estop"):
        assert key in body


def test_estop_and_csv_export() -> None:
    client = TestClient(app)
    r1 = client.post("/api/control", json={"estop": True, "belt_speed": 0.75})
    assert r1.status_code == 200
    assert r1.json()["estop"] is True
    assert r1.json()["belt_speed"] == 0.75

    # Reset estop so live dashboard stays running
    r2 = client.post("/api/control", json={"estop": False, "belt_speed": 0.50})
    assert r2.status_code == 200 and r2.json()["estop"] is False

    r_csv = client.get("/api/export.csv")
    assert r_csv.status_code == 200
    assert "part_id,timestamp,verdict,primary_defect" in r_csv.text
