from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_demo_load():
    response = client.post("/api/demo/load")
    assert response.status_code == 200
    body = response.json()
    assert body["notice"].startswith("Demo scenario loaded")


def test_dashboard_contains_sample_notice():
    client.post("/api/demo/load")
    response = client.get("/api/dashboard")
    assert response.status_code == 200
    body = response.json()
    assert body["sample_data"] is True
    assert body["statistics"]["objects_detected"] >= 0


def test_rejects_unsupported_upload():
    response = client.post("/api/upload", files={"file": ("unsafe.exe", b"not executable", "application/octet-stream")})
    assert response.status_code == 400


def test_rejects_missing_upload():
    response = client.post("/api/upload")
    assert response.status_code == 422


def test_assistant_uses_current_records():
    client.post("/api/demo/load")
    response = client.post("/api/assistant/query", params={"query": "How many people are detected?"})
    assert response.status_code == 200
    assert "person detections" in response.json()["answer"]


def test_map_exports_geojson():
    client.post("/api/demo/load")
    response = client.get("/api/export/geojson/demo-assessment")
    assert response.status_code == 200
    assert response.json()["type"] == "FeatureCollection"


def test_risk_assessment_is_explainable():
    response = client.post("/api/risk-assessment/run")
    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "Deterministic weighted score"
    assert "limitations" in body
