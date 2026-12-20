import os
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

os.environ["USE_MOCK_MODEL"] = "true"
os.environ["ACTIVE_MODEL_VERSION"] = "test_v1_mock"

from app.main import app
from pipeline.steps import step_validate

client = TestClient(app)

def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True

def test_version_endpoint():
    resp = client.get("/version")
    assert resp.status_code == 200
    data = resp.json()
    assert data["active_model_version"] == "test_v1_mock"
    assert "conf_threshold" in data

def test_predict_valid_image():
    img_path = Path("eval/images/01.jpg")
    assert img_path.exists(), "Тестовое изображение eval/images/01.jpg не найдено"

    with img_path.open("rb") as f:
        resp = client.post("/predict", files={"file": ("01.jpg", f, "image/jpeg")})

    assert resp.status_code == 200
    data = resp.json()
    assert "request_id" in data and len(data["request_id"]) > 10
    assert data["model_version"] == "test_v1_mock"
    assert data["person_detected"] is True
    assert len(data["detections"]) >= 1
    assert data["latency_ms"] >= 0

def test_predict_invalid_and_empty_inputs():
    empty_path = Path("eval/images/invalid_empty.jpg")
    with empty_path.open("rb") as f:
        resp_empty = client.post("/predict", files={"file": ("invalid_empty.jpg", f, "image/jpeg")})
    assert resp_empty.status_code == 400

    text_path = Path("eval/images/invalid_text.jpg")
    with text_path.open("rb") as f:
        resp_text = client.post("/predict", files={"file": ("invalid_text.jpg", f, "image/jpeg")})
    assert resp_text.status_code == 400

def test_quality_gate_logic(tmp_path: Path):
    bad_metrics = {
        "mlflow_run_id": "dummy_run_bad",
        "manifest": {"model_name": "weak_model", "model_path": "none", "model_sha256": "123"},
        "metrics": {
            "Recall_at_FPPI_1_0": 0.3333,
            "avg_latency_ms": 200.0,
            "invalid_handled_ratio": 1.0,
        },
    }
    bad_file = tmp_path / "bad_eval.json"
    bad_file.write_text(json.dumps(bad_metrics), encoding="utf-8")

    with pytest.raises(ValueError, match="QUALITY GATE BLOCKED"):
        step_validate(eval_metrics_path=str(bad_file), min_recall_fppi1=0.60, state_dir=str(tmp_path))

    good_metrics = {
        "mlflow_run_id": "dummy_run_good",
        "manifest": {"model_name": "strong_model", "model_path": "none", "model_sha256": "456"},
        "metrics": {
            "Recall_at_FPPI_1_0": 0.6667,
            "avg_latency_ms": 450.0,
            "invalid_handled_ratio": 1.0,
        },
    }
    good_file = tmp_path / "good_eval.json"
    good_file.write_text(json.dumps(good_metrics), encoding="utf-8")

    res_path = step_validate(eval_metrics_path=str(good_file), min_recall_fppi1=0.60, state_dir=str(tmp_path))
    decision = json.loads(Path(res_path).read_text(encoding="utf-8"))
    assert decision["status"] == "APPROVED"
