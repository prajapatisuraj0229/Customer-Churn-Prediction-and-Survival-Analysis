"""Integration tests for trained artifacts, inference service, and FastAPI endpoints."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import get_config
from src.models.predict import ChurnInferenceService


SAMPLE_CUSTOMER = {
    "customerID": "TEST-001",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 4,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
    "TotalCharges": 340.0,
}


@pytest.fixture(scope="module")
def artifacts_available() -> bool:
    manifest = get_config().artifacts_dir / "artifact_manifest.json"
    return manifest.exists()


def test_api_health_and_validation_errors(artifacts_available):
    if not artifacts_available:
        pytest.skip("Artifacts not trained yet.")
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

        # Invalid payload should return 422
        bad = dict(SAMPLE_CUSTOMER)
        bad["tenure"] = -10
        r_bad = client.post("/predict", json={"customer": bad})
        assert r_bad.status_code == 422


def test_api_predict_explain_survival_metrics(artifacts_available):
    if not artifacts_available:
        pytest.skip("Artifacts not trained yet.")
    with TestClient(app) as client:
        r_pred = client.post("/predict", json={"customer": SAMPLE_CUSTOMER})
        assert r_pred.status_code == 200
        pred = r_pred.json()
        assert 0.0 <= pred["churn_probability"] <= 1.0
        assert pred["risk_tier"] in {"Low", "Medium", "High", "Critical"}
        assert len(pred["recommendations"]) >= 1

        r_exp = client.post("/explain", json={"customer": SAMPLE_CUSTOMER, "top_n": 8})
        assert r_exp.status_code == 200
        exp = r_exp.json()
        assert len(exp["top_contributions"]) == 8

        r_surv = client.post("/survival", json={"customer": SAMPLE_CUSTOMER})
        assert r_surv.status_code == 200
        surv = r_surv.json()
        assert len(surv["timeline"]) == len(surv["survival_probability"])
        assert surv["estimated_cltv"] >= 0

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert len(r_metrics.json()["leaderboard"]) == 5

        r_meta = client.get("/metadata")
        assert r_meta.status_code == 200
        assert "selected_model" in r_meta.json()


def test_api_batch_json_and_csv(artifacts_available):
    if not artifacts_available:
        pytest.skip("Artifacts not trained yet.")
    with TestClient(app) as client:
        r_batch = client.post(
            "/predict/batch",
            json={"customers": [SAMPLE_CUSTOMER, dict(SAMPLE_CUSTOMER, customerID="TEST-002", Contract="Two year", tenure=60)]},
        )
        assert r_batch.status_code == 200
        assert r_batch.json()["count"] == 2

        df = pd.DataFrame([SAMPLE_CUSTOMER])
        buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
        r_csv = client.post(
            "/predict/batch/csv",
            files={"file": ("batch.csv", buf, "text/csv")},
        )
        assert r_csv.status_code == 200
        scored_df = pd.read_csv(io.StringIO(r_csv.text))
        assert "churn_probability" in scored_df.columns
        assert "risk_tier" in scored_df.columns
        assert "expected_revenue_at_risk" in scored_df.columns


def test_inference_service_rejects_non_csv_upload(artifacts_available):
    if not artifacts_available:
        pytest.skip("Artifacts not trained yet.")
    with TestClient(app) as client:
        r = client.post(
            "/predict/batch/csv",
            files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert r.status_code == 400
