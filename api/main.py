"""FastAPI backend for Customer Churn Intelligence.

Endpoints:
  GET  /health              - Service & model readiness check
  POST /predict             - Single customer churn prediction + BI insights
  POST /predict/batch       - JSON batch prediction
  POST /predict/batch/csv   - CSV upload batch prediction returning enriched CSV
  GET  /metrics             - Model comparison metrics & leaderboard
  POST /explain             - Local SHAP explanation for a single customer
  POST /survival            - Survival curve, cumulative hazard & CLTV estimate
  GET  /metadata            - Model version, training config & dataset metadata
"""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api.schemas import (
    BatchPredictionRequest,
    CustomerRecord,
    ExplainRequest,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    SurvivalRequest,
)
from src.config import get_config
from src.logging_config import setup_logging
from src.models.predict import ChurnInferenceService


config = get_config()
logger = setup_logging(level=config.log_level)
service = ChurnInferenceService(config=config)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Attempt to load verified model artifacts on startup."""
    try:
        service.load()
        logger.info(
            "Loaded model artifacts: %s (v%s)",
            service.metadata.get("selected_model"),
            service.metadata.get("model_version"),
        )
    except Exception as exc:
        logger.warning("Model artifacts not loaded at startup: %s", exc)
    yield


app = FastAPI(
    title="Customer Churn Intelligence API",
    description=(
        "Enterprise API for telecom customer churn prediction, survival analysis, "
        "SHAP explainability, and retention intelligence."
    ),
    version=config.model_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
def root() -> Dict[str, str]:
    return {
        "service": "Customer Churn Intelligence API",
        "version": config.model_version,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    if not service.is_loaded:
        return HealthResponse(status="degraded_model_not_loaded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=service.metadata.get("model_version"),
        selected_model=service.metadata.get("selected_model"),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(payload: PredictionRequest) -> PredictionResponse:
    try:
        result = service.predict_single(
            payload.customer.model_dump(),
            threshold=payload.threshold,
        )
        return PredictionResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Internal prediction error.") from exc


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(payload: BatchPredictionRequest) -> Dict[str, Any]:
    try:
        records = [c.model_dump() for c in payload.customers]
        df = pd.DataFrame(records)
        scored = service.predict_batch(df, threshold=payload.threshold)
        return {
            "count": int(len(scored)),
            "high_or_critical_count": int(
                scored["risk_tier"].isin(["High", "Critical"]).sum()
            ),
            "total_expected_revenue_at_risk": round(
                float(scored["expected_revenue_at_risk"].sum()), 2
            ),
            "predictions": scored.to_dict(orient="records"),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Internal batch prediction error.") from exc


@app.post("/predict/batch/csv", tags=["Prediction"])
async def predict_batch_csv(
    file: UploadFile = File(...),
    threshold: float | None = Query(default=None, ge=0.05, le=0.95),
) -> StreamingResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    try:
        raw_bytes = await file.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
        scored = service.predict_batch(df, threshold=threshold)
        buf = io.StringIO()
        scored.to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=churn_predictions_report.csv"
            },
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("CSV batch prediction failed")
        raise HTTPException(status_code=500, detail="Failed to process uploaded CSV.") from exc


@app.post("/explain", tags=["Explainability"])
def explain_prediction(payload: ExplainRequest) -> Dict[str, Any]:
    try:
        return service.explain_single(
            payload.customer.model_dump(),
            top_n=payload.top_n,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("SHAP explanation failed")
        raise HTTPException(status_code=500, detail="Internal explanation error.") from exc


@app.post("/survival", tags=["Survival Analysis"])
def survival_prediction(payload: SurvivalRequest) -> Dict[str, Any]:
    try:
        return service.predict_survival(
            payload.customer.model_dump(),
            survival_cutoff=payload.survival_cutoff,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Survival prediction failed")
        raise HTTPException(status_code=500, detail="Internal survival analysis error.") from exc


@app.get("/metrics", tags=["Model Governance"])
def model_metrics() -> Dict[str, Any]:
    try:
        return service.get_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/metadata", tags=["Model Governance"])
def model_metadata() -> Dict[str, Any]:
    try:
        return service.get_metadata()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
