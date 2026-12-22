"""Pydantic request/response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class CustomerRecord(BaseModel):
    """Input schema representing a single telecom customer."""

    customerID: Optional[str] = Field(default=None, examples=["CUST-1001"])
    gender: Literal["Male", "Female"] = Field(..., examples=["Female"])
    SeniorCitizen: Literal[0, 1] = Field(..., examples=[0])
    Partner: Literal["Yes", "No"] = Field(..., examples=["No"])
    Dependents: Literal["Yes", "No"] = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, le=120, examples=[4])
    PhoneService: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., examples=["No"])
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., examples=["Fiber optic"])
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(..., examples=["Yes"])
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., examples=["Month-to-month"]
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0.0, le=500.0, examples=[84.5])
    TotalCharges: float = Field(..., ge=0.0, le=50000.0, examples=[338.0])


class PredictionRequest(BaseModel):
    customer: CustomerRecord
    threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)


class BatchPredictionRequest(BaseModel):
    customers: List[CustomerRecord] = Field(..., min_length=1, max_length=1000)
    threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)


class ExplainRequest(BaseModel):
    customer: CustomerRecord
    top_n: int = Field(default=12, ge=1, le=40)


class SurvivalRequest(BaseModel):
    customer: CustomerRecord
    survival_cutoff: Optional[float] = Field(default=None, ge=0.01, le=0.50)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    selected_model: Optional[str] = None


class RecommendationItem(BaseModel):
    action: str
    reason: str
    suggested_offer: str
    priority: str


class PredictionResponse(BaseModel):
    customer_id: Optional[str] = None
    churn_probability: float
    predicted_churn: int
    decision_threshold: float
    risk_tier: str
    priority: Dict[str, Any]
    revenue_at_risk: Dict[str, float]
    recommendations: List[RecommendationItem]
    model_name: Optional[str] = None
    model_version: Optional[str] = None
