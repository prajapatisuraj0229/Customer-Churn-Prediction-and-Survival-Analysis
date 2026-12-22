"""Thread-safe inference service loading SHA-256 verified artifacts."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.business_intelligence import (
    enrich_batch_predictions,
    estimate_revenue_at_risk,
    generate_retention_recommendations,
    retention_priority_score,
    segment_risk,
)
from src.config import REQUIRED_INPUT_COLUMNS, AppConfig, get_config
from src.explainability.shap_explainer import ChurnShapExplainer
from src.models.artifact_security import verify_and_load_joblib
from src.preprocessing.schema import clean_raw_dataframe, validate_dataset


class ChurnInferenceService:
    """Singleton-friendly inference wrapper for predictions, SHAP, and survival."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or get_config()
        self.artifacts_dir: Path = self.config.artifacts_dir
        self._lock = threading.Lock()
        self._loaded = False

        self.model = None
        self.cox_service = None
        self.background_df: Optional[pd.DataFrame] = None
        self.shap_explainer: Optional[ChurnShapExplainer] = None
        self.metadata: Dict[str, Any] = {}

    def load(self) -> None:
        """Load verified artifacts once in a thread-safe manner."""
        with self._lock:
            if self._loaded:
                return
            metadata_path = self.artifacts_dir / "model_metadata.json"
            if not metadata_path.exists():
                raise FileNotFoundError(
                    f"Model metadata not found at {metadata_path}. "
                    "Run `python -m src.models.train` first."
                )
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.model = verify_and_load_joblib(self.artifacts_dir, "churn_model")
            self.cox_service = verify_and_load_joblib(self.artifacts_dir, "cox_model")
            self.background_df = verify_and_load_joblib(
                self.artifacts_dir, "background_sample"
            )
            self.shap_explainer = ChurnShapExplainer(
                self.model, self.background_df, max_background_samples=150
            )
            self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _prepare_frame(self, records: List[Dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        cleaned = clean_raw_dataframe(df)
        report = validate_dataset(cleaned, require_target=False, strict_categories=True)
        if not report.is_valid:
            raise ValueError(f"Invalid input data: {report.errors}")
        return cleaned[REQUIRED_INPUT_COLUMNS].copy()

    def predict_single(
        self,
        customer: Dict[str, Any],
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Predict churn probability, risk segment, priority, revenue-at-risk, and actions."""
        if not self._loaded:
            self.load()
        th = float(
            threshold
            if threshold is not None
            else self.metadata.get("default_decision_threshold", self.config.decision_threshold)
        )
        X = self._prepare_frame([customer])
        prob = float(self.model.predict_proba(X)[0, 1])
        risk_tier = segment_risk(prob, self.config.risk_thresholds)
        monthly = float(X["MonthlyCharges"].iloc[0])
        rev_at_risk = estimate_revenue_at_risk(prob, monthly, self.config.business)
        priority = retention_priority_score(prob, monthly)
        actions = generate_retention_recommendations(customer, prob, risk_tier)

        return {
            "customer_id": customer.get("customerID"),
            "churn_probability": round(prob, 4),
            "predicted_churn": int(prob >= th),
            "decision_threshold": round(th, 4),
            "risk_tier": risk_tier,
            "priority": priority,
            "revenue_at_risk": rev_at_risk,
            "recommendations": actions,
            "model_name": self.metadata.get("selected_model"),
            "model_version": self.metadata.get("model_version"),
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Score a batch DataFrame and attach business intelligence columns."""
        if not self._loaded:
            self.load()
        th = float(
            threshold
            if threshold is not None
            else self.metadata.get("default_decision_threshold", self.config.decision_threshold)
        )
        cleaned = clean_raw_dataframe(df)
        report = validate_dataset(cleaned, require_target=False, strict_categories=True)
        if not report.is_valid:
            raise ValueError(f"Invalid batch input: {report.errors}")

        X = cleaned[REQUIRED_INPUT_COLUMNS].copy()
        probs = self.model.predict_proba(X)[:, 1].tolist()
        return enrich_batch_predictions(
            cleaned,
            probs,
            decision_threshold=th,
            thresholds=self.config.risk_thresholds,
            assumptions=self.config.business,
        )

    def explain_single(
        self,
        customer: Dict[str, Any],
        top_n: int = 12,
    ) -> Dict[str, Any]:
        """Compute local SHAP explanation for a single customer."""
        if not self._loaded:
            self.load()
        X = self._prepare_frame([customer])
        prob = float(self.model.predict_proba(X)[0, 1])
        explanation = self.shap_explainer.explain_instance(X, top_n=top_n)
        explanation["churn_probability"] = round(prob, 4)
        explanation["customer_id"] = customer.get("customerID")
        return explanation

    def predict_survival(
        self,
        customer: Dict[str, Any],
        survival_cutoff: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute survival curve, cumulative hazard, and conservative CLTV."""
        if not self._loaded:
            self.load()
        cutoff = float(
            survival_cutoff
            if survival_cutoff is not None
            else self.config.business.survival_cutoff_probability
        )
        X = self._prepare_frame([customer])
        result = self.cox_service.predict_customer(X, survival_cutoff=cutoff)
        result["customer_id"] = customer.get("customerID")
        return result

    def get_metrics(self) -> Dict[str, Any]:
        """Load persisted model comparison report."""
        report_path = self.config.reports_dir / "model_comparison.json"
        if not report_path.exists():
            raise FileNotFoundError(
                f"Model comparison report not found at {report_path}."
            )
        return json.loads(report_path.read_text(encoding="utf-8"))

    def get_metadata(self) -> Dict[str, Any]:
        if not self._loaded:
            self.load()
        return self.metadata
