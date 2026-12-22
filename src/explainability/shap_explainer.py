"""SHAP explainability utilities for trained sklearn churn pipelines.

Supports global feature importance and single-customer local explanations
without relying on untrusted serialized explainer files.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def _unwrap_estimator(estimator):
    """If wrapped in CalibratedClassifierCV, unwrap base fitted estimator for SHAP."""
    if isinstance(estimator, CalibratedClassifierCV):
        calibrated = getattr(estimator, "calibrated_classifiers_", [])
        if calibrated:
            inner = calibrated[0].estimator
            return inner
    return estimator


def _extract_positive_shap(raw_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions & model types to (n_samples, n_features)."""
    if isinstance(raw_values, list):
        return np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0], dtype=float)
    arr = np.asarray(raw_values, dtype=float)
    if arr.ndim == 3:
        # (n_samples, n_features, n_classes)
        return arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return arr


def _extract_positive_base_value(expected_value: Any) -> float:
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        arr = np.asarray(expected_value, dtype=float).ravel()
        return float(arr[1] if len(arr) > 1 else arr[0])
    return float(expected_value)


def _clean_feature_name(name: str) -> str:
    return name.replace("num__", "").replace("bin__", "").replace("cat__", "")


def _build_shap_explainer(model, X_background: np.ndarray):
    """Select the most appropriate fast SHAP explainer for the estimator type."""
    unwrapped = _unwrap_estimator(model)
    cls_name = unwrapped.__class__.__name__.lower()

    if isinstance(
        unwrapped, (RandomForestClassifier, GradientBoostingClassifier, DecisionTreeClassifier)
    ) or "xgb" in cls_name:
        return shap.TreeExplainer(unwrapped), "TreeExplainer"

    if isinstance(unwrapped, LogisticRegression):
        return shap.LinearExplainer(unwrapped, X_background), "LinearExplainer"

    # Generic model-agnostic fallback using a small background summary
    bg = shap.kmeans(X_background, min(25, len(X_background)))
    return shap.KernelExplainer(unwrapped.predict_proba, bg), "KernelExplainer"


class ChurnShapExplainer:
    """Compute global and local SHAP explanations for a fitted churn Pipeline."""

    def __init__(
        self,
        pipeline: Pipeline,
        background_df: pd.DataFrame,
        max_background_samples: int = 200,
    ) -> None:
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.classifier = pipeline.named_steps["classifier"]

        bg_sample = background_df.sample(
            n=min(len(background_df), max_background_samples),
            random_state=42,
        )
        self.X_background = np.asarray(
            self.preprocessor.transform(bg_sample), dtype=float
        )
        ct = self.preprocessor.named_steps["column_transformer"]
        self.feature_names = [
            _clean_feature_name(str(f)) for f in ct.get_feature_names_out()
        ]
        self.explainer, self.explainer_type = _build_shap_explainer(
            self.classifier, self.X_background
        )

    def global_importance(
        self,
        X_df: pd.DataFrame,
        max_samples: int = 300,
        top_n: int = 20,
    ) -> Dict[str, Any]:
        """Compute mean absolute SHAP values across a sample of customers."""
        sample = X_df.sample(n=min(len(X_df), max_samples), random_state=42)
        X_trans = np.asarray(self.preprocessor.transform(sample), dtype=float)
        raw_vals = self.explainer.shap_values(X_trans)
        shap_mat = _extract_positive_shap(raw_vals)

        mean_abs = np.mean(np.abs(shap_mat), axis=0)
        order = np.argsort(mean_abs)[::-1][:top_n]
        features = [
            {
                "feature": self.feature_names[i],
                "mean_abs_shap": round(float(mean_abs[i]), 5),
            }
            for i in order
        ]
        return {
            "explainer_type": self.explainer_type,
            "samples_evaluated": int(len(sample)),
            "top_features": features,
            "disclaimer": (
                "SHAP values quantify feature contributions to model predictions based on "
                "statistical associations in historical data; they do not prove causality."
            ),
        }

    def explain_instance(
        self,
        customer_df: pd.DataFrame,
        top_n: int = 12,
    ) -> Dict[str, Any]:
        """Compute SHAP feature contributions for a single customer."""
        row = customer_df.iloc[[0]].copy()
        X_trans = np.asarray(self.preprocessor.transform(row), dtype=float)
        raw_vals = self.explainer.shap_values(X_trans)
        shap_vec = _extract_positive_shap(raw_vals)[0]
        base_val = _extract_positive_base_value(self.explainer.expected_value)

        contributions = []
        for idx, name in enumerate(self.feature_names):
            val = float(shap_vec[idx])
            contributions.append(
                {
                    "feature": name,
                    "shap_value": round(val, 5),
                    "transformed_feature_value": round(float(X_trans[0, idx]), 4),
                    "direction": "increases_risk" if val >= 0 else "decreases_risk",
                }
            )
        contributions.sort(key=lambda r: abs(r["shap_value"]), reverse=True)
        top_items = contributions[:top_n]

        risk_drivers = [c for c in contributions if c["shap_value"] > 0][:5]
        protective_factors = [c for c in contributions if c["shap_value"] < 0][:5]

        return {
            "explainer_type": self.explainer_type,
            "base_value": round(base_val, 5),
            "sum_shap_values": round(float(np.sum(shap_vec)), 5),
            "top_contributions": top_items,
            "top_risk_drivers": risk_drivers,
            "top_protective_factors": protective_factors,
            "disclaimer": (
                "Feature impacts explain model output statistically and should not be "
                "interpreted as proven causal relationships."
            ),
        }
