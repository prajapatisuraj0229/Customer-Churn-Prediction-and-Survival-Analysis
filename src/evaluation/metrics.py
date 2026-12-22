"""Comprehensive classification evaluation metrics and threshold analysis."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute full suite of binary classification metrics at a given threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_proba, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def threshold_sweep(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: List[float] | None = None,
) -> List[Dict[str, float]]:
    """Evaluate precision, recall, F1, and accuracy across probability thresholds."""
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.20, 0.81, 0.05)]
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_proba, dtype=float)
    rows: List[Dict[str, float]] = []
    for th in thresholds:
        y_pred = (y_prob_arr >= th).astype(int)
        rows.append(
            {
                "threshold": float(th),
                "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
                "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
            }
        )
    return rows


def find_optimal_f1_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> float:
    """Find the probability threshold maximizing F1-score on validation predictions."""
    sweep = threshold_sweep(
        y_true,
        y_proba,
        thresholds=[round(t, 2) for t in np.arange(0.25, 0.76, 0.05)],
    )
    best = max(sweep, key=lambda r: (r["f1_score"], r["recall"]))
    return float(best["threshold"])
