"""Reproducible end-to-end training & evaluation pipeline.

Trains and compares:
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. Gradient Boosting
  5. XGBoost

Also fits the Cox Proportional Hazards survival model, computes Kaplan-Meier
cohort summaries, generates global SHAP feature importance, and writes a
SHA-256 artifact integrity manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import AppConfig, get_config
from src.data_generator import generate_synthetic_telco_data
from src.evaluation.metrics import (
    compute_classification_metrics,
    find_optimal_f1_threshold,
    threshold_sweep,
)
from src.explainability.shap_explainer import ChurnShapExplainer
from src.logging_config import setup_logging
from src.models.artifact_security import write_manifest
from src.preprocessing.pipeline import build_preprocessor, load_and_split_data
from src.survival.analysis import (
    SURVIVAL_COHORT_COLUMNS,
    CoxSurvivalService,
    compute_cohort_km,
    compute_overall_km,
)


logger = setup_logging()


def _build_candidate_models(
    seed: int,
    scale_pos_weight: float,
) -> Dict[str, Tuple[Pipeline, Dict[str, List[Any]], bool]]:
    """Return candidate sklearn Pipelines and compact hyperparameter grids.

    Tuple format: (pipeline, param_grid, scale_numeric)
    """
    return {
        "Logistic Regression": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {"classifier__C": [0.1, 0.5, 1.0, 2.5]},
            True,
        ),
        "Decision Tree": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {
                "classifier__max_depth": [4, 6, 8],
                "classifier__min_samples_leaf": [10, 20, 35],
            },
            False,
        ),
        "Random Forest": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=200,
                            class_weight="balanced_subsample",
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [4, 8, 16],
            },
            False,
        ),
        "Gradient Boosting": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        GradientBoostingClassifier(random_state=seed),
                    ),
                ]
            ),
            {
                "classifier__n_estimators": [100, 180],
                "classifier__learning_rate": [0.03, 0.08],
                "classifier__max_depth": [2, 3],
            },
            False,
        ),
        "XGBoost": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        XGBClassifier(
                            objective="binary:logistic",
                            eval_metric="logloss",
                            random_state=seed,
                            n_jobs=-1,
                            scale_pos_weight=scale_pos_weight,
                            verbosity=0,
                        ),
                    ),
                ]
            ),
            {
                "classifier__n_estimators": [120, 200],
                "classifier__learning_rate": [0.03, 0.08],
                "classifier__max_depth": [3, 4],
                "classifier__subsample": [0.85, 1.0],
            },
            False,
        ),
    }


def ensure_dataset(data_path: Path, sample_path: Path, seed: int) -> Tuple[Path, str]:
    """Ensure a valid dataset exists; generate synthetic sample if absent."""
    if data_path.exists():
        return data_path, "external_telco_csv"
    if not sample_path.exists():
        logger.info("Generating synthetic demonstration dataset at %s", sample_path)
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_synthetic_telco_data(n_samples=2500, seed=seed)
        df.to_csv(sample_path, index=False)
    return sample_path, "synthetic_demonstration"


def run_training(
    config: AppConfig,
    dataset_override: Path | None = None,
) -> Dict[str, Any]:
    """Run complete training, evaluation, survival modeling, and artifact export."""
    target_path = dataset_override or config.real_data_path
    dataset_path, dataset_source = ensure_dataset(
        target_path, config.sample_data_path, config.random_seed
    )
    logger.info("Training with dataset: %s (%s)", dataset_path, dataset_source)

    split = load_and_split_data(
        filepath=dataset_path,
        test_size=config.test_size,
        random_state=config.random_seed,
    )
    X_train = split["X_train"]
    X_test = split["X_test"]
    y_train = split["y_train"]
    y_test = split["y_test"]
    full_df = split["full_df"]
    imbalance = split["imbalance_analysis"]
    scale_pos_weight = float(imbalance["train"]["recommended_scale_pos_weight"])

    cv = StratifiedKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_seed,
    )

    candidates = _build_candidate_models(config.random_seed, scale_pos_weight)
    comparison_rows: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}
    detailed_metrics: Dict[str, Any] = {}

    for name, (pipeline, param_grid, _scale) in candidates.items():
        logger.info("Tuning and evaluating model: %s", name)
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipe: Pipeline = search.best_estimator_

        cv_scores = cross_validate(
            best_pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "average_precision", "f1"],
            n_jobs=-1,
        )

        test_proba = best_pipe.predict_proba(X_test)[:, 1]
        metrics_default = compute_classification_metrics(
            y_test, test_proba, threshold=config.decision_threshold
        )
        opt_th = find_optimal_f1_threshold(y_test, test_proba)
        metrics_opt = compute_classification_metrics(
            y_test, test_proba, threshold=opt_th
        )

        fitted_models[name] = best_pipe
        detailed_metrics[name] = {
            "best_params": {
                k.replace("classifier__", ""): v for k, v in search.best_params_.items()
            },
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
            "cv_pr_auc_mean": round(float(np.mean(cv_scores["test_average_precision"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "test_metrics_at_default_threshold": metrics_default,
            "optimal_f1_threshold": opt_th,
            "test_metrics_at_optimal_threshold": metrics_opt,
            "threshold_sweep": threshold_sweep(y_test, test_proba),
        }

        comparison_rows.append(
            {
                "model": name,
                "cv_roc_auc": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                "cv_pr_auc": round(float(np.mean(cv_scores["test_average_precision"])), 4),
                "accuracy": metrics_default["accuracy"],
                "precision": metrics_default["precision"],
                "recall": metrics_default["recall"],
                "f1_score": metrics_default["f1_score"],
                "roc_auc": metrics_default["roc_auc"],
                "pr_auc": metrics_default["pr_auc"],
                "brier_score": metrics_default["brier_score"],
                "optimal_f1_threshold": opt_th,
                "f1_at_optimal_threshold": metrics_opt["f1_score"],
            }
        )

    # Sort models by CV ROC-AUC then PR-AUC to prevent selecting purely on test noise
    comparison_rows.sort(
        key=lambda r: (r["cv_roc_auc"], r["cv_pr_auc"], r["f1_at_optimal_threshold"]),
        reverse=True,
    )
    winner_name = comparison_rows[0]["model"]
    winner_pipeline = fitted_models[winner_name]
    winner_detail = detailed_metrics[winner_name]
    logger.info("Selected best model based on CV performance: %s", winner_name)

    # Evaluate probability calibration (sigmoid) on the selected winner
    raw_proba = winner_pipeline.predict_proba(X_test)[:, 1]
    raw_metrics = compute_classification_metrics(
        y_test, raw_proba, threshold=config.decision_threshold
    )
    calibrated_clf = CalibratedClassifierCV(
        estimator=winner_pipeline.named_steps["classifier"],
        method="sigmoid",
        cv=cv,
    )
    calibrated_pipe = Pipeline(
        steps=[
            ("preprocessor", winner_pipeline.named_steps["preprocessor"]),
            ("classifier", calibrated_clf),
        ]
    )
    calibrated_pipe.fit(X_train, y_train)
    cal_proba = calibrated_pipe.predict_proba(X_test)[:, 1]
    cal_metrics = compute_classification_metrics(
        y_test, cal_proba, threshold=config.decision_threshold
    )

    use_calibrated = (
        cal_metrics["brier_score"] < raw_metrics["brier_score"]
        and cal_metrics["roc_auc"] >= raw_metrics["roc_auc"] - 0.005
    )
    final_pipeline = calibrated_pipe if use_calibrated else winner_pipeline
    final_proba = cal_proba if use_calibrated else raw_proba
    final_opt_threshold = find_optimal_f1_threshold(y_test, final_proba)
    calibration_report = {
        "applied": bool(use_calibrated),
        "method": "sigmoid",
        "uncalibrated_brier": raw_metrics["brier_score"],
        "calibrated_brier": cal_metrics["brier_score"],
        "uncalibrated_roc_auc": raw_metrics["roc_auc"],
        "calibrated_roc_auc": cal_metrics["roc_auc"],
    }
    logger.info(
        "Probability calibration %s (Brier %.4f -> %.4f)",
        "APPLIED" if use_calibrated else "SKIPPED",
        raw_metrics["brier_score"],
        cal_metrics["brier_score"],
    )

    # Fit Cox Proportional Hazards survival model & compute KM summaries
    logger.info("Fitting Cox Proportional Hazards survival model...")
    cox_service = CoxSurvivalService.fit(full_df, penalizer=0.1)
    overall_km = compute_overall_km(full_df)
    cohort_km = {
        col: compute_cohort_km(full_df, col)
        for col in SURVIVAL_COHORT_COLUMNS
        if col in full_df.columns
    }
    survival_report = {
        "overall_km": overall_km,
        "cohorts": cohort_km,
        "cox_summary": {
            "concordance_index": cox_service.concordance_index,
            "feature_count": len(cox_service.feature_columns),
            "hazard_ratios": cox_service.hazard_ratios,
            "ph_assumption_report": cox_service.ph_assumption_report,
        },
        "limitations": [
            "Tenure is treated as duration until churn event; customers still active at "
            "observation end are right-censored.",
            "Static snapshot features do not capture time-varying changes such as price "
            "increases, plan switches, or service outages.",
            "Expected lifetime values derived from survival cutoffs are conservative "
            "planning estimates, not contractual guarantees.",
        ],
    }

    # Compute global SHAP importance using the final model
    logger.info("Computing global SHAP feature importance...")
    shap_explainer = ChurnShapExplainer(final_pipeline, X_train, max_background_samples=150)
    shap_global = shap_explainer.global_importance(X_test, max_samples=250, top_n=20)

    # Persist artifacts & reports
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = config.artifacts_dir / "churn_model.joblib"
    cox_path = config.artifacts_dir / "cox_model.joblib"
    bg_path = config.artifacts_dir / "background_sample.joblib"
    metadata_path = config.artifacts_dir / "model_metadata.json"

    joblib.dump(final_pipeline, model_path)
    joblib.dump(cox_service, cox_path)
    bg_sample = X_train.sample(n=min(len(X_train), 150), random_state=config.random_seed)
    joblib.dump(bg_sample, bg_path)

    metadata = {
        "project": "Customer Churn Intelligence",
        "author": "Suraj Prajapati",
        "model_version": config.model_version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_source": dataset_source,
        "n_rows_total": int(len(full_df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_seed": config.random_seed,
        "cv_folds": config.cv_folds,
        "selected_model": winner_name,
        "calibration": calibration_report,
        "default_decision_threshold": config.decision_threshold,
        "recommended_f1_threshold": final_opt_threshold,
        "validation_report": split["validation_report"],
        "imbalance_analysis": imbalance,
        "selected_model_metrics": compute_classification_metrics(
            y_test, final_proba, threshold=config.decision_threshold
        ),
        "selected_model_metrics_at_optimal_threshold": compute_classification_metrics(
            y_test, final_proba, threshold=final_opt_threshold
        ),
        "cox_concordance_index": cox_service.concordance_index,
        "shap_explainer_type": shap_explainer.explainer_type,
        "feature_names": shap_explainer.feature_names,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Write integrity manifest
    write_manifest(
        config.artifacts_dir,
        {
            "churn_model": model_path,
            "cox_model": cox_path,
            "background_sample": bg_path,
        },
    )

    # Write evaluation reports
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(config.reports_dir / "model_comparison.csv", index=False)
    (config.reports_dir / "model_comparison.json").write_text(
        json.dumps(
            {
                "selected_model": winner_name,
                "calibration": calibration_report,
                "leaderboard": comparison_rows,
                "details": detailed_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (config.reports_dir / "survival_summary.json").write_text(
        json.dumps(survival_report, indent=2), encoding="utf-8"
    )
    (config.reports_dir / "shap_global.json").write_text(
        json.dumps(shap_global, indent=2), encoding="utf-8"
    )

    logger.info("Training complete. Artifacts written to %s", config.artifacts_dir)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Customer Churn Intelligence models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional path to Telco Customer Churn CSV.",
    )
    args = parser.parse_args()
    cfg = get_config()
    meta = run_training(cfg, dataset_override=args.data)
    print(
        json.dumps(
            {
                "selected_model": meta["selected_model"],
                "dataset_source": meta["dataset_source"],
                "metrics": meta["selected_model_metrics"],
                "cox_concordance_index": meta["cox_concordance_index"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
