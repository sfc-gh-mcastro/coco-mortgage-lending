"""
ML Observability and Monitoring Utilities for Mortgage Lending Prediction

This module provides functions for model performance monitoring, data drift detection,
alerting, and retraining trigger evaluation as defined in the PRD (FR-21 through FR-24).

Features:
- Performance metric computation and logging (FR-21)
- Population Stability Index (PSI) for numeric drift detection (FR-22)
- Chi-squared test for categorical drift detection (FR-22)
- Alert generation for performance degradation (FR-23)
- Prediction logging with input features (FR-24)
- Retraining trigger evaluation (D4.4)
"""

from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import numpy as np
from snowflake.snowpark import Session, DataFrame
from snowflake.snowpark import functions as F
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from scipy import stats
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# ============================================================================
# Constants - from PRD Section 5.4.1
# ============================================================================

MODEL_NAME = "MORTGAGE_LENDING_XGBOOST"

# Performance thresholds
PERFORMANCE_THRESHOLDS = {
    "AUC_ROC": {"warning": 0.82, "critical": 0.78, "target": 0.85},
    "ACCURACY": {"warning": 0.82, "critical": 0.78, "target": 0.85},
    "PRECISION_DENY": {"target": 0.70},
    "RECALL_DENY": {"target": 0.65},
}

# Drift thresholds
DRIFT_THRESHOLDS = {
    "LOAN_AMOUNT_000S": {"method": "PSI", "threshold": 0.2},
    "APPLICANT_INCOME_000S": {"method": "PSI", "threshold": 0.2},
    "LOAN_TO_INCOME_RATIO": {"method": "PSI", "threshold": 0.2},
    "LOAN_TYPE_NAME": {"method": "CHI_SQUARED", "threshold": 0.05},
    "COUNTY_NAME": {"method": "CHI_SQUARED", "threshold": 0.05},
}

# Retraining triggers
RETRAIN_PSI_CRITICAL = 0.25
RETRAIN_MAX_DAYS = 90

# PSI bin count
PSI_NUM_BINS = 10


# ============================================================================
# Performance Monitoring (FR-21)
# ============================================================================

def compute_performance_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """
    Compute classification metrics for model monitoring.

    Args:
        y_true: Ground truth labels (0=Deny, 1=Approve).
        y_pred: Predicted labels.
        y_prob: Predicted probability of positive class (Approve).

    Returns:
        Dictionary of metric name to value.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)),
        "precision_approve": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_approve": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_approve": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_deny": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_deny": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_deny": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "total_predictions": int(len(y_true)),
        "approved_count": int(np.sum(y_pred == 1)),
        "denied_count": int(np.sum(y_pred == 0)),
    }
    return metrics


def evaluate_performance_status(metrics: Dict[str, float]) -> Dict[str, str]:
    """
    Evaluate current metrics against PRD thresholds.

    Returns a dict mapping metric names to status strings:
    'MEETS_TARGET', 'WARNING', 'CRITICAL', or 'SEVERE'.
    """
    status = {}
    for metric_key, thresholds in PERFORMANCE_THRESHOLDS.items():
        value = metrics.get(metric_key.lower())
        if value is None:
            status[metric_key] = "UNKNOWN"
            continue
        if "target" in thresholds and value >= thresholds["target"]:
            status[metric_key] = "MEETS_TARGET"
        elif "warning" in thresholds and value >= thresholds["warning"]:
            status[metric_key] = "WARNING"
        elif "critical" in thresholds and value >= thresholds["critical"]:
            status[metric_key] = "CRITICAL"
        elif "target" in thresholds and value < thresholds.get("critical", thresholds["target"]):
            status[metric_key] = "SEVERE"
        else:
            status[metric_key] = "BELOW_TARGET"
    return status


def log_performance_to_snowflake(
    session: Session,
    metrics: Dict[str, float],
    model_name: str,
    model_version: str,
    evaluation_dataset: str = "test_set",
    notes: str = "",
) -> None:
    """
    Log performance metrics to OBSERVABILITY.MODEL_PERFORMANCE_METRICS via stored procedure.
    """
    session.call(
        "OBSERVABILITY.LOG_PERFORMANCE_METRICS",
        model_name,
        model_version,
        metrics["accuracy"],
        metrics["auc_roc"],
        metrics["precision_approve"],
        metrics["recall_approve"],
        metrics["f1_approve"],
        metrics["precision_deny"],
        metrics["recall_deny"],
        metrics["f1_deny"],
        metrics["total_predictions"],
        metrics["approved_count"],
        metrics["denied_count"],
        evaluation_dataset,
        notes,
    )
    logger.info(
        "Performance metrics logged for %s %s (AUC: %.4f, Acc: %.4f)",
        model_name, model_version, metrics["auc_roc"], metrics["accuracy"],
    )


# ============================================================================
# Data Drift Detection (FR-22)
# ============================================================================

def compute_psi(
    baseline: np.ndarray,
    current: np.ndarray,
    num_bins: int = PSI_NUM_BINS,
) -> float:
    """
    Compute Population Stability Index (PSI) between two distributions.

    PSI interpretation:
        < 0.1  : No significant change
        0.1-0.2: Moderate change, monitor
        > 0.2  : Significant change, action needed

    Args:
        baseline: Reference distribution values (training data).
        current: Current distribution values (new data).
        num_bins: Number of bins for histogram.

    Returns:
        PSI score.
    """
    baseline = baseline[~np.isnan(baseline)]
    current = current[~np.isnan(current)]

    if len(baseline) == 0 or len(current) == 0:
        return 0.0

    # Create bins from baseline distribution
    breakpoints = np.percentile(baseline, np.linspace(0, 100, num_bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    # Deduplicate breakpoints
    breakpoints = np.unique(breakpoints)

    baseline_counts = np.histogram(baseline, bins=breakpoints)[0]
    current_counts = np.histogram(current, bins=breakpoints)[0]

    # Convert to proportions, adding small epsilon to avoid division by zero
    eps = 1e-6
    baseline_pct = (baseline_counts + eps) / (baseline_counts.sum() + eps * len(baseline_counts))
    current_pct = (current_counts + eps) / (current_counts.sum() + eps * len(current_counts))

    psi = np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))
    return float(psi)


def compute_chi_squared(
    baseline: pd.Series,
    current: pd.Series,
) -> Tuple[float, float]:
    """
    Compute chi-squared test statistic for categorical drift detection.

    Args:
        baseline: Reference distribution (categorical values).
        current: Current distribution (categorical values).

    Returns:
        Tuple of (chi2_statistic, p_value).
    """
    # Get combined categories
    all_categories = set(baseline.unique()) | set(current.unique())

    baseline_counts = baseline.value_counts()
    current_counts = current.value_counts()

    # Align to same categories
    baseline_aligned = np.array([baseline_counts.get(cat, 0) for cat in sorted(all_categories)])
    current_aligned = np.array([current_counts.get(cat, 0) for cat in sorted(all_categories)])

    # Normalize to expected frequencies
    total_baseline = baseline_aligned.sum()
    total_current = current_aligned.sum()

    if total_baseline == 0 or total_current == 0:
        return 0.0, 1.0

    # Scale baseline to current total for comparison
    expected = baseline_aligned * (total_current / total_baseline)

    # Filter out zero-expected bins
    mask = expected > 0
    if mask.sum() < 2:
        return 0.0, 1.0

    chi2, p_value = stats.chisquare(current_aligned[mask], f_exp=expected[mask])
    return float(chi2), float(p_value)


def detect_drift(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features_config: Optional[Dict[str, Dict]] = None,
) -> List[Dict[str, Any]]:
    """
    Run drift detection across all monitored features.

    Args:
        baseline_df: Reference data (training set).
        current_df: Current data (recent predictions/inputs).
        features_config: Optional override of DRIFT_THRESHOLDS.

    Returns:
        List of drift result dicts, one per feature.
    """
    config = features_config or DRIFT_THRESHOLDS
    results = []

    for feature, cfg in config.items():
        if feature not in baseline_df.columns or feature not in current_df.columns:
            logger.warning("Feature %s not found in data, skipping drift check", feature)
            continue

        method = cfg["method"]
        threshold = cfg["threshold"]

        if method == "PSI":
            baseline_vals = baseline_df[feature].dropna().values.astype(float)
            current_vals = current_df[feature].dropna().values.astype(float)
            score = compute_psi(baseline_vals, current_vals)
            is_drifted = score > threshold

            results.append({
                "feature_name": feature,
                "drift_method": method,
                "drift_score": score,
                "drift_threshold": threshold,
                "p_value": None,
                "is_drifted": is_drifted,
                "baseline_mean": float(np.nanmean(baseline_vals)) if len(baseline_vals) > 0 else None,
                "baseline_stddev": float(np.nanstd(baseline_vals)) if len(baseline_vals) > 0 else None,
                "current_mean": float(np.nanmean(current_vals)) if len(current_vals) > 0 else None,
                "current_stddev": float(np.nanstd(current_vals)) if len(current_vals) > 0 else None,
                "baseline_count": len(baseline_vals),
                "current_count": len(current_vals),
            })

        elif method == "CHI_SQUARED":
            baseline_vals = baseline_df[feature].dropna()
            current_vals = current_df[feature].dropna()
            chi2_stat, p_value = compute_chi_squared(baseline_vals, current_vals)
            # For chi-squared, drift when p_value < threshold
            is_drifted = p_value < threshold

            results.append({
                "feature_name": feature,
                "drift_method": method,
                "drift_score": chi2_stat,
                "drift_threshold": threshold,
                "p_value": p_value,
                "is_drifted": is_drifted,
                "baseline_mean": None,
                "baseline_stddev": None,
                "current_mean": None,
                "current_stddev": None,
                "baseline_count": len(baseline_vals),
                "current_count": len(current_vals),
            })

    return results


def log_drift_results_to_snowflake(
    session: Session,
    drift_results: List[Dict[str, Any]],
    model_name: str,
    model_version: str,
) -> None:
    """
    Log drift detection results to OBSERVABILITY.DATA_DRIFT_METRICS.
    """
    for result in drift_results:
        session.call(
            "OBSERVABILITY.LOG_DRIFT_METRIC",
            model_name,
            model_version,
            result["feature_name"],
            result["drift_method"],
            result["drift_score"],
            result["drift_threshold"],
            result.get("p_value"),
            result.get("baseline_mean"),
            result.get("baseline_stddev"),
            result.get("current_mean"),
            result.get("current_stddev"),
            result.get("baseline_count", 0),
            result.get("current_count", 0),
        )

    drifted_count = sum(1 for r in drift_results if r["is_drifted"])
    logger.info(
        "Drift results logged for %s %s: %d/%d features drifted",
        model_name, model_version, drifted_count, len(drift_results),
    )


# ============================================================================
# Prediction Logging (FR-24)
# ============================================================================

def log_predictions_to_snowflake(
    session: Session,
    predictions_df: pd.DataFrame,
    model_name: str,
    model_version: str,
) -> int:
    """
    Log batch predictions to OBSERVABILITY.PREDICTION_LOG.

    Args:
        session: Active Snowflake session.
        predictions_df: DataFrame with columns:
            LOAN_ID, PREDICTED_CLASS, APPROVAL_PROBABILITY, DENIAL_PROBABILITY,
            LOAN_AMOUNT_000S, APPLICANT_INCOME_000S, LOAN_TO_INCOME_RATIO,
            LOAN_TYPE_NAME, LOAN_PURPOSE_NAME, COUNTY_NAME
        model_name: Model name.
        model_version: Model version.

    Returns:
        Number of predictions logged.
    """
    df = predictions_df.copy()
    df["MODEL_NAME"] = model_name
    df["MODEL_VERSION"] = model_version
    df["CONFIDENCE"] = df[["APPROVAL_PROBABILITY", "DENIAL_PROBABILITY"]].max(axis=1)

    # Select columns that match the log table
    log_columns = [
        "LOAN_ID", "MODEL_NAME", "MODEL_VERSION",
        "PREDICTED_CLASS", "APPROVAL_PROBABILITY", "DENIAL_PROBABILITY", "CONFIDENCE",
        "LOAN_AMOUNT_000S", "APPLICANT_INCOME_000S", "LOAN_TO_INCOME_RATIO",
        "LOAN_TYPE_NAME", "LOAN_PURPOSE_NAME", "COUNTY_NAME",
    ]
    existing_cols = [c for c in log_columns if c in df.columns]
    df_to_log = df[existing_cols]

    snowpark_df = session.create_dataframe(df_to_log)
    snowpark_df.write.mode("append").save_as_table(
        "OBSERVABILITY.PREDICTION_LOG"
    )

    count = len(df_to_log)
    logger.info("Logged %d predictions for %s %s", count, model_name, model_version)
    return count


# ============================================================================
# Retraining Triggers (D4.4)
# ============================================================================

def check_retraining_triggers(
    session: Session,
    model_name: str = MODEL_NAME,
) -> Dict[str, Any]:
    """
    Check if retraining is needed based on performance, drift, or schedule.

    Args:
        session: Active Snowflake session.
        model_name: Model name to check.

    Returns:
        Dict with 'needs_retrain' (bool), 'reason', and details.
    """
    result_str = session.call("OBSERVABILITY.CHECK_RETRAINING_TRIGGERS", model_name)

    needs_retrain = result_str.startswith("RETRAIN_NEEDED")
    return {
        "needs_retrain": needs_retrain,
        "message": result_str,
        "model_name": model_name,
        "checked_at": datetime.utcnow().isoformat(),
    }


def evaluate_retraining_from_metrics(
    metrics: Dict[str, float],
    drift_results: List[Dict[str, Any]],
    days_since_last_train: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluate retraining need purely from in-memory metrics (no Snowflake call).

    Args:
        metrics: Performance metrics dict.
        drift_results: List of drift result dicts.
        days_since_last_train: Days since last model training.

    Returns:
        Dict with 'needs_retrain', 'reason', and trigger details.
    """
    triggers = []

    # Check performance degradation
    auc = metrics.get("auc_roc", 1.0)
    acc = metrics.get("accuracy", 1.0)
    if auc < PERFORMANCE_THRESHOLDS["AUC_ROC"]["critical"]:
        triggers.append({
            "reason": "PERFORMANCE_DEGRADATION",
            "metric": "AUC_ROC",
            "value": auc,
            "threshold": PERFORMANCE_THRESHOLDS["AUC_ROC"]["critical"],
        })
    if acc < PERFORMANCE_THRESHOLDS["ACCURACY"]["critical"]:
        triggers.append({
            "reason": "PERFORMANCE_DEGRADATION",
            "metric": "ACCURACY",
            "value": acc,
            "threshold": PERFORMANCE_THRESHOLDS["ACCURACY"]["critical"],
        })

    # Check critical drift
    for dr in drift_results:
        if dr["drift_method"] == "PSI" and dr["drift_score"] > RETRAIN_PSI_CRITICAL:
            triggers.append({
                "reason": "DATA_DRIFT",
                "metric": dr["feature_name"],
                "value": dr["drift_score"],
                "threshold": RETRAIN_PSI_CRITICAL,
            })

    # Check scheduled retraining
    if days_since_last_train is not None and days_since_last_train > RETRAIN_MAX_DAYS:
        triggers.append({
            "reason": "SCHEDULED",
            "metric": "DAYS_SINCE_LAST_TRAIN",
            "value": days_since_last_train,
            "threshold": RETRAIN_MAX_DAYS,
        })

    needs_retrain = len(triggers) > 0
    primary_reason = triggers[0]["reason"] if triggers else None

    return {
        "needs_retrain": needs_retrain,
        "primary_reason": primary_reason,
        "triggers": triggers,
        "trigger_count": len(triggers),
    }


# ============================================================================
# Alert Utilities (FR-23)
# ============================================================================

def get_unresolved_alerts(session: Session) -> pd.DataFrame:
    """Fetch unresolved alerts from Snowflake."""
    return session.table("OBSERVABILITY.V_UNRESOLVED_ALERTS").to_pandas()


def resolve_alert(session: Session, alert_id: int, notes: str) -> str:
    """Resolve a specific alert."""
    return session.call("OBSERVABILITY.RESOLVE_ALERT", alert_id, notes)


# ============================================================================
# Dashboard Data Helpers (D4.1)
# ============================================================================

def get_performance_trend(session: Session, model_name: Optional[str] = None) -> pd.DataFrame:
    """Fetch performance trend data for dashboard visualization."""
    df = session.table("OBSERVABILITY.V_PERFORMANCE_TREND")
    if model_name:
        df = df.filter(F.col("MODEL_NAME") == model_name)
    return df.to_pandas()


def get_latest_performance(session: Session) -> pd.DataFrame:
    """Fetch latest performance summary."""
    return session.table("OBSERVABILITY.V_LATEST_PERFORMANCE").to_pandas()


def get_drift_status(session: Session) -> pd.DataFrame:
    """Fetch latest drift status for all features."""
    return session.table("OBSERVABILITY.V_ACTIVE_DRIFT").to_pandas()


def get_prediction_volume(session: Session, days: int = 30) -> pd.DataFrame:
    """Fetch prediction volume for the last N days."""
    df = session.table("OBSERVABILITY.V_PREDICTION_VOLUME")
    df = df.filter(
        F.col("PREDICTION_DATE") >= F.dateadd("day", F.lit(-days), F.current_timestamp())
    )
    return df.to_pandas()


def get_retraining_history(session: Session) -> pd.DataFrame:
    """Fetch retraining history."""
    return session.table("OBSERVABILITY.V_RETRAINING_STATUS").to_pandas()


# ============================================================================
# Monitoring Report Generation
# ============================================================================

def generate_monitoring_summary(
    metrics: Dict[str, float],
    drift_results: List[Dict[str, Any]],
    model_name: str,
    model_version: str,
) -> Dict[str, Any]:
    """
    Generate a comprehensive monitoring summary combining performance and drift.

    Returns a structured report dict suitable for logging or display.
    """
    perf_status = evaluate_performance_status(metrics)
    retrain_eval = evaluate_retraining_from_metrics(metrics, drift_results)

    drifted_features = [r["feature_name"] for r in drift_results if r["is_drifted"]]
    stable_features = [r["feature_name"] for r in drift_results if not r["is_drifted"]]

    overall_health = "HEALTHY"
    if retrain_eval["needs_retrain"]:
        overall_health = "ACTION_REQUIRED"
    elif any(s in ("WARNING", "CRITICAL") for s in perf_status.values()):
        overall_health = "DEGRADED"

    return {
        "model_name": model_name,
        "model_version": model_version,
        "timestamp": datetime.utcnow().isoformat(),
        "overall_health": overall_health,
        "performance": {
            "metrics": metrics,
            "status": perf_status,
        },
        "drift": {
            "drifted_features": drifted_features,
            "stable_features": stable_features,
            "total_checked": len(drift_results),
            "details": drift_results,
        },
        "retraining": retrain_eval,
    }


def print_monitoring_report(summary: Dict[str, Any]) -> None:
    """Print a formatted monitoring report to console."""
    print("\n" + "=" * 80)
    print("MODEL MONITORING REPORT")
    print("=" * 80)
    print(f"  Model:   {summary['model_name']} {summary['model_version']}")
    print(f"  Time:    {summary['timestamp']}")
    print(f"  Health:  {summary['overall_health']}")

    print("\n--- Performance Metrics ---")
    metrics = summary["performance"]["metrics"]
    status = summary["performance"]["status"]
    for key in ("auc_roc", "accuracy", "precision_deny", "recall_deny"):
        val = metrics.get(key)
        st = status.get(key.upper(), "")
        if val is not None:
            print(f"  {key:25s}: {val:.4f}  [{st}]")

    print(f"\n  Total Predictions: {metrics.get('total_predictions', 'N/A')}")
    print(f"  Approved: {metrics.get('approved_count', 'N/A')} | Denied: {metrics.get('denied_count', 'N/A')}")

    print("\n--- Data Drift ---")
    drift = summary["drift"]
    print(f"  Features Checked: {drift['total_checked']}")
    print(f"  Drifted:  {drift['drifted_features'] or 'None'}")
    print(f"  Stable:   {drift['stable_features'] or 'None'}")

    if drift["details"]:
        for d in drift["details"]:
            marker = "DRIFT" if d["is_drifted"] else "OK"
            p_str = f"  p={d['p_value']:.4f}" if d["p_value"] is not None else ""
            print(f"    {d['feature_name']:30s} {d['drift_method']:12s} score={d['drift_score']:.4f} thresh={d['drift_threshold']}{p_str}  [{marker}]")

    print("\n--- Retraining Assessment ---")
    retrain = summary["retraining"]
    print(f"  Needs Retrain: {retrain['needs_retrain']}")
    if retrain["triggers"]:
        for t in retrain["triggers"]:
            print(f"    Trigger: {t['reason']} ({t['metric']} = {t['value']:.4f}, threshold = {t['threshold']})")

    print("\n" + "=" * 80)
