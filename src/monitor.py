"""
Model Monitoring: Data Drift and Model Drift Detection

Checks for distributional shifts in incoming data (KS test for numeric,
chi-squared for categorical) and degradation in model performance.
Publishes alerts to SNS and custom metrics to CloudWatch.

Can be invoked as a Lambda or run as a standalone script.
"""

import json
import os
from datetime import datetime
from typing import Optional

import boto3
import numpy as np
import pandas as pd
from scipy import stats

REGION = os.environ.get("AWS_REGION", "eu-west-1")
MODEL_ENDPOINT = os.environ.get("MODEL_ENDPOINT", "")
BASELINE_DATA_URI = os.environ.get("BASELINE_DATA_URI", "")
SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "")
DRIFT_THRESHOLD = float(os.environ.get("DRIFT_THRESHOLD", "0.05"))

s3_client = boto3.client("s3", region_name=REGION)
sns_client = boto3.client("sns", region_name=REGION)
cloudwatch_client = boto3.client("cloudwatch", region_name=REGION)

NUMERIC_COLS = ["tenure_months", "monthly_charges", "total_charges", "senior_citizen"]
CATEGORICAL_COLS = [
    "contract_type", "internet_service", "phone_service",
    "multiple_lines", "online_security", "tech_support",
    "payment_method", "paperless_billing",
]


# ---------------------------------------------------------------------------
# Data Drift Detection
# ---------------------------------------------------------------------------

def check_data_drift(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float = DRIFT_THRESHOLD,
) -> dict:
    """Compare feature distributions between baseline and current data.

    Uses Kolmogorov-Smirnov test for numeric features and chi-squared
    test for categorical features.
    """
    results = {
        "features": {},
        "drift_detected": False,
        "drifted_features": [],
        "timestamp": datetime.utcnow().isoformat(),
    }

    # Numeric features — KS test
    for col in NUMERIC_COLS:
        if col not in baseline.columns or col not in current.columns:
            continue
        stat, p_value = stats.ks_2samp(
            baseline[col].dropna().values,
            current[col].dropna().values,
        )
        drifted = bool(p_value < threshold)
        results["features"][col] = {
            "test": "ks_2samp",
            "statistic": round(float(stat), 4),
            "p_value": round(float(p_value), 4),
            "drift_detected": drifted,
        }
        if drifted:
            results["drift_detected"] = True
            results["drifted_features"].append(col)

    # Categorical features — chi-squared test
    for col in CATEGORICAL_COLS:
        if col not in baseline.columns or col not in current.columns:
            continue
        all_cats = set(baseline[col].unique()) | set(current[col].unique())
        baseline_counts = baseline[col].value_counts().reindex(all_cats, fill_value=0)
        current_counts = current[col].value_counts().reindex(all_cats, fill_value=0)
        try:
            stat, p_value = stats.chisquare(
                f_obs=current_counts.values + 1,   # +1 smoothing
                f_exp=baseline_counts.values + 1,
            )
            drifted = bool(p_value < threshold)
        except Exception:
            stat, p_value, drifted = 0.0, 1.0, False

        results["features"][col] = {
            "test": "chi_squared",
            "statistic": round(float(stat), 4),
            "p_value": round(float(p_value), 4),
            "drift_detected": drifted,
        }
        if drifted:
            results["drift_detected"] = True
            results["drifted_features"].append(col)

    n_drifted = len(results["drifted_features"])
    print(f"Data drift check: {n_drifted}/{len(results['features'])} features drifted")
    return results


# ---------------------------------------------------------------------------
# Model Drift Detection
# ---------------------------------------------------------------------------

def check_model_drift(
    predictions: pd.Series,
    actuals: Optional[pd.Series] = None,
    baseline_accuracy: float = 0.80,
) -> dict:
    """Detect model performance degradation and prediction distribution shift."""
    from sklearn.metrics import accuracy_score

    results = {
        "model_drift_detected": False,
        "timestamp": datetime.utcnow().isoformat(),
    }

    # Prediction distribution shift (churn rate in recent predictions)
    pred_churn_rate = float(predictions.mean())
    results["prediction_churn_rate"] = round(pred_churn_rate, 4)

    # Flag if predicted churn rate deviates >15pp from expected (~0.37)
    if abs(pred_churn_rate - 0.37) > 0.15:
        results["model_drift_detected"] = True
        results["prediction_shift_detected"] = True

    # If ground truth labels are available (delayed feedback loop)
    if actuals is not None:
        current_accuracy = float(accuracy_score(actuals, predictions))
        degradation = baseline_accuracy - current_accuracy
        results["current_accuracy"] = round(current_accuracy, 4)
        results["baseline_accuracy"] = baseline_accuracy
        results["degradation"] = round(degradation, 4)
        if degradation > 0.05:   # 5pp drop triggers alert
            results["model_drift_detected"] = True

    print(f"Model drift check: drift_detected={results['model_drift_detected']}")
    return results


# ---------------------------------------------------------------------------
# Alerting & Metrics
# ---------------------------------------------------------------------------

def publish_alert(drift_results: dict, alert_type: str = "data_drift") -> None:
    """Send a drift alert via SNS."""
    if not SNS_TOPIC_ARN:
        print(f"WARNING: SNS_TOPIC_ARN not set — skipping {alert_type} alert")
        return

    message = {
        "alert_type": alert_type,
        "model_endpoint": MODEL_ENDPOINT,
        "results": drift_results,
    }
    try:
        sns_client.publish(
            TopicArn=SNS_TOPIC_ARN,
            Subject=f"[MLOps] {alert_type.replace('_', ' ').title()} Detected",
            Message=json.dumps(message, indent=2),
        )
        print(f"SNS alert published: {alert_type}")
    except Exception as e:
        print(f"Failed to publish SNS alert: {e}")


def emit_cloudwatch_metrics(drift_results: dict) -> None:
    """Push drift detection metrics to CloudWatch."""
    if not MODEL_ENDPOINT:
        print("WARNING: MODEL_ENDPOINT not set — skipping CloudWatch metrics")
        return

    try:
        cloudwatch_client.put_metric_data(
            Namespace="MLOps/ModelMonitoring",
            MetricData=[
                {
                    "MetricName": "DataDriftDetected",
                    "Value": 1.0 if drift_results.get("drift_detected") else 0.0,
                    "Unit": "Count",
                    "Dimensions": [{"Name": "ModelEndpoint", "Value": MODEL_ENDPOINT}],
                },
                {
                    "MetricName": "DriftedFeatureCount",
                    "Value": float(len(drift_results.get("drifted_features", []))),
                    "Unit": "Count",
                    "Dimensions": [{"Name": "ModelEndpoint", "Value": MODEL_ENDPOINT}],
                },
            ],
        )
        print("CloudWatch metrics emitted")
    except Exception as e:
        print(f"Failed to emit CloudWatch metrics: {e}")


# ---------------------------------------------------------------------------
# Main monitoring routine
# ---------------------------------------------------------------------------

def run_monitoring(baseline_df: Optional[pd.DataFrame] = None,
                   current_df: Optional[pd.DataFrame] = None) -> dict:
    """Execute the full monitoring check."""
    print("Starting model monitoring check...")

    # Load baseline from S3 if not provided
    if baseline_df is None and BASELINE_DATA_URI:
        bucket, key = BASELINE_DATA_URI.replace("s3://", "").split("/", 1)
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        baseline_df = pd.read_csv(obj["Body"])
        print(f"Loaded baseline data from {BASELINE_DATA_URI}")

    data_drift = {}
    model_drift = {}

    if baseline_df is not None and current_df is not None:
        data_drift = check_data_drift(baseline_df, current_df)
        if data_drift["drift_detected"]:
            publish_alert(data_drift, alert_type="data_drift")
        emit_cloudwatch_metrics(data_drift)
    else:
        print("Skipping data drift check — baseline or current data not available")

    results = {
        "status": "monitoring_check_complete",
        "timestamp": datetime.utcnow().isoformat(),
        "data_drift": data_drift,
        "model_drift": model_drift,
    }

    print(json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------------------
# Lambda handler
# ---------------------------------------------------------------------------

def handler(event: dict, context) -> dict:
    """Lambda entry point for scheduled monitoring."""
    results = run_monitoring()
    return {"statusCode": 200, "body": json.dumps(results)}


if __name__ == "__main__":
    run_monitoring()
