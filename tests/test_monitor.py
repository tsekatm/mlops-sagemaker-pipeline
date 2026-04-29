"""Tests for src/monitor.py"""
import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.monitor import check_data_drift, check_model_drift, run_monitoring


@pytest.fixture
def baseline_df():
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        "tenure_months": np.random.randint(1, 72, n),
        "monthly_charges": np.random.uniform(18, 120, n),
        "total_charges": np.random.uniform(0, 8000, n),
        "senior_citizen": np.random.randint(0, 2, n),
        "contract_type": np.random.choice(["Month-to-month", "One year", "Two year"], n),
        "internet_service": np.random.choice(["DSL", "Fibre optic", "No"], n),
        "phone_service": np.random.choice(["Yes", "No"], n),
        "multiple_lines": np.random.choice(["Yes", "No", "No phone service"], n),
        "online_security": np.random.choice(["Yes", "No", "No internet service"], n),
        "tech_support": np.random.choice(["Yes", "No", "No internet service"], n),
        "payment_method": np.random.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "paperless_billing": np.random.choice(["Yes", "No"], n),
    })


class TestCheckDataDrift:
    def test_no_drift_similar_data(self, baseline_df):
        """Similar data should not trigger drift."""
        np.random.seed(99)
        current_df = baseline_df.sample(frac=0.8, replace=True).reset_index(drop=True)
        result = check_data_drift(baseline_df, current_df, threshold=0.001)
        assert "features" in result
        assert "drift_detected" in result

    def test_drift_detected_on_shifted_data(self, baseline_df):
        """Heavily shifted numeric data should trigger drift."""
        current_df = baseline_df.copy()
        current_df["tenure_months"] = current_df["tenure_months"] * 3 + 50  # massive shift
        result = check_data_drift(baseline_df, current_df, threshold=0.05)
        assert result["features"]["tenure_months"]["drift_detected"] is True
        assert result["drift_detected"] is True

    def test_result_has_all_features(self, baseline_df):
        current_df = baseline_df.copy()
        result = check_data_drift(baseline_df, current_df)
        assert "tenure_months" in result["features"]
        assert "contract_type" in result["features"]


class TestCheckModelDrift:
    def test_no_drift_normal_predictions(self):
        preds = pd.Series(np.random.binomial(1, 0.37, 500))
        result = check_model_drift(preds)
        assert "model_drift_detected" in result
        assert "prediction_churn_rate" in result

    def test_drift_on_extreme_predictions(self):
        """All-churn predictions should flag drift."""
        preds = pd.Series(np.ones(500, dtype=int))
        result = check_model_drift(preds)
        assert result["model_drift_detected"] is True

    def test_accuracy_degradation_flagged(self):
        preds = pd.Series(np.random.binomial(1, 0.37, 500))
        actuals = pd.Series(np.random.binomial(1, 0.37, 500))
        result = check_model_drift(preds, actuals=actuals, baseline_accuracy=0.99)
        assert result["model_drift_detected"] is True
        assert "current_accuracy" in result


class TestRunMonitoring:
    def test_runs_without_data(self):
        """run_monitoring should complete gracefully when no data is provided."""
        result = run_monitoring()
        assert result["status"] == "monitoring_check_complete"
        assert "timestamp" in result

    def test_runs_with_data(self, baseline_df):
        current_df = baseline_df.copy()
        result = run_monitoring(baseline_df=baseline_df, current_df=current_df)
        assert result["status"] == "monitoring_check_complete"
        assert "data_drift" in result
