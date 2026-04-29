"""
Model Evaluation Script for SageMaker Processing Step

Loads the trained model artifact, runs predictions on the test set,
and outputs an evaluation report as JSON. The pipeline's ConditionalStep
reads this report to decide whether to register the model.

Input:  /opt/ml/processing/model/   (model.tar.gz from TrainingStep)
        /opt/ml/processing/test/    (test.csv from ProcessingStep)
Output: /opt/ml/processing/evaluation/evaluation.json
"""

import json
import os
import tarfile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

MODEL_DIR = "/opt/ml/processing/model"
TEST_DIR = "/opt/ml/processing/test"
EVALUATION_DIR = "/opt/ml/processing/evaluation"


def load_model(model_dir: str):
    """Extract and load the trained model from model.tar.gz."""
    model_tar = os.path.join(model_dir, "model.tar.gz")
    if os.path.exists(model_tar):
        with tarfile.open(model_tar, "r:gz") as tar:
            tar.extractall(path=model_dir)
        print(f"Extracted model.tar.gz to {model_dir}")

    # Try joblib first (sklearn), then keras
    for fname in os.listdir(model_dir):
        fpath = os.path.join(model_dir, fname)
        if fname.endswith(".pkl") or fname.endswith(".joblib"):
            model = joblib.load(fpath)
            print(f"Loaded sklearn model from {fpath}")
            return model, "sklearn"
        if fname.endswith(".keras") or fname.endswith(".h5"):
            from tensorflow import keras
            model = keras.models.load_model(fpath)
            print(f"Loaded Keras model from {fpath}")
            return model, "keras"

    raise FileNotFoundError(f"No supported model file found in {model_dir}")


def load_test_data(test_dir: str) -> tuple:
    """Load test CSV — SageMaker convention: target column first, no header."""
    test_files = [f for f in os.listdir(test_dir) if f.endswith(".csv")]
    if not test_files:
        raise FileNotFoundError(f"No CSV files found in {test_dir}")

    df = pd.read_csv(os.path.join(test_dir, test_files[0]), header=None)
    y_test = df.iloc[:, 0].values.astype(int)
    X_test = df.iloc[:, 1:].values.astype(float)
    print(f"Test set: {len(y_test)} rows | churn rate: {y_test.mean():.1%}")
    return X_test, y_test


def compute_metrics(model, model_type: str, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Compute evaluation metrics for the model."""
    if model_type == "keras":
        y_prob = model.predict(X_test, verbose=0).flatten()
        y_pred = (y_prob >= 0.5).astype(int)
    else:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  {"value": float(accuracy_score(y_test, y_pred))},
        "precision": {"value": float(precision_score(y_test, y_pred, zero_division=0))},
        "recall":    {"value": float(recall_score(y_test, y_pred, zero_division=0))},
        "f1":        {"value": float(f1_score(y_test, y_pred, zero_division=0))},
        "roc_auc":   {"value": float(roc_auc_score(y_test, y_prob))},
    }

    print("Evaluation metrics:")
    for name, m in metrics.items():
        print(f"  {name}: {m['value']:.4f}")

    return metrics


def write_evaluation_report(metrics: dict, output_dir: str) -> None:
    """Write evaluation.json for the pipeline ConditionalStep."""
    report = {"metrics": metrics}
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "evaluation.json")
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Evaluation report written to {output_path}")
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Starting model evaluation...")
    model, model_type = load_model(MODEL_DIR)
    X_test, y_test = load_test_data(TEST_DIR)
    metrics = compute_metrics(model, model_type, X_test, y_test)
    write_evaluation_report(metrics, EVALUATION_DIR)
    print("Evaluation complete.")
