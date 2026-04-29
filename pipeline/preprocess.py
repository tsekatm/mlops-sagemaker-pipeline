"""
Data Preprocessing Script for SageMaker Processing Step

Reads raw data from the input channel, performs cleaning and feature
engineering, and writes train/test splits to the output channels.
If no CSV is found in the input directory, generates a synthetic
telecom churn dataset so the pipeline can run end-to-end without
external data.

Input:  /opt/ml/processing/input/
Output: /opt/ml/processing/output/train/
        /opt/ml/processing/output/test/
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

INPUT_DIR = "/opt/ml/processing/input"
TRAIN_OUTPUT_DIR = "/opt/ml/processing/output/train"
TEST_OUTPUT_DIR = "/opt/ml/processing/output/test"

CATEGORICAL_COLS = [
    "contract_type", "internet_service", "phone_service",
    "multiple_lines", "online_security", "tech_support",
    "payment_method", "paperless_billing",
]
NUMERIC_COLS = ["tenure_months", "monthly_charges", "total_charges", "senior_citizen"]
TARGET = "churn"


# ---------------------------------------------------------------------------
# Synthetic data generator (used when no real data is available)
# ---------------------------------------------------------------------------

def generate_synthetic_data(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic telecom churn dataset."""
    np.random.seed(seed)

    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.24, 0.21]
    )
    tenure = np.where(
        contract == "Month-to-month",
        np.random.exponential(scale=18, size=n).clip(1, 72).astype(int),
        np.where(
            contract == "One year",
            np.random.uniform(12, 60, size=n).astype(int),
            np.random.uniform(24, 72, size=n).astype(int),
        ),
    )
    internet_service = np.random.choice(
        ["DSL", "Fibre optic", "No"], size=n, p=[0.34, 0.44, 0.22]
    )
    phone_service = np.random.choice(["Yes", "No"], size=n, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        np.random.choice(["Yes", "No"], size=n, p=[0.48, 0.52]),
    )
    def addon(yes_p=0.45):
        return np.where(
            internet_service == "No", "No internet service",
            np.random.choice(["Yes", "No"], size=n, p=[yes_p, 1 - yes_p]),
        )
    online_security = addon(0.29)
    tech_support = addon(0.29)
    base_charge = np.where(internet_service == "Fibre optic", 70,
                           np.where(internet_service == "DSL", 45, 20))
    monthly_charges = (
        base_charge
        + np.where(phone_service == "Yes", 20, 0)
        + np.where(multiple_lines == "Yes", 10, 0)
        + np.where(online_security == "Yes", 5, 0)
        + np.where(tech_support == "Yes", 5, 0)
        + np.random.normal(0, 5, size=n)
    ).clip(18, 120).round(2)
    total_charges = (monthly_charges * tenure + np.random.normal(0, 10, size=n)).clip(0).round(2)
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n, p=[0.34, 0.23, 0.22, 0.21],
    )
    paperless_billing = np.random.choice(["Yes", "No"], size=n, p=[0.59, 0.41])
    senior_citizen = np.random.choice([0, 1], size=n, p=[0.84, 0.16])

    log_odds = (
        -2.5
        + 1.8 * (contract == "Month-to-month").astype(float)
        + 0.6 * (contract == "One year").astype(float)
        + 0.8 * (internet_service == "Fibre optic").astype(float)
        - 0.05 * tenure
        + 0.015 * monthly_charges
        + 0.3 * (payment_method == "Electronic check").astype(float)
        + 0.2 * (online_security == "No").astype(float)
        + 0.3 * senior_citizen
        + np.random.normal(0, 0.3, size=n)
    )
    churn_prob = 1 / (1 + np.exp(-log_odds))
    churn = (np.random.uniform(size=n) < churn_prob).astype(int)

    return pd.DataFrame({
        "tenure_months": tenure,
        "contract_type": contract,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "internet_service": internet_service,
        "phone_service": phone_service,
        "multiple_lines": multiple_lines,
        "online_security": online_security,
        "tech_support": tech_support,
        "payment_method": payment_method,
        "paperless_billing": paperless_billing,
        "senior_citizen": senior_citizen,
        "churn": churn,
    })


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def load_data(input_dir: str) -> pd.DataFrame:
    """Load raw data from input directory, or generate synthetic data."""
    csv_files = [f for f in os.listdir(input_dir) if f.endswith(".csv")] if os.path.isdir(input_dir) else []

    if csv_files:
        frames = [pd.read_csv(os.path.join(input_dir, f)) for f in csv_files]
        df = pd.concat(frames, ignore_index=True)
        print(f"Loaded {len(df)} rows from {len(csv_files)} file(s)")
    else:
        print("No CSV files found — generating synthetic telecom churn data")
        df = generate_synthetic_data(n=8000)
        print(f"Generated {len(df)} synthetic rows | churn rate: {df['churn'].mean():.1%}")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, drop rows with missing target."""
    before = len(df)
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    print(f"Cleaned: {before} → {len(df)} rows")
    return df


def engineer_features(df: pd.DataFrame) -> tuple:
    """Encode categoricals and scale numerics. Returns (X_array, y_array)."""
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

    feature_cols = [c for c in NUMERIC_COLS + CATEGORICAL_COLS if c in df.columns]
    X = df[feature_cols].values
    y = df[TARGET].values.astype(int)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print(f"Features: {len(feature_cols)} cols | X shape: {X.shape}")
    return X, y


def split_and_save(X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> None:
    """Split into train/test and write CSV files to output directories."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    os.makedirs(TRAIN_OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)

    # SageMaker convention: target column first, no header
    train_df = pd.DataFrame(np.column_stack([y_train, X_train]))
    test_df = pd.DataFrame(np.column_stack([y_test, X_test]))

    train_df.to_csv(os.path.join(TRAIN_OUTPUT_DIR, "train.csv"), index=False, header=False)
    test_df.to_csv(os.path.join(TEST_OUTPUT_DIR, "test.csv"), index=False, header=False)

    print(f"Train: {len(train_df)} rows → {TRAIN_OUTPUT_DIR}")
    print(f"Test:  {len(test_df)} rows → {TEST_OUTPUT_DIR}")
    print(f"Churn rate — train: {y_train.mean():.1%} | test: {y_test.mean():.1%}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Starting data preprocessing...")
    df = load_data(INPUT_DIR)
    df = clean_data(df)
    X, y = engineer_features(df)
    split_and_save(X, y)
    print("Preprocessing complete.")
