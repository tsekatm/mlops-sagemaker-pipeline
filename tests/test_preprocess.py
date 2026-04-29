"""Tests for pipeline/preprocess.py"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline.preprocess import (
    clean_data,
    engineer_features,
    generate_synthetic_data,
    load_data,
    split_and_save,
)


class TestGenerateSyntheticData:
    def test_shape(self):
        df = generate_synthetic_data(n=500)
        assert len(df) == 500
        assert "churn" in df.columns

    def test_churn_rate_realistic(self):
        df = generate_synthetic_data(n=2000, seed=42)
        rate = df["churn"].mean()
        assert 0.20 <= rate <= 0.55, f"Unexpected churn rate: {rate:.2%}"

    def test_no_nulls(self):
        df = generate_synthetic_data(n=500)
        assert df.isnull().sum().sum() == 0


class TestCleanData:
    def test_removes_duplicates(self):
        df = generate_synthetic_data(n=100)
        df = pd.concat([df, df.iloc[:10]], ignore_index=True)
        cleaned = clean_data(df)
        assert len(cleaned) == 100

    def test_drops_missing_target(self):
        df = generate_synthetic_data(n=100)
        df.loc[0, "churn"] = None
        cleaned = clean_data(df)
        assert len(cleaned) == 99


class TestEngineerFeatures:
    def test_returns_arrays(self):
        df = generate_synthetic_data(n=200)
        X, y = engineer_features(df)
        assert isinstance(X, np.ndarray)
        assert isinstance(y, np.ndarray)
        assert X.shape[0] == len(df)

    def test_target_binary(self):
        df = generate_synthetic_data(n=200)
        _, y = engineer_features(df)
        assert set(y).issubset({0, 1})

    def test_features_scaled(self):
        df = generate_synthetic_data(n=500)
        X, _ = engineer_features(df)
        # After StandardScaler each feature should have mean ~0
        col_means = np.abs(X.mean(axis=0))
        assert col_means.max() < 1.0


class TestSplitAndSave:
    def test_files_created(self, tmp_path):
        df = generate_synthetic_data(n=500)
        X, y = engineer_features(df)

        import pipeline.preprocess as pp
        orig_train = pp.TRAIN_OUTPUT_DIR
        orig_test = pp.TEST_OUTPUT_DIR
        pp.TRAIN_OUTPUT_DIR = str(tmp_path / "train")
        pp.TEST_OUTPUT_DIR = str(tmp_path / "test")

        split_and_save(X, y)

        assert os.path.exists(os.path.join(pp.TRAIN_OUTPUT_DIR, "train.csv"))
        assert os.path.exists(os.path.join(pp.TEST_OUTPUT_DIR, "test.csv"))

        pp.TRAIN_OUTPUT_DIR = orig_train
        pp.TEST_OUTPUT_DIR = orig_test

    def test_split_ratio(self, tmp_path):
        df = generate_synthetic_data(n=1000)
        X, y = engineer_features(df)

        import pipeline.preprocess as pp
        pp.TRAIN_OUTPUT_DIR = str(tmp_path / "train")
        pp.TEST_OUTPUT_DIR = str(tmp_path / "test")

        split_and_save(X, y, test_size=0.2)

        train_df = pd.read_csv(os.path.join(pp.TRAIN_OUTPUT_DIR, "train.csv"), header=None)
        test_df = pd.read_csv(os.path.join(pp.TEST_OUTPUT_DIR, "test.csv"), header=None)

        assert abs(len(test_df) / (len(train_df) + len(test_df)) - 0.2) < 0.02
