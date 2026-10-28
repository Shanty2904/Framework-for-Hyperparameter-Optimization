"""
Unit tests for data harmonization, cleaning, and preprocessing.
"""

import numpy as np
import pandas as pd
import pytest

from src.data import (
    CVDPreprocessor,
    apply_smote_fold,
    get_stratified_splits,
    harmonize_and_clean,
)


def test_harmonize_and_clean():
    # Synthetic Kaggle mock
    df_k = pd.DataFrame({
        "age": [18000, 19000, 20000, 18000, 18000],  # One dup, one invalid BP
        "gender": [1, 2, 1, 1, 1],
        "ap_hi": [120, 140, 300, 120, 70],           # 300 is invalid BP, 70/80 is sys < dia
        "ap_lo": [80, 90, 80, 80, 80],
        "cholesterol": [1, 2, 3, 1, 1],
        "gluc": [1, 1, 2, 1, 1],
        "smoke": [0, 1, 0, 0, 0],
        "active": [1, 1, 0, 1, 1],
        "cardio": [0, 1, 1, 0, 0],
    })

    # Synthetic Cleveland mock
    df_c = pd.DataFrame({
        "age": [55.0, 62.0],
        "sex": [1.0, 0.0],
        "trestbps": [130.0, 140.0],
        "chol": [190.0, 250.0],
        "fbs": [0.0, 1.0],
        "num": [0, 2],
    })

    combined, report = harmonize_and_clean(df_k, df_c)

    assert report.final_count > 0
    assert "source" in combined.columns
    assert "target" in combined.columns
    # Check that systolic > diastolic everywhere
    assert (combined["systolic"] > combined["diastolic"]).all()
    # Check BP ranges
    assert (combined["systolic"] >= 60.0).all() and (combined["systolic"] <= 240.0).all()
    assert (combined["diastolic"] >= 40.0).all() and (combined["diastolic"] <= 140.0).all()


def test_preprocessor_no_leakage():
    X = pd.DataFrame({
        "age": [40.0, 50.0, 60.0, 70.0],
        "gender": [0, 1, 0, 1],
        "systolic": [110.0, 120.0, 130.0, 140.0],
        "diastolic": [70.0, 80.0, 85.0, 90.0],
        "cholesterol": [1, 2, 2, 3],
        "glucose": [1, 1, 2, 2],
        "smoke": [0, 0, 1, 1],
        "active": [1, 1, 0, 1],
    })

    prep = CVDPreprocessor()
    transformed = prep.fit_transform(X)

    assert transformed.shape == (4, 8)
    # Age scaled to [0, 1]
    assert np.isclose(transformed[:, 0].min(), 0.0)
    assert np.isclose(transformed[:, 0].max(), 1.0)


def test_smote_fold():
    X_tr = np.random.randn(100, 8).astype(np.float32)
    y_tr = np.array([0] * 80 + [1] * 20)  # Imbalanced

    X_res, y_res = apply_smote_fold(X_tr, y_tr, random_state=42)
    counts = np.bincount(y_res)
    assert counts[0] == counts[1] == 80
