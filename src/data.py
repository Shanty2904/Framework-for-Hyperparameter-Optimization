"""
Data ingestion, harmonization, quality filtering, and leakage-free preprocessing
for the Kaggle Cardiovascular Disease and UCI Cleveland datasets.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler

logger = logging.getLogger(__name__)


@dataclass
class DatasetReport:
    """Summary statistics for data harmonization and cleaning."""
    raw_kaggle_count: int
    raw_cleveland_count: int
    raw_combined_count: int
    duplicates_removed: int
    implausible_bp_removed: int
    final_count: int
    positive_target_count: int
    negative_target_count: int
    prevalence: float
    feature_names: list[str]


def locate_kaggle_dataset(custom_path: Optional[str | Path] = None) -> Path:
    """
    Locates the Kaggle cardio_train.csv file across common candidate paths.
    """
    candidate_paths = [
        custom_path,
        Path("data/raw/cardio_train.csv"),
        Path("Kaggle Dataset/cardio_train.csv"),
        Path("c:/scoa/Kaggle Dataset/cardio_train.csv"),
        Path("../Kaggle Dataset/cardio_train.csv"),
    ]
    for p in candidate_paths:
        if p and Path(p).is_file():
            return Path(p).resolve()

    raise FileNotFoundError(
        "Kaggle Cardiovascular Disease dataset not found! Please place 'cardio_train.csv' "
        "in 'data/raw/' or 'Kaggle Dataset/' directory, or configure Kaggle API credentials "
        "(kaggle.json) and run 'python scripts/download_data.py'."
    )


def locate_uci_cleveland_dataset(custom_path: Optional[str | Path] = None) -> Optional[Path]:
    """
    Locates local copy of processed.cleveland.data as fallback.
    """
    candidate_paths = [
        custom_path,
        Path("data/raw/processed.cleveland.data"),
        Path("UCI Cleaveland/processed.cleveland.data"),
        Path("c:/scoa/UCI Cleaveland/processed.cleveland.data"),
        Path("../UCI Cleaveland/processed.cleveland.data"),
    ]
    for p in candidate_paths:
        if p and Path(p).is_file():
            return Path(p).resolve()
    return None


def fetch_uci_cleveland() -> pd.DataFrame:
    """
    Fetches the UCI Cleveland dataset via ucimlrepo (id=45), falling back to local file.
    """
    try:
        from ucimlrepo import fetch_ucirepo
        heart_disease = fetch_ucirepo(id=45)
        X = heart_disease.data.features
        y = heart_disease.data.targets
        df = pd.concat([X, y], axis=1)
        logger.info("Successfully fetched UCI Cleveland dataset via ucimlrepo.")
        return df
    except Exception as e:
        logger.warning("ucimlrepo fetch failed (%s). Falling back to local file.", e)
        local_path = locate_uci_cleveland_dataset()
        if local_path is None:
            raise FileNotFoundError(
                "Could not fetch UCI Cleveland via ucimlrepo and no local copy found at "
                "'UCI Cleaveland/processed.cleveland.data' or 'data/raw/'."
            )
        col_names = [
            "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
        ]
        df = pd.read_csv(local_path, header=None, names=col_names, na_values="?")
        return df


def load_raw_data(
    kaggle_path: Optional[str | Path] = None,
    cleveland_path: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads raw Kaggle and UCI Cleveland datasets.
    """
    k_path = locate_kaggle_dataset(kaggle_path)
    df_kaggle = pd.read_csv(k_path, sep=";")

    df_cleveland = fetch_uci_cleveland()
    return df_kaggle, df_cleveland


def harmonize_and_clean(
    df_kaggle: pd.DataFrame,
    df_cleveland: pd.DataFrame,
    bp_sys_range: Tuple[float, float] = (60.0, 240.0),
    bp_dia_range: Tuple[float, float] = (40.0, 140.0),
) -> Tuple[pd.DataFrame, DatasetReport]:
    """
    Harmonizes Kaggle and UCI Cleveland datasets onto canonical clinical features:
    - age (in years)
    - gender (0 = female, 1 = male)
    - systolic (mmHg)
    - diastolic (mmHg)
    - cholesterol (1 = normal <200, 2 = borderline 200-239, 3 = high >=240)
    - glucose (1 = normal <=120, 2 = elevated >120)
    - smoke (0 = no, 1 = yes)
    - active (0 = inactive, 1 = active)
    - target (0 = no CVD, 1 = CVD present)
    - source ('kaggle' | 'cleveland')
    - diastolic_imputed, smoke_imputed, active_imputed (binary indicators)

    Quality filters applied:
    - Deduplication
    - Implausible blood pressure checks (systolic & diastolic ranges and systolic > diastolic)
    """
    raw_k_n = len(df_kaggle)
    raw_c_n = len(df_cleveland)

    # 1. Process Kaggle
    # Age in Kaggle is in days -> convert to years
    k_df = pd.DataFrame()
    k_df["age"] = df_kaggle["age"] / 365.25
    # Kaggle gender: 1 = female, 2 = male -> map to 0 = female, 1 = male
    k_df["gender"] = (df_kaggle["gender"] == 2).astype(int)
    k_df["systolic"] = df_kaggle["ap_hi"].astype(float)
    k_df["diastolic"] = df_kaggle["ap_lo"].astype(float)
    k_df["cholesterol"] = df_kaggle["cholesterol"].astype(int)
    k_df["glucose"] = df_kaggle["gluc"].astype(int)
    k_df["smoke"] = df_kaggle["smoke"].astype(int)
    k_df["active"] = df_kaggle["active"].astype(int)
    k_df["target"] = df_kaggle["cardio"].astype(int)
    k_df["source"] = "kaggle"
    k_df["diastolic_imputed"] = 0
    k_df["smoke_imputed"] = 0
    k_df["active_imputed"] = 0

    # 2. Process Cleveland
    c_df = pd.DataFrame()
    c_df["age"] = df_cleveland["age"].astype(float)
    # Cleveland sex: 1 = male, 0 = female
    c_df["gender"] = df_cleveland["sex"].astype(int)
    c_df["systolic"] = df_cleveland["trestbps"].astype(float)

    # Cleveland has no diastolic BP.
    # Impute diastolic based on standard clinical relationship: DBP ~ 0.65 * SBP or median 80
    c_df["diastolic"] = (0.65 * c_df["systolic"]).clip(lower=60.0, upper=100.0).round()
    c_df["diastolic_imputed"] = 1

    # Chol mg/dL: <200 -> 1, 200-239 -> 2, >=240 -> 3
    chol_val = df_cleveland["chol"].astype(float)
    chol_bin = np.where(chol_val < 200.0, 1, np.where(chol_val < 240.0, 2, 3))
    c_df["cholesterol"] = chol_bin

    # Glucose: fbs > 120 (1 if true, 0 if false) -> 1 if normal (<=120), 2 if elevated (>120)
    fbs_val = df_cleveland["fbs"].astype(float).fillna(0)
    c_df["glucose"] = (fbs_val > 0).astype(int) + 1

    # Smoke & Active are absent in Cleveland -> impute with mode/reference and flag
    c_df["smoke"] = 0
    c_df["smoke_imputed"] = 1
    c_df["active"] = 1
    c_df["active_imputed"] = 1

    # Target: num > 0 indicates disease presence
    c_target = df_cleveland["num"].astype(float)
    c_df["target"] = (c_target > 0).astype(int)
    c_df["source"] = "cleveland"

    # Combine datasets
    combined = pd.concat([k_df, c_df], ignore_index=True)
    raw_combined_n = len(combined)

    # Remove duplicates
    # Feature columns used for duplicate detection (excluding target/source)
    feature_cols_for_dup = ["age", "gender", "systolic", "diastolic", "cholesterol", "glucose", "smoke", "active"]
    initial_len = len(combined)
    combined = combined.drop_duplicates(subset=feature_cols_for_dup).reset_index(drop=True)
    duplicates_removed = initial_len - len(combined)

    # Remove implausible blood pressure values
    before_bp_filter = len(combined)
    valid_bp = (
        (combined["systolic"] >= bp_sys_range[0]) &
        (combined["systolic"] <= bp_sys_range[1]) &
        (combined["diastolic"] >= bp_dia_range[0]) &
        (combined["diastolic"] <= bp_dia_range[1]) &
        (combined["systolic"] > combined["diastolic"])
    )
    combined = combined[valid_bp].reset_index(drop=True)
    implausible_bp_removed = before_bp_filter - len(combined)

    final_count = len(combined)
    pos_count = int((combined["target"] == 1).sum())
    neg_count = int((combined["target"] == 0).sum())
    prevalence = pos_count / final_count if final_count > 0 else 0.0

    report = DatasetReport(
        raw_kaggle_count=raw_k_n,
        raw_cleveland_count=raw_c_n,
        raw_combined_count=raw_combined_n,
        duplicates_removed=duplicates_removed,
        implausible_bp_removed=implausible_bp_removed,
        final_count=final_count,
        positive_target_count=pos_count,
        negative_target_count=neg_count,
        prevalence=prevalence,
        feature_names=[
            "age", "gender", "systolic", "diastolic",
            "cholesterol", "glucose", "smoke", "active"
        ],
    )

    logger.info(
        "Harmonization complete: Final N = %d (Removed %d dups, %d invalid BPs). Prevalence: %.2f%%",
        final_count, duplicates_removed, implausible_bp_removed, prevalence * 100.0
    )
    return combined, report


class CVDPreprocessor:
    """
    Leakage-free preprocessor:
    - Min-Max scaling on age (fit only on train).
    - RobustScaler on systolic and diastolic (fit only on train).
    - Ordinal values for cholesterol and glucose preserved.
    """

    def __init__(self):
        self.age_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        self.bp_scaler = RobustScaler()
        self.feature_columns = [
            "age", "gender", "systolic", "diastolic",
            "cholesterol", "glucose", "smoke", "active"
        ]
        self._fitted = False

    def fit(self, X: pd.DataFrame) -> "CVDPreprocessor":
        self.age_scaler.fit(X[["age"]])
        self.bp_scaler.fit(X[["systolic", "diastolic"]])
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("CVDPreprocessor must be fitted before transforming.")

        X_copy = X.copy()
        X_copy["age"] = self.age_scaler.transform(X_copy[["age"]]).ravel()
        bp_scaled = self.bp_scaler.transform(X_copy[["systolic", "diastolic"]])
        X_copy["systolic"] = bp_scaled[:, 0]
        X_copy["diastolic"] = bp_scaled[:, 1]

        return X_copy[self.feature_columns].to_numpy(dtype=np.float32)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)


def get_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Performs 70/15/15 stratified train/validation/test split.
    """
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Split ratios must sum to 1.0"

    # Step 1: Split train and temp (val + test)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["target"],
        random_state=random_state,
    )

    # Step 2: Split temp into val and test
    relative_test_ratio = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["target"],
        random_state=random_state,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def apply_smote_fold(
    X_train_fold: np.ndarray,
    y_train_fold: np.ndarray,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies SMOTE strictly to training folds inside cross-validation.
    Ensures zero data leakage to validation or test splits.
    """
    # Only apply SMOTE if class imbalance exists
    counts = np.bincount(y_train_fold)
    if len(counts) > 1 and counts[0] != counts[1]:
        smote = SMOTE(random_state=random_state)
        X_res, y_res = smote.fit_resample(X_train_fold, y_train_fold)
        return X_res, y_res
    return X_train_fold, y_train_fold
