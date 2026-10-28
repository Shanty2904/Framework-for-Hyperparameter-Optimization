"""
Data acquisition and processing script:
- Checks local workspace directories ('Kaggle Dataset' and 'UCI Cleaveland').
- Attempts Kaggle API / ucimlrepo download if missing.
- Harmonizes and splits data into train/val/test splits without data leakage.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import (
    CVDPreprocessor,
    get_stratified_splits,
    harmonize_and_clean,
    load_raw_data,
    locate_kaggle_dataset,
    locate_uci_cleveland_dataset,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_data")


def prepare_raw_data_dir() -> Path:
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Check or copy Kaggle dataset
    target_kaggle = raw_dir / "cardio_train.csv"
    if not target_kaggle.exists():
        try:
            source_kaggle = locate_kaggle_dataset()
            logger.info("Found Kaggle dataset at %s. Copying to %s...", source_kaggle, target_kaggle)
            shutil.copy2(source_kaggle, target_kaggle)
        except FileNotFoundError:
            logger.info("Checking Kaggle API credentials...")
            try:
                import kaggle
                logger.info("Downloading sulianova/cardiovascular-disease-dataset via Kaggle API...")
                kaggle.api.dataset_download_files(
                    "sulianova/cardiovascular-disease-dataset",
                    path=str(raw_dir),
                    unzip=True,
                )
            except Exception as e:
                logger.error(
                    "Failed to acquire Kaggle dataset! Please place 'cardio_train.csv' in "
                    "'data/raw/' or ensure Kaggle API credentials (~/.kaggle/kaggle.json) are valid. Error: %s",
                    e,
                )
                sys.exit(1)

    # 2. Check or copy UCI Cleveland dataset
    target_cleveland = raw_dir / "processed.cleveland.data"
    if not target_cleveland.exists():
        source_cleve = locate_uci_cleveland_dataset()
        if source_cleve and source_cleve.exists():
            logger.info("Copying local Cleveland dataset from %s to %s...", source_cleve, target_cleveland)
            shutil.copy2(source_cleve, target_cleveland)
        else:
            logger.info("UCI Cleveland file will be queried dynamically via ucimlrepo (id=45).")

    return raw_dir


def main():
    logger.info("Initializing raw data directories...")
    raw_dir = prepare_raw_data_dir()

    logger.info("Loading raw Kaggle and UCI Cleveland datasets...")
    df_kaggle, df_cleveland = load_raw_data(
        kaggle_path=raw_dir / "cardio_train.csv",
        cleveland_path=raw_dir / "processed.cleveland.data",
    )

    logger.info("Harmonizing and cleaning datasets...")
    df_clean, report = harmonize_and_clean(df_kaggle, df_cleveland)

    print("\n" + "=" * 60)
    print("DATASET HARMONIZATION & PREPROCESSING REPORT")
    print("=" * 60)
    print(f"Raw Kaggle records:           {report.raw_kaggle_count:,}")
    print(f"Raw UCI Cleveland records:    {report.raw_cleveland_count:,}")
    print(f"Combined raw records:         {report.raw_combined_count:,}")
    print(f"Duplicates removed:           {report.duplicates_removed:,}")
    print(f"Implausible BP rows removed:  {report.implausible_bp_removed:,}")
    print(f"FINAL CLEANED DATASET (N):    {report.final_count:,}")
    print(f"CVD Positive (Target=1):      {report.positive_target_count:,} ({report.prevalence*100:.2f}%)")
    print(f"CVD Negative (Target=0):      {report.negative_target_count:,} ({(1-report.prevalence)*100:.2f}%)")
    print("Features:", ", ".join(report.feature_names))
    print("=" * 60 + "\n")

    # Save cleaned harmonized dataset
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(processed_dir / "harmonized_cleaned.parquet", index=False)
    df_clean.to_csv(processed_dir / "harmonized_cleaned.csv", index=False)
    logger.info("Saved harmonized cleaned dataset to data/processed/")

    # Generate 70/15/15 stratified splits
    logger.info("Generating 70/15/15 stratified train/val/test splits...")
    train_df, val_df, test_df = get_stratified_splits(df_clean, random_state=42)

    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "val.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    logger.info(
        "Splits saved: Train N=%d (%.1f%%), Val N=%d (%.1f%%), Test N=%d (%.1f%%)",
        len(train_df), 100 * len(train_df) / len(df_clean),
        len(val_df), 100 * len(val_df) / len(df_clean),
        len(test_df), 100 * len(test_df) / len(df_clean),
    )


if __name__ == "__main__":
    main()
