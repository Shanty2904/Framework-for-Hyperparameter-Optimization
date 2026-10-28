"""
Evaluation suite:
- Calculates test metrics: Accuracy, Sensitivity (Recall), Specificity, F1, ROC-AUC, N_conv, Runtime.
- Pairwise Wilcoxon signed-rank tests (F-HGA-PSO vs each baseline).
- Multi-seed experiment execution.
- Generates CSV and Markdown result tables.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


@dataclass
class ModelMetrics:
    method: str
    seed: int
    accuracy: float
    sensitivity: float
    specificity: float
    f1: float
    roc_auc: float
    n_conv: int
    runtime: float
    best_params: dict[str, Any]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    method: str = "",
    seed: int = 42,
    n_conv: int = -1,
    runtime: float = 0.0,
    best_params: Optional[dict[str, Any]] = None,
) -> ModelMetrics:
    """
    Computes standard diagnostic evaluation metrics:
    Accuracy, Sensitivity, Specificity, F1-score, ROC-AUC.
    """
    acc = float(accuracy_score(y_true, y_pred))
    sens = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # Specificity = TN / (TN + FP)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # ROC-AUC
    auc = float(roc_auc_score(y_true, y_prob))

    return ModelMetrics(
        method=method,
        seed=seed,
        accuracy=acc,
        sensitivity=sens,
        specificity=spec,
        f1=f1,
        roc_auc=auc,
        n_conv=n_conv,
        runtime=runtime,
        best_params=best_params or {},
    )


def train_and_evaluate_model(
    best_params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    method: str,
    seed: int,
    n_conv: int,
    runtime: float,
    apply_smote_train: bool = True,
    max_estimators: Optional[int] = None,
    max_depth_cap: Optional[int] = None,
) -> tuple[ModelMetrics, XGBClassifier, np.ndarray, np.ndarray]:
    """
    Trains final XGBoost model on full training set using best hyperparameters,
    evaluating on held-out test set.
    """
    X_tr = X_train.copy()
    y_tr = y_train.copy()

    params = dict(best_params)
    if max_estimators:
        params["n_estimators"] = min(int(params.get("n_estimators", 100)), max_estimators)
    if max_depth_cap:
        params["max_depth"] = min(int(params.get("max_depth", 6)), max_depth_cap)

    if apply_smote_train:
        from imblearn.over_sampling import SMOTE
        bincount = np.bincount(y_tr)
        if len(bincount) > 1 and bincount[0] != bincount[1]:
            smote = SMOTE(random_state=seed)
            X_tr, y_tr = smote.fit_resample(X_tr, y_tr)

    model = XGBClassifier(
        **params,
        random_state=seed,
        eval_metric="logloss",
        tree_method="hist",
    )
    model.fit(X_tr, y_tr)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = compute_metrics(
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        method=method,
        seed=seed,
        n_conv=n_conv,
        runtime=runtime,
        best_params=best_params,
    )

    return metrics, model, y_prob, y_pred


def perform_wilcoxon_tests(df_metrics: pd.DataFrame, target_method: str = "F-HGA-PSO") -> pd.DataFrame:
    """
    Performs pairwise Wilcoxon signed-rank tests comparing target_method against each baseline.
    """
    methods = [m for m in df_metrics["method"].unique() if m != target_method]
    target_data = df_metrics[df_metrics["method"] == target_method].sort_values("seed")

    rows = []
    for m in methods:
        baseline_data = df_metrics[df_metrics["method"] == m].sort_values("seed")
        # Ensure aligned seeds
        common_seeds = sorted(set(target_data["seed"]).intersection(set(baseline_data["seed"])))
        if len(common_seeds) < 5:
            # Not enough samples for meaningful Wilcoxon
            p_auc = np.nan
            p_acc = np.nan
            stat_auc = np.nan
            stat_acc = np.nan
        else:
            t_auc = target_data[target_data["seed"].isin(common_seeds)]["roc_auc"].values
            b_auc = baseline_data[baseline_data["seed"].isin(common_seeds)]["roc_auc"].values

            t_acc = target_data[target_data["seed"].isin(common_seeds)]["accuracy"].values
            b_acc = baseline_data[baseline_data["seed"].isin(common_seeds)]["accuracy"].values

            diff_auc = t_auc - b_auc
            if np.all(diff_auc == 0):
                stat_auc, p_auc = 0.0, 1.0
            else:
                stat_auc, p_auc = wilcoxon(t_auc, b_auc)

            diff_acc = t_acc - b_acc
            if np.all(diff_acc == 0):
                stat_acc, p_acc = 0.0, 1.0
            else:
                stat_acc, p_acc = wilcoxon(t_acc, b_acc)

        rows.append({
            "Comparison": f"{target_method} vs {m}",
            "N_Seeds": len(common_seeds),
            "Wilcoxon_W_AUC": stat_auc,
            "p_value_AUC": p_auc,
            "AUC_Significant (p<0.05)": bool(p_auc < 0.05) if not np.isnan(p_auc) else False,
            "Wilcoxon_W_Acc": stat_acc,
            "p_value_Acc": p_acc,
            "Acc_Significant (p<0.05)": bool(p_acc < 0.05) if not np.isnan(p_acc) else False,
        })

    return pd.DataFrame(rows)


def summarize_results(df_metrics: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Generates mean +/- std summary table across all metrics for each method.
    Returns DataFrame and GitHub Markdown formatted table.
    """
    metric_cols = ["accuracy", "sensitivity", "specificity", "f1", "roc_auc", "n_conv", "runtime"]
    grouped = df_metrics.groupby("method")

    summary_rows = []
    for method, group in grouped:
        row = {"Method": method}
        for col in metric_cols:
            mean = group[col].mean()
            std = group[col].std()
            if col in ["n_conv"]:
                row[f"{col}_mean"] = mean
                row[f"{col}_std"] = std
                row[col] = f"{mean:.1f} ± {std:.1f}"
            elif col in ["runtime"]:
                row[f"{col}_mean"] = mean
                row[f"{col}_std"] = std
                row[col] = f"{mean:.2f}s ± {std:.2f}s"
            else:
                row[f"{col}_mean"] = mean
                row[f"{col}_std"] = std
                row[col] = f"{mean:.4f} ± {std:.4f}"
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)

    # Sort so F-HGA-PSO is highlighted
    if "F-HGA-PSO" in df_summary["Method"].values:
        df_summary = df_summary.sort_values(
            by=["roc_auc_mean"], ascending=False
        ).reset_index(drop=True)

    # Markdown format
    display_cols = ["Method", "accuracy", "sensitivity", "specificity", "f1", "roc_auc", "n_conv", "runtime"]
    headers = ["Method", "Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC", "N_conv", "Runtime"]
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in df_summary.iterrows():
        md_lines.append(
            f"| {r['Method']} | {r['accuracy']} | {r['sensitivity']} | {r['specificity']} | "
            f"{r['f1']} | {r['roc_auc']} | {r['n_conv']} | {r['runtime']} |"
        )
    md_table = "\n".join(md_lines)

    return df_summary, md_table
