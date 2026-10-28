"""
Fitness objective function with 5-fold Stratified Cross-Validation,
SMOTE applied strictly inside CV training folds, overfit penalty,
and evaluation caching.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

PARAM_NAMES = [
    "learning_rate",
    "max_depth",
    "n_estimators",
    "subsample",
    "colsample_bytree",
    "min_child_weight",
    "gamma",
    "reg_alpha",
]

# Lower and upper bounds according to the paper
PARAM_BOUNDS = np.array([
    [0.001, 0.30],   # learning_rate (float)
    [3.0, 12.0],     # max_depth (int)
    [50.0, 1000.0],  # n_estimators (int)
    [0.5, 1.0],      # subsample (float)
    [0.4, 1.0],      # colsample_bytree (float)
    [1.0, 10.0],     # min_child_weight (int)
    [0.0, 5.0],      # gamma (float)
    [0.0, 10.0],     # reg_alpha (float)
], dtype=np.float64)

LOWER_BOUNDS = PARAM_BOUNDS[:, 0]
UPPER_BOUNDS = PARAM_BOUNDS[:, 1]


def vector_to_params(vector: np.ndarray) -> dict[str, Any]:
    """
    Decodes continuous vector into XGBoost hyperparameters with integer rounding.
    Clips vector to bounds.
    """
    vec = np.clip(vector, LOWER_BOUNDS, UPPER_BOUNDS)
    return {
        "learning_rate": float(vec[0]),
        "max_depth": int(np.round(vec[1])),
        "n_estimators": int(np.round(vec[2])),
        "subsample": float(vec[3]),
        "colsample_bytree": float(vec[4]),
        "min_child_weight": int(np.round(vec[5])),
        "gamma": float(vec[6]),
        "reg_alpha": float(vec[7]),
    }


def params_to_cache_key(params: dict[str, Any]) -> tuple:
    """
    Creates a discrete hashable key from hyperparameter dict for cache lookups.
    """
    return (
        round(params["learning_rate"], 4),
        int(params["max_depth"]),
        int(params["n_estimators"]),
        round(params["subsample"], 3),
        round(params["colsample_bytree"], 3),
        int(params["min_child_weight"]),
        round(params["gamma"], 3),
        round(params["reg_alpha"], 3),
    )


@dataclass
class EvaluationResult:
    fitness: float
    auc_val: float
    auc_train: float
    params: dict[str, Any]
    eval_time: float


class FitnessEvaluator:
    """
    Evaluates XGBoost hyperparameter configurations using:
    Fitness = (1 - AUC_val) + lambda * |AUC_train - AUC_val|
    Across Stratified 5-Fold Cross-Validation.
    """

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_splits: int = 5,
        lam: float = 0.1,
        apply_smote: bool = True,
        n_jobs: int = 1,
        tree_method: str = "hist",
        random_state: int = 42,
        max_estimators: Optional[int] = None,
        max_depth_cap: Optional[int] = None,
    ):
        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.y_train = np.asarray(y_train, dtype=np.int32)
        self.n_splits = n_splits
        self.lam = lam
        self.apply_smote = apply_smote
        self.n_jobs = n_jobs
        self.tree_method = tree_method
        self.random_state = random_state
        self.max_estimators = max_estimators
        self.max_depth_cap = max_depth_cap

        # Precompute StratifiedKFold splits to ensure identical folds across all evaluations
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.folds = list(skf.split(self.X_train, self.y_train))

        self.cache: dict[tuple, EvaluationResult] = {}
        self.total_evals: int = 0
        self.cache_hits: int = 0

    def evaluate_params(self, params: dict[str, Any]) -> EvaluationResult:
        """
        Runs 5-fold CV evaluation with caching.
        """
        import time
        eff_params = dict(params)
        if self.max_estimators:
            eff_params["n_estimators"] = min(int(eff_params.get("n_estimators", 100)), self.max_estimators)
        if self.max_depth_cap:
            eff_params["max_depth"] = min(int(eff_params.get("max_depth", 6)), self.max_depth_cap)

        cache_key = params_to_cache_key(eff_params)
        if cache_key in self.cache:
            self.cache_hits += 1
            return self.cache[cache_key]

        start_time = time.perf_counter()
        val_aucs = []
        train_aucs = []

        for train_idx, val_idx in self.folds:
            X_tr, y_tr = self.X_train[train_idx], self.y_train[train_idx]
            X_va, y_va = self.X_train[val_idx], self.y_train[val_idx]

            # SMOTE applied ONLY to fold training set, never val or test
            if self.apply_smote:
                bincount = np.bincount(y_tr)
                if len(bincount) > 1 and bincount[0] != bincount[1]:
                    smote = SMOTE(random_state=self.random_state)
                    X_tr, y_tr = smote.fit_resample(X_tr, y_tr)

            model = XGBClassifier(
                **eff_params,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                tree_method=self.tree_method,
                eval_metric="logloss",
            )
            model.fit(X_tr, y_tr)

            # Predict probabilities
            y_va_prob = model.predict_proba(X_va)[:, 1]
            y_tr_prob = model.predict_proba(X_tr)[:, 1]

            val_aucs.append(roc_auc_score(y_va, y_va_prob))
            train_aucs.append(roc_auc_score(y_tr, y_tr_prob))

        mean_val_auc = float(np.mean(val_aucs))
        mean_tr_auc = float(np.mean(train_aucs))
        fitness = float((1.0 - mean_val_auc) + self.lam * np.abs(mean_tr_auc - mean_val_auc))
        elapsed = time.perf_counter() - start_time

        result = EvaluationResult(
            fitness=fitness,
            auc_val=mean_val_auc,
            auc_train=mean_tr_auc,
            params=params,
            eval_time=elapsed,
        )

        self.cache[cache_key] = result
        self.total_evals += 1
        return result

    def evaluate_vector(self, vector: np.ndarray) -> float:
        """
        Evaluates continuous candidate vector and returns scalar fitness.
        """
        params = vector_to_params(vector)
        res = self.evaluate_params(params)
        return res.fitness
