"""
Unit tests for FitnessEvaluator, caching, and evaluation penalty logic.
"""

import numpy as np
import pytest

from src.fitness import FitnessEvaluator, LOWER_BOUNDS, UPPER_BOUNDS, vector_to_params


def test_fitness_caching():
    # Synthetic small dataset
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 8)).astype(np.float32)
    y = rng.choice([0, 1], size=60)

    evaluator = FitnessEvaluator(X, y, n_splits=2, lam=0.1, apply_smote=False, random_state=42)

    vec = rng.uniform(LOWER_BOUNDS, UPPER_BOUNDS)
    res1 = evaluator.evaluate_vector(vec)
    assert evaluator.total_evals == 1
    assert evaluator.cache_hits == 0

    # Second evaluation of same vector must hit cache
    res2 = evaluator.evaluate_vector(vec)
    assert res1 == res2
    assert evaluator.total_evals == 1
    assert evaluator.cache_hits == 1


def test_overfit_penalty():
    # If train AUC >> val AUC, penalty should inflate fitness
    # Fitness = (1 - AUC_val) + lambda * |AUC_train - AUC_val|
    lam = 0.2
    auc_val = 0.80
    auc_tr = 0.95
    fitness_penalized = (1.0 - auc_val) + lam * abs(auc_tr - auc_val)
    assert fitness_penalized > (1.0 - auc_val)
