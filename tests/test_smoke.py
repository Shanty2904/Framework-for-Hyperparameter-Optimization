"""
Integration smoke test of one full F-HGA-PSO run on a small subsample.
"""

import numpy as np
import pytest

from src.fhgapso import FHGAPSO
from src.fitness import FitnessEvaluator, vector_to_params


def test_full_fhgapso_smoke_run():
    rng = np.random.default_rng(42)
    # 80 samples, 8 features
    X = rng.normal(size=(80, 8)).astype(np.float32)
    y = rng.choice([0, 1], size=80)

    evaluator = FitnessEvaluator(
        X, y, n_splits=2, lam=0.1, apply_smote=False, random_state=42
    )

    optimizer = FHGAPSO(
        fitness_fn=evaluator.evaluate_vector,
        n_particles=6,
        max_generations=4,
        k_stagnation=2,
        random_state=42,
    )

    best_vec, best_fit, history = optimizer.optimize()

    assert best_vec is not None
    assert len(best_vec) == 8
    assert 0.0 <= best_fit <= 1.0
    assert len(history.best_fitness_history) == 4
    assert len(history.sdi_history) == 4
    assert len(history.w_history) == 4
    assert len(history.pm_history) == 4
    assert history.total_time > 0.0

    params = vector_to_params(best_vec)
    assert 0.001 <= params["learning_rate"] <= 0.30
    assert 3 <= params["max_depth"] <= 12
