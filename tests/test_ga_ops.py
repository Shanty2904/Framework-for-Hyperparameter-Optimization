"""
Unit tests for Genetic Algorithm operators: SBX and Polynomial Mutation.
"""

import numpy as np
import pytest

from src.fitness import LOWER_BOUNDS, UPPER_BOUNDS
from src.ga_ops import (
    ga_stagnation_injection,
    polynomial_mutation,
    simulated_binary_crossover,
)


def test_sbx_bounds():
    rng = np.random.default_rng(42)
    p1 = rng.uniform(LOWER_BOUNDS, UPPER_BOUNDS)
    p2 = rng.uniform(LOWER_BOUNDS, UPPER_BOUNDS)

    for _ in range(50):
        c1, c2 = simulated_binary_crossover(p1, p2, LOWER_BOUNDS, UPPER_BOUNDS, eta_c=2.0, rng=rng)
        assert np.all(c1 >= LOWER_BOUNDS - 1e-9), f"c1 violated lower bound: {c1}"
        assert np.all(c1 <= UPPER_BOUNDS + 1e-9), f"c1 violated upper bound: {c1}"
        assert np.all(c2 >= LOWER_BOUNDS - 1e-9), f"c2 violated lower bound: {c2}"
        assert np.all(c2 <= UPPER_BOUNDS + 1e-9), f"c2 violated upper bound: {c2}"


def test_polynomial_mutation_bounds():
    rng = np.random.default_rng(42)
    ind = rng.uniform(LOWER_BOUNDS, UPPER_BOUNDS)

    for _ in range(50):
        mutated = polynomial_mutation(ind, LOWER_BOUNDS, UPPER_BOUNDS, pm=0.5, eta_m=20.0, rng=rng)
        assert np.all(mutated >= LOWER_BOUNDS - 1e-9), f"Mutated violated lower bound: {mutated}"
        assert np.all(mutated <= UPPER_BOUNDS + 1e-9), f"Mutated violated upper bound: {mutated}"


def test_ga_stagnation_injection():
    rng = np.random.default_rng(42)
    stagnant = rng.uniform(LOWER_BOUNDS, UPPER_BOUNDS)
    gbest = rng.uniform(LOWER_BOUNDS, UPPER_BOUNDS)

    injected = ga_stagnation_injection(
        stagnant, gbest, LOWER_BOUNDS, UPPER_BOUNDS, pm=0.15, rng=rng
    )
    assert np.all(injected >= LOWER_BOUNDS - 1e-9)
    assert np.all(injected <= UPPER_BOUNDS + 1e-9)
    # With probability 1, the new injected particle should not be bitwise identical to stagnant
    assert not np.array_equal(injected, stagnant)
