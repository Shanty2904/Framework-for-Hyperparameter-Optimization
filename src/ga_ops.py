"""
Genetic Algorithm Operators: Simulated Binary Crossover (SBX) and Polynomial Mutation
used for stagnation recovery in F-HGA-PSO.
"""

from __future__ import annotations

import numpy as np


def simulated_binary_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    eta_c: float = 2.0,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulated Binary Crossover (SBX).
    Produces two offspring from parent1 (stagnant particle) and parent2 (gbest).
    Clips outputs strictly within [lower_bounds, upper_bounds].
    """
    if rng is None:
        rng = np.random.default_rng()

    p1 = np.asarray(parent1, dtype=float)
    p2 = np.asarray(parent2, dtype=float)
    lb = np.asarray(lower_bounds, dtype=float)
    ub = np.asarray(upper_bounds, dtype=float)

    c1 = p1.copy()
    c2 = p2.copy()

    for j in range(len(p1)):
        if np.abs(p1[j] - p2[j]) > 1e-12:
            y1 = min(p1[j], p2[j])
            y2 = max(p1[j], p2[j])
            u = rng.random()

            # Bound-preserving beta calculation
            beta = 1.0 + (2.0 * (y1 - lb[j]) / (y2 - y1))
            alpha = 2.0 - beta ** -(eta_c + 1.0)
            if u <= 1.0 / alpha:
                beta_q = (u * alpha) ** (1.0 / (eta_c + 1.0))
            else:
                beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta_c + 1.0))

            child1_val = 0.5 * ((y1 + y2) - beta_q * (y2 - y1))

            beta = 1.0 + (2.0 * (ub[j] - y2) / (y2 - y1))
            alpha = 2.0 - beta ** -(eta_c + 1.0)
            if u <= 1.0 / alpha:
                beta_q = (u * alpha) ** (1.0 / (eta_c + 1.0))
            else:
                beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta_c + 1.0))

            child2_val = 0.5 * ((y1 + y2) + beta_q * (y2 - y1))

            # Randomly assign to c1 and c2
            if rng.random() <= 0.5:
                c1[j] = child1_val
                c2[j] = child2_val
            else:
                c1[j] = child2_val
                c2[j] = child1_val

    c1 = np.clip(c1, lb, ub)
    c2 = np.clip(c2, lb, ub)
    return c1, c2


def polynomial_mutation(
    individual: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    pm: float,
    eta_m: float = 20.0,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Polynomial Mutation with bound-preservation.
    Mutates each dimension with probability Pm.
    """
    if rng is None:
        rng = np.random.default_rng()

    x = np.asarray(individual, dtype=float).copy()
    lb = np.asarray(lower_bounds, dtype=float)
    ub = np.asarray(upper_bounds, dtype=float)

    for j in range(len(x)):
        if rng.random() < pm:
            delta1 = (x[j] - lb[j]) / max(ub[j] - lb[j], 1e-12)
            delta2 = (ub[j] - x[j]) / max(ub[j] - lb[j], 1e-12)
            u = rng.random()

            if u <= 0.5:
                xy = 1.0 - delta1
                val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (eta_m + 1.0))
                delta_q = (val ** (1.0 / (eta_m + 1.0))) - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (eta_m + 1.0))
                delta_q = 1.0 - (val ** (1.0 / (eta_m + 1.0)))

            x[j] = x[j] + delta_q * (ub[j] - lb[j])

    return np.clip(x, lb, ub)


def ga_stagnation_injection(
    stagnant_particle: np.ndarray,
    gbest: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    pm: float,
    eta_c: float = 2.0,
    eta_m: float = 20.0,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Applies SBX between the stagnant particle and gbest, followed by Polynomial Mutation.
    Returns the injected particle position.
    """
    if rng is None:
        rng = np.random.default_rng()

    # SBX crossover
    c1, c2 = simulated_binary_crossover(
        stagnant_particle, gbest, lower_bounds, upper_bounds, eta_c=eta_c, rng=rng
    )
    # Pick offspring randomly
    offspring = c1 if rng.random() < 0.5 else c2

    # Polynomial mutation with probability Pm
    mutated = polynomial_mutation(
        offspring, lower_bounds, upper_bounds, pm=pm, eta_m=eta_m, rng=rng
    )
    return mutated
