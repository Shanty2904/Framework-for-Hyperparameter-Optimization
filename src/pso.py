"""
Standard Particle Swarm Optimization (PSO) baseline with linearly decaying inertia weight.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from src.fitness import LOWER_BOUNDS, UPPER_BOUNDS

logger = logging.getLogger(__name__)


@dataclass
class PSOHistory:
    best_fitness_history: list[float] = field(default_factory=list)
    mean_fitness_history: list[float] = field(default_factory=list)
    w_history: list[float] = field(default_factory=list)
    generation_times: list[float] = field(default_factory=list)
    n_conv: int = -1
    total_time: float = 0.0


class StandardPSO:
    """
    Standard Particle Swarm Optimization with linearly decaying inertia weight (0.9 -> 0.4).
    """

    def __init__(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        n_particles: int = 40,
        max_generations: int = 100,
        c1: float = 1.894,
        c2: float = 1.894,
        w_start: float = 0.90,
        w_end: float = 0.40,
        tol: float = 1e-5,
        patience: int = 10,
        lower_bounds: np.ndarray = LOWER_BOUNDS,
        upper_bounds: np.ndarray = UPPER_BOUNDS,
        random_state: int = 42,
    ):
        self.fitness_fn = fitness_fn
        self.n_particles = n_particles
        self.max_generations = max_generations
        self.c1 = c1
        self.c2 = c2
        self.w_start = w_start
        self.w_end = w_end
        self.tol = tol
        self.patience = patience
        self.lb = np.asarray(lower_bounds, dtype=float)
        self.ub = np.asarray(upper_bounds, dtype=float)
        self.dim = len(self.lb)
        self.v_max = 0.20 * (self.ub - self.lb)
        self.rng = np.random.default_rng(random_state)

        # Initialize particles
        self.positions = self.rng.uniform(self.lb, self.ub, size=(self.n_particles, self.dim))
        self.velocities = self.rng.uniform(-self.v_max, self.v_max, size=(self.n_particles, self.dim))

        self.pbest_positions = self.positions.copy()
        self.pbest_fitnesses = np.full(self.n_particles, np.inf)

        self.gbest_position = self.positions[0].copy()
        self.gbest_fitness = np.inf

    def optimize(self) -> tuple[np.ndarray, float, PSOHistory]:
        start_time = time.perf_counter()
        history = PSOHistory()

        # Initial evaluation
        for i in range(self.n_particles):
            fit = self.fitness_fn(self.positions[i])
            self.pbest_fitnesses[i] = fit
            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = self.positions[i].copy()

        n_conv = self.max_generations

        for t in range(self.max_generations):
            gen_start = time.perf_counter()

            # Linearly decaying inertia weight
            w = self.w_start - (t / max(self.max_generations - 1, 1)) * (self.w_start - self.w_end)
            history.w_history.append(float(w))

            # Update velocity and position
            r1 = self.rng.uniform(0.0, 1.0, size=(self.n_particles, self.dim))
            r2 = self.rng.uniform(0.0, 1.0, size=(self.n_particles, self.dim))

            cognitive = self.c1 * r1 * (self.pbest_positions - self.positions)
            social = self.c2 * r2 * (self.gbest_position - self.positions)
            self.velocities = w * self.velocities + cognitive + social

            # Velocity clamping
            self.velocities = np.clip(self.velocities, -self.v_max, self.v_max)

            # Position update and clipping
            self.positions = np.clip(self.positions + self.velocities, self.lb, self.ub)

            # Fitness evaluation
            current_fits = []
            for i in range(self.n_particles):
                fit = self.fitness_fn(self.positions[i])
                current_fits.append(fit)
                if fit < self.pbest_fitnesses[i]:
                    self.pbest_fitnesses[i] = fit
                    self.pbest_positions[i] = self.positions[i].copy()
                    if fit < self.gbest_fitness:
                        self.gbest_fitness = fit
                        self.gbest_position = self.positions[i].copy()

            history.best_fitness_history.append(float(self.gbest_fitness))
            history.mean_fitness_history.append(float(np.mean(current_fits)))
            history.generation_times.append(time.perf_counter() - gen_start)

            # Check convergence iteration N_conv
            if len(history.best_fitness_history) > self.patience and n_conv == self.max_generations:
                fit_past = history.best_fitness_history[- (self.patience + 1)]
                if abs(fit_past - self.gbest_fitness) < self.tol:
                    n_conv = t + 1

        history.n_conv = n_conv
        history.total_time = time.perf_counter() - start_time
        return self.gbest_position, self.gbest_fitness, history
