"""
Core implementation of the proposed F-HGA-PSO algorithm
(Fuzzy-Guided Hybrid Genetic Algorithm and Particle Swarm Optimization),
as well as the ablation baseline HGA-PSO (without Fuzzy controller).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from src.fitness import LOWER_BOUNDS, UPPER_BOUNDS
from src.fuzzy_controller import MamdaniFuzzyController, calculate_sdi
from src.ga_ops import ga_stagnation_injection

logger = logging.getLogger(__name__)


@dataclass
class FHGAPSOHistory:
    best_fitness_history: list[float] = field(default_factory=list)
    mean_fitness_history: list[float] = field(default_factory=list)
    sdi_history: list[float] = field(default_factory=list)
    nir_history: list[float] = field(default_factory=list)
    w_history: list[float] = field(default_factory=list)
    pm_history: list[float] = field(default_factory=list)
    ga_injections_history: list[int] = field(default_factory=list)
    generation_times: list[float] = field(default_factory=list)
    n_conv: int = -1
    total_time: float = 0.0


class FHGAPSO:
    """
    F-HGA-PSO:
    - Particle Swarm Optimization with c1=c2=1.894, P=40 particles.
    - Dynamic inertia weight w and mutation probability Pm computed each generation
      via Mamdani Fuzzy Inference System from SDI and NIR.
    - Genetic Algorithm (SBX + Polynomial Mutation) injected into particles stagnating
      for k=3 consecutive generations.
    """

    def __init__(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        n_particles: int = 40,
        max_generations: int = 100,
        k_stagnation: int = 3,
        c1: float = 1.894,
        c2: float = 1.894,
        tol: float = 1e-5,
        patience: int = 10,
        lower_bounds: np.ndarray = LOWER_BOUNDS,
        upper_bounds: np.ndarray = UPPER_BOUNDS,
        random_state: int = 42,
    ):
        self.fitness_fn = fitness_fn
        self.n_particles = n_particles
        self.max_generations = max_generations
        self.k_stagnation = k_stagnation
        self.c1 = c1
        self.c2 = c2
        self.tol = tol
        self.patience = patience
        self.lb = np.asarray(lower_bounds, dtype=float)
        self.ub = np.asarray(upper_bounds, dtype=float)
        self.dim = len(self.lb)
        self.v_max = 0.20 * (self.ub - self.lb)
        self.rng = np.random.default_rng(random_state)

        self.fuzzy_controller = MamdaniFuzzyController()

        # Swarm state initialization
        self.positions = self.rng.uniform(self.lb, self.ub, size=(self.n_particles, self.dim))
        self.velocities = self.rng.uniform(-self.v_max, self.v_max, size=(self.n_particles, self.dim))

        self.pbest_positions = self.positions.copy()
        self.pbest_fitnesses = np.full(self.n_particles, np.inf)

        self.gbest_position = self.positions[0].copy()
        self.gbest_fitness = np.inf

        # Stagnation counter per particle
        self.stagnation_counters = np.zeros(self.n_particles, dtype=int)

    def optimize(self, callback: Optional[Callable[[int, dict], None]] = None) -> tuple[np.ndarray, float, FHGAPSOHistory]:
        """
        Runs the full F-HGA-PSO optimization loop.
        Optional callback receives (generation, stats_dict) for live UI visualization.
        """
        start_time = time.perf_counter()
        history = FHGAPSOHistory()

        # Initial particle evaluations
        for i in range(self.n_particles):
            fit = self.fitness_fn(self.positions[i])
            self.pbest_fitnesses[i] = fit
            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = self.positions[i].copy()

        n_conv = self.max_generations

        for t in range(self.max_generations):
            gen_start = time.perf_counter()

            # 1. Compute Swarm Diversity Index (SDI) and Normalized Iteration Ratio (NIR)
            sdi = calculate_sdi(self.positions, self.lb, self.ub)
            nir = float(t / max(self.max_generations - 1, 1))

            # 2. Evaluate Mamdani FIS for dynamic w and Pm
            w, pm = self.fuzzy_controller.evaluate(sdi, nir)

            history.sdi_history.append(float(sdi))
            history.nir_history.append(float(nir))
            history.w_history.append(float(w))
            history.pm_history.append(float(pm))

            # 3. Particle velocity and position updates
            r1 = self.rng.uniform(0.0, 1.0, size=(self.n_particles, self.dim))
            r2 = self.rng.uniform(0.0, 1.0, size=(self.n_particles, self.dim))

            cognitive = self.c1 * r1 * (self.pbest_positions - self.positions)
            social = self.c2 * r2 * (self.gbest_position - self.positions)
            self.velocities = w * self.velocities + cognitive + social

            # Clamping velocities
            self.velocities = np.clip(self.velocities, -self.v_max, self.v_max)

            # Update positions and clamp bounds
            self.positions = np.clip(self.positions + self.velocities, self.lb, self.ub)

            # 4. Fitness evaluation and stagnation detection
            current_fits = []
            ga_injections = 0

            for i in range(self.n_particles):
                fit = self.fitness_fn(self.positions[i])
                current_fits.append(fit)

                if fit < self.pbest_fitnesses[i]:
                    self.pbest_fitnesses[i] = fit
                    self.pbest_positions[i] = self.positions[i].copy()
                    self.stagnation_counters[i] = 0
                    if fit < self.gbest_fitness:
                        self.gbest_fitness = fit
                        self.gbest_position = self.positions[i].copy()
                else:
                    self.stagnation_counters[i] += 1

                # 5. GA Stagnation Injection if stagnant for k generations
                if self.stagnation_counters[i] >= self.k_stagnation:
                    injected_pos = ga_stagnation_injection(
                        stagnant_particle=self.positions[i],
                        gbest=self.gbest_position,
                        lower_bounds=self.lb,
                        upper_bounds=self.ub,
                        pm=pm,
                        eta_c=2.0,
                        eta_m=20.0,
                        rng=self.rng,
                    )
                    self.positions[i] = injected_pos
                    # Reset particle velocity to encourage fresh exploration
                    self.velocities[i] = self.rng.uniform(-self.v_max, self.v_max)
                    self.stagnation_counters[i] = 0
                    ga_injections += 1

                    # Re-evaluate injected particle
                    fit_inj = self.fitness_fn(injected_pos)
                    if fit_inj < self.pbest_fitnesses[i]:
                        self.pbest_fitnesses[i] = fit_inj
                        self.pbest_positions[i] = injected_pos.copy()
                        if fit_inj < self.gbest_fitness:
                            self.gbest_fitness = fit_inj
                            self.gbest_position = injected_pos.copy()

            history.best_fitness_history.append(float(self.gbest_fitness))
            history.mean_fitness_history.append(float(np.mean(current_fits)))
            history.ga_injections_history.append(ga_injections)
            history.generation_times.append(time.perf_counter() - gen_start)

            # Check convergence iteration N_conv: |Fitness(t) - Fitness(t-10)| < 1e-5
            if len(history.best_fitness_history) > self.patience and n_conv == self.max_generations:
                fit_past = history.best_fitness_history[- (self.patience + 1)]
                if abs(fit_past - self.gbest_fitness) < self.tol:
                    n_conv = t + 1

            if callback:
                callback(t + 1, {
                    "generation": t + 1,
                    "best_fitness": self.gbest_fitness,
                    "sdi": sdi,
                    "nir": nir,
                    "w": w,
                    "pm": pm,
                    "ga_injections": ga_injections,
                })

        history.n_conv = n_conv
        history.total_time = time.perf_counter() - start_time
        return self.gbest_position, self.gbest_fitness, history


class NonFuzzyHGAPSO:
    """
    Ablation baseline: HGA-PSO without Fuzzy Controller.
    Uses constant inertia weight w=0.60 and constant mutation probability Pm=0.05.
    Retains GA stagnation injection (k=3).
    """

    def __init__(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        n_particles: int = 40,
        max_generations: int = 100,
        k_stagnation: int = 3,
        w_fixed: float = 0.60,
        pm_fixed: float = 0.05,
        c1: float = 1.894,
        c2: float = 1.894,
        tol: float = 1e-5,
        patience: int = 10,
        lower_bounds: np.ndarray = LOWER_BOUNDS,
        upper_bounds: np.ndarray = UPPER_BOUNDS,
        random_state: int = 42,
    ):
        self.fitness_fn = fitness_fn
        self.n_particles = n_particles
        self.max_generations = max_generations
        self.k_stagnation = k_stagnation
        self.w_fixed = w_fixed
        self.pm_fixed = pm_fixed
        self.c1 = c1
        self.c2 = c2
        self.tol = tol
        self.patience = patience
        self.lb = np.asarray(lower_bounds, dtype=float)
        self.ub = np.asarray(upper_bounds, dtype=float)
        self.dim = len(self.lb)
        self.v_max = 0.20 * (self.ub - self.lb)
        self.rng = np.random.default_rng(random_state)

        self.positions = self.rng.uniform(self.lb, self.ub, size=(self.n_particles, self.dim))
        self.velocities = self.rng.uniform(-self.v_max, self.v_max, size=(self.n_particles, self.dim))

        self.pbest_positions = self.positions.copy()
        self.pbest_fitnesses = np.full(self.n_particles, np.inf)

        self.gbest_position = self.positions[0].copy()
        self.gbest_fitness = np.inf

        self.stagnation_counters = np.zeros(self.n_particles, dtype=int)

    def optimize(self) -> tuple[np.ndarray, float, FHGAPSOHistory]:
        start_time = time.perf_counter()
        history = FHGAPSOHistory()

        for i in range(self.n_particles):
            fit = self.fitness_fn(self.positions[i])
            self.pbest_fitnesses[i] = fit
            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = self.positions[i].copy()

        n_conv = self.max_generations

        for t in range(self.max_generations):
            gen_start = time.perf_counter()
            sdi = calculate_sdi(self.positions, self.lb, self.ub)
            nir = float(t / max(self.max_generations - 1, 1))

            history.sdi_history.append(float(sdi))
            history.nir_history.append(float(nir))
            history.w_history.append(self.w_fixed)
            history.pm_history.append(self.pm_fixed)

            r1 = self.rng.uniform(0.0, 1.0, size=(self.n_particles, self.dim))
            r2 = self.rng.uniform(0.0, 1.0, size=(self.n_particles, self.dim))

            cognitive = self.c1 * r1 * (self.pbest_positions - self.positions)
            social = self.c2 * r2 * (self.gbest_position - self.positions)
            self.velocities = self.w_fixed * self.velocities + cognitive + social

            self.velocities = np.clip(self.velocities, -self.v_max, self.v_max)
            self.positions = np.clip(self.positions + self.velocities, self.lb, self.ub)

            current_fits = []
            ga_injections = 0

            for i in range(self.n_particles):
                fit = self.fitness_fn(self.positions[i])
                current_fits.append(fit)

                if fit < self.pbest_fitnesses[i]:
                    self.pbest_fitnesses[i] = fit
                    self.pbest_positions[i] = self.positions[i].copy()
                    self.stagnation_counters[i] = 0
                    if fit < self.gbest_fitness:
                        self.gbest_fitness = fit
                        self.gbest_position = self.positions[i].copy()
                else:
                    self.stagnation_counters[i] += 1

                if self.stagnation_counters[i] >= self.k_stagnation:
                    injected_pos = ga_stagnation_injection(
                        stagnant_particle=self.positions[i],
                        gbest=self.gbest_position,
                        lower_bounds=self.lb,
                        upper_bounds=self.ub,
                        pm=self.pm_fixed,
                        eta_c=2.0,
                        eta_m=20.0,
                        rng=self.rng,
                    )
                    self.positions[i] = injected_pos
                    self.velocities[i] = self.rng.uniform(-self.v_max, self.v_max)
                    self.stagnation_counters[i] = 0
                    ga_injections += 1

                    fit_inj = self.fitness_fn(injected_pos)
                    if fit_inj < self.pbest_fitnesses[i]:
                        self.pbest_fitnesses[i] = fit_inj
                        self.pbest_positions[i] = injected_pos.copy()
                        if fit_inj < self.gbest_fitness:
                            self.gbest_fitness = fit_inj
                            self.gbest_position = injected_pos.copy()

            history.best_fitness_history.append(float(self.gbest_fitness))
            history.mean_fitness_history.append(float(np.mean(current_fits)))
            history.ga_injections_history.append(ga_injections)
            history.generation_times.append(time.perf_counter() - gen_start)

            if len(history.best_fitness_history) > self.patience and n_conv == self.max_generations:
                fit_past = history.best_fitness_history[- (self.patience + 1)]
                if abs(fit_past - self.gbest_fitness) < self.tol:
                    n_conv = t + 1

        history.n_conv = n_conv
        history.total_time = time.perf_counter() - start_time
        return self.gbest_position, self.gbest_fitness, history
