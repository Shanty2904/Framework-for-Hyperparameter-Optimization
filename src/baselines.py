"""
Baseline optimizers:
- Default XGBoost
- Coarse Grid Search (~810 evaluations)
- Random Search (200 evaluations)
- Optuna Bayesian Optimization (TPE)
- Standard Genetic Algorithm (DEAP)
- Standard PSO (from src.pso)
- Non-Fuzzy HGA-PSO (from src.fhgapso)
"""

from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import optuna
from deap import base, creator, tools

from src.fitness import (
    FitnessEvaluator,
    LOWER_BOUNDS,
    PARAM_BOUNDS,
    PARAM_NAMES,
    UPPER_BOUNDS,
    vector_to_params,
)
from src.fhgapso import FHGAPSO, NonFuzzyHGAPSO
from src.pso import StandardPSO

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class BaselineHistory:
    best_fitness_history: list[float] = field(default_factory=list)
    total_evals: int = 0
    n_conv: int = -1
    total_time: float = 0.0


def run_default_xgboost(evaluator: FitnessEvaluator) -> tuple[dict[str, Any], float, BaselineHistory]:
    """
    Evaluates default baseline XGBoost.
    """
    start_time = time.perf_counter()
    default_params = {
        "learning_rate": 0.1,
        "max_depth": 6,
        "n_estimators": 100,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "min_child_weight": 1,
        "gamma": 0.0,
        "reg_alpha": 0.0,
    }
    res = evaluator.evaluate_params(default_params)
    history = BaselineHistory(
        best_fitness_history=[res.fitness],
        total_evals=1,
        n_conv=1,
        total_time=time.perf_counter() - start_time,
    )
    return default_params, res.fitness, history


def run_grid_search(
    evaluator: FitnessEvaluator,
    max_evals: int = 810,
    random_state: int = 42,
) -> tuple[dict[str, Any], float, BaselineHistory]:
    """
    Coarse grid search (~810 evaluations).
    Combinations: 3 x 3 x 3 x 3 x 2 x 1 x 5 = 810
    """
    start_time = time.perf_counter()
    history = BaselineHistory()

    grid_lr = [0.01, 0.10, 0.25]             # 3
    grid_depth = [3, 6, 10]                   # 3
    grid_n_est = [100, 300, 600]              # 3
    grid_subsample = [0.6, 0.8, 1.0]          # 3
    grid_colsample = [0.6, 1.0]               # 2
    grid_child = [1]                          # 1
    grid_gamma = [0.0]                        # 1
    grid_alpha = [0.0, 0.5, 1.0, 3.0, 5.0]    # 5
    # 3 * 3 * 3 * 3 * 2 * 1 * 1 * 5 = 810

    all_combos = list(itertools.product(
        grid_lr, grid_depth, grid_n_est, grid_subsample,
        grid_colsample, grid_child, grid_gamma, grid_alpha
    ))

    rng = np.random.default_rng(random_state)
    rng.shuffle(all_combos)
    combos = all_combos[:max_evals]

    best_fitness = np.inf
    best_params = None

    for i, combo in enumerate(combos):
        params = {
            "learning_rate": combo[0],
            "max_depth": combo[1],
            "n_estimators": combo[2],
            "subsample": combo[3],
            "colsample_bytree": combo[4],
            "min_child_weight": combo[5],
            "gamma": combo[6],
            "reg_alpha": combo[7],
        }
        res = evaluator.evaluate_params(params)
        if res.fitness < best_fitness:
            best_fitness = res.fitness
            best_params = params
        history.best_fitness_history.append(float(best_fitness))

    history.total_evals = len(combos)
    history.n_conv = len(combos)
    history.total_time = time.perf_counter() - start_time
    return best_params, best_fitness, history


def run_random_search(
    evaluator: FitnessEvaluator,
    n_iter: int = 200,
    random_state: int = 42,
) -> tuple[dict[str, Any], float, BaselineHistory]:
    """
    Random search with 200 evaluations.
    """
    start_time = time.perf_counter()
    history = BaselineHistory()
    rng = np.random.default_rng(random_state)

    best_fitness = np.inf
    best_params = None

    for _ in range(n_iter):
        vec = rng.uniform(LOWER_BOUNDS, UPPER_BOUNDS)
        params = vector_to_params(vec)
        res = evaluator.evaluate_params(params)
        if res.fitness < best_fitness:
            best_fitness = res.fitness
            best_params = params
        history.best_fitness_history.append(float(best_fitness))

    history.total_evals = n_iter
    history.n_conv = n_iter
    history.total_time = time.perf_counter() - start_time
    return best_params, best_fitness, history


def run_optuna_tpe(
    evaluator: FitnessEvaluator,
    n_trials: int = 200,
    random_state: int = 42,
) -> tuple[dict[str, Any], float, BaselineHistory]:
    """
    Optuna Bayesian Optimization using Tree-structured Parzen Estimator (TPE).
    """
    start_time = time.perf_counter()
    history = BaselineHistory()

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.30),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "n_estimators": trial.suggest_int("n_estimators", 50, 1000),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
        }
        res = evaluator.evaluate_params(params)
        return res.fitness

    best_so_far = np.inf

    def callback(study: optuna.Study, trial: optuna.trial.FrozenTrial):
        nonlocal best_so_far
        if trial.value is not None and trial.value < best_so_far:
            best_so_far = trial.value
        history.best_fitness_history.append(float(best_so_far))

    study.optimize(objective, n_trials=n_trials, callbacks=[callback])

    history.total_evals = len(study.trials)
    history.n_conv = len(study.trials)
    history.total_time = time.perf_counter() - start_time
    return study.best_params, study.best_value, history


def run_deap_ga(
    evaluator: FitnessEvaluator,
    population_size: int = 40,
    n_generations: int = 100,
    cxpb: float = 0.8,
    mutpb: float = 0.2,
    random_state: int = 42,
) -> tuple[dict[str, Any], float, BaselineHistory]:
    """
    Standard continuous Genetic Algorithm using DEAP.
    """
    start_time = time.perf_counter()
    history = BaselineHistory()

    rng = np.random.default_rng(random_state)

    # Unique type names for thread safety
    type_suffix = f"_{random_state}_{int(time.time()*1000)%100000}"
    fitness_name = f"FitnessMin{type_suffix}"
    individual_name = f"Individual{type_suffix}"

    if not hasattr(creator, fitness_name):
        creator.create(fitness_name, base.Fitness, weights=(-1.0,))
    if not hasattr(creator, individual_name):
        creator.create(individual_name, list, fitness=getattr(creator, fitness_name))

    toolbox = base.Toolbox()

    def create_gene():
        return rng.uniform(LOWER_BOUNDS, UPPER_BOUNDS).tolist()

    toolbox.register("individual", tools.initIterate, getattr(creator, individual_name), create_gene)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def evaluate_ind(ind):
        vec = np.asarray(ind, dtype=float)
        params = vector_to_params(vec)
        res = evaluator.evaluate_params(params)
        return (res.fitness,)

    toolbox.register("evaluate", evaluate_ind)
    toolbox.register(
        "mate",
        tools.cxSimulatedBinaryBounded,
        low=LOWER_BOUNDS.tolist(),
        up=UPPER_BOUNDS.tolist(),
        eta=2.0,
    )
    toolbox.register(
        "mutate",
        tools.mutPolynomialBounded,
        low=LOWER_BOUNDS.tolist(),
        up=UPPER_BOUNDS.tolist(),
        eta=20.0,
        indpb=0.15,
    )
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=population_size)
    fitnesses = list(map(toolbox.evaluate, pop))
    for ind, fit in zip(pop, fitnesses):
        ind.fitness.values = fit

    best_ind = tools.selBest(pop, 1)[0]
    best_fitness = best_ind.fitness.values[0]
    history.best_fitness_history.append(float(best_fitness))

    n_conv = n_generations
    tol = 1e-5
    patience = 10

    for gen in range(1, n_generations + 1):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))

        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if rng.random() < cxpb:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values

        for mutant in offspring:
            if rng.random() < mutpb:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        pop[:] = offspring
        gen_best = tools.selBest(pop, 1)[0]
        if gen_best.fitness.values[0] < best_fitness:
            best_fitness = gen_best.fitness.values[0]
            best_ind = toolbox.clone(gen_best)

        history.best_fitness_history.append(float(best_fitness))

        if len(history.best_fitness_history) > patience and n_conv == n_generations:
            past_fit = history.best_fitness_history[- (patience + 1)]
            if abs(past_fit - best_fitness) < tol:
                n_conv = gen

    best_params = vector_to_params(np.asarray(best_ind, dtype=float))
    history.total_evals = population_size + n_generations * population_size
    history.n_conv = n_conv
    history.total_time = time.perf_counter() - start_time
    return best_params, best_fitness, history
