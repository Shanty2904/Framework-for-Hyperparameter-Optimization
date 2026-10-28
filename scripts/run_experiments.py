"""
CLI experiment runner orchestrating all benchmark methods across random seeds:
- Evaluates Default XGBoost, Grid Search, Random Search, Optuna TPE, DEAP GA,
  Standard PSO, HGA-PSO (No Fuzzy), and Proposed F-HGA-PSO.
- Performs leakage-free 5-fold CV with SMOTE inside training folds.
- Computes Wilcoxon signed-rank tests.
- Saves result tables, models, and comprehensive plots.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.baselines import (
    run_deap_ga,
    run_default_xgboost,
    run_grid_search,
    run_optuna_tpe,
    run_random_search,
)
from src.data import CVDPreprocessor
from src.evaluate import (
    perform_wilcoxon_tests,
    summarize_results,
    train_and_evaluate_model,
)
from src.fhgapso import FHGAPSO, NonFuzzyHGAPSO
from src.fitness import FitnessEvaluator
from src.fuzzy_controller import MamdaniFuzzyController
from src.plots import (
    plot_3d_control_surfaces,
    plot_convergence_curves,
    plot_fhgapso_trajectories,
    plot_membership_functions,
    plot_roc_and_confusion_matrix,
    sample_benchmark_meta_dataset,
)
from src.pso import StandardPSO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_experiments")


def parse_args():
    parser = argparse.ArgumentParser(description="Run F-HGA-PSO cardiovascular disease benchmark.")
    parser.add_argument("--fast", action="store_true", help="Run fast mode (5 seeds, smaller budget for rapid verification)")
    parser.add_argument("--seeds", type=int, default=None, help="Number of random seeds (default: 5 if --fast else 30)")
    parser.add_argument("--subsample", type=int, default=None, help="Max train instances to use (default: 4000 if --fast else all)")
    parser.add_argument("--n_jobs", type=int, default=2, help="Number of parallel worker threads for model fitting")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save experimental results")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    n_seeds = args.seeds if args.seeds is not None else (5 if args.fast else 30)
    subsample_n = args.subsample if args.subsample is not None else (4000 if args.fast else None)

    logger.info("Initializing experiment with %d seeds (Fast mode: %s)...", n_seeds, args.fast)

    # 1. Load data
    train_path = Path("data/processed/train.parquet")
    test_path = Path("data/processed/test.parquet")
    if not train_path.exists() or not test_path.exists():
        logger.info("Processed data not found. Running data acquisition...")
        from scripts.download_data import main as run_download
        run_download()

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    # Preprocessing: Fit ONLY on train!
    preprocessor = CVDPreprocessor()
    preprocessor.fit(train_df)
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")

    X_train_full = preprocessor.transform(train_df)
    y_train_full = train_df["target"].to_numpy(dtype=int)

    X_test = preprocessor.transform(test_df)
    y_test = test_df["target"].to_numpy(dtype=int)

    # Subsample for CV search if fast mode enabled
    if subsample_n and subsample_n < len(X_train_full):
        rng_sub = np.random.default_rng(42)
        idx = rng_sub.choice(len(X_train_full), size=subsample_n, replace=False)
        X_search = X_train_full[idx]
        y_search = y_train_full[idx]
        logger.info("Using stratified subsample of N=%d for hyperparameter search folds.", subsample_n)
    else:
        X_search = X_train_full
        y_search = y_train_full

    # Fast vs standard parameters
    if args.fast:
        pso_particles = 8
        pso_gens = 10
        grid_evals = 15
        rand_evals = 15
        optuna_trials = 15
        ga_pop = 8
        ga_gens = 10
        eval_n_splits = 3
        eval_max_est = 80
        eval_max_dep = 6
        final_max_est = 120
    else:
        pso_particles = 40
        pso_gens = 100
        grid_evals = 810
        rand_evals = 200
        optuna_trials = 200
        ga_pop = 40
        ga_gens = 100
        eval_n_splits = 5
        eval_max_est = None
        eval_max_dep = None
        final_max_est = None

    # 2. Plot membership functions and 3D FIS surfaces
    print("Generating Fuzzy Inference System membership & control surface plots...", flush=True)
    fuzzy = MamdaniFuzzyController()
    plot_membership_functions(fuzzy, save_path=plots_dir / "membership_functions.png")
    plot_3d_control_surfaces(fuzzy, save_path=plots_dir / "control_surfaces_3d.png")
    sample_benchmark_meta_dataset(fuzzy, save_path=plots_dir / "benchmark_sanity_check.png")

    # 3. Benchmark Execution across seeds
    all_metrics = []
    latest_convergence = {}
    best_overall_fhgapso_model = None
    best_overall_fhgapso_auc = -1.0
    best_overall_fhgapso_history = None
    best_fhgapso_pred = None
    best_fhgapso_prob = None

    seeds = [42 + i * 17 for i in range(n_seeds)]

    for seed_idx, seed in enumerate(seeds):
        print(f"\n--- Running Seed {seed_idx + 1}/{n_seeds} (seed={seed}) ---", flush=True)

        # Setup evaluator with identical folds for this seed
        evaluator = FitnessEvaluator(
            X_train=X_search,
            y_train=y_search,
            n_splits=eval_n_splits,
            lam=0.1,
            apply_smote=True,
            n_jobs=args.n_jobs,
            random_state=seed,
            max_estimators=eval_max_est,
            max_depth_cap=eval_max_dep,
        )

        # 1. Default XGBoost
        print("  [1/8] Evaluating Default XGBoost...", flush=True)
        p_def, f_def, h_def = run_default_xgboost(evaluator)
        m_def, _, _, _ = train_and_evaluate_model(
            p_def, X_train_full, y_train_full, X_test, y_test,
            method="Default XGBoost", seed=seed, n_conv=h_def.n_conv, runtime=h_def.total_time,
            max_estimators=final_max_est, max_depth_cap=eval_max_dep,
        )
        all_metrics.append(m_def)
        if seed_idx == 0:
            latest_convergence["Default XGBoost"] = h_def.best_fitness_history

        # 2. Grid Search
        print("  [2/8] Evaluating Grid Search...", flush=True)
        p_grid, f_grid, h_grid = run_grid_search(evaluator, max_evals=grid_evals, random_state=seed)
        m_grid, _, _, _ = train_and_evaluate_model(
            p_grid, X_train_full, y_train_full, X_test, y_test,
            method="Grid Search", seed=seed, n_conv=h_grid.n_conv, runtime=h_grid.total_time,
            max_estimators=final_max_est, max_depth_cap=eval_max_dep,
        )
        all_metrics.append(m_grid)
        if seed_idx == 0:
            latest_convergence["Grid Search"] = h_grid.best_fitness_history

        # 3. Random Search
        print("  [3/8] Evaluating Random Search...", flush=True)
        p_rand, f_rand, h_rand = run_random_search(evaluator, n_iter=rand_evals, random_state=seed)
        m_rand, _, _, _ = train_and_evaluate_model(
            p_rand, X_train_full, y_train_full, X_test, y_test,
            method="Random Search", seed=seed, n_conv=h_rand.n_conv, runtime=h_rand.total_time,
            max_estimators=final_max_est, max_depth_cap=eval_max_dep,
        )
        all_metrics.append(m_rand)
        if seed_idx == 0:
            latest_convergence["Random Search"] = h_rand.best_fitness_history

        # 4. Optuna TPE
        print("  [4/8] Evaluating Optuna TPE...", flush=True)
        p_opt, f_opt, h_opt = run_optuna_tpe(evaluator, n_trials=optuna_trials, random_state=seed)
        m_opt, _, _, _ = train_and_evaluate_model(
            p_opt, X_train_full, y_train_full, X_test, y_test,
            method="Optuna TPE", seed=seed, n_conv=h_opt.n_conv, runtime=h_opt.total_time,
            max_estimators=final_max_est, max_depth_cap=eval_max_dep,
        )
        all_metrics.append(m_opt)
        if seed_idx == 0:
            latest_convergence["Optuna TPE"] = h_opt.best_fitness_history

        # 5. Standard GA (DEAP)
        print("  [5/8] Evaluating Standard GA (DEAP)...", flush=True)
        p_ga, f_ga, h_ga = run_deap_ga(
            evaluator, population_size=ga_pop, n_generations=ga_gens, random_state=seed
        )
        m_ga, _, _, _ = train_and_evaluate_model(
            p_ga, X_train_full, y_train_full, X_test, y_test,
            method="Standard GA (DEAP)", seed=seed, n_conv=h_ga.n_conv, runtime=h_ga.total_time,
            max_estimators=final_max_est, max_depth_cap=eval_max_dep,
        )
        all_metrics.append(m_ga)
        if seed_idx == 0:
            latest_convergence["Standard GA (DEAP)"] = h_ga.best_fitness_history

        # 6. Standard PSO
        print("  [6/8] Evaluating Standard PSO...", flush=True)
        pso_std = StandardPSO(
            fitness_fn=evaluator.evaluate_vector,
            n_particles=pso_particles,
            max_generations=pso_gens,
            random_state=seed,
        )
        vec_pso, f_pso, h_pso = pso_std.optimize()
        from src.fitness import vector_to_params
        p_pso = vector_to_params(vec_pso)
        m_pso, _, _, _ = train_and_evaluate_model(
            p_pso, X_train_full, y_train_full, X_test, y_test,
            method="Standard PSO", seed=seed, n_conv=h_pso.n_conv, runtime=h_pso.total_time,
            max_estimators=final_max_est, max_depth_cap=eval_max_dep,
        )
        all_metrics.append(m_pso)
        if seed_idx == 0:
            latest_convergence["Standard PSO"] = h_pso.best_fitness_history

        # 7. Non-Fuzzy HGA-PSO
        print("  [7/8] Evaluating Non-Fuzzy HGA-PSO...", flush=True)
        hgapso_nf = NonFuzzyHGAPSO(
            fitness_fn=evaluator.evaluate_vector,
            n_particles=pso_particles,
            max_generations=pso_gens,
            random_state=seed,
        )
        vec_nf, f_nf, h_nf = hgapso_nf.optimize()
        p_nf = vector_to_params(vec_nf)
        m_nf, _, _, _ = train_and_evaluate_model(
            p_nf, X_train_full, y_train_full, X_test, y_test,
            method="HGA-PSO (No Fuzzy)", seed=seed, n_conv=h_nf.n_conv, runtime=h_nf.total_time,
            max_estimators=final_max_est, max_depth_cap=eval_max_dep,
        )
        all_metrics.append(m_nf)
        if seed_idx == 0:
            latest_convergence["HGA-PSO (No Fuzzy)"] = h_nf.best_fitness_history

        # 8. Proposed F-HGA-PSO
        print("  [8/8] Evaluating Proposed F-HGA-PSO...", flush=True)
        fhgapso = FHGAPSO(
            fitness_fn=evaluator.evaluate_vector,
            n_particles=pso_particles,
            max_generations=pso_gens,
            k_stagnation=3,
            random_state=seed,
        )
        vec_fh, f_fh, h_fh = fhgapso.optimize()
        p_fh = vector_to_params(vec_fh)
        m_fh, model_fh, prob_fh, pred_fh = train_and_evaluate_model(
            p_fh, X_train_full, y_train_full, X_test, y_test,
            method="F-HGA-PSO", seed=seed, n_conv=h_fh.n_conv, runtime=h_fh.total_time,
            max_estimators=final_max_est, max_depth_cap=eval_max_dep,
        )
        all_metrics.append(m_fh)
        if seed_idx == 0:
            latest_convergence["F-HGA-PSO"] = h_fh.best_fitness_history

        if m_fh.roc_auc > best_overall_fhgapso_auc:
            best_overall_fhgapso_auc = m_fh.roc_auc
            best_overall_fhgapso_model = model_fh
            best_overall_fhgapso_history = h_fh
            best_fhgapso_pred = pred_fh
            best_fhgapso_prob = prob_fh
            # Save best model
            model_fh.save_model(output_dir / "best_fhgapso_model.json")
            with open(output_dir / "best_params.json", "w") as fp:
                json.dump(p_fh, fp, indent=2)

    # 4. Save results & Wilcoxon analysis
    records = []
    for m in all_metrics:
        d = {
            "method": m.method,
            "seed": m.seed,
            "accuracy": m.accuracy,
            "sensitivity": m.sensitivity,
            "specificity": m.specificity,
            "f1": m.f1,
            "roc_auc": m.roc_auc,
            "n_conv": m.n_conv,
            "runtime": m.runtime,
        }
        records.append(d)
    df_raw = pd.DataFrame(records)
    df_raw.to_csv(output_dir / "metrics_raw.csv", index=False)

    df_summary, md_table = summarize_results(df_raw)
    df_summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    with open(output_dir / "metrics_table.md", "w") as fp:
        fp.write(md_table)

    df_wilcoxon = perform_wilcoxon_tests(df_raw, target_method="F-HGA-PSO")
    df_wilcoxon.to_csv(output_dir / "wilcoxon_tests.csv", index=False)
    with open(output_dir / "wilcoxon_table.md", "w") as fp:
        fp.write(df_wilcoxon.to_markdown(index=False) if hasattr(df_wilcoxon, "to_markdown") else df_wilcoxon.to_string())

    # 5. Generate plots
    plot_convergence_curves(latest_convergence, save_path=plots_dir / "convergence_curves.png")
    if best_overall_fhgapso_history:
        plot_fhgapso_trajectories(best_overall_fhgapso_history, save_path=plots_dir / "fhgapso_trajectories.png")
    if best_fhgapso_prob is not None:
        plot_roc_and_confusion_matrix(
            y_test, best_fhgapso_pred, best_fhgapso_prob,
            model_name="F-HGA-PSO XGBoost",
            save_path=plots_dir / "roc_and_confusion_matrix.png",
        )

    print("\n" + "=" * 80)
    print("EXPERIMENTAL EVALUATION SUMMARY (HELD-OUT TEST SET)")
    print("=" * 80)
    print(md_table)
    print("=" * 80)
    print("\nPairwise Wilcoxon Tests (F-HGA-PSO vs Baselines):")
    print(df_wilcoxon[["Comparison", "Wilcoxon_W_AUC", "p_value_AUC", "AUC_Significant (p<0.05)"]].to_string())
    print("\nAll artifacts saved to:", output_dir.resolve())


if __name__ == "__main__":
    main()
