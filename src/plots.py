"""
Visualization utilities for F-HGA-PSO:
- Fuzzy Membership Functions (SDI, NIR, w, Pm)
- 3D Fuzzy Inference Control Surfaces (w and Pm vs SDI & NIR)
- Convergence Curves (Validation Error vs Generation)
- Swarm Trajectories (SDI, w, Pm, GA Injections)
- ROC Curves and Confusion Matrices
- Benchmark function surface evaluation
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import auc, confusion_matrix, roc_curve

from src.fuzzy_controller import MamdaniFuzzyController

logger = logging.getLogger(__name__)

# Apply modern clean style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def plot_membership_functions(
    fuzzy_controller: MamdaniFuzzyController,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Plots the triangular and trapezoidal membership functions for inputs (SDI, NIR)
    and outputs (w, Pm) corresponding to Figure 2 from the paper.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.patch.set_facecolor("#ffffff")

    # 1. SDI
    ax = axes[0, 0]
    ax.plot(fuzzy_controller.sdi_universe, [fuzzy_controller._trapmf_eval(x, fuzzy_controller.sdi_mf["low"]) for x in fuzzy_controller.sdi_universe], label="Low", color="#1f77b4", lw=2.2)
    ax.plot(fuzzy_controller.sdi_universe, [fuzzy_controller._trimf_eval(x, fuzzy_controller.sdi_mf["med"]) for x in fuzzy_controller.sdi_universe], label="Medium", color="#ff7f0e", lw=2.2)
    ax.plot(fuzzy_controller.sdi_universe, [fuzzy_controller._trapmf_eval(x, fuzzy_controller.sdi_mf["high"]) for x in fuzzy_controller.sdi_universe], label="High", color="#2ca02c", lw=2.2)
    ax.set_title("Input: Swarm Diversity Index (SDI)", fontsize=12, fontweight="bold")
    ax.set_xlabel("SDI")
    ax.set_ylabel("Degree of Membership")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="center right")

    # 2. NIR
    ax = axes[0, 1]
    ax.plot(fuzzy_controller.nir_universe, [fuzzy_controller._trapmf_eval(x, fuzzy_controller.nir_mf["early"]) for x in fuzzy_controller.nir_universe], label="Early", color="#1f77b4", lw=2.2)
    ax.plot(fuzzy_controller.nir_universe, [fuzzy_controller._trimf_eval(x, fuzzy_controller.nir_mf["mid"]) for x in fuzzy_controller.nir_universe], label="Mid", color="#ff7f0e", lw=2.2)
    ax.plot(fuzzy_controller.nir_universe, [fuzzy_controller._trapmf_eval(x, fuzzy_controller.nir_mf["late"]) for x in fuzzy_controller.nir_universe], label="Late", color="#2ca02c", lw=2.2)
    ax.set_title("Input: Normalized Iteration Ratio (NIR)", fontsize=12, fontweight="bold")
    ax.set_xlabel("NIR (t / T_max)")
    ax.set_ylabel("Degree of Membership")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="center right")

    # 3. Inertia Weight w
    ax = axes[1, 0]
    ax.plot(fuzzy_controller.w_universe, [fuzzy_controller._trapmf_eval(x, fuzzy_controller.w_mf["low"]) for x in fuzzy_controller.w_universe], label="Low (0.25)", color="#d62728", lw=2.2)
    ax.plot(fuzzy_controller.w_universe, [fuzzy_controller._trimf_eval(x, fuzzy_controller.w_mf["med"]) for x in fuzzy_controller.w_universe], label="Medium (0.55)", color="#9467bd", lw=2.2)
    ax.plot(fuzzy_controller.w_universe, [fuzzy_controller._trapmf_eval(x, fuzzy_controller.w_mf["high"]) for x in fuzzy_controller.w_universe], label="High (0.85)", color="#8c564b", lw=2.2)
    ax.set_title("Output: Inertia Weight (w)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Inertia Weight w")
    ax.set_ylabel("Degree of Membership")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="center right")

    # 4. Mutation Probability Pm
    ax = axes[1, 1]
    ax.plot(fuzzy_controller.pm_universe, [fuzzy_controller._trapmf_eval(x, fuzzy_controller.pm_mf["low"]) for x in fuzzy_controller.pm_universe], label="Low (0.01)", color="#e377c2", lw=2.2)
    ax.plot(fuzzy_controller.pm_universe, [fuzzy_controller._trimf_eval(x, fuzzy_controller.pm_mf["med"]) for x in fuzzy_controller.pm_universe], label="Medium (0.08)", color="#7f7f7f", lw=2.2)
    ax.plot(fuzzy_controller.pm_universe, [fuzzy_controller._trapmf_eval(x, fuzzy_controller.pm_mf["high"]) for x in fuzzy_controller.pm_universe], label="High (0.15)", color="#bcbd22", lw=2.2)
    ax.set_title("Output: Mutation Probability (Pm)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mutation Probability Pm")
    ax.set_ylabel("Degree of Membership")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="center right")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info("Saved membership functions plot to %s", save_path)
    return fig


def plot_3d_control_surfaces(
    fuzzy_controller: MamdaniFuzzyController,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Renders 3D control surfaces for w(SDI, NIR) and Pm(SDI, NIR).
    """
    surf_data = fuzzy_controller.generate_control_surface(resolution=35)
    S = surf_data["sdi_grid"]
    N = surf_data["nir_grid"]
    W = surf_data["w_surface"]
    PM = surf_data["pm_surface"]

    fig = plt.figure(figsize=(15, 6))
    fig.patch.set_facecolor("#ffffff")

    # 1. w surface
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    surf1 = ax1.plot_surface(S, N, W, cmap="viridis", edgecolor="none", alpha=0.9)
    ax1.set_title("FIS Control Surface: Inertia Weight w(SDI, NIR)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("SDI")
    ax1.set_ylabel("NIR")
    ax1.set_zlabel("Inertia w")
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10)

    # 2. Pm surface
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    surf2 = ax2.plot_surface(S, N, PM, cmap="plasma", edgecolor="none", alpha=0.9)
    ax2.set_title("FIS Control Surface: Mutation Rate Pm(SDI, NIR)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("SDI")
    ax2.set_ylabel("NIR")
    ax2.set_zlabel("Mutation Pm")
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info("Saved 3D control surfaces plot to %s", save_path)
    return fig


def create_plotly_3d_surface(fuzzy_controller: MamdaniFuzzyController, target: str = "w") -> go.Figure:
    """
    Creates interactive Plotly 3D surface plot for Streamlit.
    """
    surf_data = fuzzy_controller.generate_control_surface(resolution=35)
    S = surf_data["sdi_grid"]
    N = surf_data["nir_grid"]
    Z = surf_data["w_surface"] if target == "w" else surf_data["pm_surface"]
    z_title = "Inertia Weight w" if target == "w" else "Mutation Rate Pm"
    colorscale = "Viridis" if target == "w" else "Plasma"

    fig = go.Figure(data=[go.Surface(x=S, y=N, z=Z, colorscale=colorscale)])
    fig.update_layout(
        title=f"3D Mamdani Control Surface: {z_title}",
        scene=dict(
            xaxis_title="Swarm Diversity (SDI)",
            yaxis_title="Normalized Iteration (NIR)",
            zaxis_title=z_title,
        ),
        margin=dict(l=10, r=10, b=10, t=40),
    )
    return fig


def plot_convergence_curves(
    convergence_dict: dict[str, list[float]],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Plots validation error (fitness) vs generations/evaluations for all metaheuristics.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#ffffff")

    palette = {
        "F-HGA-PSO": "#d62728",
        "HGA-PSO (No Fuzzy)": "#ff7f0e",
        "Standard PSO": "#1f77b4",
        "Standard GA (DEAP)": "#2ca02c",
        "Optuna TPE": "#9467bd",
        "Random Search": "#8c564b",
        "Grid Search": "#7f7f7f",
        "Default XGBoost": "#17becf",
    }

    for method, history in convergence_dict.items():
        color = palette.get(method, "#333333")
        lw = 2.8 if method == "F-HGA-PSO" else 1.6
        alpha = 1.0 if method == "F-HGA-PSO" else 0.8
        ax.plot(history, label=method, color=color, linewidth=lw, alpha=alpha)

    ax.set_title("Hyperparameter Optimization Convergence Comparison", fontsize=13, fontweight="bold")
    ax.set_xlabel("Iteration / Generation", fontsize=11)
    ax.set_ylabel("Validation Fitness Objective (1 - AUC + λ|AUC_tr - AUC_val|)", fontsize=11)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info("Saved convergence curves to %s", save_path)
    return fig


def plot_fhgapso_trajectories(
    history,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Plots SDI, w, Pm trajectories and GA injection events over generations.
    """
    gens = np.arange(1, len(history.sdi_history) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.patch.set_facecolor("#ffffff")

    # 1. SDI
    ax = axes[0, 0]
    ax.plot(gens, history.sdi_history, color="#1f77b4", lw=2)
    ax.set_title("Swarm Diversity Index (SDI) Trajectory", fontsize=11, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("SDI")
    ax.set_ylim(-0.05, 1.05)

    # 2. Inertia w
    ax = axes[0, 1]
    ax.plot(gens, history.w_history, color="#2ca02c", lw=2)
    ax.set_title("Fuzzy-Adapted Inertia Weight (w)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("w")
    ax.set_ylim(0.15, 0.95)

    # 3. Mutation Pm
    ax = axes[1, 0]
    ax.plot(gens, history.pm_history, color="#ff7f0e", lw=2)
    ax.set_title("Fuzzy-Adapted Mutation Rate (Pm)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Pm")
    ax.set_ylim(0.0, 0.22)

    # 4. GA Injections
    ax = axes[1, 1]
    ax.bar(gens, history.ga_injections_history, color="#d62728", alpha=0.75)
    ax.set_title("GA Stagnation Injections per Generation", fontsize=11, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Particles Injected")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info("Saved F-HGA-PSO trajectories to %s", save_path)
    return fig


def plot_roc_and_confusion_matrix(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "F-HGA-PSO XGBoost",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Plots held-out test ROC Curve and Confusion Matrix side-by-side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#ffffff")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc_val = auc(fpr, tpr)
    ax1 = axes[0]
    ax1.plot(fpr, tpr, color="#d62728", lw=2.5, label=f"ROC (AUC = {roc_auc_val:.4f})")
    ax1.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--")
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.set_title(f"ROC Curve - {model_name}", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    ax2 = axes[1]
    cax = ax2.matshow(cm, cmap="Blues", alpha=0.7)
    fig.colorbar(cax, ax=ax2)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(x=j, y=i, s=f"{cm[i, j]:,}", va="center", ha="center", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Predicted Label", fontsize=10)
    ax2.set_ylabel("True Label", fontsize=10)
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["No CVD (0)", "CVD (1)"])
    ax2.set_yticklabels(["No CVD (0)", "CVD (1)"])
    ax2.set_title(f"Confusion Matrix - {model_name}", fontsize=11, fontweight="bold", pad=20)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info("Saved ROC and Confusion Matrix to %s", save_path)
    return fig


def sample_benchmark_meta_dataset(
    fuzzy_controller: MamdaniFuzzyController,
    save_path: Optional[str | Path] = None,
) -> dict:
    """
    Evaluates FIS on Rastrigin and Rosenbrock optimization trajectories.
    Sanity checks control surface behaviour.
    """
    def rastrigin(x):
        return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

    def rosenbrock(x):
        return np.sum(100.0 * (x[1:] - x[:-1]**2.0)**2.0 + (1 - x[:-1])**2.0)

    np.random.seed(42)
    dim = 8
    benchmarks = {"rastrigin": rastrigin, "rosenbrock": rosenbrock}
    meta_results = {}

    for name, fn in benchmarks.items():
        bounds = np.array([[-5.12, 5.12]] * dim) if name == "rastrigin" else np.array([[-2.048, 2.048]] * dim)
        P = 20
        T = 30
        pos = np.random.uniform(bounds[:, 0], bounds[:, 1], size=(P, dim))
        sdi_list = []
        w_list = []
        pm_list = []
        for t in range(T):
            mean_j = np.mean(pos, axis=0)
            rng_j = bounds[:, 1] - bounds[:, 0]
            sdi = float(np.mean(np.abs(pos - mean_j) / rng_j))
            nir = float(t / T)
            w, pm = fuzzy_controller.evaluate(sdi, nir)
            sdi_list.append(sdi)
            w_list.append(w)
            pm_list.append(pm)
            # simulate swarm contraction
            pos = pos * 0.95 + np.random.normal(0, 0.05, size=(P, dim))

        meta_results[name] = {"sdi": sdi_list, "w": w_list, "pm": pm_list}

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for idx, (name, res) in enumerate(meta_results.items()):
            ax = axes[idx]
            ax.plot(res["sdi"], label="SDI", color="#1f77b4", lw=2)
            ax.plot(res["w"], label="w", color="#2ca02c", lw=2)
            ax.plot(res["pm"], label="Pm", color="#ff7f0e", lw=2)
            ax.set_title(f"FIS Dynamic Response on {name.capitalize()} Function", fontweight="bold")
            ax.set_xlabel("Iteration")
            ax.legend()
        plt.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info("Saved benchmark meta-dataset plot to %s", save_path)

    return meta_results
