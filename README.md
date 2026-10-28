# F-HGA-PSO: Fuzzy-Guided Hybrid GA-PSO for Cardiovascular Disease Prediction

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A complete, runnable, and reproducible implementation of the research paper:
> **"A Fuzzy-Guided Hybrid Genetic Algorithm and Particle Swarm Optimization (F-HGA-PSO) Framework for Hyperparameter Optimization in Cardiovascular Disease Prediction"**

Includes an end-to-end data harmonization pipeline, leakage-free cross-validation, 8 benchmark optimization methods, pairwise Wilcoxon signed-rank tests, automated diagnostic plotting, unit tests, and an interactive 5-tab Streamlit web application.

---

## 📑 Table of Contents
- [1. Theoretical Architecture](#1-theoretical-architecture)
  - [Mamdani Fuzzy Inference System (FIS)](#mamdani-fuzzy-inference-system-fis)
  - [Swarm Diversity Index (SDI) & Normalized Iteration Ratio (NIR)](#swarm-diversity-index-sdi--normalized-iteration-ratio-nir)
  - [GA Stagnation Injection (SBX + Polynomial Mutation)](#ga-stagnation-injection-sbx--polynomial-mutation)
  - [Fitness Objective Function](#fitness-objective-function)
- [2. Critical Methodological Fix: Leakage-Free Preprocessing](#2-critical-methodological-fix-leakage-free-preprocessing)
- [3. Datasets & Harmonization Pipeline](#3-datasets--harmonization-pipeline)
- [4. Repository Structure](#4-repository-structure)
- [5. Installation & Setup](#5-installation--setup)
- [6. Running Experiments](#6-running-experiments)
- [7. Interactive Streamlit Demo](#7-interactive-streamlit-demo)
- [8. Test Suite](#8-test-suite)
- [9. Deviations & Methodological Enhancements](#9-deviations--methodological-enhancements)
- [10. Clinical Disclaimer & Limitations](#10-clinical-disclaimer--limitations)

---

## 1. Theoretical Architecture

### Mamdani Fuzzy Inference System (FIS)
Standard PSO algorithms suffer from premature convergence due to static or blindly decaying inertia weights. F-HGA-PSO solves this by dynamically adapting the inertia weight $w \in [0.20, 0.90]$ and the Genetic Algorithm mutation probability $P_m \in [0.005, 0.20]$ every generation using a 2-input, 2-output Mamdani Fuzzy Inference System (FIS) with Centre-of-Gravity (Centroid) defuzzification.

#### Inputs:
1. **Swarm Diversity Index (SDI):**
   $$\text{SDI}(t) = \frac{1}{P \cdot d} \sum_{i=1}^P \sum_{j=1}^d \frac{|x_{ij} - \bar{x}_j|}{x_{\max, j} - x_{\min, j}} \in [0, 1]$$
   - Linguistic states: **Low** (trapezoidal), **Medium** (triangular), **High** (trapezoidal).
2. **Normalized Iteration Ratio (NIR):**
   $$\text{NIR}(t) = \frac{t}{T_{\max}} \in [0, 1]$$
   - Linguistic states: **Early** (trapezoidal), **Mid** (triangular), **Late** (trapezoidal).

#### Outputs:
1. **Inertia Weight ($w$):** Low ($\approx 0.25$), Medium ($\approx 0.55$), High ($\approx 0.85$).
2. **Mutation Probability ($P_m$):** Low ($\approx 0.01$), Medium ($\approx 0.08$), High ($\approx 0.15$).

#### The 9 Fuzzy Rules (Table II from Paper):
| Rule | SDI (Diversity) | NIR (Phase) | Inertia Weight ($w$) | Mutation Rate ($P_m$) | Search Intent |
|---|---|---|---|---|---|
| **R1** | Low | Early | High (0.85) | High (0.15) | Intense exploration & diversity revival |
| **R2** | Low | Mid | Medium (0.55) | High (0.15) | Moderate momentum, high mutation injection |
| **R3** | Low | Late | Low (0.25) | Medium (0.08) | Local exploitation with mild perturbation |
| **R4** | Medium | Early | High (0.85) | Medium (0.08) | Balanced broad exploration |
| **R5** | Medium | Mid | Medium (0.55) | Medium (0.08) | Steady-state search progression |
| **R6** | Medium | Late | Low (0.25) | Low (0.01) | Controlled descent into local valley |
| **R7** | High | Early | High (0.85) | Low (0.01) | High momentum across wide dispersion |
| **R8** | High | Mid | Medium (0.55) | Low (0.01) | Condensing swarm toward promising regions |
| **R9** | High | Late | Low (0.25) | Low (0.01) | Fine-tuning near global optimum |

### GA Stagnation Injection (SBX + Polynomial Mutation)
Each particle maintains a counter tracking consecutive generations without personal best improvement:
- If a particle fails to improve for $k = 3$ consecutive generations, it is considered trapped in a local attractor.
- **Simulated Binary Crossover (SBX)** ($\eta_c = 2.0$) is executed between the stagnant particle and the swarm's global best ($gbest$).
- **Polynomial Mutation** ($\eta_m = 20.0$) is applied to the resulting offspring with the dynamically inferred probability $P_m(t)$.
- The particle's position is replaced with the offspring, its velocity randomized within $[ -v_{\max}, v_{\max} ]$, and the stagnation counter reset.

### Fitness Objective Function
To prevent overfitting while maximizing diagnostic discrimination, the objective function minimizes:
$$\text{Fitness}(x) = (1 - \text{AUC}_{\text{val}}) + \lambda \cdot |\text{AUC}_{\text{train}} - \text{AUC}_{\text{val}}|$$
where $\lambda = 0.1$. Evaluation is performed across 5-fold Stratified Cross-Validation. Evaluated configurations are hashed to an exact discrete cache key to eliminate redundant model training.

---

## 2. Critical Methodological Fix: Leakage-Free Preprocessing

> [!IMPORTANT]
> **Data Leakage in Prior Literature:**
> In numerous published biomedical optimization papers, authors inadvertently apply feature scalers (`MinMaxScaler`, `RobustScaler`) and synthetic oversampling (`SMOTE`) to the entire combined dataset **prior** to splitting, or across the full training set before cross-validation. This introduces severe optimistic bias:
> 1. Scaling parameters ($\min, \max, \text{IQR}$) leak information from the validation and test distributions into the training pipeline.
> 2. Generating synthetic minority samples prior to cross-validation splits results in synthetic twins existing simultaneously in training and validation folds.

### Our Leakage-Free Implementation:
1. **Partitioning Before Preprocessing:**
   The harmonized dataset is split into **70% Train, 15% Validation, and 15% Test** partitions using stratified sampling.
2. **Train-Only Scaling:**
   `MinMaxScaler` (Age) and `RobustScaler` (Blood Pressure) are **fitted strictly on the training partition**. Transform is subsequently applied to validation and test partitions.
3. **In-Fold SMOTE:**
   SMOTE is applied **strictly within the training fold of each cross-validation split**. Validation folds and test sets are never oversampled or synthesized.

---

## 3. Datasets & Harmonization Pipeline

Two prominent cardiovascular datasets are ingested and harmonized onto a unified clinical schema:
1. **Kaggle Cardiovascular Disease Dataset** (sulianova, ~70,000 records).
2. **UCI Cleveland Heart Disease Dataset** (303 records, fetched via `ucimlrepo` with offline fallback).

### Canonical Clinical Schema:
- `age`: Normalized to years ($t_{\text{days}} / 365.25$).
- `gender`: Binary (0 = Female, 1 = Male).
- `systolic`: Systolic blood pressure (mmHg).
- `diastolic`: Diastolic blood pressure (mmHg; imputed for Cleveland with indicator flag).
- `cholesterol`: Ordinal 3-bin classification:
  - $1 = \text{Normal } (<200\text{ mg/dL})$
  - $2 = \text{Borderline } (200-239\text{ mg/dL})$
  - $3 = \text{High } (\ge 240\text{ mg/dL})$
- `glucose`: Ordinal 2-bin classification:
  - $1 = \text{Normal } (\le 120\text{ mg/dL})$
  - $2 = \text{Elevated } (> 120\text{ mg/dL})$
- `smoke`: Binary smoking status (0/1; imputed for Cleveland with indicator flag).
- `active`: Binary physical activity status (0/1; imputed for Cleveland with indicator flag).
- `target`: Binary cardiovascular disease indicator ($1 = \text{Disease Present}, 0 = \text{Healthy}$).
- `source`: Dataset origin tag (`kaggle` or `cleveland`).

### Data Quality Filters:
- Deduplication over physiological profiles.
- Physiological plausibility filtering:
  - $60 \le \text{Systolic BP} \le 240\text{ mmHg}$
  - $40 \le \text{Diastolic BP} \le 140\text{ mmHg}$
  - $\text{Systolic BP} > \text{Diastolic BP}$
- **Dynamic Sample Size Reporting:** The raw combined count is $70,303$. Deduplication removes $8,035$ profiles and quality filtering removes $1,334$ implausible BP entries, yielding a final cleaned cohort of **$N = 60,934$** (Prevalence: $51.36\%$).

---

## 4. Repository Structure

```
c:/scoa/
├── data/
│   ├── raw/                       # Raw cardio_train.csv and UCI Cleveland files
│   └── processed/                 # Harmonized cleaned data & train/val/test splits
├── src/
│   ├── __init__.py
│   ├── data.py                    # Harmonization, quality filters, leakage-free preprocessing
│   ├── fitness.py                 # 5-fold CV fitness objective, SMOTE fold isolation, caching
│   ├── fuzzy_controller.py        # Mamdani FIS, 9 rules, MFs, direct & skfuzzy defuzzifiers
│   ├── ga_ops.py                  # Simulated Binary Crossover (SBX) & Polynomial Mutation
│   ├── pso.py                     # Standard PSO with linearly decaying inertia weight
│   ├── fhgapso.py                 # Core F-HGA-PSO and Non-Fuzzy HGA-PSO optimizers
│   ├── baselines.py               # Grid, Random, Optuna TPE, DEAP GA, Default XGBoost
│   ├── evaluate.py                # Test metrics calculation & Wilcoxon signed-rank tests
│   └── plots.py                   # Plotting utilities for MFs, 3D surface, convergence, trajectories
├── scripts/
│   ├── download_data.py           # Ingestion script with dynamic reporting
│   └── run_experiments.py         # Multi-seed CLI benchmark runner with --fast flag
├── tests/
│   ├── test_data.py               # Data harmonization, scaler isolation, fold SMOTE
│   ├── test_fuzzy.py              # SDI [0,1], FIS output bounds, monotonicity
│   ├── test_ga_ops.py             # SBX and Polynomial Mutation bound preservation
│   ├── test_fitness.py            # Evaluation caching and lambda penalty logic
│   └── test_smoke.py              # End-to-end integration smoke test
├── results/                       # Generated CSV tables, models, and plot figures
├── app.py                         # 5-tab interactive Streamlit web application
├── Makefile                       # Convenient command shortcuts
├── requirements.txt               # Pinned reproducible dependencies
├── PLAN.md                        # Architectural design & implementation plan
└── README.md                      # Comprehensive documentation (this file)
```

---

## 5. Installation & Setup

### Prerequisites
- Python 3.11, 3.12, or 3.13 (64-bit)
- PowerShell (Windows) or Bash (Linux / macOS)

### 1. Environment Setup
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate    # Linux / macOS

# Install pinned dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Dataset Ingestion & Harmonization
```powershell
python scripts/download_data.py
```
This automatically locates existing workspace dataset directories (`Kaggle Dataset` and `UCI Cleaveland`), downloads via Kaggle API / `ucimlrepo` if absent, applies quality filters, creates stratified splits, and saves parquet files into `data/processed/`.

---

## 6. Running Experiments

### Fast Verification Mode (`--fast`)
Runs 5 seeds with smaller search budgets for rapid execution:
```powershell
python scripts/run_experiments.py --fast
```

### Full Benchmark Mode (30 Seeds)
Executes the complete paper evaluation across 30 random seeds:
```powershell
python scripts/run_experiments.py --seeds 30
```

### Command Line Flags:
- `--fast`: Enables fast mode with reduced population and generations.
- `--seeds <int>`: Number of random seeds to evaluate (default: 5 in fast mode, 30 in full mode).
- `--subsample <int>`: Number of training samples to subsample for CV search.
- `--n_jobs <int>`: Number of CPU worker threads for model fitting.
- `--output_dir <path>`: Destination folder for output CSVs and plot figures (default: `results`).

### Generated Artifacts in `results/`:
- `metrics_raw.csv`: Per-seed test performance across all 8 methods.
- `metrics_summary.csv`: Aggregated $\text{mean} \pm \text{std}$ table.
- `metrics_table.md`: GitHub Markdown formatted results table.
- `wilcoxon_tests.csv` / `wilcoxon_table.md`: Pairwise Wilcoxon tests ($W$, $p$-value, significance).
- `best_fhgapso_model.json`: Serialized optimal XGBoost model.
- `best_params.json`: Discovered hyperparameter configuration.
- `plots/membership_functions.png`: 2D linguistic membership functions.
- `plots/control_surfaces_3d.png`: 3D Mamdani control surfaces for $w$ and $P_m$.
- `plots/convergence_curves.png`: Validation error trajectories across all optimizers.
- `plots/fhgapso_trajectories.png`: Internal dynamics of SDI, $w(t)$, $P_m(t)$, and GA injections.
- `plots/roc_and_confusion_matrix.png`: Diagnostic discrimination on held-out test set.
- `plots/benchmark_sanity_check.png`: Rastrigin and Rosenbrock benchmark trajectory validation.

---

## 7. Interactive Streamlit Demo

Launch the 5-tab interactive clinical optimization dashboard:
```powershell
streamlit run app.py
```

### Dashboard Features:
1. **📊 Tab 1: Dataset Overview & Preprocessing:**
   - Summary statistics cards ($N=60,934$, Kaggle vs Cleveland counts, prevalence).
   - Data leakage prevention callout box.
   - Interactive Plotly blood pressure and age distribution histograms.
2. **⚡ Tab 2: Live Optimization Engine:**
   - Sliders for Swarm Size ($P$), Max Generations ($T_{\max}$), Stagnation Limit ($k$), and Subsample size.
   - Real-time progress bar with live updating Plotly graphs for Fitness Convergence, SDI trajectory, dynamic $w$ and $P_m$, and GA injection triggers.
   - Live JSON output of optimal hyperparameters found.
3. **📈 Tab 3: Method Comparison:**
   - Benchmark tables comparing all 8 methods on the held-out test set.
   - Pairwise Wilcoxon test significance matrix ($p < 0.05$).
   - Embedded high-resolution convergence and ROC visualizations.
4. **🩺 Tab 4: Patient Cardiovascular Risk Predictor:**
   - Medical intake form (Age, Sex, Systolic/Diastolic BP, Cholesterol, Glucose, Smoking, Activity).
   - Real-time probability estimation gauge (Low < 35%, Moderate 35-65%, High > 65%).
   - Explainable AI: **Local SHAP waterfall/bar attributions** indicating each risk factor's positive or negative push on the patient's individual diagnosis.
5. **🧠 Tab 5: Mamdani Fuzzy Inference Explorer:**
   - Interactive sliders for Swarm Diversity Index (SDI) and Normalized Iteration Ratio (NIR).
   - Real-time gauges displaying inferred Inertia Weight $w$ and Mutation Rate $P_m$.
   - Interactive 3D Plotly control surfaces.
   - Matrix showing which of the 9 fuzzy rules from Table II are active.

---

## 8. Test Suite

Execute the comprehensive test suite:
```powershell
python -m pytest -v
```

### Test Coverage (12 Unit & Integration Tests):
- `test_data.py`:
  - `test_harmonize_and_clean`: Verifies BP plausibility filtering, duplicate removal, and canonical mapping.
  - `test_preprocessor_no_leakage`: Confirms scalers normalize correctly without leaking validation distributions.
  - `test_smote_fold`: Validates that SMOTE balances folds strictly in training.
- `test_fuzzy.py`:
  - `test_sdi_bounds`: Validates SDI produces exactly $0.0$ on identical swarms, $0.5$ on split swarms, and strictly stays in $[0, 1]$.
  - `test_fis_output_bounds`: Confirms $w \in [0.20, 0.90]$ and $P_m \in [0.005, 0.20]$ across boundary conditions.
  - `test_fis_monotonicity`: Verifies that $w$ decreases as NIR advances and $P_m$ decreases as diversity rises.
- `test_ga_ops.py`:
  - `test_sbx_bounds`: Ensures Simulated Binary Crossover never generates offspring outside bounds.
  - `test_polynomial_mutation_bounds`: Verifies Polynomial Mutation respects variable limits.
  - `test_ga_stagnation_injection`: Tests hybrid injection operation and bound adherence.
- `test_fitness.py`:
  - `test_fitness_caching`: Verifies identical hyperparameter vectors hit evaluation cache immediately.
  - `test_overfit_penalty`: Checks that train-val gap penalties properly penalize overfitting models.
- `test_smoke.py`:
  - `test_full_fhgapso_smoke_run`: End-to-end integration test validating a complete F-HGA-PSO optimization run.

---

## 9. Deviations & Methodological Enhancements

| Component | Paper Description | Our Implementation & Enhancement | Rationale |
|---|---|---|---|
| **Data Partitioning** | Hardcoded $N=70,303$ with global scaling | Rigorous deduplication and physiological filtering yields $N=60,934$. Train-only scaling. | Prevents data leakage and ensures models train on valid physiological records. |
| **SMOTE Application** | Applied globally prior to CV | Applied strictly within training folds of cross-validation. | Eliminates data leakage where synthetic twins appear in validation folds. |
| **Defuzzification Engine** | Generic Mamdani FIS | Dual-engine: `scikit-fuzzy` with pure NumPy fallback defuzzifier. | Guarantees numerical determinism, high speed, and immunity to edge singularities. |
| **Evaluation Caching** | Mentioned conceptually | Exact hashable cache key based on rounded discrete hyperparameters. | Eliminates redundant tree boosting fits when particles converge or re-evaluate. |
| **Explainability** | Focus on global metrics | Local patient-level **SHAP TreeExplainer** embedded in clinical demo. | Essential for clinical translation and algorithmic interpretability. |

---

## 10. Clinical Disclaimer & Limitations

> [!CAUTION]
> **Investigational Research Notice:**
> This repository is developed solely for machine learning research and academic benchmarking. It has **NOT** been evaluated in prospective clinical trials, cleared by the FDA or international regulatory bodies, and **MUST NOT** be used as a medical device or diagnostic instrument in human healthcare settings.
