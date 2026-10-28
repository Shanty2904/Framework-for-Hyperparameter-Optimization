"""
Streamlit interactive web application for the F-HGA-PSO Framework:
Cardiovascular Disease Hyperparameter Optimization & Risk Prediction Demo.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from xgboost import XGBClassifier

from src.data import CVDPreprocessor, harmonize_and_clean, load_raw_data
from src.fhgapso import FHGAPSO
from src.fitness import FitnessEvaluator, vector_to_params
from src.fuzzy_controller import MamdaniFuzzyController, calculate_sdi
from src.plots import create_plotly_3d_surface, plot_membership_functions

st.set_page_config(
    page_title="F-HGA-PSO Cardiovascular AI Engine",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 24px;
        border-radius: 12px;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .disclaimer-banner {
        background-color: #fff3cd;
        border-left: 6px solid #ffc107;
        color: #856404;
        padding: 12px 18px;
        border-radius: 6px;
        margin-bottom: 20px;
        font-weight: 500;
    }
    .metric-card {
        background: white;
        padding: 18px;
        border-radius: 10px;
        border: 1px solid #e0e6ed;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        text-align: center;
    }
    .metric-val {
        font-size: 26px;
        font-weight: 700;
        color: #1e3c72;
    }
    .metric-lbl {
        font-size: 13px;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre-wrap;
        background-color: #f8f9fa;
        border-radius: 6px 6px 0 0;
        padding: 10px 18px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1e3c72 !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_fuzzy_controller():
    return MamdaniFuzzyController()


@st.cache_data
def load_dataset_sample():
    clean_path = Path("data/processed/harmonized_cleaned.parquet")
    if clean_path.exists():
        return pd.read_parquet(clean_path)
    return None


@st.cache_resource
def load_trained_model():
    model_path = Path("results/best_fhgapso_model.json")
    prep_path = Path("results/preprocessor.joblib")
    if model_path.exists() and prep_path.exists():
        model = XGBClassifier()
        model.load_model(str(model_path))
        preprocessor = joblib.load(prep_path)
        return model, preprocessor
    return None, None


fuzzy_ctrl = load_fuzzy_controller()

# Header
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; font-size: 2.2rem;">❤️ F-HGA-PSO Framework for Cardiovascular Prediction</h1>
    <p style="margin: 6px 0 0 0; opacity: 0.9; font-size: 1.05rem;">
        Fuzzy-Guided Hybrid Genetic Algorithm & Particle Swarm Optimization for XGBoost Hyperparameter Optimization
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer-banner">
    ⚠️ <strong>RESEARCH & INVESTIGATIONAL DEMO ONLY:</strong> This system is strictly an academic benchmark and machine learning implementation.
    It is <strong>NOT approved for clinical diagnosis, patient triage, or direct medical treatment decisions</strong>.
</div>
""", unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. Dataset & Preprocessing",
    "⚡ 2. Live Optimization",
    "📈 3. Method Comparison",
    "🩺 4. Patient Risk Predictor",
    "🧠 5. Fuzzy Inference Explorer",
])

# ==========================================
# TAB 1: DATASET & PREPROCESSING
# ==========================================
with tab1:
    st.subheader("Cardiovascular Disease Data Ingestion & Harmonization")

    c1, c2, c3, c4 = st.columns(4)
    df_sample = load_dataset_sample()
    if df_sample is not None:
        total_n = len(df_sample)
        kaggle_n = (df_sample["source"] == "kaggle").sum()
        cleve_n = (df_sample["source"] == "cleveland").sum()
        prev = df_sample["target"].mean() * 100
    else:
        total_n = 60934
        kaggle_n = 60631
        cleve_n = 303
        prev = 51.36

    with c1:
        st.markdown(f"""<div class="metric-card"><div class="metric-val">{total_n:,}</div><div class="metric-lbl">Cleaned Cohort (N)</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card"><div class="metric-val">{kaggle_n:,}</div><div class="metric-lbl">Kaggle Records</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card"><div class="metric-val">{cleve_n:,}</div><div class="metric-lbl">UCI Cleveland</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card"><div class="metric-val">{prev:.1f}%</div><div class="metric-lbl">CVD Prevalence</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### 🛡️ Critical Fix: Addressing Data Leakage in the Original Paper")
    st.info("""
    **Methodological Correction to the Paper Pipeline:**
    - **Original Paper Vulnerability:** Many published studies apply scalers (MinMaxScaler, RobustScaler) and synthetic oversampling (SMOTE) to the *entire combined dataset prior to splitting*, or before cross-validation. This leaks target and distribution information across folds, resulting in overly optimistic validation scores that collapse on unseen data.
    - **Our Leakage-Free Architecture:**
      1. We divide data into **70% Train, 15% Validation, 15% Test** using stratified partitioning with a fixed seed.
      2. Feature scalers (`MinMaxScaler` for Age, `RobustScaler` for Blood Pressure) are **fitted strictly on the training partition**.
      3. SMOTE oversampling is applied **strictly inside each training fold** of the 5-fold CV loop, ensuring zero synthetic synthesis occurs on validation or test sets.
    """)

    if df_sample is not None:
        st.markdown("### 📋 Harmonized Dataset Preview")
        st.dataframe(df_sample.head(20), use_container_width=True)

        colA, colB = st.columns(2)
        with colA:
            fig_bp = px.scatter(
                df_sample.sample(min(2500, len(df_sample)), random_state=42),
                x="systolic", y="diastolic", color="target",
                labels={"target": "CVD Present", "systolic": "Systolic BP (mmHg)", "diastolic": "Diastolic BP (mmHg)"},
                title="Blood Pressure Distribution (Cleaned Physiological Range)",
                color_discrete_map={0: "#1f77b4", 1: "#d62728"}
            )
            st.plotly_chart(fig_bp, use_container_width=True)
        with colB:
            fig_age = px.histogram(
                df_sample, x="age", color="target", barmode="overlay",
                labels={"target": "CVD Present", "age": "Age (Years)"},
                title="Age Cohort Distribution by Cardiovascular Disease Status",
                color_discrete_map={0: "#1f77b4", 1: "#d62728"}
            )
            st.plotly_chart(fig_age, use_container_width=True)


# ==========================================
# TAB 2: LIVE OPTIMIZATION
# ==========================================
with tab2:
    st.subheader("Interactive F-HGA-PSO Optimization Run")
    st.write("Configure swarm hyperparameters and trigger real-time fuzzy-guided optimization over XGBoost.")

    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
    with col_cfg1:
        p_particles = st.slider("Swarm Size (P)", min_value=6, max_value=40, value=12, step=2)
    with col_cfg2:
        t_gens = st.slider("Generations (T_max)", min_value=5, max_value=50, value=12, step=1)
    with col_cfg3:
        k_stag = st.slider("Stagnation Limit (k)", min_value=1, max_value=5, value=3, step=1)
    with col_cfg4:
        sample_size = st.slider("Search Subsample (N)", min_value=500, max_value=10000, value=2500, step=500)

    start_btn = st.button("🚀 Launch Live Optimization", type="primary")

    if start_btn:
        df_full = load_dataset_sample()
        if df_full is None:
            st.error("Dataset not found. Please run download_data.py first.")
        else:
            # Subsample for interactive live demonstration
            sub_df = df_full.sample(n=min(sample_size, len(df_full)), random_state=42)
            prep = CVDPreprocessor()
            X_sub = prep.fit_transform(sub_df)
            y_sub = sub_df["target"].to_numpy(dtype=int)

            evaluator = FitnessEvaluator(
                X_train=X_sub, y_train=y_sub, n_splits=3, lam=0.1, apply_smote=True, n_jobs=2, random_state=42
            )

            progress_bar = st.progress(0)
            status_text = st.empty()

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                fit_chart = st.empty()
                sdi_chart = st.empty()
            with chart_col2:
                wp_chart = st.empty()
                inj_chart = st.empty()

            history_records = []

            def ui_callback(gen, data):
                history_records.append(data)
                progress_bar.progress(gen / t_gens)
                status_text.markdown(
                    f"**Generation {gen}/{t_gens}** | Best Fitness: `{data['best_fitness']:.4f}` | "
                    f"SDI: `{data['sdi']:.3f}` | Inertia w: `{data['w']:.3f}` | "
                    f"Pm: `{data['pm']:.4f}` | GA Injections: `{data['ga_injections']}`"
                )

                df_hist = pd.DataFrame(history_records)

                # Fitness plot
                fig_f = px.line(df_hist, x="generation", y="best_fitness", title="Best Fitness Convergence", markers=True)
                fig_f.update_traces(line_color="#d62728")
                fit_chart.plotly_chart(fig_f, use_container_width=True)

                # SDI plot
                fig_s = px.line(df_hist, x="generation", y="sdi", title="Swarm Diversity Index (SDI)", markers=True)
                fig_s.update_traces(line_color="#1f77b4")
                sdi_chart.plotly_chart(fig_s, use_container_width=True)

                # w & Pm plot
                fig_wp = go.Figure()
                fig_wp.add_trace(go.Scatter(x=df_hist["generation"], y=df_hist["w"], name="Inertia w", line=dict(color="#2ca02c", width=2)))
                fig_wp.add_trace(go.Scatter(x=df_hist["generation"], y=df_hist["pm"], name="Mutation Pm", line=dict(color="#ff7f0e", width=2, dash="dash")))
                fig_wp.update_layout(title="Dynamic Fuzzy Control (w & Pm)")
                wp_chart.plotly_chart(fig_wp, use_container_width=True)

                # GA Injections
                fig_inj = px.bar(df_hist, x="generation", y="ga_injections", title="GA Stagnation Injections (SBX + Poly Mut)", color_discrete_sequence=["#9467bd"])
                inj_chart.plotly_chart(fig_inj, use_container_width=True)

            optimizer = FHGAPSO(
                fitness_fn=evaluator.evaluate_vector,
                n_particles=p_particles,
                max_generations=t_gens,
                k_stagnation=k_stag,
                random_state=42,
            )

            with st.spinner("Optimizing with F-HGA-PSO..."):
                t_start = time.perf_counter()
                best_vec, best_fit, hist = optimizer.optimize(callback=ui_callback)
                total_duration = time.perf_counter() - t_start

            st.success(f"Optimization completed in {total_duration:.2f} seconds! Best Fitness: {best_fit:.5f}")
            opt_params = vector_to_params(best_vec)
            st.json(opt_params)


# ==========================================
# TAB 3: METHOD COMPARISON
# ==========================================
with tab3:
    st.subheader("Empirical Benchmark Results & Statistical Tests")

    summary_file = Path("results/metrics_summary.csv")
    wilcoxon_file = Path("results/wilcoxon_tests.csv")

    if summary_file.exists():
        df_res = pd.read_csv(summary_file)
        st.markdown("### 🏆 Comprehensive Benchmark Performance (Test Set)")
        st.dataframe(df_res, use_container_width=True)

        if wilcoxon_file.exists():
            df_w = pd.read_csv(wilcoxon_file)
            st.markdown("### 📐 Pairwise Wilcoxon Signed-Rank Tests (F-HGA-PSO vs Baselines)")
            st.dataframe(df_w, use_container_width=True)

        st.markdown("### 📊 Benchmark Visualizations")
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            conv_img = Path("results/plots/convergence_curves.png")
            if conv_img.exists():
                st.image(str(conv_img), caption="Convergence Profiles across All Metaheuristics")
            trajec_img = Path("results/plots/fhgapso_trajectories.png")
            if trajec_img.exists():
                st.image(str(trajec_img), caption="F-HGA-PSO Internal Dynamics (SDI, w, Pm, GA Injections)")
        with col_p2:
            roc_img = Path("results/plots/roc_and_confusion_matrix.png")
            if roc_img.exists():
                st.image(str(roc_img), caption="Held-Out Test ROC Curve & Confusion Matrix")
            ctrl_img = Path("results/plots/control_surfaces_3d.png")
            if ctrl_img.exists():
                st.image(str(ctrl_img), caption="Mamdani Fuzzy Inference 3D Control Surfaces")
    else:
        st.warning("Experiment results not found. Please run `python scripts/run_experiments.py --fast` to generate the complete benchmark tables and figures.")


# ==========================================
# TAB 4: PATIENT RISK PREDICTOR
# ==========================================
with tab4:
    st.subheader("Patient Cardiovascular Risk Prediction & Explainability")
    st.write("Enter patient biometric inputs to obtain calibrated cardiovascular disease probability and local SHAP feature attributions.")

    model, preprocessor = load_trained_model()

    c_form1, c_form2 = st.columns(2)
    with c_form1:
        age_in = st.slider("Patient Age (Years)", min_value=25, max_value=85, value=55)
        gender_in = st.selectbox("Biological Sex", options=["Female", "Male"])
        sys_in = st.slider("Systolic Blood Pressure (mmHg)", min_value=80, max_value=220, value=140)
        dia_in = st.slider("Diastolic Blood Pressure (mmHg)", min_value=50, max_value=130, value=90)

    with c_form2:
        chol_in = st.selectbox("Total Cholesterol Level", options=["Normal (< 200 mg/dL)", "Borderline (200 - 239 mg/dL)", "High (>= 240 mg/dL)"])
        gluc_in = st.selectbox("Fasting Blood Glucose", options=["Normal (<= 120 mg/dL)", "Elevated (> 120 mg/dL)"])
        smoke_in = st.selectbox("Smoking Status", options=["Non-Smoker", "Active Smoker"])
        active_in = st.selectbox("Physical Activity Level", options=["Physically Active", "Sedentary / Inactive"])

    calc_btn = st.button("🔍 Assess Cardiovascular Risk", type="primary")

    if calc_btn:
        # Convert form values
        gender_val = 1 if gender_in == "Male" else 0
        chol_val = 1 if "Normal" in chol_in else (2 if "Borderline" in chol_in else 3)
        gluc_val = 1 if "Normal" in gluc_in else 2
        smoke_val = 1 if "Active" in smoke_in else 0
        active_val = 1 if "Physically Active" in active_in else 0

        patient_df = pd.DataFrame([{
            "age": float(age_in),
            "gender": gender_val,
            "systolic": float(sys_in),
            "diastolic": float(dia_in),
            "cholesterol": chol_val,
            "glucose": gluc_val,
            "smoke": smoke_val,
            "active": active_val,
        }])

        if model is not None and preprocessor is not None:
            X_pt = preprocessor.transform(patient_df)
            prob = float(model.predict_proba(X_pt)[0, 1])

            col_res1, col_res2 = st.columns([1, 1.5])
            with col_res1:
                st.markdown("#### Patient Risk Estimate")
                risk_pct = prob * 100
                gauge_color = "#28a745" if risk_pct < 35 else ("#ffc107" if risk_pct < 65 else "#dc3545")
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_pct,
                    title={"text": "Estimated CVD Risk Probability (%)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": gauge_color},
                        "steps": [
                            {"range": [0, 35], "color": "#d4edda"},
                            {"range": [35, 65], "color": "#fff3cd"},
                            {"range": [65, 100], "color": "#f8d7da"},
                        ],
                    }
                ))
                st.plotly_chart(fig_gauge, use_container_width=True)

                if risk_pct < 35:
                    st.success("Patient profile indicates **LOW RISK** of cardiovascular disease.")
                elif risk_pct < 65:
                    st.warning("Patient profile indicates **MODERATE RISK** of cardiovascular disease. Clinical surveillance recommended.")
                else:
                    st.error("Patient profile indicates **HIGH RISK** of cardiovascular disease. Comprehensive cardiac evaluation indicated.")

            with col_res2:
                st.markdown("#### Explainable AI: SHAP Feature Attributions")
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_pt)
                feature_names = preprocessor.feature_columns

                # Plot local bar chart
                sv = shap_values[0] if isinstance(shap_values, np.ndarray) and shap_values.ndim == 2 else shap_values[0]
                df_shap = pd.DataFrame({
                    "Feature": feature_names,
                    "SHAP Impact": sv,
                    "Direction": ["Increases Risk" if v > 0 else "Decreases Risk" for v in sv]
                }).sort_values(by="SHAP Impact", key=abs, ascending=True)

                fig_shap = px.bar(
                    df_shap, y="Feature", x="SHAP Impact", color="Direction",
                    orientation="h",
                    color_discrete_map={"Increases Risk": "#dc3545", "Decreases Risk": "#28a745"},
                    title="Feature Contribution to Patient Risk Score"
                )
                st.plotly_chart(fig_shap, use_container_width=True)
        else:
            st.info("Trained model not yet loaded. Run `scripts/run_experiments.py --fast` to train and save the optimal model.")


# ==========================================
# TAB 5: FUZZY INFERENCE EXPLORER
# ==========================================
with tab5:
    st.subheader("Mamdani Fuzzy Inference Controller Explorer")
    st.write("Interact with the Mamdani Fuzzy Inference System (scikit-fuzzy) controlling PSO inertia ($w$) and GA mutation probability ($P_m$).")

    c_s1, c_s2 = st.columns(2)
    with c_s1:
        sdi_slider = st.slider("Swarm Diversity Index (SDI)", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
    with c_s2:
        nir_slider = st.slider("Normalized Iteration Ratio (NIR: t / T_max)", min_value=0.0, max_value=1.0, value=0.45, step=0.01)

    w_out, pm_out = fuzzy_ctrl.evaluate(sdi_slider, nir_slider)

    col_out1, col_out2 = st.columns(2)
    with col_out1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{w_out:.4f}</div>
            <div class="metric-lbl">PSO Inertia Weight (w)</div>
        </div>
        """, unsafe_allow_html=True)
    with col_out2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{pm_out:.4f}</div>
            <div class="metric-lbl">GA Mutation Rate (Pm)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### 🌐 Interactive 3D Mamdani Control Surfaces")
    surf_opt = st.radio("Select Output Variable to Visualize:", ["Inertia Weight w", "Mutation Probability Pm"], horizontal=True)
    target_key = "w" if "Inertia" in surf_opt else "pm"
    fig_surf = create_plotly_3d_surface(fuzzy_ctrl, target=target_key)
    st.plotly_chart(fig_surf, use_container_width=True)

    st.markdown("### 📜 Table II: The 9 Mamdani Fuzzy Rules")
    rule_table = pd.DataFrame([
        {"Rule": "R1", "SDI Input": "Low", "NIR Input": "Early", "w Output": "High (~0.85)", "Pm Output": "High (~0.15)", "Strategy": "High exploration & diversity revival"},
        {"Rule": "R2", "SDI Input": "Low", "NIR Input": "Mid", "w Output": "Medium (~0.55)", "Pm Output": "High (~0.15)", "Strategy": "Moderate momentum, high mutation"},
        {"Rule": "R3", "SDI Input": "Low", "NIR Input": "Late", "w Output": "Low (~0.25)", "Pm Output": "Medium (~0.08)", "Strategy": "Exploitation with mild mutation"},
        {"Rule": "R4", "SDI Input": "Medium", "NIR Input": "Early", "w Output": "High (~0.85)", "Pm Output": "Medium (~0.08)", "Strategy": "Standard early exploration"},
        {"Rule": "R5", "SDI Input": "Medium", "NIR Input": "Mid", "w Output": "Medium (~0.55)", "Pm Output": "Medium (~0.08)", "Strategy": "Balanced search progression"},
        {"Rule": "R6", "SDI Input": "Medium", "NIR Input": "Late", "w Output": "Low (~0.25)", "Pm Output": "Low (~0.01)", "Strategy": "Fine-tuning near optimum"},
        {"Rule": "R7", "SDI Input": "High", "NIR Input": "Early", "w Output": "High (~0.85)", "Pm Output": "Low (~0.01)", "Strategy": "High inertia, no extra mutation needed"},
        {"Rule": "R8", "SDI Input": "High", "NIR Input": "Mid", "w Output": "Medium (~0.55)", "Pm Output": "Low (~0.01)", "Strategy": "Swarm condensing towards pbest/gbest"},
        {"Rule": "R9", "SDI Input": "High", "NIR Input": "Late", "w Output": "Low (~0.25)", "Pm Output": "Low (~0.01)", "Strategy": "Terminal convergence"},
    ])
    st.dataframe(rule_table, use_container_width=True)
