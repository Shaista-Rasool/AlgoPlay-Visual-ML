"""
ML LAB - Model Evaluation Laboratory
In-depth diagnostic laboratory: Confusion Matrices, ROC/AUC, and the Bias-Variance Tradeoff curve.
"""

import streamlit as st
import numpy as np
import pandas as pd
from utils.helpers import render_header, track_algorithm_visit
from preprocessing.data_loader import load_classification_dataset, load_regression_dataset
from preprocessing.transformers import prepare_supervised_data
from algorithms.classification import train_logistic_regression
from algorithms.regression import train_polynomial_regression
from visualization.evaluation_plots import (
    plot_confusion_matrix_annotated,
    plot_roc_curve,
    plot_generalization_curve,
)


def render_evaluation_lab():
    render_header(
        title="📊 Model Evaluation Studio",
        subtitle="Master the diagnostics: dissect confusion matrices, evaluate sensitivity vs specificity on ROC curves, and diagnose the Bias-Variance tradeoff.",
        badge="Model Diagnostics",
    )
    track_algorithm_visit("Model Evaluation")

    eval_tab1, eval_tab2 = st.tabs(["🎯 Classification Diagnostics (Confusion Matrix & ROC)", "📈 Generalization & Overfitting/Underfitting Curve"])

    # TAB 1: CLASSIFICATION DIAGNOSTICS
    with eval_tab1:
        st.markdown("### 🔍 Classification Metrics & Threshold Tuning")
        st.markdown(
            """
            In binary classification, models output a continuous probability $P(Y=1|X) \\in [0, 1]$. 
            The **classification threshold** decides where to draw the line between positive and negative predictions.
            Move the slider below to observe how the **Confusion Matrix, True Positives (TP), and False Positives (FP)** shift in real time!
            """
        )

        col1, col2 = st.columns([1, 2])
        with col1:
            ds_choice = st.selectbox("Select Diagnostic Dataset:", ["Breast Cancer", "Synthetic Moons"], index=0)
            df, target_col = load_classification_dataset(ds_choice)
            features = [c for c in df.columns if c != target_col]

            threshold = st.slider("Classification Probability Threshold (T):", 0.05, 0.95, 0.50, 0.05)

            # Fit logistic regression
            X_train, X_test, y_train, y_test, _, _ = prepare_supervised_data(
                df, features, target_col, test_size=0.30, random_state=42, stratify=True, scaling_type="StandardScaler"
            )
            res = train_logistic_regression(X_train, y_train, X_test, y_test, threshold=threshold)
            metrics = res["test_metrics"]

            st.markdown("#### 📘 Metrics Glossary")
            st.markdown(
                f"""
                - **Accuracy:** `{(metrics['Accuracy']*100):.1f}%` $\\frac{{TP + TN}}{{Total}}$
                - **Precision:** `{metrics['Precision']:.3f}` $\\frac{{TP}}{{TP + FP}}$ (Avoid false alarms)
                - **Recall / Sensitivity:** `{metrics['Recall']:.3f}` $\\frac{{TP}}{{TP + FN}}$ (Catch all positives)
                - **F1-Score:** `{metrics['F1']:.3f}` Harmonic mean of Precision & Recall
                """
            )

        with col2:
            st.markdown("#### Live Confusion Matrix")
            classes_str = [str(c) for c in metrics["Classes"]]
            cm_fig = plot_confusion_matrix_annotated(metrics["Confusion_Matrix"], classes_str)
            st.plotly_chart(cm_fig, use_container_width=True)

            if metrics.get("ROC_Data") is not None and metrics.get("AUC") is not None:
                roc_fig = plot_roc_curve(metrics["ROC_Data"], metrics["AUC"], current_threshold=threshold)
                st.plotly_chart(roc_fig, use_container_width=True)

    # TAB 2: GENERALIZATION & OVERFITTING
    with eval_tab2:
        st.markdown("### ⚖️ Generalization & The Bias-Variance Tradeoff")
        st.markdown(
            """
            As model complexity increases, training error drops monotonically toward zero. 
            However, test error initially drops (reducing bias) before rebounding upward (increasing variance / overfitting).
            """
        )

        noise_level = st.slider("Data Noise Level (Sigma):", 0.5, 4.0, 2.0, 0.5)
        df_poly, target_poly = load_regression_dataset("Synthetic Polynomial", n_samples=120, noise=noise_level)
        X_poly_train, X_poly_test, y_poly_train, y_poly_test, _, _ = prepare_supervised_data(
            df_poly, ["Feature (X)"], target_poly, test_size=0.30, random_state=42, scaling_type="StandardScaler"
        )

        degrees = list(range(1, 11))
        train_r2_scores = []
        test_r2_scores = []

        for d in degrees:
            r = train_polynomial_regression(X_poly_train, y_poly_train, X_poly_test, y_poly_test, degree=d)
            # Clip negative R2 to -1 for clean visualization
            train_r2_scores.append(max(-1.0, r["train_metrics"]["R2"]))
            test_r2_scores.append(max(-1.0, r["test_metrics"]["R2"]))

        gen_fig = plot_generalization_curve(
            complexity_values=degrees,
            train_scores=train_r2_scores,
            test_scores=test_r2_scores,
            param_name="Polynomial Degree (Model Complexity)",
            metric_name="R² Score",
        )
        st.plotly_chart(gen_fig, use_container_width=True)

        st.markdown(
            """
            - **Left Region (Degrees 1–2): Underfitting (High Bias)** — The model is too simple to capture the underlying pattern. Both training and testing scores are low.
            - **Middle Region (Degrees 3–4): Optimal Generalization** — The model captures the underlying polynomial function while ignoring stochastic noise. Test score peaks!
            - **Right Region (Degrees 7–10): Overfitting (High Variance)** — Training score approaches 1.0, but the test score plummets as the curve oscillates wildly.
            """
        )
