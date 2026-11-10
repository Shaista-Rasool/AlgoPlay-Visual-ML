"""
AlgoPlay - Algorithm Battle Arena
Fair, head-to-head benchmarking of multiple algorithms trained on identical data splits.
"""

import streamlit as st
import numpy as np
import pandas as pd
from utils.helpers import render_header, track_algorithm_visit
from preprocessing.data_loader import load_classification_dataset, load_regression_dataset
from preprocessing.transformers import prepare_supervised_data
from algorithms.classification import (
    train_logistic_regression,
    train_knn,
    train_decision_tree_classifier,
    train_random_forest_classifier,
    train_svm,
    train_naive_bayes,
)
from algorithms.regression import (
    train_linear_regression,
    train_polynomial_regression,
    train_decision_tree_regressor,
    train_random_forest_regressor,
)
from visualization.evaluation_plots import plot_arena_comparison


def _render_champion_banner(winner_name: str, test_score: float, metric_label: str, train_ms: float):
    """Highlights the top performing algorithm in a dark glassmorphic champion card."""
    st.markdown(
        f"""
        <div class="glass-card" style="border-color: rgba(52, 211, 153, 0.45); border-left: 5px solid #34D399; display: flex; align-items: center; justify-content: space-between; margin: 12px 0;">
            <div>
                <span class="mint-chip">🏆 Arena Champion</span>
                <h3 style="margin: 6px 0 2px 0; color: #F8FAFC;">{winner_name}</h3>
                <p style="margin: 0; color: #CBD5E1; font-size: 0.92rem;">Highest unseen generalization performance on identical train/test splits.</p>
            </div>
            <div style="text-align: right;">
                <div style="font-size: 1.65rem; font-weight: 800; color: #34D399;">{test_score:.3f} <span style="font-size: 0.85rem; color: #94A3B8;">{metric_label}</span></div>
                <div style="font-size: 0.82rem; color: #38BDF8;">Fit time: {train_ms:.2f} ms</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_battle_arena():
    render_header(
        title="⚔️ Algorithm Battle Arena",
        subtitle="Benchmark multiple algorithms head-to-head under strictly controlled conditions with identical train/test splits.",
        badge="Performance Benchmark",
    )
    track_algorithm_visit("Battle Arena")

    task_type = st.radio("Select Arena Task Domain:", ["Classification Arena", "Regression Arena"], horizontal=True)

    st.markdown("---")

    if task_type == "Classification Arena":
        st.markdown("### 🎯 Classification Showdown")
        col1, col2 = st.columns([1, 2])

        with col1:
            ds_name = st.selectbox("Benchmark Dataset:", ["Iris", "Breast Cancer", "Wine", "Synthetic Moons", "Synthetic Blobs"])
            df, target_col = load_classification_dataset(ds_name)
            available_algos = [
                "Logistic Regression",
                "K-Nearest Neighbors (KNN)",
                "Decision Tree",
                "Random Forest",
                "Support Vector Machine (SVM)",
                "Naive Bayes",
            ]
            selected_algos = st.multiselect(
                "Select Contenders to Compete (Pick 2 or more):",
                available_algos,
                default=["Logistic Regression", "K-Nearest Neighbors (KNN)", "Random Forest", "Support Vector Machine (SVM)"],
            )

        with col2:
            st.info(f"**Dataset:** `{ds_name}` | **Samples:** `{len(df)}` | **Classes:** `{list(df[target_col].unique())}`")
            features = [c for c in df.columns if c != target_col]

        if len(selected_algos) < 2:
            st.warning("Please select at least 2 algorithms to benchmark.")
            return

        # Prepare unified split
        X_train, X_test, y_train, y_test, _, _ = prepare_supervised_data(
            df, features, target_col, test_size=0.25, random_state=42, stratify=True, scaling_type="StandardScaler"
        )

        arena_results = []

        for algo in selected_algos:
            if algo == "Logistic Regression":
                res = train_logistic_regression(X_train, y_train, X_test, y_test)
            elif algo == "K-Nearest Neighbors (KNN)":
                res = train_knn(X_train, y_train, X_test, y_test, n_neighbors=5)
            elif algo == "Decision Tree":
                res = train_decision_tree_classifier(X_train, y_train, X_test, y_test, max_depth=5)
            elif algo == "Random Forest":
                res = train_random_forest_classifier(X_train, y_train, X_test, y_test, n_estimators=40, max_depth=5)
            elif algo == "Support Vector Machine (SVM)":
                res = train_svm(X_train, y_train, X_test, y_test, kernel="rbf")
            elif algo == "Naive Bayes":
                res = train_naive_bayes(X_train, y_train, X_test, y_test)

            arena_results.append({
                "Algorithm": algo,
                "Train Accuracy": res["train_metrics"]["Accuracy"],
                "Test Accuracy": res["test_metrics"]["Accuracy"],
                "Test Precision": res["test_metrics"]["Precision"],
                "Test Recall": res["test_metrics"]["Recall"],
                "Test F1-Score": res["test_metrics"]["F1"],
                "Training Time (ms)": round(res["train_time_ms"], 2),
                "Generalization Gap": round(abs(res["train_metrics"]["Accuracy"] - res["test_metrics"]["Accuracy"]), 3),
            })

        results_df = pd.DataFrame(arena_results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)

        champ = results_df.iloc[0]
        _render_champion_banner(champ["Algorithm"], champ["Test Accuracy"], "Test Accuracy", champ["Training Time (ms)"])

        st.markdown("#### 🏆 Leaderboard Standings")
        st.dataframe(results_df, use_container_width=True)

        # Plotly comparison
        fig = plot_arena_comparison(
            results_df["Algorithm"].tolist(),
            results_df["Train Accuracy"].tolist(),
            results_df["Test Accuracy"].tolist(),
            results_df["Training Time (ms)"].tolist(),
            metric_label="Accuracy",
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.markdown("### 📈 Regression Showdown")
        col1, col2 = st.columns([1, 2])

        with col1:
            ds_name = st.selectbox("Benchmark Dataset:", ["Synthetic Linear", "Synthetic Polynomial", "Diabetes", "Synthetic Multi-Feature"])
            df, target_col = load_regression_dataset(ds_name)
            available_algos = [
                "Linear Regression",
                "Polynomial Regression (Deg 3)",
                "Decision Tree Regressor",
                "Random Forest Regressor",
            ]
            selected_algos = st.multiselect(
                "Select Contenders to Compete (Pick 2 or more):",
                available_algos,
                default=["Linear Regression", "Polynomial Regression (Deg 3)", "Random Forest Regressor"],
            )

        with col2:
            st.info(f"**Dataset:** `{ds_name}` | **Samples:** `{len(df)}` | **Target:** `{target_col}`")
            features = [c for c in df.columns if c != target_col]

        if len(selected_algos) < 2:
            st.warning("Please select at least 2 algorithms to benchmark.")
            return

        X_train, X_test, y_train, y_test, _, _ = prepare_supervised_data(
            df, features, target_col, test_size=0.25, random_state=42, scaling_type="StandardScaler"
        )

        arena_results = []

        for algo in selected_algos:
            if algo == "Linear Regression":
                res = train_linear_regression(X_train, y_train, X_test, y_test)
            elif "Polynomial" in algo:
                res = train_polynomial_regression(X_train, y_train, X_test, y_test, degree=3)
            elif algo == "Decision Tree Regressor":
                res = train_decision_tree_regressor(X_train, y_train, X_test, y_test, max_depth=4)
            elif algo == "Random Forest Regressor":
                res = train_random_forest_regressor(X_train, y_train, X_test, y_test, n_estimators=40, max_depth=5)

            arena_results.append({
                "Algorithm": algo,
                "Train R²": round(res["train_metrics"]["R2"], 3),
                "Test R²": round(res["test_metrics"]["R2"], 3),
                "Test MAE": round(res["test_metrics"]["MAE"], 3),
                "Test RMSE": round(res["test_metrics"]["RMSE"], 3),
                "Training Time (ms)": round(res["train_time_ms"], 2),
            })

        results_df = pd.DataFrame(arena_results).sort_values("Test R²", ascending=False).reset_index(drop=True)

        champ = results_df.iloc[0]
        _render_champion_banner(champ["Algorithm"], champ["Test R²"], "Test R²", champ["Training Time (ms)"])

        st.markdown("#### 🏆 Leaderboard Standings")
        st.dataframe(results_df, use_container_width=True)

        fig = plot_arena_comparison(
            results_df["Algorithm"].tolist(),
            results_df["Train R²"].tolist(),
            results_df["Test R²"].tolist(),
            results_df["Training Time (ms)"].tolist(),
            metric_label="R² Score",
        )
        st.plotly_chart(fig, use_container_width=True)
