"""
ML LAB - Algorithm X-Ray
Interactive step-by-step mathematical dissection exposing internal algorithmic mechanics.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from utils.helpers import render_header, track_algorithm_visit
from algorithms.educational_steps import (
    run_knn_xray,
    run_decision_tree_xray,
    run_kmeans_xray,
    run_linear_regression_xray,
)


def render_algorithm_xray():
    render_header(
        title="🔍 Algorithm X-Ray",
        subtitle="Step inside the mathematical engine. Observe how algorithms calculate distances, split nodes, move centroids, and derive closed-form solutions.",
        badge="Deep-Dive Educational Engine",
    )

    algo_xray = st.selectbox(
        "🔬 Select Algorithm to Dissect:",
        [
            "K-Nearest Neighbors (KNN) Arithmetic Walkthrough",
            "Decision Tree Node Splitting & Information Gain",
            "K-Means Centroid Recalculation Stepper",
            "Ordinary Least Squares (OLS) Closed-Form Derivation",
        ],
        index=0,
    )
    track_algorithm_visit(f"X-Ray: {algo_xray.split(' ')[0]}")

    st.markdown("---")

    # -------------------------------------------------------------------------
    # 1. KNN X-RAY
    # -------------------------------------------------------------------------
    if "K-Nearest Neighbors" in algo_xray:
        st.markdown("### 🎯 KNN Step-by-Step Distance & Voting Engine")
        st.markdown(
            """
            In this interactive demonstration, we place a query point in a small 8-sample 2D space. 
            Observe how the computer computes distance to **every single sample**, sorts them, picks the top $K$, and conducts a majority vote.
            """
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            qx = st.slider("Query Point X-Coordinate:", 0.0, 8.0, 3.2, 0.2)
        with col2:
            qy = st.slider("Query Point Y-Coordinate:", 0.0, 8.0, 3.8, 0.2)
        with col3:
            k_val = st.slider("Neighbors (K):", 1, 7, 3, 2)
            metric_type = st.selectbox("Distance Formula:", ["Euclidean", "Manhattan"])

        xray_res = run_knn_xray(qx, qy, k=k_val, metric=metric_type)

        # 4 Discrete Educational Steps
        step1, step2, step3, step4 = st.tabs([
            "Step 1: Distance Calculation Table",
            "Step 2: Sorted Distance Ranking",
            "Step 3: Top-K Neighborhood Selection",
            "Step 4: Majority Voting & Posterior Probability",
        ])

        with step1:
            st.markdown(f"#### Step 1: Compute {metric_type} Distance to Every Training Sample")
            if metric_type == "Euclidean":
                st.latex(r"d(\mathbf{q}, \mathbf{p}_i) = \sqrt{(q_x - p_{ix})^2 + (q_y - p_{iy})^2}")
            else:
                st.latex(r"d(\mathbf{q}, \mathbf{p}_i) = |q_x - p_{ix}| + |q_y - p_{iy}|")
            st.dataframe(xray_res["all_distances_table"][["Sample ID", "Coordinate (X, Y)", "True Class", "Distance Formula", "Distance"]], use_container_width=True)

        with step2:
            st.markdown("#### Step 2: Sort Distances in Ascending Order")
            st.dataframe(xray_res["all_distances_table"][["Rank", "Sample ID", "Coordinate (X, Y)", "True Class", "Distance"]], use_container_width=True)

        with step3:
            st.markdown(f"#### Step 3: Select Top K = {k_val} Nearest Neighbors")
            st.dataframe(xray_res["top_k_table"][["Rank", "Sample ID", "Coordinate (X, Y)", "True Class", "Distance"]], use_container_width=True)

        with step4:
            st.markdown("#### Step 4: Majority Voting Consensus")
            v_col1, v_col2 = st.columns(2)
            with v_col1:
                st.markdown("**Vote Tally Across Selected Neighbors:**")
                for cls_name, votes in xray_res["vote_counts"].items():
                    pct = (votes / k_val) * 100
                    st.write(f"- **{cls_name}:** `{votes}` / `{k_val}` votes ({pct:.1f}%)")
            with v_col2:
                st.success(f"🏆 **Predicted Class:** `{xray_res['predicted_class']}` (Confidence: `{xray_res['confidence']:.1f}%`)")

    # -------------------------------------------------------------------------
    # 2. DECISION TREE X-RAY
    # -------------------------------------------------------------------------
    elif "Decision Tree" in algo_xray:
        st.markdown("### 🌲 Decision Tree Impurity & Split Evaluation Engine")
        st.markdown(
            """
            How does a Decision Tree decide where to place its first cut?
            It tests every feature and every potential threshold, computes the **Impurity** of the resulting subsets, 
            and picks the split that yields the maximum **Information Gain**.
            """
        )

        crit = st.selectbox("Impurity Metric:", ["gini", "entropy"])
        dt_res = run_decision_tree_xray(criterion=crit)

        st.markdown(f"**Parent Node Impurity ({crit.capitalize()}):** `{dt_res['parent_impurity']:.4f}` across 10 samples (3 Fail, 7 Pass).")

        t1, t2, t3 = st.tabs(["Candidate Splits Evaluation", "Best Split Selection", "Data Table"])
        with t1:
            st.markdown("#### All Evaluated Candidate Splits Ranked by Information Gain:")
            st.dataframe(dt_res["split_table"], use_container_width=True)
        with t2:
            best = dt_res["best_split"]
            st.success(
                f"🌟 **Optimal Root Split Chosen:** Feature **`{best['Feature']}`** at threshold **`<= {best['Threshold']}`**\n\n"
                f"- Left Child Samples: `{best['Left Count (<=)']}` (Impurity: `{best['Left Impurity']}`)\n"
                f"- Right Child Samples: `{best['Right Count (>)']}` (Impurity: `{best['Right Impurity']}`)\n"
                f"- **Information Gain:** `+{best['Information Gain']}`"
            )
        with t3:
            st.dataframe(dt_res["dataset"], use_container_width=True)

    # -------------------------------------------------------------------------
    # 3. K-MEANS X-RAY
    # -------------------------------------------------------------------------
    elif "K-Means" in algo_xray:
        st.markdown("### 🫧 K-Means Centroid Recalculation Stepper")
        st.markdown(
            """
            Examine how centroids migrate from their initial positions to cluster centers in a single iteration.
            """
        )

        k_choice = st.radio("Number of Clusters (K):", [2, 3], horizontal=True)
        km_res = run_kmeans_xray(initial_k=k_choice)

        t1, t2 = st.tabs(["Step 1 & 2: Distance Matrix & Assignments", "Step 3: New Centroid Coordinates"])
        with t1:
            st.markdown("#### Point-to-Centroid Distance Matrix & Minimal Distance Assignment:")
            st.dataframe(km_res["dist_table"], use_container_width=True)
        with t2:
            st.markdown("#### Recomputing Centroids via Arithmetic Mean of Assigned Points:")
            st.dataframe(km_res["recompute_table"], use_container_width=True)

    # -------------------------------------------------------------------------
    # 4. OLS LINEAR REGRESSION X-RAY
    # -------------------------------------------------------------------------
    elif "Ordinary Least Squares" in algo_xray:
        st.markdown("### 📐 Ordinary Least Squares (OLS) Step-by-Step Closed-Form")
        st.markdown(
            """
            How are the slope $m$ and intercept $c$ calculated without guesswork?
            Using the closed-form normal equations derived from setting the partial derivatives of the Residual Sum of Squares (RSS) to zero!
            """
        )

        ols_res = run_linear_regression_xray()

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Sample Mean x̄", f"{ols_res['x_mean']:.2f}")
        with c2:
            st.metric("Sample Mean ȳ", f"{ols_res['y_mean']:.2f}")
        with c3:
            st.metric("Slope m (SS_xy / SS_xx)", f"{ols_res['slope_m']:.4f}")
        with c4:
            st.metric("Intercept c (ȳ - m·x̄)", f"{ols_res['intercept_c']:.4f}")

        st.markdown("#### Full Stepwise Derivation Table:")
        st.dataframe(ols_res["table"], use_container_width=True)

        st.info(
            f"📐 **Final Analytical OLS Solution:** `ŷ = {ols_res['slope_m']:.4f}·x + {ols_res['intercept_c']:.4f}` | "
            f"Total RSS: `{ols_res['rss']:.4f}` | R² Score: `{ols_res['r2']:.4f}`"
        )
