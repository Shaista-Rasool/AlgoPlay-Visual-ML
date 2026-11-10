"""
AlgoPlay - Clustering Studio & Point Sandbox (k-Means & DBSCAN)
Allows users to place points, inject outliers, and watch centroids gravitate across iterations.
Step-by-step beginner-friendly guidance like ChatGPT.
"""

import streamlit as st
import numpy as np
import pandas as pd
from utils.helpers import render_header, render_step_guide, track_algorithm_visit, init_session_state
from preprocessing.data_loader import load_clustering_dataset, parse_uploaded_csv
from algorithms.clustering import (
    train_kmeans,
    simulate_kmeans_steps,
    train_dbscan,
)
from visualization.clustering_plots import (
    plot_clusters_2d,
    plot_kmeans_step,
    plot_dbscan_points,
)


def render_clustering_studio(default_mode: str = "k-Means"):
    render_header(
        title="🫧 Clustering Studio & Point Sandbox",
        subtitle="Place points, inject outliers, and watch centroids gravitate across iterations without labels.",
        badge="Unsupervised Models",
    )
    init_session_state()
    track_algorithm_visit("Clustering")

    is_kmeans = ("k-means" in default_mode.lower()) or ("kmeans" in default_mode.lower())
    algo_choice = st.radio(
        "Select Clustering Algorithm:",
        ["k-Means Clustering (Centroid Gravitation)", "DBSCAN (Density & Noise Detection)"],
        index=0 if is_kmeans else 1,
        horizontal=True,
        key=f"clu_algo_radio_{default_mode}",
    )

    st.markdown("### 🎨 1. Interactive Data Canvas & Point Sandbox")

    data_mode = st.radio(
        "Choose Data Source:",
        ["✏️ Interactive Point Sandbox (Add Your Own Points)", "📁 Built-in Presets", "📤 Upload Custom CSV"],
        horizontal=True,
    )

    if data_mode == "✏️ Interactive Point Sandbox (Add Your Own Points)":
        sandbox_df = st.session_state["custom_clustering_points"]

        col1, col2, col3, col4 = st.columns([1.2, 1.2, 1.2, 1.4])
        with col1:
            px = st.number_input("Coordinate X:", value=0.0, step=0.5)
        with col2:
            py = st.number_input("Coordinate Y:", value=0.0, step=0.5)
        with col3:
            st.write("")
            st.write("")
            if st.button("➕ Add Point", type="primary"):
                new_row = pd.DataFrame({"Coordinate X": [px], "Coordinate Y": [py]})
                st.session_state["custom_clustering_points"] = pd.concat([sandbox_df, new_row], ignore_index=True)
                st.rerun()
        with col4:
            st.write("")
            st.write("")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("💥 Add Outlier"):
                    outlier_row = pd.DataFrame({"Coordinate X": [6.0], "Coordinate Y": [-6.0]})
                    st.session_state["custom_clustering_points"] = pd.concat([sandbox_df, outlier_row], ignore_index=True)
                    st.rerun()
            with b2:
                if st.button("🔄 Reset Canvas"):
                    st.session_state["custom_clustering_points"] = pd.DataFrame({
                        "Coordinate X": [-2.0, -1.8, -2.2, 2.5, 2.8, 2.2, 0.0, 0.2],
                        "Coordinate Y": [-1.5, -1.2, -2.0, 2.0, 1.7, 2.4, 0.5, -0.2],
                    })
                    st.rerun()

        df = st.session_state["custom_clustering_points"]
        features = ["Coordinate X", "Coordinate Y"]

    elif data_mode == "📁 Built-in Presets":
        ds_name = st.selectbox("Preset Dataset:", ["Synthetic Blobs", "Synthetic Interleaved Moons", "Synthetic Concentric Circles"])
        df = load_clustering_dataset(ds_name)
        features = df.columns.tolist()[:2]

    else:
        uploaded_file = st.file_uploader("Upload Unsupervised CSV:", type=["csv"])
        if uploaded_file is not None:
            df = parse_uploaded_csv(uploaded_file)
            if df is None:
                st.error("Could not parse CSV.")
                return
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            features = num_cols[:2]
        else:
            st.info("Upload a CSV file or switch to the Interactive Point Sandbox above.")
            return

    # Hyperparameters
    c1, c2 = st.columns(2)
    with c1:
        if "k-Means" in algo_choice:
            k_val = st.slider("Number of Clusters (K):", 2, min(6, max(2, len(df))), 3)
        else:
            eps_val = st.slider("Epsilon Radius (ε):", 0.1, 3.0, 0.6, 0.1)
            min_pts = st.slider("Min Samples:", 2, 10, 3)

    with c2:
        st.write(f"**Total Points on Canvas:** `{len(df)}` points")

    X_mat = df[features].values

    if "k-Means" in algo_choice:
        results = train_kmeans(X_mat, n_clusters=k_val)
        steps_history = simulate_kmeans_steps(X_mat, n_clusters=k_val, max_iter=8)

        st.markdown("### 🎬 Watch the Centroids Gravitate (Step Slider)")
        step_idx = st.slider("Scrub Through Iterations (1 to Final Convergence):", 0, len(steps_history) - 1, len(steps_history) - 1)
        step_fig = plot_kmeans_step(X_mat, steps_history[step_idx], steps_history, feature_names=features)
        st.plotly_chart(step_fig, use_container_width=True)

        st.markdown("### 💬 Step-by-Step Guide: How does k-Means group data without labels?")
        render_step_guide(
            title="Understanding k-Means Clustering",
            steps=[
                f"<strong>Step 1 (The Flags):</strong> We pick <code>K = {k_val}</code> initial leader flags (centroids μ) and place them randomly on the canvas.",
                "<strong>Step 2 (Claiming Points):</strong> Every single data point looks around and joins whichever leader flag is physically closest to it.",
                "<strong>Step 3 (Moving to the Center):</strong> Each leader flag calculates the average position (center of gravity) of all its members, and slides over to that exact spot!",
                "<strong>Step 4 (Repeat until Happy):</strong> The points re-check who is closest, and the leader flags move again. Notice the red dashed migration paths above showing how the flags danced to the center!",
            ],
        )

    else:
        results = train_dbscan(X_mat, eps=eps_val, min_samples=min_pts)
        db_fig = plot_dbscan_points(X_mat, results["labels"], results["point_types"], eps=eps_val, min_samples=min_pts, feature_names=features)
        st.plotly_chart(db_fig, use_container_width=True)

        st.markdown("### 💬 Step-by-Step Guide: How does DBSCAN find clusters and noise?")
        render_step_guide(
            title="Understanding DBSCAN (Density Clustering)",
            steps=[
                f"<strong>Step 1 (The Crowd Search):</strong> DBSCAN draws a circle of radius <code>ε = {eps_val:.2f}</code> around each point.",
                f"<strong>Step 2 (Core Points):</strong> If a point has at least <code>{min_pts} neighbors</code> inside its circle, it becomes a <strong>Core Point</strong> (a crowded party).",
                "<strong>Step 3 (Border Points):</strong> Points that touch a party but don't have enough neighbors themselves become <strong>Border Points</strong>.",
                "<strong>Step 4 (Noise Detection):</strong> Notice the gray <code>'x'</code> markers? Those points are completely isolated and DBSCAN smartly labels them as <strong>Noise Outliers</strong>!",
            ],
        )


# Export alias
render_clustering_lab = render_clustering_studio

