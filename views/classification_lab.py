"""
AlgoPlay - Classification Studios & Point Sandbox
Supports KNN, Logistic Regression, Support Vector Machines (SVM), and Naive Bayes.
Interactive point sandbox, 2D boundaries, 3D Kernel Trick, and step-by-step beginner guidance.
"""

import streamlit as st
import numpy as np
import pandas as pd
from utils.helpers import render_header, render_step_guide, track_algorithm_visit, init_session_state
from preprocessing.data_loader import load_classification_dataset, parse_uploaded_csv
from algorithms.classification import (
    train_knn,
    train_svm,
    train_logistic_regression,
    train_naive_bayes,
)
from visualization.classification_plots import (
    plot_decision_boundary_3b1b,
    plot_knn_ripples,
    plot_svm_margin_ribbon,
    plot_logistic_sigmoid,
    plot_svm_3d_kernel_trick,
    plot_naive_bayes_densities,
)


def render_classification_studio(default_algo: str = "KNN"):
    init_session_state()

    algo_list = [
        "📍 k-Nearest Neighbors (KNN)",
        "📊 Logistic Regression",
        "⚡ Support Vector Machine (SVM)",
        "🎲 Naive Bayes",
    ]

    default_idx = 0
    if "logistic" in default_algo.lower():
        default_idx = 1
    elif "svm" in default_algo.lower() or "support" in default_algo.lower():
        default_idx = 2
    elif "naive" in default_algo.lower() or "bayes" in default_algo.lower():
        default_idx = 3

    algo_choice = st.radio(
        "Choose Classification Model:",
        algo_list,
        index=default_idx,
        horizontal=True,
        key=f"cls_algo_radio_{default_algo}",
    )

    clean_algo_name = algo_choice.split(" ")[1] if " " in algo_choice else algo_choice
    track_algorithm_visit(clean_algo_name)

    if "KNN" in algo_choice:
        badge_text = "Instance-Based Model"
        sub_text = "Place points, drop test probes, and watch expanding distance ripples locate closest voting neighbors."
    elif "Logistic" in algo_choice:
        badge_text = "Probabilistic Model"
        sub_text = "Map linear scores through the S-shaped Sigmoid curve to predict crisp probabilities between 0% and 100%."
    elif "SVM" in algo_choice:
        badge_text = "Maximum Margin Model"
        sub_text = "Find the widest separating road (margin) between classes, powered by Linear, Poly, and 3D RBF Kernels."
    else:
        badge_text = "Bayesian Model"
        sub_text = "Multiply prior beliefs with feature likelihoods using Bayes theorem under the independence assumption."

    render_header(
        title=f"{algo_choice.split(' ')[0]} {algo_choice.split(' ', 1)[1]} Studio",
        subtitle=sub_text,
        badge=badge_text,
    )

    # 1. Canvas / Data Source
    st.markdown("### 🎨 1. Interactive Data Canvas & Point Sandbox")

    data_mode = st.radio(
        "Choose Data Source:",
        ["✏️ Interactive Point Sandbox (Add Your Own Points)", "📁 Built-in Presets", "📤 Upload Custom CSV"],
        horizontal=True,
        key=f"data_mode_{clean_algo_name}",
    )

    if data_mode == "✏️ Interactive Point Sandbox (Add Your Own Points)":
        sandbox_df = st.session_state["custom_classification_points"]

        col1, col2, col3, col4 = st.columns([1.2, 1.2, 1.2, 1.4])
        with col1:
            px = st.number_input("Point X Coordinate:", value=0.5, step=0.5, key="pt_x")
        with col2:
            py = st.number_input("Point Y Coordinate:", value=-0.5, step=0.5, key="pt_y")
        with col3:
            p_cls = st.selectbox("Assign Class:", ["Class 0", "Class 1"], key="pt_cls")
            if st.button("➕ Add Custom Point", type="primary", key="btn_add_pt"):
                new_row = pd.DataFrame({"Feature 1": [px], "Feature 2": [py], "Class": [p_cls]})
                st.session_state["custom_classification_points"] = pd.concat([sandbox_df, new_row], ignore_index=True)
                st.rerun()
        with col4:
            st.write("")
            st.write("")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("💥 Add Outlier", key="btn_add_outl"):
                    outlier_row = pd.DataFrame({"Feature 1": [3.5], "Feature 2": [-3.5], "Class": ["Class 0"]})
                    st.session_state["custom_classification_points"] = pd.concat([sandbox_df, outlier_row], ignore_index=True)
                    st.rerun()
            with b2:
                if st.button("🔄 Reset Canvas", key="btn_rst_canvas"):
                    st.session_state["custom_classification_points"] = pd.DataFrame({
                        "Feature 1": [-2.0, -1.5, -2.2, 1.5, 2.0, 2.5],
                        "Feature 2": [-1.0, -1.8, -0.5, 1.2, 2.1, 1.8],
                        "Class": ["Class 0", "Class 0", "Class 0", "Class 1", "Class 1", "Class 1"],
                    })
                    st.rerun()

        df = st.session_state["custom_classification_points"]
        features = ["Feature 1", "Feature 2"]
        target_col = "Class"

    elif data_mode == "📁 Built-in Presets":
        preset_options = ["Synthetic Linearly Separable", "Synthetic Moons", "Synthetic Concentric Circles", "Iris"]
        ds_name = st.selectbox("Preset Dataset:", preset_options, key="preset_ds_select")
        df, target_col = load_classification_dataset(ds_name)
        features = [c for c in df.columns if c != target_col][:2]

    else:
        uploaded_file = st.file_uploader("Upload CSV File:", type=["csv"], key="csv_upload_cls")
        if uploaded_file is not None:
            df = parse_uploaded_csv(uploaded_file)
            if df is None:
                st.error("Failed to parse uploaded CSV.")
                return
            target_col = st.selectbox("Select Target Column (Class):", df.columns.tolist(), key="target_col_select")
            features = [c for c in df.columns if c != target_col][:2]
        else:
            st.info("Upload a CSV file or switch to the Interactive Point Sandbox above.")
            return

    X_mat = df[features].values
    y_vec = df[target_col].values

    if len(np.unique(y_vec)) < 2:
        st.warning("Please add at least 1 point for both classes to compute a decision boundary.")
        return

    # -------------------------------------------------------------------------
    # 2. SPECIFIC ALGORITHM CONTROLS & VISUALIZATION
    # -------------------------------------------------------------------------
    st.markdown("### 📊 2. Visual Model Space")

    # A) KNN
    if "KNN" in algo_choice:
        c1, c2 = st.columns(2)
        with c1:
            k_val = st.slider("Number of Neighbors (K):", 1, min(15, max(1, len(df))), 3, 2, help="K is how many close friends vote!")
        with c2:
            st.write(f"**Total Samples on Canvas:** `{len(df)}` points")
            st.write(f"**Classes Present:** `{list(np.unique(y_vec))}`")

        res = train_knn(X_mat, y_vec, X_mat, y_vec, n_neighbors=k_val)

        st.markdown("#### 📍 Move the Probe Point: Watch Who Votes!")
        qp_c1, qp_c2 = st.columns(2)
        with qp_c1:
            qx = st.slider(f"Probe {features[0]}:", float(X_mat[:, 0].min() - 0.5), float(X_mat[:, 0].max() + 0.5), float(np.mean(X_mat[:, 0])), 0.1, key="knn_qx")
        with qp_c2:
            qy = st.slider(f"Probe {features[1]}:", float(X_mat[:, 1].min() - 0.5), float(X_mat[:, 1].max() + 0.5), float(np.mean(X_mat[:, 1])), 0.1, key="knn_qy")

        probe_pt = np.array([qx, qy])
        knn_fig = plot_knn_ripples(X_mat, y_vec, res["model"], probe_pt, k_val, feature_names=features)
        st.plotly_chart(knn_fig, use_container_width=True)

        pred_label = res["model"].predict([probe_pt])[0]
        render_step_guide(
            title="How k-Nearest Neighbors (KNN) Decides",
            steps=[
                f"<strong>Step 1 (The Probe):</strong> You placed a probe star at coordinates <code>({qx:.2f}, {qy:.2f})</code>.",
                "<strong>Step 2 (Measuring Distances):</strong> The computer calculates the straight-line distance from your probe to every single point on the screen.",
                f"<strong>Step 3 (The Ripple Circle):</strong> The orange dashed circle expands outward until it captures exactly the <strong>{k_val} closest neighbors</strong>.",
                f"<strong>Step 4 (The Vote):</strong> Those {k_val} neighbors cast their votes. The majority class wins!",
                f"<strong>Final Decision:</strong> Probe classified as <strong>{pred_label}</strong>.",
            ],
        )

    # B) Logistic Regression
    elif "Logistic" in algo_choice:
        c1, c2, c3 = st.columns(3)
        with c1:
            c_reg = st.slider("Regularization Strength (C):", 0.01, 10.0, 1.0, 0.1, help="Higher C means tighter fit.")
        with c2:
            threshold = st.slider("Probability Decision Threshold:", 0.10, 0.90, 0.50, 0.05, help="Points with P(Y=1) >= Threshold become Class 1.")
        with c3:
            st.metric("Samples", f"{len(df)}")

        res = train_logistic_regression(X_mat, y_vec, X_mat, y_vec, C=c_reg, threshold=threshold)

        # 2D Boundary and 1D Sigmoid
        tab1, tab2 = st.tabs(["🗺️ 2D Decision Boundary Space", "📈 1D Sigmoid Probability S-Curve"])
        with tab1:
            fig_boundary = plot_decision_boundary_3b1b(X_mat, y_vec, res["model"], feature_names=features, title="Logistic Regression Linear Separation")
            st.plotly_chart(fig_boundary, use_container_width=True)
        with tab2:
            fig_sig = plot_logistic_sigmoid(X_mat, y_vec, res["model"], feature_name=features[0], threshold=threshold)
            st.plotly_chart(fig_sig, use_container_width=True)

        render_step_guide(
            title="Understanding Logistic Regression",
            steps=[
                "<strong>Step 1 (The Straight Line):</strong> First, the model calculates a linear score: <code>z = w₁·x₁ + w₂·x₂ + b</code>.",
                "<strong>Step 2 (The S-Curve Squeeze):</strong> Because probabilities must be between 0% and 100%, it squeezes that score through the <strong>Sigmoid function</strong>: <code>P = 1 / (1 + e⁻ᶻ)</code>.",
                f"<strong>Step 3 (The Threshold):</strong> You set the threshold to <strong>{threshold:.2f}</strong>. If a point's predicted probability is above {threshold:.2f}, it gets labeled as Class 1!",
                "<strong>Step 4 (Try moving the slider!):</strong> Slide the threshold up or down and watch the vertical cutoff line and boundary shift!",
            ],
        )

    # C) Support Vector Machine (SVM)
    elif "SVM" in algo_choice:
        c1, c2, c3 = st.columns(3)
        with c1:
            kernel_choice = st.selectbox("Kernel Function:", ["linear", "rbf", "poly"], index=1)
        with c2:
            c_val = st.slider("Soft Margin Penalty (C):", 0.1, 10.0, 1.0, 0.2, help="Low C = wide margin with errors. High C = strict narrow margin.")
        with c3:
            gamma_val = st.selectbox("Kernel Gamma:", ["scale", "auto"])

        res = train_svm(X_mat, y_vec, X_mat, y_vec, kernel=kernel_choice, C=c_val, gamma=gamma_val)

        tab1, tab2 = st.tabs(["🛣️ 2D Maximum Margin Ribbon", "✨ 3D Kernel Trick Visualizer"])
        with tab1:
            fig_svm = plot_svm_margin_ribbon(X_mat, y_vec, res["model"], feature_names=features)
            st.plotly_chart(fig_svm, use_container_width=True)
        with tab2:
            st.markdown("##### 🚀 Watch 2D points lift into 3D space to become linearly separable!")
            fig_3d_svm = plot_svm_3d_kernel_trick(X_mat, y_vec, feature_names=features)
            st.plotly_chart(fig_3d_svm, use_container_width=True)

        n_sv = res["n_support"]
        render_step_guide(
            title="Understanding Support Vector Machines (SVM)",
            steps=[
                f"<strong>Step 1 (The Road / Margin):</strong> SVM doesn't just draw any line. It builds the <strong>widest possible road (margin)</strong> separating both groups.",
                f"<strong>Step 2 (The Support Vectors):</strong> Notice the green rings on {n_sv} points? Those are <strong>Support Vectors</strong>. They are the critical pillars holding up the road boundaries!",
                f"<strong>Step 3 (The Kernel Trick):</strong> In 2D, circular or curvy points cannot be cut by a straight line. Click the <em>'3D Kernel Trick Visualizer'</em> tab above to see how SVM lifts points into 3D, where a flat sheet slices them easily!",
                "<strong>Step 4 (The C Parameter):</strong> Adjust <code>C</code>. A smaller C allows a few points to step onto the road to keep the road wide (soft margin). A high C makes the road strict and narrow.",
            ],
        )

    # D) Naive Bayes
    else:
        res = train_naive_bayes(X_mat, y_vec, X_mat, y_vec)
        tab1, tab2 = st.tabs(["🗺️ 2D Decision Space", "🔔 Gaussian Bell Curves (P(X|Class))"])
        with tab1:
            fig_nb = plot_decision_boundary_3b1b(X_mat, y_vec, res["model"], feature_names=features, title="Naive Bayes Decision Regions")
            st.plotly_chart(fig_nb, use_container_width=True)
        with tab2:
            fig_bells = plot_naive_bayes_densities(X_mat, y_vec, feature_names=features)
            st.plotly_chart(fig_bells, use_container_width=True)

        render_step_guide(
            title="Understanding Naive Bayes",
            steps=[
                "<strong>Step 1 (Prior Probability):</strong> How common is each class before looking at any features? <code>P(Class)</code>.",
                f"<strong>Step 2 (The Clues / Likelihood):</strong> Look at the bell curves in Tab 2. If a point has <code>{features[0]} = 2.0</code>, which class's bell curve is taller there?",
                "<strong>Step 3 (Why 'Naive'?):</strong> It naively assumes that each feature is an independent clue and simply multiplies their chances together: <code>P(Class | Features) ∝ P(Class) × P(Feat1 | Class) × P(Feat2 | Class)</code>.",
                "<strong>Step 4 (Prediction):</strong> Whichever class scores the highest combined probability wins!",
            ],
        )


# Export backwards-compatible aliases
render_classification_lab = render_classification_studio
render_knn_studio = render_classification_studio
