"""
AlgoPlay - Linear Regression Studio & Point Sandbox
Allows users to add custom points, inject outliers, visualize OLS error squares,
and observe gradient descent cost landscapes in real-time.
"""

import streamlit as st
import numpy as np
import pandas as pd
from utils.helpers import render_header, render_step_guide, track_algorithm_visit, init_session_state
from preprocessing.data_loader import load_regression_dataset, parse_uploaded_csv
from algorithms.regression import (
    train_linear_regression,
    train_polynomial_regression,
)
from visualization.regression_plots import (
    plot_regression_3b1b,
    plot_cost_function_valley,
    plot_3d_regression_surface,
)


def render_regression_studio():
    render_header(
        title="📈 Linear Regression Studio",
        subtitle="Place points, inject outliers, and watch the line bend to minimize physical squared error areas.",
        badge="Continuous Models",
    )
    init_session_state()
    track_algorithm_visit("Linear Regression")

    st.markdown("### 🎨 1. Interactive Data Canvas & Point Sandbox")

    data_mode = st.radio(
        "Choose Data Source:",
        ["✏️ Interactive Point Sandbox (Add Your Own Points)", "📁 Built-in Presets", "📤 Upload Custom CSV"],
        horizontal=True,
    )

    if data_mode == "✏️ Interactive Point Sandbox (Add Your Own Points)":
        sandbox_df = st.session_state["custom_regression_points"]

        sb_col1, sb_col2, sb_col3, sb_col4 = st.columns([1.2, 1.2, 1.2, 1.4])
        with sb_col1:
            new_x = st.number_input("Point X Coordinate:", value=2.5, step=0.5)
        with sb_col2:
            new_y = st.number_input("Point Y Coordinate:", value=5.0, step=0.5)
        with sb_col3:
            st.write("")
            st.write("")
            if st.button("➕ Add Custom Point", type="primary"):
                new_row = pd.DataFrame({"Feature (X)": [new_x], "Target (Y)": [new_y]})
                st.session_state["custom_regression_points"] = pd.concat([sandbox_df, new_row], ignore_index=True)
                st.rerun()

        with sb_col4:
            st.write("")
            st.write("")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("💥 Add Outlier"):
                    outlier_row = pd.DataFrame({"Feature (X)": [2.5], "Target (Y)": [-12.0]})
                    st.session_state["custom_regression_points"] = pd.concat([sandbox_df, outlier_row], ignore_index=True)
                    st.rerun()
            with b2:
                if st.button("🔄 Reset Canvas"):
                    st.session_state["custom_regression_points"] = pd.DataFrame({
                        "Feature (X)": [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
                        "Target (Y)": [-5.5, -3.8, -1.9, 0.2, 2.4, 4.1, 6.2],
                    })
                    st.rerun()

        df = st.session_state["custom_regression_points"]
        target_col = "Target (Y)"
        feature_col = "Feature (X)"

    elif data_mode == "📁 Built-in Presets":
        ds_name = st.selectbox("Preset Dataset:", ["Synthetic Linear", "Synthetic Polynomial", "Diabetes"])
        df, target_col = load_regression_dataset(ds_name)
        feature_col = [c for c in df.columns if c != target_col][0]

    else:
        uploaded_file = st.file_uploader("Upload CSV File:", type=["csv"])
        if uploaded_file is not None:
            df = parse_uploaded_csv(uploaded_file)
            if df is None:
                st.error("Failed to parse uploaded CSV.")
                return
            target_col = st.selectbox("Select Target Column (Y):", df.columns.tolist())
            feature_col = [c for c in df.columns if c != target_col][0]
        else:
            st.info("Upload a CSV file or switch to the Interactive Point Sandbox above.")
            return

    # Visual toggles
    c1, c2, c3 = st.columns(3)
    with c1:
        model_type = st.selectbox("Fit Type:", ["Straight Best-Fit Line (Linear)", "Curved Line (Polynomial Degree 2)", "Curved Line (Polynomial Degree 3)"])
    with c2:
        show_squares = st.checkbox("🟦 Show Squared Error Area Boxes (e²)", value=True)
        show_res = st.checkbox("🔴 Show Residual Drop-Lines", value=True)
    with c3:
        st.write(f"**Total Points on Canvas:** `{len(df)}`")

    X_mat = df[[feature_col]].values
    y_vec = df[target_col].values

    # Train
    if "Linear" in model_type:
        res = train_linear_regression(X_mat, y_vec, X_mat, y_vec)
    elif "Degree 2" in model_type:
        res = train_polynomial_regression(X_mat, y_vec, X_mat, y_vec, degree=2)
    else:
        res = train_polynomial_regression(X_mat, y_vec, X_mat, y_vec, degree=3)

    # Plot
    plot_fig = plot_regression_3b1b(
        X_mat,
        y_vec,
        res["model"],
        feature_name=feature_col,
        target_name=target_col,
        title="Interactive Fit & Squared Error Areas",
        show_error_squares=show_squares,
        show_residuals=show_res,
    )
    st.plotly_chart(plot_fig, use_container_width=True)

    # Metrics
    m1, m2, m3 = st.columns(3)
    m = res["train_metrics"]
    with m1:
        st.metric("R² Score (Accuracy of Line)", f"{m['R2']:.3f}")
    with m2:
        st.metric("Mean Squared Error (Total Area of Boxes)", f"{m['MSE']:.3f}")
    with m3:
        st.metric("Average Absolute Error (Distance)", f"{m['MAE']:.3f}")

    # 💬 Step-by-Step Beginner Guide (Like ChatGPT for beginners)
    st.markdown("### 💬 Step-by-Step Guide: Why does the line sit here?")
    render_step_guide(
        title="Understanding Linear Regression",
        steps=[
            "<strong>Step 1 (The Goal):</strong> We want to draw a line that passes as close to all dots as possible.",
            "<strong>Step 2 (The Errors):</strong> The red vertical dotted lines show how much the line missed each dot. That difference is called the <em>residual</em> (error).",
            "<strong>Step 3 (The Square Boxes):</strong> If you check the box above, notice the pink squares attached to each point. The area of each square is <code>error × error</code>.",
            "<strong>Step 4 (Why this exact position?):</strong> The mathematical algorithm rotates and slides the line until the <strong>combined total area of all those pink squares is as tiny as possible</strong>!",
            "<strong>Step 5 (Try this experiment!):</strong> Click <em>'Add Outlier'</em> above. Notice how the line immediately tilts toward the outlier? That happens because the outlier created a giant square box, and the line had to move to shrink it!",
        ],
    )

    # Gradient Descent Cost Valley
    if "Linear" in model_type and len(res.get("coef", [])) > 0:
        opt_slope = float(res["coef"][0])
        st.markdown("---")
        st.markdown("### 🏔️ 3D Cost Valley: Watch the Ball Roll to the Minimum")
        st.markdown("Adjust the weight slider below to see how changing the slope moves the loss up or down the valley:")
        slider_slope = st.slider("Adjust Slope (w):", opt_slope - 3.0, opt_slope + 3.0, opt_slope, 0.1)
        valley_fig = plot_cost_function_valley(slider_slope, opt_slope)
        st.plotly_chart(valley_fig, use_container_width=True)


# Export alias for backwards-compatibility
render_regression_lab = render_regression_studio

