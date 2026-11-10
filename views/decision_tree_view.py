"""
AlgoPlay - Animated Decision Tree Studio (Dual Mode: Classification & Regression)
Features:
1. Smart Auto-Detection of Classification vs Regression from CSVs, Presets, or Custom Points
2. Root Node Calculation Showcase (Candidate Splits Competition)
3. Animated Node-by-Node Tree Growth + Synchronized Data Partition Slicing
4. Step-by-Step Node Calculation & Condition Check Inspector
5. Live Overfitting / Underfitting Doctor with Complexity Curve & 1-Click Solutions
"""

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from utils.helpers import render_header, render_step_guide, track_algorithm_visit, init_session_state
from preprocessing.data_loader import load_classification_dataset, load_regression_dataset, parse_uploaded_csv
from algorithms.tree_step_engine import (
    compute_root_candidates,
    extract_tree_steps,
    diagnose_tree_fit,
)
from visualization.tree_plots import (
    plot_root_candidate_splits,
    plot_animated_tree_and_partition,
    plot_tree_snapshot_at_step,
    plot_fit_diagnosis_curve,
)


def _init_dt_controls():
    """Initializes Decision Tree widget defaults and applies any pending 1-click fixes safely."""
    defaults = {"dt_max_depth": 3, "dt_min_samples_leaf": 1, "dt_ccp_alpha": 0.0, "dt_step_idx": 1}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    pending = st.session_state.pop("dt_pending_fix", None)
    if pending:
        st.session_state["dt_max_depth"] = int(pending["max_depth"])
        st.session_state["dt_min_samples_leaf"] = int(pending["min_samples_leaf"])
        st.session_state["dt_ccp_alpha"] = float(pending["ccp_alpha"])


def render_decision_tree_studio():
    init_session_state()
    _init_dt_controls()
    track_algorithm_visit("Decision Tree")

    render_header(
        title="🌲 Decision Tree Studio (Animated & Step-by-Step)",
        subtitle="See how the Root Node is calculated, watch the tree grow node-by-node, and catch Overfitting/Underfitting live.",
        badge="Tree-Based Models",
    )

    # -------------------------------------------------------------------------
    # 1. DATA SELECTION & SMART AUTO-DETECTION
    # -------------------------------------------------------------------------
    st.markdown("### 📂 1. Choose Data, Add Points, or Upload CSV")

    col_src, col_mode = st.columns([1.2, 1.2])
    with col_src:
        data_src = st.radio(
            "Dataset Source:",
            ["📁 Built-in Presets", "✏️ Interactive Point Sandbox", "📤 Upload Custom CSV"],
            horizontal=True,
            key="dt_src_radio",
        )
    with col_mode:
        task_preference = st.radio(
            "Tree Mode:",
            ["🤖 Smart Auto-Detect", "🌲 Force Classification", "📈 Force Regression"],
            horizontal=True,
            key="dt_task_pref",
        )

    if data_src == "📁 Built-in Presets":
        preset_type = st.selectbox(
            "Select Preset Dataset:",
            [
                "Classification: Synthetic Moons (Great for Splits & Overfitting!)",
                "Classification: Iris Flowers",
                "Regression: Synthetic Curve (Polynomial)",
                "Regression: Diabetes Progression",
            ],
            key="dt_preset_select",
        )
        if "Moons" in preset_type:
            df, target_col = load_classification_dataset("Synthetic Moons", n_samples=160, noise=0.28)
        elif "Iris" in preset_type:
            df, target_col = load_classification_dataset("Iris")
        elif "Polynomial" in preset_type:
            df, target_col = load_regression_dataset("Synthetic Polynomial", n_samples=120, noise=1.6)
        else:
            df, target_col = load_regression_dataset("Diabetes")

    elif data_src == "✏️ Interactive Point Sandbox":
        st.markdown("##### ✏️ Add custom points or inject noisy outliers to watch tree cuts shift live:")
        default_sb = pd.DataFrame({
            "Feature 1": [-2.5, -2.0, -1.2, -0.8, 0.2, 1.2, 1.8, 2.5, 3.0, 3.5],
            "Feature 2": [-1.8, -0.5, -1.2, 0.4, -0.3, 1.5, 2.2, 1.2, 2.8, 2.0],
            "Target": ["Class 0", "Class 0", "Class 0", "Class 0", "Class 0", "Class 1", "Class 1", "Class 1", "Class 1", "Class 1"],
        })
        if "custom_dt_points" not in st.session_state:
            st.session_state["custom_dt_points"] = default_sb.copy()

        sandbox_df = st.session_state["custom_dt_points"]
        sb_c1, sb_c2, sb_c3, sb_c4 = st.columns([1.1, 1.1, 1.1, 1.5])
        with sb_c1:
            nx = st.number_input("Feature 1 (X):", value=1.5, step=0.5, key="dt_nx")
        with sb_c2:
            ny = st.number_input("Feature 2 (Y):", value=-1.0, step=0.5, key="dt_ny")
        with sb_c3:
            nt = st.selectbox("Class:", ["Class 0", "Class 1"], key="dt_nt")
            if st.button("➕ Add Point", type="primary", key="btn_dt_add_pt"):
                new_row = pd.DataFrame({"Feature 1": [nx], "Feature 2": [ny], "Target": [nt]})
                st.session_state["custom_dt_points"] = pd.concat([sandbox_df, new_row], ignore_index=True)
                st.rerun()
        with sb_c4:
            st.write("")
            st.write("")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("💥 Add Noisy Outlier", key="btn_dt_outlier"):
                    # Put a Class 0 point right inside Class 1 territory to trigger overfitting at high depth!
                    out_row = pd.DataFrame({"Feature 1": [2.2], "Feature 2": [2.0], "Target": ["Class 0"]})
                    st.session_state["custom_dt_points"] = pd.concat([sandbox_df, out_row], ignore_index=True)
                    st.rerun()
            with b2:
                if st.button("🔄 Reset", key="btn_dt_rst"):
                    st.session_state["custom_dt_points"] = default_sb.copy()
                    st.rerun()

        df = st.session_state["custom_dt_points"]
        target_col = "Target"

    else:
        uploaded_file = st.file_uploader("Upload CSV File:", type=["csv"], key="dt_csv_uploader")
        if uploaded_file is not None:
            df = parse_uploaded_csv(uploaded_file)
            if df is None:
                st.error("Could not parse uploaded CSV.")
                return
            target_col = st.selectbox(
                "Select Target Column to Predict:",
                df.columns.tolist(),
                index=len(df.columns) - 1,
                key="dt_target_select",
            )
        else:
            st.info("Upload a CSV file or use Built-in Presets / Interactive Point Sandbox above.")
            return

    # Safe Smart Auto-Detection (StringDtype-safe!)
    target_series = df[target_col].dropna()
    is_numeric = bool(pd.api.types.is_numeric_dtype(target_series))
    unique_count = int(target_series.nunique())

    if not is_numeric or unique_count <= 10:
        detected_mode = "Classification"
        sample_cats = list(target_series.unique()[:4])
        detected_reason = f"Target '{target_col}' has {unique_count} distinct categories ({sample_cats})."
    else:
        detected_mode = "Regression"
        detected_reason = (
            f"Target '{target_col}' has continuous numbers from {float(target_series.min()):.2f} to {float(target_series.max()):.2f}."
        )

    if "Force Classification" in task_preference:
        final_mode = "Classification"
        status_msg = "🌲 <strong>Forced Mode:</strong> Classification Tree (User Selection)"
    elif "Force Regression" in task_preference:
        final_mode = "Regression"
        status_msg = "📈 <strong>Forced Mode:</strong> Regression Tree (User Selection)"
    else:
        final_mode = detected_mode
        status_msg = f"🤖 <strong>Smart Auto-Detection:</strong> Detected <strong>{detected_mode} Tree</strong> — {detected_reason}"

    st.markdown(
        f"""
        <div class="visual-callout" style="margin: 10px 0 18px 0;">
            {status_msg}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Feature preparation
    available_features = [c for c in df.columns if c != target_col]
    num_features = df[available_features].select_dtypes(include=[np.number]).columns.tolist()
    if not num_features:
        st.error("No numerical feature columns found in dataset.")
        return

    # Hyperparameters & Pruning Controls
    st.markdown("#### 🎛️ Tree Controls & Pruning Settings")
    p1, p2, p3, p4 = st.columns([1.2, 1.0, 1.0, 1.3])
    with p1:
        if final_mode == "Classification":
            default_feats = num_features[:2] if len(num_features) >= 2 else num_features[:1]
            selected_features = st.multiselect("Features (Pick 2 for 2D map):", num_features, default=default_feats)
            criterion = st.selectbox("Impurity Formula:", ["gini", "entropy"])
        else:
            selected_features = st.multiselect("Feature (Pick 1 for step curve):", num_features, default=num_features[:1])
            criterion = st.selectbox("Error Formula:", ["squared_error", "absolute_error"])
    with p2:
        tree_depth = st.slider(
            "Max Tree Depth:",
            1, 7,
            key="dt_max_depth",
            help="Depth = 1 can cause Underfitting; Depth = 6-7 can cause Overfitting!",
        )
    with p3:
        min_samples_leaf = st.slider(
            "Min Samples per Leaf:",
            1, 15,
            key="dt_min_samples_leaf",
            help="Higher values stop the tree from making tiny boxes around single noisy outliers.",
        )
    with p4:
        ccp_alpha = st.slider(
            "Pruning Strength (ccp_alpha):",
            0.0, 0.05,
            step=0.005,
            key="dt_ccp_alpha",
            help="Trims weak branches that don't improve purity enough.",
        )

    if not selected_features:
        st.warning("Please select at least 1 numerical feature.")
        return

    # Clean valid rows
    work_df = df[selected_features + [target_col]].dropna().copy()
    X = work_df[selected_features].values.astype(float)
    if final_mode == "Regression":
        y = pd.to_numeric(work_df[target_col], errors="coerce").values
        valid_mask = ~np.isnan(y)
        X, y = X[valid_mask], y[valid_mask]
    else:
        y = work_df[target_col].astype(str).values

    if len(X) < 3:
        st.warning("Need at least 3 valid samples to build a Decision Tree.")
        return

    # Train Tree
    if final_mode == "Classification":
        model = DecisionTreeClassifier(
            max_depth=tree_depth,
            min_samples_leaf=min_samples_leaf,
            ccp_alpha=ccp_alpha,
            criterion=criterion,
            random_state=42,
        )
    else:
        model = DecisionTreeRegressor(
            max_depth=tree_depth,
            min_samples_leaf=min_samples_leaf,
            ccp_alpha=ccp_alpha,
            criterion=criterion,
            random_state=42,
        )
    model.fit(X, y)

    # Extract step-by-step growth & root candidate math
    root_calc = compute_root_candidates(X, y, selected_features, mode=final_mode, criterion=criterion)
    tree_steps = extract_tree_steps(model, X, selected_features, mode=final_mode)
    n_splits = len(tree_steps["split_order"])

    # -------------------------------------------------------------------------
    # 2. STEP 1: HOW WAS THE ROOT NODE CALCULATED?
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 🧮 2. How Was the Root Node Calculated First?")

    rc1, rc2 = st.columns([1.3, 1.0])
    with rc1:
        fig_root = plot_root_candidate_splits(root_calc["candidates_df"], root_calc["metric_label"])
        st.plotly_chart(fig_root, use_container_width=True)
    with rc2:
        best = root_calc["best_candidate"]
        if best:
            render_step_guide(
                title="Root Node Winner Calculation",
                steps=[
                    f"<strong>1. Starting Confusion ({root_calc['metric_label']}):</strong> Before making any cut, all <code>{len(X)}</code> points sit in one messy group with Impurity/Error = <code>{root_calc['parent_impurity']:.4f}</code>.",
                    f"<strong>2. Testing Questions:</strong> AlgoPlay tested cuts across your features to see which question drops the confusion the most.",
                    f"<strong>3. Winner Crowned!</strong> <code>{best['Question']}</code> produced the biggest drop (+<code>{best['Gain (Improvement)']:.4f}</code>): sending <strong>{best['Left Count (YES)']}</strong> points Left (Impurity=<code>{best['Left Impurity']:.3f}</code>) and <strong>{best['Right Count (NO)']}</strong> points Right (Impurity=<code>{best['Right Impurity']:.3f}</code>).",
                ],
            )
        else:
            st.info("No split improved the root node under current constraints.")

    # -------------------------------------------------------------------------
    # 3. ANIMATED TREE GROWTH & CONDITION-CHECK STEPPER
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 🎬 3. Watch the Tree Grow Condition-by-Condition (Animated)")

    tab_anim, tab_step, tab_rules = st.tabs([
        "▶ Play Animated Tree & Cuts",
        "🔍 Node-by-Node Calculation Stepper",
        "📜 Full Tree Text Rules",
    ])

    with tab_anim:
        st.caption("Click **▶ Play Growth** at the bottom-left of the chart (or drag the stage slider) to watch each condition check add a new node and slice the graph live!")
        fig_anim = plot_animated_tree_and_partition(X, y, model, tree_steps, selected_features, mode=final_mode)
        st.plotly_chart(fig_anim, use_container_width=True)

    with tab_step:
        # Interactive Node-by-Node Stepper
        cur_step = min(st.session_state["dt_step_idx"], n_splits)
        btn_c1, btn_c2, btn_c3 = st.columns([1, 2.5, 1])
        with btn_c1:
            if st.button("⬅️ Previous Node", disabled=(cur_step <= 0), key="btn_dt_prev", use_container_width=True):
                st.session_state["dt_step_idx"] = max(0, cur_step - 1)
                st.rerun()
        with btn_c2:
            slider_step = st.slider(
                "Jump to Build Step (0 = Root Box, Higher = More Splits):",
                0, max(0, n_splits), cur_step,
                key="dt_step_slider",
            )
            if slider_step != cur_step:
                st.session_state["dt_step_idx"] = slider_step
                cur_step = slider_step
        with btn_c3:
            if st.button("Next Node ➡️", disabled=(cur_step >= n_splits), type="primary", key="btn_dt_next", use_container_width=True):
                st.session_state["dt_step_idx"] = min(n_splits, cur_step + 1)
                st.rerun()

        # Render frozen high-res snapshot
        fig_snap = plot_tree_snapshot_at_step(X, y, model, tree_steps, selected_features, mode=final_mode, step_idx=cur_step)
        st.plotly_chart(fig_snap, use_container_width=True)

        # Detailed explanation of what happened at THIS exact step
        nodes = tree_steps["nodes"]
        if cur_step == 0 or n_splits == 0:
            root_info = nodes[0]
            render_step_guide(
                title="Step 0: Unsplit Root Box",
                steps=[
                    f"Right now, zero cuts have been drawn! All <strong>{root_info['n_samples']}</strong> points sit in one box.",
                    f"Without splitting, the tree predicts the overall winner: <strong>{root_info['prediction']}</strong> (Impurity = <code>{root_info['impurity']:.3f}</code>).",
                    "Click <strong>Next Node ➡️</strong> to watch the Root Node ask its first YES/NO question!",
                ],
            )
        else:
            sid = tree_steps["split_order"][cur_step - 1]
            s_info = nodes[sid]
            l_info = nodes[s_info["left_child"]]
            r_info = nodes[s_info["right_child"]]
            render_step_guide(
                title=f"Step {cur_step}: Condition Check at Node #{sid} (Highlighted in Gold 🌟)",
                steps=[
                    f"<strong>Condition Checked:</strong> <code>Is {s_info['feature_name']} ≤ {s_info['threshold']:.2f}?</code> (Depth {s_info['depth']})",
                    f"<strong>Before Split:</strong> <code>{s_info['n_samples']}</code> points entered this node with Impurity = <code>{s_info['impurity']:.3f}</code>.",
                    f"<strong>⬅️ YES Branch (≤ {s_info['threshold']:.2f}):</strong> <code>{l_info['n_samples']}</code> points answered YES! Their new guess is <strong>{l_info['prediction']}</strong> (Impurity dropped to <code>{l_info['impurity']:.3f}</code>).",
                    f"<strong>➡️ NO Branch (> {s_info['threshold']:.2f}):</strong> <code>{r_info['n_samples']}</code> points answered NO! Their new guess is <strong>{r_info['prediction']}</strong> (Impurity dropped to <code>{r_info['impurity']:.3f}</code>).",
                    f"<strong>Why did this cut appear on the graph?</strong> Because drawing a dashed line at <code>{s_info['feature_name']} = {s_info['threshold']:.2f}</code> reduced confusion by <code>+{s_info['gain']:.4f}</code>!",
                ],
            )

    with tab_rules:
        st.code(export_text(model, feature_names=selected_features), language="markdown")

    # -------------------------------------------------------------------------
    # 4. LIVE OVERFITTING & UNDERFITTING DOCTOR + SOLUTIONS
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 🩺 4. Live Overfitting & Underfitting Doctor")

    diag = diagnose_tree_fit(
        X, y,
        mode=final_mode,
        criterion=criterion,
        max_depth=tree_depth,
        min_samples_leaf=min_samples_leaf,
        ccp_alpha=ccp_alpha,
    )

    d_col1, d_col2 = st.columns([1.15, 1.0])

    with d_col1:
        # Score summary pills
        m1, m2, m3 = st.columns(3)
        unit = "%" if final_mode == "Classification" else ""
        scale = 100.0 if final_mode == "Classification" else 1.0
        with m1:
            st.metric("Train Score (Seen)", f"{diag['train_score']*scale:.1f}{unit}")
        with m2:
            st.metric("Test Score (Unseen)", f"{diag['test_score']*scale:.1f}{unit}")
        with m3:
            st.metric("Tree Leaves", f"{diag['n_leaves']} (Tiny 1-pt: {diag['tiny_leaves']})")

        # Colored Diagnosis Box
        border_col = "#34D399" if diag["status"] == "optimal" else ("#38BDF8" if diag["status"] == "underfitting" else "#F43F5E")
        sol_html = "".join([f"<p style='margin: 5px 0; color: #E2E8F0; font-size: 0.90rem;'>• {s}</p>" for s in diag["solutions"]])

        st.markdown(
            f"""
            <div style="background: rgba(15, 23, 42, 0.9); border: 1.5px solid {border_col}; border-left: 6px solid {border_col}; border-radius: 12px; padding: 16px 20px; margin-top: 10px;">
                <h4 style="margin: 0 0 8px 0; color: {border_col};">{diag['headline']}</h4>
                <p style="margin: 0 0 10px 0; color: #CBD5E1; font-size: 0.93rem; line-height: 1.5;">
                    <strong>Why is this happening?</strong> {diag['why_happening']}
                </p>
                <div style="border-top: 1px solid #1E293B; padding-top: 8px;">
                    <strong style="color: #F8FAFC; font-size: 0.92rem;">🛠️ Solutions:</strong>
                    {sol_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 1-Click Auto-Fix Button if Overfitting or Underfitting!
        if diag["status"] in ("overfitting", "underfitting"):
            st.write("")
            btn_lbl = (
                "✂️ Apply Recommended Pruning Fix (Stop Overfitting)"
                if diag["status"] == "overfitting"
                else "✨ Apply Recommended Depth Fix (Stop Underfitting)"
            )
            if st.button(btn_lbl, type="primary", key="btn_dt_autofix", use_container_width=True):
                st.session_state["dt_pending_fix"] = diag["recommended_params"]
                st.rerun()

    with d_col2:
        fig_fit = plot_fit_diagnosis_curve(diag["sweep_df"], current_depth=tree_depth, metric_name=diag["metric_name"])
        st.plotly_chart(fig_fit, use_container_width=True)


# Export alias
render_decision_tree_view = render_decision_tree_studio
