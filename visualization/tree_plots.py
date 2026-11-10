"""
AlgoPlay - Decision Tree Visualizations
Animated node-by-node tree growth, root candidate comparison charts,
synchronized data space partitioning, and Overfitting/Underfitting diagnostics curves.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from algorithms.tree_step_engine import predict_partial_tree

NEON_COLORS = ["#38BDF8", "#F43F5E", "#34D399", "#F59E0B", "#A78BFA", "#EC4899"]
BG_HEX_SOFT = ["#0C4A6E", "#881337", "#064E3B", "#78350F", "#4C1D95", "#831843"]


def plot_root_candidate_splits(candidates_df: pd.DataFrame, metric_label: str) -> go.Figure:
    """Horizontal bar chart ranking candidate root splits by Gain / Error Reduction."""
    fig = go.Figure()
    if candidates_df.empty:
        fig.update_layout(title="No valid root splits found", plot_bgcolor="#0A0E17", paper_bgcolor="#0A0E17")
        return fig

    df_plot = candidates_df.iloc[::-1].reset_index(drop=True)  # highest at top
    gains = df_plot["Gain (Improvement)"].values
    max_gain = max(gains) if len(gains) > 0 else 0
    colors = ["#34D399" if abs(g - max_gain) < 1e-9 else "#334155" for g in gains]

    hover_texts = [
        f"<b>{row['Question']}</b><br>"
        f"Gain: <b>{row['Gain (Improvement)']:.4f}</b><br>"
        f"Left (YES): {row['Left Count (YES)']} pts (Imp={row['Left Impurity']:.3f})<br>"
        f"Right (NO): {row['Right Count (NO)']} pts (Imp={row['Right Impurity']:.3f})"
        for _, row in df_plot.iterrows()
    ]

    fig.add_trace(
        go.Bar(
            x=df_plot["Gain (Improvement)"],
            y=df_plot["Question"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="#38BDF8", width=1)),
            text=[f" +{g:.4f}" for g in gains],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=12),
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"🏆 Root Node Split Competition ({metric_label} Reduction)",
            font=dict(size=15, color="#F8FAFC"),
        ),
        xaxis=dict(title="Gain / Confusion Reduction (Higher Wins!)", gridcolor="#1E293B", range=[0, max(0.05, max_gain * 1.25)]),
        yaxis=dict(title="", gridcolor="#1E293B", tickfont=dict(color="#CBD5E1")),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        margin=dict(l=140, r=40, t=45, b=35),
        height=310,
    )
    return fig


def _prepare_grid_meta(X: np.ndarray, mode: str) -> Dict[str, Any]:
    """Precomputes 2D or 1D evaluation grid shared across all animation steps."""
    x0_min, x0_max = float(X[:, 0].min() - 0.6), float(X[:, 0].max() + 0.6)
    if mode == "Classification" and X.shape[1] >= 2:
        x1_min, x1_max = float(X[:, 1].min() - 0.6), float(X[:, 1].max() + 0.6)
        gx = np.linspace(x0_min, x0_max, 70)
        gy = np.linspace(x1_min, x1_max, 70)
        xx, yy = np.meshgrid(gx, gy)
        grid = np.c_[xx.ravel(), yy.ravel()]
        return {"kind": "2d", "gx": gx, "gy": gy, "grid": grid, "shape": xx.shape}
    elif mode == "Regression" and X.shape[1] == 1:
        gx = np.linspace(x0_min, x0_max, 180)
        return {"kind": "1d", "gx": gx, "grid": gx.reshape(-1, 1)}
    return {"kind": "multi", "grid": X}


def _collect_visible_tree_elements(
    tree_steps: Dict[str, Any],
    step_idx: int,
) -> Tuple[set, List[int], int]:
    """Determines which internal splits have fired and which nodes are currently visible."""
    split_order = tree_steps["split_order"]
    nodes = tree_steps["nodes"]
    active_splits = set(split_order[:step_idx])
    latest_split = split_order[step_idx - 1] if step_idx > 0 and step_idx <= len(split_order) else -1

    visible_nodes = [0]
    for sid in split_order[:step_idx]:
        info = nodes[sid]
        if info["left_child"] != -1:
            visible_nodes.append(info["left_child"])
        if info["right_child"] != -1:
            visible_nodes.append(info["right_child"])

    return active_splits, visible_nodes, latest_split


def _build_step_traces(
    X: np.ndarray,
    y: np.ndarray,
    model,
    tree_steps: Dict[str, Any],
    feature_names: List[str],
    mode: str,
    step_idx: int,
    grid_meta: Dict[str, Any],
    n_classes: int = 2,
) -> List[Any]:
    """Builds the exact 6 animated traces (4 tree diagram + 2 data space partition) for a given step."""
    nodes = tree_steps["nodes"]
    split_order = tree_steps["split_order"]
    active_splits, visible_nodes, latest_split = _collect_visible_tree_elements(tree_steps, step_idx)

    # 1. Tree YES & NO Edges
    yes_x, yes_y = [], []
    no_x, no_y = [], []
    lbl_x, lbl_y, lbl_txt, lbl_col = [], [], [], []

    for nid in visible_nodes:
        info = nodes[nid]
        pid = info["parent_id"]
        if pid is not None:
            px, py = nodes[pid]["pos"]
            cx, cy = info["pos"]
            if info["branch_dir"] == "YES":
                yes_x.extend([px, cx, None])
                yes_y.extend([py, cy, None])
                lbl_col.append("#22C55E")
                lbl_txt.append("YES")
            else:
                no_x.extend([px, cx, None])
                no_y.extend([py, cy, None])
                lbl_col.append("#F43F5E")
                lbl_txt.append("NO")
            lbl_x.append((px + cx) / 2.0)
            lbl_y.append((py + cy) / 2.0 + 0.08)

    trace_yes_edges = go.Scatter(
        x=yes_x if yes_x else [None],
        y=yes_y if yes_y else [None],
        mode="lines",
        line=dict(color="#22C55E", width=2.5),
        name="YES (≤)",
        hoverinfo="skip",
        showlegend=(step_idx == 0),
    )
    trace_no_edges = go.Scatter(
        x=no_x if no_x else [None],
        y=no_y if no_y else [None],
        mode="lines",
        line=dict(color="#F43F5E", width=2.5),
        name="NO (>)",
        hoverinfo="skip",
        showlegend=(step_idx == 0),
    )
    trace_edge_labels = go.Scatter(
        x=lbl_x if lbl_x else [None],
        y=lbl_y if lbl_y else [None],
        mode="text",
        text=lbl_txt if lbl_txt else [""],
        textfont=dict(size=10, color=lbl_col if lbl_col else "#94A3B8"),
        hoverinfo="skip",
        showlegend=False,
    )

    # 2. Tree Nodes
    node_x, node_y, node_txt, node_hover, node_col, node_border, node_sz = [], [], [], [], [], [], []
    for nid in visible_nodes:
        info = nodes[nid]
        nx, ny = info["pos"]
        node_x.append(nx)
        node_y.append(ny)

        is_currently_split = (nid in active_splits) and (not info["is_leaf"])
        if is_currently_split:
            short_lbl = f"<b>{info['feature_name']}</b><br>≤ {info['threshold']:.2f}"
            if nid == latest_split:
                col, bcol, sz = "#F59E0B", "#FFFFFF", 34  # Gold highlight for newest split!
                status_str = "ACTIVE SPLIT"
            else:
                col, bcol, sz = "#0284C7", "#38BDF8", 28
                status_str = "Split Node"
        else:
            short_lbl = f"<b>{info['prediction']}</b><br>(n={info['n_samples']})"
            if nid == 0 and step_idx == 0:
                col, bcol, sz = "#6366F1", "#A5B4FC", 36
                status_str = "Unsplit Root"
            else:
                col, bcol, sz = "#10B981", "#6EE7B7", 26
                status_str = "Current Leaf"

        node_txt.append(short_lbl)
        node_col.append(col)
        node_border.append(bcol)
        node_sz.append(sz)
        hover_line = (
            f"<b>Node #{nid} ({status_str})</b><br>"
            f"Samples: {info['n_samples']}<br>"
            f"Impurity/Error: {info['impurity']:.3f}<br>"
            f"Prediction: {info['prediction']}"
        )
        if not info["is_leaf"]:
            hover_line += f"<br>Condition: {info['feature_name']} ≤ {info['threshold']:.2f}<br>Split Gain: +{info['gain']:.4f}"
        node_hover.append(hover_line)

    trace_nodes = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_txt,
        textposition="bottom center",
        textfont=dict(size=10, color="#F8FAFC"),
        marker=dict(
            size=node_sz,
            color=node_col,
            symbol="circle",
            line=dict(color=node_border, width=2.5),
        ),
        hovertext=node_hover,
        hoverinfo="text",
        name="Tree Nodes",
        showlegend=False,
    )

    # 3. Right Subplot: Data Space Partition at Step `step_idx`
    kind = grid_meta["kind"]
    if kind == "2d":
        preds = predict_partial_tree(model, active_splits, grid_meta["grid"], mode)
        z_mat = preds.reshape(grid_meta["shape"])
        colorscale = [[i / max(1, n_classes - 1), BG_HEX_SOFT[i % len(BG_HEX_SOFT)]] for i in range(max(2, n_classes))]
        trace_space = go.Heatmap(
            x=grid_meta["gx"],
            y=grid_meta["gy"],
            z=z_mat,
            zmin=0,
            zmax=max(1, n_classes - 1),
            colorscale=colorscale,
            opacity=0.65,
            showscale=False,
            zsmooth=False,
            hoverinfo="skip",
            name="Regions",
        )

        # Split lines
        cut_x, cut_y = [], []
        for sid in split_order[:step_idx]:
            seg = nodes[sid]["segment"]
            if seg is not None:
                sx0, sy0, sx1, sy1 = seg
                cut_x.extend([sx0, sx1, None])
                cut_y.extend([sy0, sy1, None])

        trace_cuts = go.Scatter(
            x=cut_x if cut_x else [None],
            y=cut_y if cut_y else [None],
            mode="lines",
            line=dict(color="#F8FAFC", width=2.5, dash="dash"),
            name="Tree Split Lines",
            hoverinfo="skip",
            showlegend=(step_idx == 0),
        )
    elif kind == "1d":
        y_step = predict_partial_tree(model, active_splits, grid_meta["grid"], mode)
        trace_space = go.Scatter(
            x=grid_meta["gx"],
            y=y_step,
            mode="lines",
            line=dict(color="#38BDF8", width=3.5),
            name="Tree Step Curve",
        )
        y_min, y_max = float(y.min() - 0.5), float(y.max() + 0.5)
        cut_x, cut_y = [], []
        for sid in split_order[:step_idx]:
            th = nodes[sid]["threshold"]
            if th is not None:
                cut_x.extend([th, th, None])
                cut_y.extend([y_min, y_max, None])

        trace_cuts = go.Scatter(
            x=cut_x if cut_x else [None],
            y=cut_y if cut_y else [None],
            mode="lines",
            line=dict(color="#F59E0B", width=2, dash="dash"),
            name="Threshold Cuts",
            hoverinfo="skip",
        )
    else:
        preds = predict_partial_tree(model, active_splits, grid_meta["grid"], mode)
        trace_space = go.Scatter(
            x=y,
            y=preds,
            mode="markers",
            marker=dict(color="#38BDF8", size=9, opacity=0.85),
            name="Actual vs Step Pred",
        )
        min_v, max_v = float(min(y.min(), preds.min())), float(max(y.max(), preds.max()))
        trace_cuts = go.Scatter(
            x=[min_v, max_v],
            y=[min_v, max_v],
            mode="lines",
            line=dict(color="#34D399", dash="dash"),
            name="Ideal Perfect Fit",
        )

    return [trace_yes_edges, trace_no_edges, trace_edge_labels, trace_nodes, trace_space, trace_cuts]


def _add_static_data_traces(fig: go.Figure, X: np.ndarray, y: np.ndarray, feature_names: List[str], mode: str):
    """Adds static scatter points onto subplot (row=1, col=2)."""
    if mode == "Classification" and X.shape[1] >= 2:
        for idx, cls in enumerate(np.unique(y)):
            mask = (y == cls)
            fig.add_trace(
                go.Scatter(
                    x=X[mask, 0],
                    y=X[mask, 1],
                    mode="markers",
                    name=f"{cls}",
                    marker=dict(
                        color=NEON_COLORS[idx % len(NEON_COLORS)],
                        size=9,
                        line=dict(color="#0F172A", width=1.5),
                    ),
                    hovertemplate=f"Class: {cls}<br>{feature_names[0]}: %{{x:.2f}}<br>{feature_names[1]}: %{{y:.2f}}<extra></extra>",
                ),
                row=1,
                col=2,
            )
    elif mode == "Regression" and X.shape[1] == 1:
        fig.add_trace(
            go.Scatter(
                x=X[:, 0],
                y=y,
                mode="markers",
                name="Training Data",
                marker=dict(color="#F43F5E", size=9, line=dict(color="#FFFFFF", width=1)),
            ),
            row=1,
            col=2,
        )


def _configure_dual_layout(fig: go.Figure, tree_steps: Dict[str, Any], feature_names: List[str], mode: str, title: str):
    """Applies clean dark theme layout to synchronized Tree + Data Space subplots."""
    max_depth = max((info["depth"] for info in tree_steps["nodes"].values()), default=1)
    fig.update_xaxes(visible=False, range=[-0.12, 1.12], row=1, col=1)
    fig.update_yaxes(visible=False, range=[-max_depth - 0.85, 0.55], row=1, col=1)

    if mode == "Classification" and len(feature_names) >= 2:
        fig.update_xaxes(title_text=feature_names[0], gridcolor="#1E293B", row=1, col=2)
        fig.update_yaxes(title_text=feature_names[1], gridcolor="#1E293B", row=1, col=2)
    elif mode == "Regression" and len(feature_names) == 1:
        fig.update_xaxes(title_text=feature_names[0], gridcolor="#1E293B", row=1, col=2)
        fig.update_yaxes(title_text="Target Value (Y)", gridcolor="#1E293B", row=1, col=2)
    else:
        fig.update_xaxes(title_text="Actual Target", gridcolor="#1E293B", row=1, col=2)
        fig.update_yaxes(title_text="Tree Prediction", gridcolor="#1E293B", row=1, col=2)

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F8FAFC")),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        height=490,
        margin=dict(l=25, r=25, t=65, b=85),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1, font=dict(color="#94A3B8")),
    )


def plot_animated_tree_and_partition(
    X: np.ndarray,
    y: np.ndarray,
    model,
    tree_steps: Dict[str, Any],
    feature_names: List[str],
    mode: str = "Classification",
) -> go.Figure:
    """
    Renders side-by-side interactive Plotly figure with native Play/Pause animation
    and step slider showing node-by-node tree growth synced with data space cuts.
    """
    grid_meta = _prepare_grid_meta(X, mode)
    n_classes = len(np.unique(y)) if mode == "Classification" else 2
    n_steps = len(tree_steps["split_order"])

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.52, 0.48],
        subplot_titles=("🌳 Tree Growing Node-by-Node", "✂️ Data Space Being Sliced Live"),
        horizontal_spacing=0.07,
    )

    # Initial frame (Step 0 = Unsplit Root)
    init_traces = _build_step_traces(X, y, model, tree_steps, feature_names, mode, 0, grid_meta, n_classes)
    for idx, tr in enumerate(init_traces):
        col = 1 if idx < 4 else 2
        fig.add_trace(tr, row=1, col=col)

    _add_static_data_traces(fig, X, y, feature_names, mode)

    # Frames for Steps 0 .. n_steps
    frames = []
    slider_steps = []
    nodes = tree_steps["nodes"]
    split_order = tree_steps["split_order"]

    for s in range(n_steps + 1):
        step_traces = _build_step_traces(X, y, model, tree_steps, feature_names, mode, s, grid_meta, n_classes)
        frame_name = f"step_{s}"
        frames.append(go.Frame(data=step_traces, traces=[0, 1, 2, 3, 4, 5], name=frame_name))

        if s == 0:
            lbl = "Start (Root)"
        else:
            sid = split_order[s - 1]
            info = nodes[sid]
            lbl = f"Split {s}: {info['feature_name']}≤{info['threshold']:.1f}"

        slider_steps.append({
            "args": [[frame_name], {"frame": {"duration": 900, "redraw": True}, "mode": "immediate", "transition": {"duration": 350}}],
            "label": f"Step {s}" if n_steps > 5 else lbl,
            "method": "animate",
        })

    fig.frames = frames
    _configure_dual_layout(fig, tree_steps, feature_names, mode, "🎬 Animated Decision Tree Builder (Press Play ▶)")

    fig.update_layout(
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "y": -0.14,
            "x": 0.0,
            "xanchor": "left",
            "yanchor": "top",
            "direction": "left",
            "pad": {"r": 10, "t": 10},
            "buttons": [
                {
                    "label": "▶ Play Growth",
                    "method": "animate",
                    "args": [None, {"frame": {"duration": 1100, "redraw": True}, "fromcurrent": True, "transition": {"duration": 350}}],
                },
                {
                    "label": "⏸ Pause",
                    "method": "animate",
                    "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "transition": {"duration": 0}}],
                },
            ],
            "bgcolor": "#0284C7",
            "bordercolor": "#38BDF8",
            "font": {"color": "#FFFFFF", "size": 12},
        }],
        sliders=[{
            "active": 0,
            "yanchor": "top",
            "xanchor": "left",
            "currentvalue": {"font": {"size": 13, "color": "#38BDF8"}, "prefix": "Building Stage: ", "visible": True, "xanchor": "left"},
            "pad": {"b": 5, "t": 20},
            "len": 0.78,
            "x": 0.20,
            "y": -0.06,
            "steps": slider_steps,
            "bgcolor": "#1E293B",
            "bordercolor": "#334155",
            "font": {"color": "#CBD5E1", "size": 10},
        }],
    )
    return fig


def plot_tree_snapshot_at_step(
    X: np.ndarray,
    y: np.ndarray,
    model,
    tree_steps: Dict[str, Any],
    feature_names: List[str],
    mode: str,
    step_idx: int,
) -> go.Figure:
    """Renders static synchronized Tree + Data Space snapshot frozen at `step_idx`."""
    grid_meta = _prepare_grid_meta(X, mode)
    n_classes = len(np.unique(y)) if mode == "Classification" else 2

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.52, 0.48],
        subplot_titles=(f"🌳 Tree Structure (Step {step_idx})", "✂️ Resulting Partition Lines"),
        horizontal_spacing=0.07,
    )

    step_traces = _build_step_traces(X, y, model, tree_steps, feature_names, mode, step_idx, grid_meta, n_classes)
    for idx, tr in enumerate(step_traces):
        fig.add_trace(tr, row=1, col=(1 if idx < 4 else 2))

    _add_static_data_traces(fig, X, y, feature_names, mode)
    _configure_dual_layout(fig, tree_steps, feature_names, mode, f"🔍 Node-by-Node Inspector — Step {step_idx} of {len(tree_steps['split_order'])}")
    fig.update_layout(height=430, margin=dict(l=25, r=25, t=65, b=40))
    return fig


def plot_fit_diagnosis_curve(
    sweep_df: pd.DataFrame,
    current_depth: int,
    metric_name: str = "Accuracy",
) -> go.Figure:
    """Plots Train vs Validation Score across tree depths to visually expose Underfitting vs Overfitting."""
    fig = go.Figure()

    depths = sweep_df["Depth"].values
    tr = sweep_df["Train Score"].values * 100.0 if metric_name == "Accuracy" else sweep_df["Train Score"].values
    va = sweep_df["Validation Score"].values * 100.0 if metric_name == "Accuracy" else sweep_df["Validation Score"].values
    unit = " (%)" if metric_name == "Accuracy" else ""

    fig.add_trace(
        go.Scatter(
            x=depths,
            y=tr,
            mode="lines+markers",
            name="Training Score (Seen Data)",
            line=dict(color="#38BDF8", width=3),
            marker=dict(size=8),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=depths,
            y=va,
            mode="lines+markers",
            name="Test/Validation Score (Unseen Data)",
            line=dict(color="#F59E0B", width=3, dash="dash"),
            marker=dict(size=8, symbol="diamond"),
        )
    )

    # Current depth vertical marker
    fig.add_vline(
        x=current_depth,
        line_width=2.5,
        line_dash="dot",
        line_color="#34D399",
        annotation_text=f" Your Tree (Depth={current_depth})",
        annotation_position="top right",
        annotation_font_color="#34D399",
    )

    # Best validation point
    best_idx = int(np.argmax(va))
    fig.add_trace(
        go.Scatter(
            x=[depths[best_idx]],
            y=[va[best_idx]],
            mode="markers",
            name="Sweet Spot (Best Test Score)",
            marker=dict(size=15, color="#34D399", symbol="star", line=dict(color="#FFFFFF", width=1.5)),
        )
    )

    fig.update_layout(
        title=dict(text="🩺 Tree Complexity Curve: Finding Underfitting vs Overfitting", font=dict(size=15, color="#F8FAFC")),
        xaxis=dict(title="Max Tree Depth (Complexity)", tickmode="linear", dtick=1, gridcolor="#1E293B"),
        yaxis=dict(title=f"{metric_name}{unit}", gridcolor="#1E293B"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=45, r=30, t=55, b=40),
        height=330,
    )
    return fig
