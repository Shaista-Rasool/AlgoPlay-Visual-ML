"""
AlgoPlay - Classification Visualizations
Plots decision boundaries, KNN neighbor vectors, SVM margin ribbons,
Logistic Sigmoid curves, 3D SVM Kernel Trick, and Naive Bayes Gaussian distributions.
"""

from typing import List, Optional
import numpy as np
import plotly.graph_objects as go
from scipy.stats import norm

# Neon theme palette
NEON_COLORS = ["#38BDF8", "#F43F5E", "#34D399", "#F59E0B", "#A78BFA", "#EC4899"]
BG_NEON = [
    "rgba(56, 189, 248, 0.2)",
    "rgba(244, 63, 94, 0.2)",
    "rgba(52, 211, 153, 0.2)",
    "rgba(245, 158, 11, 0.2)",
]


def plot_decision_boundary_3b1b(
    X: np.ndarray,
    y: np.ndarray,
    model,
    feature_names: List[str] = ["Feature 1", "Feature 2"],
    title: str = "Decision Boundary Topology",
    resolution: int = 120,
) -> go.Figure:
    """Renders sleek 2D decision boundary with dark neon glow."""
    fig = go.Figure()

    x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
    y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    try:
        preds = model.predict(grid_points)
        unique_classes = np.unique(y)
        class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
        z_idx = np.array([class_to_idx.get(p, 0) for p in preds]).reshape(xx.shape)

        fig.add_trace(
            go.Contour(
                x=np.linspace(x_min, x_max, resolution),
                y=np.linspace(y_min, y_max, resolution),
                z=z_idx,
                colorscale=[
                    [i / max(1, len(unique_classes) - 1), BG_NEON[i % len(BG_NEON)]]
                    for i in range(len(unique_classes))
                ],
                showscale=False,
                opacity=0.55,
                line=dict(width=1.5, color="#475569"),
                hoverinfo="skip",
                name="Decision Space",
            )
        )
    except Exception:
        pass

    # Scatter points per class
    unique_classes = np.unique(y)
    for idx, cls in enumerate(unique_classes):
        mask = (y == cls)
        fig.add_trace(
            go.Scatter(
                x=X[mask, 0],
                y=X[mask, 1],
                mode="markers",
                name=f"{cls}",
                marker=dict(
                    color=NEON_COLORS[idx % len(NEON_COLORS)],
                    size=10,
                    line=dict(color="#0F172A", width=1.5),
                    opacity=0.9,
                ),
                hovertemplate=f"Class: {cls}<br>{feature_names[0]}: %{{x:.2f}}<br>{feature_names[1]}: %{{y:.2f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F8FAFC")),
        xaxis=dict(title=feature_names[0], gridcolor="#1E293B"),
        yaxis=dict(title=feature_names[1], gridcolor="#1E293B"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig


def plot_knn_ripples(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model,
    query_point: np.ndarray,
    k_neighbors: int,
    feature_names: List[str] = ["Feature 1", "Feature 2"],
) -> go.Figure:
    """Renders KNN decision space with expanding distance ripples and neighbor vector links."""
    fig = plot_decision_boundary_3b1b(
        X_train, y_train, model, feature_names=feature_names, title=f"KNN Distance Ripples & Majority Vote (K={k_neighbors})"
    )

    distances, indices = model.kneighbors(query_point.reshape(1, -1), n_neighbors=k_neighbors)
    neighbor_points = X_train[indices[0]]
    neighbor_labels = y_train[indices[0]]
    max_radius = distances[0][-1]

    # Expanding circular ripple encompassing top K
    theta = np.linspace(0, 2 * np.pi, 100)
    circle_x = query_point[0] + max_radius * np.cos(theta)
    circle_y = query_point[1] + max_radius * np.sin(theta)

    fig.add_trace(
        go.Scatter(
            x=circle_x,
            y=circle_y,
            mode="lines",
            name=f"K={k_neighbors} Neighborhood Boundary",
            line=dict(color="#F59E0B", width=2, dash="dash"),
            hoverinfo="skip",
        )
    )

    # Neighbor connection lines
    for i, (n_pt, dist, n_lbl) in enumerate(zip(neighbor_points, distances[0], neighbor_labels)):
        fig.add_trace(
            go.Scatter(
                x=[query_point[0], n_pt[0]],
                y=[query_point[1], n_pt[1]],
                mode="lines",
                line=dict(color="#E2E8F0", width=1.8, dash="dot"),
                name="Distance Vector" if i == 0 else None,
                showlegend=(i == 0),
                hovertemplate=f"Neighbor {i+1} ({n_lbl})<br>d = {dist:.3f}<extra></extra>",
            )
        )

    # Query point probe
    pred_class = model.predict(query_point.reshape(1, -1))[0]
    fig.add_trace(
        go.Scatter(
            x=[query_point[0]],
            y=[query_point[1]],
            mode="markers+text",
            name=f"Probe Point (Pred: {pred_class})",
            text=[f"Probe ({pred_class})"],
            textposition="top center",
            marker=dict(size=16, color="#F43F5E", symbol="star", line=dict(color="#FFF", width=2)),
            hovertemplate=f"Probe<br>{feature_names[0]}: {query_point[0]:.2f}<br>{feature_names[1]}: {query_point[1]:.2f}<extra></extra>",
        )
    )

    return fig


def plot_svm_margin_ribbon(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model,
    feature_names: List[str] = ["Feature 1", "Feature 2"],
) -> go.Figure:
    """Renders SVM with maximum margin ribbon and support vector rings."""
    fig = plot_decision_boundary_3b1b(
        X_train, y_train, model, feature_names=feature_names, title=f"SVM Hyperplane & Margin Ribbon ({model.kernel.upper()} Kernel)"
    )

    if hasattr(model, "support_vectors_") and len(model.support_vectors_) > 0:
        sv = model.support_vectors_
        fig.add_trace(
            go.Scatter(
                x=sv[:, 0],
                y=sv[:, 1],
                mode="markers",
                name=f"Support Vectors ({len(sv)})",
                marker=dict(
                    size=18,
                    color="rgba(0,0,0,0)",
                    line=dict(color="#34D399", width=2.5),
                ),
                hovertemplate="Support Vector<br>X: %{x:.2f}<br>Y: %{y:.2f}<extra></extra>",
            )
        )

    # Margin contours
    if len(np.unique(y_train)) == 2 and hasattr(model, "decision_function"):
        try:
            x_min, x_max = X_train[:, 0].min() - 0.6, X_train[:, 0].max() + 0.6
            y_min, y_max = X_train[:, 1].min() - 0.6, X_train[:, 1].max() + 0.6
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
            Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

            fig.add_trace(
                go.Contour(
                    x=np.linspace(x_min, x_max, 100),
                    y=np.linspace(y_min, y_max, 100),
                    z=Z,
                    contours=dict(start=-1, end=1, size=1, coloring="none"),
                    line=dict(color="#F8FAFC", width=2, dash="dash"),
                    showscale=False,
                    name="Margin Corridor (-1, 0, +1)",
                    hoverinfo="skip",
                )
            )
        except Exception:
            pass

    return fig


def plot_logistic_sigmoid(
    X: np.ndarray,
    y: np.ndarray,
    model,
    feature_name: str = "Feature",
    threshold: float = 0.5,
) -> go.Figure:
    """Renders 1D Sigmoid probability S-curve with tunable classification threshold."""
    fig = go.Figure()

    if X.ndim > 1 and X.shape[1] > 1:
        x_raw = X[:, 0]
    else:
        x_raw = X.flatten()

    x_min, x_max = float(x_raw.min() - 1.0), float(x_raw.max() + 1.0)
    x_curve = np.linspace(x_min, x_max, 250)

    # Compute probability curve
    if hasattr(model, "coef_") and hasattr(model, "intercept_"):
        w = model.coef_[0][0] if model.coef_.ndim > 1 else model.coef_[0]
        b = model.intercept_[0] if hasattr(model.intercept_, "__len__") else model.intercept_
        z = w * x_curve + b
        p_curve = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    else:
        p_curve = 1.0 / (1.0 + np.exp(-x_curve))

    # Sigmoid line
    fig.add_trace(
        go.Scatter(
            x=x_curve,
            y=p_curve,
            mode="lines",
            name="Sigmoid S-Curve P(Y=1|X)",
            line=dict(color="#38BDF8", width=3.5),
        )
    )

    # Threshold horizontal reference line
    fig.add_trace(
        go.Scatter(
            x=[x_min, x_max],
            y=[threshold, threshold],
            mode="lines",
            name=f"Decision Threshold ({threshold:.2f})",
            line=dict(color="#F43F5E", width=2, dash="dash"),
        )
    )

    # Cutoff point
    try:
        if 0 < threshold < 1 and abs(w) > 1e-6:
            z_cut = np.log(threshold / (1.0 - threshold))
            x_cut = (z_cut - b) / w
            fig.add_trace(
                go.Scatter(
                    x=[x_cut, x_cut],
                    y=[0, 1],
                    mode="lines",
                    name=f"Decision Boundary (X = {x_cut:.2f})",
                    line=dict(color="#F59E0B", width=2, dash="dot"),
                )
            )
    except Exception:
        pass

    # Scatter actual data points at y=0 and y=1
    unique_classes = np.unique(y)
    for idx, cls in enumerate(unique_classes):
        mask = (y == cls)
        y_pos = idx if len(unique_classes) == 2 else 0
        fig.add_trace(
            go.Scatter(
                x=x_raw[mask],
                y=[y_pos] * np.sum(mask),
                mode="markers",
                name=f"Class {cls}",
                marker=dict(
                    color=NEON_COLORS[idx % len(NEON_COLORS)],
                    size=11,
                    line=dict(color="#FFFFFF", width=1.5),
                    opacity=0.9,
                ),
                hovertemplate=f"Class: {cls}<br>{feature_name}: %{{x:.2f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text="Logistic Sigmoid Probability Curve P(Y=1)", font=dict(size=16, color="#F8FAFC")),
        xaxis=dict(title=feature_name, gridcolor="#1E293B"),
        yaxis=dict(title="Probability P(Y=1)", range=[-0.1, 1.1], gridcolor="#1E293B"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig


def plot_svm_3d_kernel_trick(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str] = ["Feature 1", "Feature 2"],
) -> go.Figure:
    """Renders interactive 3D Kernel Trick: 2D non-separable points lifted to 3D parabolic space."""
    fig = go.Figure()

    x1 = X[:, 0]
    x2 = X[:, 1]
    z_lift = x1**2 + x2**2

    unique_classes = np.unique(y)
    for idx, cls in enumerate(unique_classes):
        mask = (y == cls)
        fig.add_trace(
            go.Scatter3d(
                x=x1[mask],
                y=x2[mask],
                z=z_lift[mask],
                mode="markers",
                name=f"Class {cls}",
                marker=dict(
                    size=6,
                    color=NEON_COLORS[idx % len(NEON_COLORS)],
                    opacity=0.9,
                    line=dict(color="#FFFFFF", width=1),
                ),
                hovertemplate=f"Class: {cls}<br>X1: %{{x:.2f}}<br>X2: %{{y:.2f}}<br>Z (Lifted): %{{z:.2f}}<extra></extra>",
            )
        )

    # 3D Separating Hyperplane at the median separation
    z_c0 = z_lift[y == unique_classes[0]] if len(unique_classes) > 0 else np.array([0])
    z_c1 = z_lift[y == unique_classes[1]] if len(unique_classes) > 1 else np.array([1])
    median_cut = float((np.mean(z_c0) + np.mean(z_c1)) / 2.0)

    x_grid = np.linspace(float(x1.min() - 0.5), float(x1.max() + 0.5), 20)
    y_grid = np.linspace(float(x2.min() - 0.5), float(x2.max() + 0.5), 20)
    XG, YG = np.meshgrid(x_grid, y_grid)
    ZG = np.full_like(XG, median_cut)

    fig.add_trace(
        go.Surface(
            x=XG,
            y=YG,
            z=ZG,
            opacity=0.45,
            colorscale=[[0, "#38BDF8"], [1, "#818CF8"]],
            showscale=False,
            name="3D Separating Hyperplane",
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title=dict(
            text="✨ 3D Kernel Trick: Points Lifted to Z = X₁² + X₂² (Spin to inspect!)",
            font=dict(size=16, color="#F8FAFC"),
        ),
        scene=dict(
            xaxis=dict(title=feature_names[0], backgroundcolor="#0A0E17", gridcolor="#1E293B"),
            yaxis=dict(title=feature_names[1], backgroundcolor="#0A0E17", gridcolor="#1E293B"),
            zaxis=dict(title="Lifted Dimension (Z)", backgroundcolor="#0A0E17", gridcolor="#1E293B"),
        ),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        margin=dict(l=20, r=20, t=50, b=20),
    )

    return fig


def plot_naive_bayes_densities(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str] = ["Feature 1", "Feature 2"],
) -> go.Figure:
    """Renders Gaussian Bell curve likelihood distributions per class for Naive Bayes intuition."""
    fig = go.Figure()

    unique_classes = np.unique(y)
    x_feat = X[:, 0]
    x_axis = np.linspace(float(x_feat.min() - 1.5), float(x_feat.max() + 1.5), 250)

    for idx, cls in enumerate(unique_classes):
        mask = (y == cls)
        pts = x_feat[mask]
        mu, std = float(np.mean(pts)), float(np.std(pts) + 1e-4)
        pdf = norm.pdf(x_axis, mu, std)

        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=pdf,
                mode="lines",
                name=f"Class {cls} Bell Curve (μ={mu:.2f}, σ={std:.2f})",
                line=dict(color=NEON_COLORS[idx % len(NEON_COLORS)], width=2.8),
                fill="tozeroy",
                fillcolor=BG_NEON[idx % len(BG_NEON)],
            )
        )

        fig.add_trace(
            go.Scatter(
                x=pts,
                y=[0.01] * len(pts),
                mode="markers",
                name=f"Samples {cls}",
                marker=dict(color=NEON_COLORS[idx % len(NEON_COLORS)], size=8),
                showlegend=False,
            )
        )

    fig.update_layout(
        title=dict(text=f"Naive Bayes Gaussian Likelihood Curves P({feature_names[0]}|Class)", font=dict(size=16, color="#F8FAFC")),
        xaxis=dict(title=feature_names[0], gridcolor="#1E293B"),
        yaxis=dict(title="Likelihood Density", gridcolor="#1E293B"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig
