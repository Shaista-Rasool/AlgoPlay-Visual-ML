"""
ML LAB - Neural Networks & Reinforcement Learning Visualizations
Plotly charts for Perceptron decision lines, activation functions, and Q-Learning Gridworld heatmaps.
"""

from typing import List, Tuple
import numpy as np
import plotly.graph_objects as go


def plot_perceptron_decision_line(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    bias: float,
    feature_names: List[str] = ["Feature 1", "Feature 2"],
) -> go.Figure:
    """
    Renders 3B1B-style Single Neuron Perceptron separating line:
    w1*x1 + w2*x2 + b = 0 => x2 = -(w1/w2)*x1 - (b/w2)
    """
    fig = go.Figure()

    # Scatter points
    unique_classes = np.unique(y)
    colors = ["#38BDF8", "#F43F5E"]
    for idx, cls in enumerate(unique_classes):
        mask = (y == cls)
        fig.add_trace(
            go.Scatter(
                x=X[mask, 0],
                y=X[mask, 1],
                mode="markers",
                name=f"{cls}",
                marker=dict(size=11, color=colors[idx % len(colors)], line=dict(color="#0F172A", width=1.5)),
                hovertemplate=f"Class: {cls}<br>{feature_names[0]}: %{{x:.2f}}<br>{feature_names[1]}: %{{y:.2f}}<extra></extra>",
            )
        )

    # Perceptron dividing line: w1*x1 + w2*x2 + b = 0
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    if abs(weights[1]) > 1e-4:
        line_x = np.array([x_min, x_max])
        line_y = -(weights[0] / weights[1]) * line_x - (bias / weights[1])
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                name=f"Perceptron Boundary (w₁={weights[0]:.2f}, w₂={weights[1]:.2f}, b={bias:.2f})",
                line=dict(color="#34D399", width=3.5),
            )
        )

    fig.update_layout(
        title=dict(text="Single Neuron Perceptron Decision Line", font=dict(size=16, color="#F8FAFC")),
        xaxis=dict(title=feature_names[0], gridcolor="#1E293B"),
        yaxis=dict(title=feature_names[1], gridcolor="#1E293B"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig


def plot_activation_functions() -> go.Figure:
    """Renders Sigmoid, ReLU, and Tanh activation function comparisons."""
    z = np.linspace(-4, 4, 200)
    sigmoid = 1.0 / (1.0 + np.exp(-z))
    relu = np.maximum(0, z)
    tanh = np.tanh(z)

    fig = go.Figure()

    fig.add_trace(go.Scatter(x=z, y=sigmoid, mode="lines", name="Sigmoid σ(z)", line=dict(color="#38BDF8", width=3)))
    fig.add_trace(go.Scatter(x=z, y=tanh, mode="lines", name="Hyperbolic Tangent tanh(z)", line=dict(color="#818CF8", width=3)))
    fig.add_trace(go.Scatter(x=z, y=relu, mode="lines", name="Rectified Linear Unit (ReLU)", line=dict(color="#34D399", width=3)))

    fig.update_layout(
        title=dict(text="Neural Network Activation Functions", font=dict(size=15, color="#F8FAFC")),
        xaxis=dict(title="Input Net Activation (z = wᵀx + b)", gridcolor="#1E293B"),
        yaxis=dict(title="Output Activation a = f(z)", gridcolor="#1E293B"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig


def plot_q_learning_gridworld(
    value_map: np.ndarray,
    optimal_path: List[Tuple[int, int]],
    grid_size: int = 4,
) -> go.Figure:
    """
    Renders 3B1B-style interactive Q-Learning Gridworld heatmap with glowing tiles,
    hazards, goal, and the agent's learned trajectory path.
    """
    fig = go.Figure()

    # Heatmap of maximum Q-values
    fig.add_trace(
        go.Heatmap(
            z=value_map,
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="Max Q(s,a) Value", tickfont=dict(color="#94A3B8")),
            hoverinfo="skip",
        )
    )

    # Path line overlay
    path_r = [s[0] for s in optimal_path]
    path_c = [s[1] for s in optimal_path]

    fig.add_trace(
        go.Scatter(
            x=path_c,
            y=path_r,
            mode="lines+markers",
            name="Learned Optimal Agent Path",
            line=dict(color="#F43F5E", width=4),
            marker=dict(size=10, color="#FFFFFF"),
            hoverinfo="skip",
        )
    )

    # Start marker
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers+text",
            name="Start (S)",
            text=["🤖 START"],
            textposition="top center",
            marker=dict(size=16, color="#38BDF8", symbol="diamond"),
            hoverinfo="skip",
        )
    )

    # Goal marker
    fig.add_trace(
        go.Scatter(
            x=[grid_size - 1],
            y=[grid_size - 1],
            mode="markers+text",
            name="Goal (+10)",
            text=["🏆 GOAL"],
            textposition="bottom center",
            marker=dict(size=18, color="#F59E0B", symbol="star"),
            hoverinfo="skip",
        )
    )

    # Traps / Pits at (1,1) and (2,2)
    fig.add_trace(
        go.Scatter(
            x=[1, 2],
            y=[1, 2],
            mode="markers+text",
            name="Hazards (-10)",
            text=["⚠️ PIT", "⚠️ PIT"],
            textposition="middle center",
            marker=dict(size=16, color="#EF4444", symbol="x"),
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title=dict(text="Q-Learning Value Landscape & Navigation Path", font=dict(size=16, color="#F8FAFC")),
        xaxis=dict(title="Grid Column", dtick=1, gridcolor="#1E293B", range=[-0.5, grid_size - 0.5]),
        yaxis=dict(title="Grid Row", dtick=1, autorange="reversed", gridcolor="#1E293B", range=[-0.5, grid_size - 0.5]),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig
