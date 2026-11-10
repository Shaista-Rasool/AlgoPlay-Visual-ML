"""
ML LAB - 3Blue1Brown-Inspired Regression Visualizations
Plots fitted curves, literal squared error area boxes, cost function descent,
actual vs predicted, and residual diagnostic distributions.
"""

from typing import Optional, List
import numpy as np
import plotly.graph_objects as go


def plot_regression_3b1b(
    X: np.ndarray,
    y: np.ndarray,
    model,
    feature_name: str = "Feature (X)",
    target_name: str = "Target (Y)",
    title: str = "OLS Fit & Geometric Squared Error Boxes",
    show_error_squares: bool = True,
    show_residuals: bool = True,
) -> go.Figure:
    """
    Renders 3Blue1Brown-style regression plot showing:
    - Scatter points
    - Fitted line/curve
    - Literal geometric squared residual boxes (e_i * e_i areas)
    """
    fig = go.Figure()

    # Generate smooth fitted curve
    x_min, x_max = X.min(), X.max()
    padding = max(0.5, (x_max - x_min) * 0.15)
    x_span = np.linspace(x_min - padding, x_max + padding, 250).reshape(-1, 1)

    try:
        y_span = model.predict(x_span)
        fig.add_trace(
            go.Scatter(
                x=x_span.ravel(),
                y=y_span.ravel(),
                mode="lines",
                name="Fitted Model (ŷ)",
                line=dict(color="#38BDF8", width=3.5),
                hoverinfo="skip",
            )
        )
    except Exception:
        pass

    # Predictions on actual points
    try:
        y_pred = model.predict(X)
    except Exception:
        y_pred = np.zeros_like(y)

    # 3Blue1Brown Geometric Squared Error Boxes
    if show_error_squares and len(X) <= 60:
        for i in range(len(X)):
            xi = X[i, 0]
            yi = y[i]
            y_hat = y_pred[i]
            err = yi - y_hat
            side = abs(err) * 0.18

            box_x = [xi, xi + side, xi + side, xi, xi]
            box_y = [yi, yi, y_hat, y_hat, yi]

            fig.add_trace(
                go.Scatter(
                    x=box_x,
                    y=box_y,
                    fill="toself",
                    fillcolor="rgba(244, 114, 182, 0.18)",
                    line=dict(color="rgba(244, 114, 182, 0.6)", width=1.2),
                    showlegend=(i == 0),
                    name="Squared Error Area (e²)",
                    hoverinfo="skip",
                )
            )

    # Vertical residual drop lines
    if show_residuals and len(X) <= 80:
        for i in range(len(X)):
            xi = X[i, 0]
            fig.add_trace(
                go.Scatter(
                    x=[xi, xi],
                    y=[y[i], y_pred[i]],
                    mode="lines",
                    line=dict(color="#F43F5E", width=1.5, dash="dot"),
                    showlegend=(i == 0),
                    name="Residual (y - ŷ)",
                    hoverinfo="skip",
                )
            )

    # Actual Observations
    fig.add_trace(
        go.Scatter(
            x=X.ravel(),
            y=y.ravel(),
            mode="markers",
            name="Data Observations",
            marker=dict(
                color="#F8FAFC",
                size=10,
                line=dict(color="#38BDF8", width=2),
            ),
            hovertemplate=f"{feature_name}: %{{x:.2f}}<br>{target_name}: %{{y:.2f}}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F8FAFC", family="Inter")),
        xaxis=dict(title=feature_name, gridcolor="#1E293B", zerolinecolor="#334155"),
        yaxis=dict(title=target_name, gridcolor="#1E293B", zerolinecolor="#334155"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
        hovermode="closest",
    )

    return fig




def plot_regression_fit_1d(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model,
    feature_name: str = "Feature (X)",
    target_name: str = "Target (Y)",
    title: str = "Fitted Regression Curve & Residuals",
    show_residuals: bool = True,
) -> go.Figure:
    """Wrapper matching standard signature for regression fit."""
    return plot_regression_3b1b(
        X_train,
        y_train,
        model,
        feature_name=feature_name,
        target_name=target_name,
        title=title,
        show_error_squares=True,
        show_residuals=show_residuals,
    )


def plot_cost_function_valley(current_slope: float, optimal_slope: float) -> go.Figure:
    """
    Renders 3B1B-style Parabolic Cost Function Valley J(w) with an interactive ball.
    """
    w_range = np.linspace(optimal_slope - 4.0, optimal_slope + 4.0, 150)
    cost = 2.5 * (w_range - optimal_slope) ** 2 + 1.2
    current_cost = 2.5 * (current_slope - optimal_slope) ** 2 + 1.2

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=w_range,
            y=cost,
            mode="lines",
            name="Cost Function J(w) = ½m Σ(y - ŷ)²",
            line=dict(color="#818CF8", width=3),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[current_slope],
            y=[current_cost],
            mode="markers+text",
            name="Current Weight State",
            text=[f"w = {current_slope:.2f}"],
            textposition="top center",
            marker=dict(size=16, color="#34D399", symbol="circle", line=dict(color="#065F46", width=2)),
            hovertemplate=f"Weight (w): {current_slope:.2f}<br>Loss J(w): {current_cost:.2f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[optimal_slope],
            y=[1.2],
            mode="markers+text",
            name="Global Minimum (∇J = 0)",
            text=["Optimal w*"],
            textposition="bottom center",
            marker=dict(size=12, color="#F59E0B", symbol="star"),
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title=dict(text="Gradient Descent Cost Valley J(w)", font=dict(size=15, color="#F8FAFC")),
        xaxis=dict(title="Model Weight / Slope (w)", gridcolor="#1E293B"),
        yaxis=dict(title="Loss / Cost J(w)", gridcolor="#1E293B"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig




def plot_actual_vs_predicted(
    y_test: np.ndarray,
    y_test_pred: np.ndarray,
    title: str = "Actual vs. Predicted Plot",
) -> go.Figure:
    """Plots Actual values vs Predicted values with a 45-degree ideal fit line."""
    fig = go.Figure()

    min_val = min(y_test.min(), y_test_pred.min())
    max_val = max(y_test.max(), y_test_pred.max())
    padding = max(0.5, (max_val - min_val) * 0.05)
    ref_line = [min_val - padding, max_val + padding]

    fig.add_trace(
        go.Scatter(
            x=ref_line,
            y=ref_line,
            mode="lines",
            name="Ideal Fit (y = ŷ)",
            line=dict(color="#34D399", width=2, dash="dash"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=y_test,
            y=y_test_pred,
            mode="markers",
            name="Predictions",
            marker=dict(color="#38BDF8", size=8, line=dict(color="#0284C7", width=1)),
            hovertemplate="Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        xaxis=dict(title="Actual Value (y)", gridcolor="#1E293B"),
        yaxis=dict(title="Predicted Value (ŷ)", gridcolor="#1E293B"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig




def plot_residual_distribution(
    y_test: np.ndarray,
    y_test_pred: np.ndarray,
    title: str = "Residual Diagnostic Plot (ŷ vs. Residuals)",
) -> go.Figure:
    """Plots residuals (y - ŷ) against predicted values."""
    residuals = y_test - y_test_pred
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[y_test_pred.min(), y_test_pred.max()],
            y=[0, 0],
            mode="lines",
            name="Zero Error Baseline",
            line=dict(color="#64748B", width=2, dash="dash"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=y_test_pred,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker=dict(color="#F43F5E", size=8, opacity=0.8),
            hovertemplate="Predicted: %{x:.2f}<br>Residual (y - ŷ): %{y:.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        xaxis=dict(title="Fitted Value (ŷ)", gridcolor="#1E293B"),
        yaxis=dict(title="Residual (e = y - ŷ)", gridcolor="#1E293B"),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig




def plot_3d_regression_surface(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model,
    feature_names: List[str],
    target_name: str,
) -> go.Figure:
    """Renders interactive 3D response plane/surface for two independent features."""
    x1 = X_train[:, 0]
    x2 = X_train[:, 1]

    grid_x1 = np.linspace(x1.min(), x1.max(), 30)
    grid_x2 = np.linspace(x2.min(), x2.max(), 30)
    xx1, xx2 = np.meshgrid(grid_x1, grid_x2)
    grid_points = np.c_[xx1.ravel(), xx2.ravel()]

    try:
        grid_y = model.predict(grid_points).reshape(xx1.shape)
    except Exception:
        grid_y = np.zeros_like(xx1)

    fig = go.Figure()

    fig.add_trace(
        go.Surface(
            x=xx1,
            y=xx2,
            z=grid_y,
            colorscale="Viridis",
            opacity=0.7,
            name="Model Plane",
            showscale=False,
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=x1,
            y=x2,
            z=y_train,
            mode="markers",
            name="Training Data",
            marker=dict(size=5, color="#F43F5E", opacity=0.9),
            hovertemplate=f"{feature_names[0]}: %{{x:.2f}}<br>{feature_names[1]}: %{{y:.2f}}<br>{target_name}: %{{z:.2f}}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text="3D Regression Response Surface", font=dict(size=16, color="#F8FAFC")),
        scene=dict(
            xaxis_title=feature_names[0],
            yaxis_title=feature_names[1],
            zaxis_title=target_name,
            bgcolor="#0A0E17",
        ),
        paper_bgcolor="#0A0E17",
        margin=dict(l=20, r=20, t=40, b=20),
    )

    return fig


# Clean alias
plot_regression_fit = plot_regression_3b1b



