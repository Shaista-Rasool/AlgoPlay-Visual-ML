"""
AlgoPlay - Model Evaluation & Battle Arena Visualizations
Dark neon Plotly charts for Confusion Matrices, ROC Curves, Complexity Curves, and Head-to-Head Arena Showdowns.
"""

from typing import List, Dict, Any, Optional
import numpy as np
import plotly.graph_objects as go


def plot_confusion_matrix_annotated(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
) -> go.Figure:
    """Renders high-contrast annotated Confusion Matrix heatmap on dark theme."""
    total = np.sum(cm)
    cm_pct = (cm / max(1, total)) * 100

    annotations = []
    max_val = max(1, np.max(cm))
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            cnt = cm[i, j]
            pct = cm_pct[i, j]

            cell_tag = ""
            if len(class_names) == 2:
                if i == 0 and j == 0:
                    cell_tag = " [TN]"
                elif i == 0 and j == 1:
                    cell_tag = " [FP]"
                elif i == 1 and j == 0:
                    cell_tag = " [FN]"
                elif i == 1 and j == 1:
                    cell_tag = " [TP]"

            cell_str = f"<b>{cnt}</b>{cell_tag}<br>({pct:.1f}%)"
            annotations.append(
                dict(
                    x=class_names[j],
                    y=class_names[i],
                    text=cell_str,
                    showarrow=False,
                    font=dict(size=14, color="#FFFFFF" if cnt < max_val * 0.72 else "#0F172A"),
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            colorscale=[[0.0, "#0F172A"], [0.5, "#0284C7"], [1.0, "#38BDF8"]],
            showscale=True,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F8FAFC")),
        xaxis=dict(title="Predicted Class", gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        yaxis=dict(title="Actual Class", autorange="reversed", gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        annotations=annotations,
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        font=dict(color="#E2E8F0"),
        margin=dict(l=60, r=40, t=55, b=50),
    )

    return fig


def plot_roc_curve(
    roc_data: Dict[str, Any],
    auc_score: float,
    current_threshold: Optional[float] = None,
) -> go.Figure:
    """Renders Receiver Operating Characteristic (ROC) curve on dark neon theme."""
    fpr = np.array(roc_data["fpr"])
    tpr = np.array(roc_data["tpr"])
    thresholds = np.array(roc_data["thresholds"])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess (AUC = 0.50)",
            line=dict(color="#64748B", width=2, dash="dash"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"ROC Curve (AUC = {auc_score:.3f})",
            line=dict(color="#38BDF8", width=3.5),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        )
    )

    if current_threshold is not None:
        idx = (np.abs(thresholds - current_threshold)).argmin()
        fig.add_trace(
            go.Scatter(
                x=[fpr[idx]],
                y=[tpr[idx]],
                mode="markers+text",
                name=f"Operating Point (T={current_threshold:.2f})",
                text=[f"T={current_threshold:.2f}"],
                textposition="bottom right",
                textfont=dict(color="#FDA4AF"),
                marker=dict(size=13, color="#F43F5E", symbol="circle", line=dict(color="#FFFFFF", width=2)),
                hovertemplate=f"Threshold: {thresholds[idx]:.2f}<br>FPR: {fpr[idx]:.3f}<br>TPR: {tpr[idx]:.3f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text=f"ROC Curve (AUC: {auc_score:.3f})", font=dict(size=16, color="#F8FAFC")),
        xaxis=dict(title="False Positive Rate", range=[-0.02, 1.02], gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        yaxis=dict(title="True Positive Rate (Recall)", range=[-0.02, 1.02], gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        font=dict(color="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#CBD5E1")),
        margin=dict(l=45, r=30, t=55, b=45),
    )

    return fig


def plot_generalization_curve(
    complexity_values: List[Any],
    train_scores: List[float],
    test_scores: List[float],
    param_name: str = "Model Complexity",
    metric_name: str = "R² Score",
) -> go.Figure:
    """Renders Training vs Validation score curve on high-contrast dark theme."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=complexity_values,
            y=train_scores,
            mode="lines+markers",
            name="Training Score",
            line=dict(color="#38BDF8", width=3),
            marker=dict(size=8),
            hovertemplate=f"{param_name}: %{{x}}<br>Train {metric_name}: %{{y:.3f}}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=complexity_values,
            y=test_scores,
            mode="lines+markers",
            name="Test Score",
            line=dict(color="#F43F5E", width=3, dash="dash"),
            marker=dict(size=8),
            hovertemplate=f"{param_name}: %{{x}}<br>Test {metric_name}: %{{y:.3f}}<extra></extra>",
        )
    )

    best_idx = int(np.argmax(test_scores))
    best_param = complexity_values[best_idx]
    best_score = test_scores[best_idx]

    fig.add_trace(
        go.Scatter(
            x=[best_param],
            y=[best_score],
            mode="markers+text",
            name="Optimal Complexity",
            text=["Optimal Fit"],
            textposition="top center",
            textfont=dict(color="#34D399"),
            marker=dict(size=15, color="#34D399", symbol="star", line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate=f"Optimal: {param_name}={best_param}<br>Score={best_score:.3f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text="Generalization: Underfitting vs Overfitting", font=dict(size=16, color="#F8FAFC")),
        xaxis=dict(title=param_name, gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        yaxis=dict(title=metric_name, gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        font=dict(color="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#CBD5E1")),
        margin=dict(l=45, r=30, t=55, b=45),
    )

    return fig


def plot_arena_comparison(
    algo_names: List[str],
    train_scores: List[float],
    test_scores: List[float],
    times_ms: List[float],
    metric_label: str = "Accuracy",
) -> go.Figure:
    """Renders crisp, dark-themed head-to-head Battle Arena bar comparison with visible numeric labels."""
    fig = go.Figure()

    # Train score bar
    fig.add_trace(
        go.Bar(
            name=f"Train {metric_label}",
            x=algo_names,
            y=train_scores,
            text=[f"{v:.3f}" for v in train_scores],
            textposition="outside",
            textfont=dict(color="#93C5FD", size=12),
            marker=dict(color="#38BDF8", line=dict(color="#0284C7", width=1.5)),
            hovertemplate=f"<b>%{{x}}</b><br>Train {metric_label}: <b>%{{y:.3f}}</b><extra></extra>",
        )
    )

    # Test score bar
    fig.add_trace(
        go.Bar(
            name=f"Test {metric_label}",
            x=algo_names,
            y=test_scores,
            text=[f"{v:.3f}" for v in test_scores],
            textposition="outside",
            textfont=dict(color="#6EE7B7", size=12),
            marker=dict(color="#34D399", line=dict(color="#059669", width=1.5)),
            hovertemplate=f"<b>%{{x}}</b><br>Test {metric_label}: <b>%{{y:.3f}}</b><extra></extra>",
        )
    )

    max_y = max([1.05] + list(train_scores) + list(test_scores)) * 1.15
    min_y = min([0.0] + list(train_scores) + list(test_scores))
    y_bottom = min_y * 1.15 if min_y < 0 else 0.0

    fig.update_layout(
        barmode="group",
        title=dict(
            text=f"⚔️ Battle Arena Showdown — {metric_label} Comparison",
            font=dict(size=17, color="#F8FAFC"),
        ),
        xaxis=dict(
            title="Competing Algorithms",
            gridcolor="#1E293B",
            tickfont=dict(color="#F1F5F9", size=12),
            title_font=dict(color="#CBD5E1", size=13),
        ),
        yaxis=dict(
            title=metric_label,
            range=[y_bottom, max_y],
            gridcolor="#1E293B",
            tickfont=dict(color="#CBD5E1", size=12),
            title_font=dict(color="#CBD5E1", size=13),
        ),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        font=dict(color="#F1F5F9"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1,
            font=dict(color="#E2E8F0", size=12),
            bgcolor="rgba(15, 23, 42, 0.7)",
        ),
        margin=dict(l=50, r=30, t=75, b=55),
        height=440,
    )

    return fig
