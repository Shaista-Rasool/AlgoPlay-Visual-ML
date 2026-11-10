"""
ML LAB - Clustering Visualizations
Plotly and Matplotlib charts for K-Means iterations, Dendrograms, and DBSCAN density topologies.
"""

from typing import List, Dict, Any, Optional
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

CLUSTER_PALETTE = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899", "#06B6D4"]


def plot_clusters_2d(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: Optional[np.ndarray] = None,
    feature_names: List[str] = ["Coordinate X", "Coordinate Y"],
    title: str = "2D Cluster Assignments",
) -> go.Figure:
    """
    Renders 2D cluster scatter plot with optional cluster centroids.
    """
    fig = go.Figure()

    unique_labels = sorted(list(set(labels)))

    for idx, cluster_id in enumerate(unique_labels):
        mask = (labels == cluster_id)
        if cluster_id == -1:
            name = "Noise (-1)"
            color = "#94A3B8"
            symbol = "x"
        else:
            name = f"Cluster {cluster_id}"
            color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
            symbol = "circle"

        fig.add_trace(
            go.Scatter(
                x=X[mask, 0],
                y=X[mask, 1],
                mode="markers",
                name=name,
                marker=dict(
                    color=color,
                    symbol=symbol,
                    size=8,
                    opacity=0.85,
                    line=dict(color="#0F172A", width=0.5),
                ),
                hovertemplate=f"{name}<br>{feature_names[0]}: %{{x:.2f}}<br>{feature_names[1]}: %{{y:.2f}}<extra></extra>",
            )
        )

    # Centroids
    if centroids is not None and len(centroids) > 0:
        fig.add_trace(
            go.Scatter(
                x=centroids[:, 0],
                y=centroids[:, 1],
                mode="markers+text",
                name="Cluster Centroids (μ)",
                text=[f"μ_{i}" for i in range(len(centroids))],
                textposition="top center",
                marker=dict(
                    color="#DC2626",
                    symbol="diamond",
                    size=15,
                    line=dict(color="#FFFFFF", width=2),
                ),
                hovertemplate="Centroid %{text}<br>X: %{x:.2f}<br>Y: %{y:.2f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F8FAFC")),
        xaxis=dict(title=feature_names[0], gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        yaxis=dict(title=feature_names[1], gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        font=dict(color="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#CBD5E1")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig


def plot_kmeans_step(
    X: np.ndarray,
    step_data: Dict[str, Any],
    all_steps: List[Dict[str, Any]],
    feature_names: List[str] = ["Coordinate X", "Coordinate Y"],
) -> go.Figure:
    """
    Renders an authentic K-Means step with centroid positions, cluster assignments,
    and dotted trajectory lines indicating centroid migration paths across iterations.
    """
    iteration = step_data["iteration"]
    centroids = step_data["centroids"]
    labels = step_data["labels"]
    wcss = step_data.get("wcss", 0.0)

    fig = plot_clusters_2d(
        X,
        labels,
        centroids,
        feature_names=feature_names,
        title=f"K-Means Iteration {iteration} (WCSS / Inertia: {wcss:.2f})",
    )

    # Draw centroid historical trajectory paths up to current iteration
    if iteration > 0 and len(all_steps) > 1:
        n_clusters = len(centroids)
        for k in range(n_clusters):
            traj_x = [all_steps[step_idx]["centroids"][k, 0] for step_idx in range(iteration + 1)]
            traj_y = [all_steps[step_idx]["centroids"][k, 1] for step_idx in range(iteration + 1)]
            fig.add_trace(
                go.Scatter(
                    x=traj_x,
                    y=traj_y,
                    mode="lines+markers",
                    name=f"Centroid {k} Path" if k == 0 else None,
                    showlegend=(k == 0),
                    line=dict(color="#DC2626", width=2, dash="dash"),
                    marker=dict(size=6, color="#991B1B"),
                    hoverinfo="skip",
                )
            )

    return fig


def generate_dendrogram_figure(
    linkage_matrix: np.ndarray,
    n_clusters: int = 3,
) -> plt.Figure:
    """
    Generates a clean Matplotlib figure of the hierarchical clustering dendrogram
    with a colored cut-off threshold line.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))

    # Calculate threshold distance for cutting into n_clusters
    # linkage_matrix: [idx1, idx2, distance, sample_count]
    if len(linkage_matrix) >= n_clusters:
        cut_height = (linkage_matrix[-(n_clusters - 1), 2] + linkage_matrix[-(n_clusters), 2]) / 2.0
    else:
        cut_height = linkage_matrix[-1, 2] * 0.7

    dendrogram(
        linkage_matrix,
        ax=ax,
        truncate_mode="lastp",
        p=25,
        leaf_rotation=45.0,
        leaf_font_size=9.0,
        show_contracted=True,
        color_threshold=cut_height,
    )

    ax.axhline(
        y=cut_height,
        color="#EF4444",
        linestyle="--",
        linewidth=1.5,
        label=f"Cluster Cut-off (K={n_clusters}, Height={cut_height:.2f})",
    )

    ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Sample or Cluster Node Index", fontsize=10)
    ax.set_ylabel("Linkage Merge Distance (Height)", fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    return fig


def plot_dbscan_points(
    X: np.ndarray,
    labels: np.ndarray,
    point_types: np.ndarray,
    eps: float,
    min_samples: int,
    feature_names: List[str] = ["Coordinate X", "Coordinate Y"],
) -> go.Figure:
    """
    Renders DBSCAN points categorized by role: Core (filled circle),
    Border (ring circle), and Noise ('x' marker).
    """
    fig = go.Figure()

    # Noise points
    noise_mask = (labels == -1)
    if np.any(noise_mask):
        fig.add_trace(
            go.Scatter(
                x=X[noise_mask, 0],
                y=X[noise_mask, 1],
                mode="markers",
                name="Noise Points (-1)",
                marker=dict(symbol="x", size=10, color="#64748B", line=dict(width=1.5)),
                hovertemplate="Noise Point<br>X: %{x:.2f}<br>Y: %{y:.2f}<extra></extra>",
            )
        )

    # Core and Border points per cluster
    unique_clusters = [c for c in set(labels) if c != -1]
    for idx, c in enumerate(unique_clusters):
        color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]

        # Core
        core_mask = (labels == c) & (point_types == "Core")
        if np.any(core_mask):
            fig.add_trace(
                go.Scatter(
                    x=X[core_mask, 0],
                    y=X[core_mask, 1],
                    mode="markers",
                    name=f"Cluster {c} (Core)",
                    marker=dict(size=10, color=color, symbol="circle"),
                    hovertemplate=f"Cluster {c} [Core]<br>X: %{{x:.2f}}<br>Y: %{{y:.2f}}<extra></extra>",
                )
            )

        # Border
        border_mask = (labels == c) & (point_types == "Border")
        if np.any(border_mask):
            fig.add_trace(
                go.Scatter(
                    x=X[border_mask, 0],
                    y=X[border_mask, 1],
                    mode="markers",
                    name=f"Cluster {c} (Border)",
                    marker=dict(
                        size=8,
                        color="white",
                        line=dict(color=color, width=2),
                        symbol="circle",
                    ),
                    hovertemplate=f"Cluster {c} [Border]<br>X: %{{x:.2f}}<br>Y: %{{y:.2f}}<extra></extra>",
                )
            )

    fig.update_layout(
        title=dict(
            text=f"DBSCAN Density Topology (ε={eps:.2f}, Min Samples={min_samples})",
            font=dict(size=15, color="#F8FAFC"),
        ),
        xaxis=dict(title=feature_names[0], gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        yaxis=dict(title=feature_names[1], gridcolor="#1E293B", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#E2E8F0")),
        plot_bgcolor="#0A0E17",
        paper_bgcolor="#0A0E17",
        font=dict(color="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#CBD5E1")),
        margin=dict(l=40, r=30, t=50, b=40),
    )

    return fig
