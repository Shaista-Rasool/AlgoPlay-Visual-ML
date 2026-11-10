"""
ML LAB - Clustering Algorithms Module
Implements K-Means, Hierarchical (Agglomerative), and DBSCAN.
Includes step-by-step state tracker for K-Means iterations.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from scipy.cluster.hierarchy import linkage
from utils.metrics import compute_clustering_metrics


def train_kmeans(X: np.ndarray, n_clusters: int = 3, random_state: int = 42) -> Dict[str, Any]:
    """Trains standard Scikit-Learn KMeans."""
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = model.fit_predict(X)
    metrics = compute_clustering_metrics(X, labels)

    return {
        "model": model,
        "labels": labels,
        "centroids": model.cluster_centers_,
        "inertia": float(model.inertia_),
        "n_iter": model.n_iter_,
        "metrics": metrics,
    }


def simulate_kmeans_steps(X: np.ndarray, n_clusters: int = 3, max_iter: int = 8, random_state: int = 42) -> List[Dict[str, Any]]:
    """
    Step-by-step authentic K-Means iteration tracker for educational animation.
    Yields intermediate states: (iteration, centroids, labels, distance_matrix).
    """
    np.random.seed(random_state)
    n_samples = len(X)

    # Initialize centroids randomly from points
    init_indices = np.random.choice(n_samples, size=n_clusters, replace=False)
    centroids = X[init_indices].copy()

    history = []

    for it in range(max_iter):
        # 1. Compute distances from all points to centroids
        # Shape: (n_samples, n_clusters)
        distances = np.linalg.norm(X[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2)
        # 2. Assign points to nearest centroid
        labels = np.argmin(distances, axis=1)

        history.append({
            "iteration": it,
            "centroids": centroids.copy(),
            "labels": labels.copy(),
            "distances": distances.copy(),
            "wcss": float(np.sum(np.min(distances, axis=1) ** 2)),
        })

        # 3. Recalculate centroids
        new_centroids = np.zeros_like(centroids)
        for k in range(n_clusters):
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                new_centroids[k] = np.mean(cluster_points, axis=0)
            else:
                new_centroids[k] = centroids[k]

        # Check convergence
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < 1e-4:
            break

    # Final converged state
    distances = np.linalg.norm(X[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2)
    labels = np.argmin(distances, axis=1)
    history.append({
        "iteration": len(history),
        "centroids": centroids.copy(),
        "labels": labels.copy(),
        "distances": distances.copy(),
        "wcss": float(np.sum(np.min(distances, axis=1) ** 2)),
        "converged": True,
    })

    return history


def train_hierarchical(
    X: np.ndarray,
    n_clusters: int = 3,
    metric: str = "euclidean",
    linkage_method: str = "ward",
) -> Dict[str, Any]:
    """Trains Agglomerative Hierarchical Clustering and computes linkage matrix for dendrogram."""
    # For ward linkage, metric must be euclidean
    if linkage_method == "ward":
        metric = "euclidean"

    model = AgglomerativeClustering(n_clusters=n_clusters, metric=metric, linkage=linkage_method)
    labels = model.fit_predict(X)
    metrics = compute_clustering_metrics(X, labels)

    # Compute linkage matrix for dendrogram plotting
    Z = linkage(X, method=linkage_method, metric=metric)

    return {
        "model": model,
        "labels": labels,
        "linkage_matrix": Z,
        "n_clusters": n_clusters,
        "metrics": metrics,
    }


def train_dbscan(X: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> Dict[str, Any]:
    """
    Trains DBSCAN and classifies samples into Core, Border, and Noise points.
    """
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)

    core_indices = set(model.core_sample_indices_)
    point_types = []
    for i, label in enumerate(labels):
        if label == -1:
            point_types.append("Noise")
        elif i in core_indices:
            point_types.append("Core")
        else:
            point_types.append("Border")

    metrics = compute_clustering_metrics(X, labels)

    return {
        "model": model,
        "labels": labels,
        "eps": eps,
        "min_samples": min_samples,
        "point_types": np.array(point_types),
        "n_core": len(core_indices),
        "n_noise": int(np.sum(labels == -1)),
        "metrics": metrics,
    }
