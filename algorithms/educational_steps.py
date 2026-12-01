"""
ML LAB - Educational X-Ray Stepwise Mathematical Engines
Implements genuine, fully transparent mathematical walkthroughs for KNN,
Decision Trees, K-Means, and OLS Linear Regression on compact educational datasets.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# 1. KNN X-Ray Stepwise Engine
# -----------------------------------------------------------------------------
def run_knn_xray(
    query_x: float,
    query_y: float,
    k: int = 3,
    metric: str = "Euclidean",
    custom_points: Any = None,
    custom_labels: Any = None,
) -> Dict[str, Any]:
    """
    Computes step-by-step neighbor distances, rankings, and majority vote tally.
    Supports either the default 8-sample toy dataset or user-provided custom points & labels.
    """
    if custom_points is not None and len(custom_points) >= 2:
        sample_points = np.asarray(custom_points, dtype=float)
        if custom_labels is not None and len(custom_labels) == len(sample_points):
            sample_labels = np.asarray(custom_labels)
        else:
            sample_labels = np.array([f"Class {i % 2}" for i in range(len(sample_points))])
    else:
        # Small, intuitive 8-sample training dataset
        sample_points = np.array([
            [1.0, 2.0],
            [1.5, 1.8],
            [2.0, 3.0],
            [2.5, 2.5],
            [5.0, 6.0],
            [6.0, 5.0],
            [6.5, 6.5],
            [7.0, 6.0],
        ])
        sample_labels = np.array(["Class A", "Class A", "Class A", "Class A", "Class B", "Class B", "Class B", "Class B"])

    q = np.array([query_x, query_y])

    # 1. Step-by-step distance calculations
    rows = []
    distances = []
    for i in range(len(sample_points)):
        xi, yi = sample_points[i]
        dx = q[0] - xi
        dy = q[1] - yi

        if metric == "Manhattan":
            dist = abs(dx) + abs(dy)
            formula_str = f"|{q[0]:.2f} - {xi:.2f}| + |{q[1]:.2f} - {yi:.2f}| = {dist:.3f}"
        else:
            # Euclidean
            dist = np.sqrt(dx**2 + dy**2)
            formula_str = f"√(({q[0]:.2f} - {xi:.2f})² + ({q[1]:.2f} - {yi:.2f})²) = {dist:.3f}"

        distances.append(dist)
        rows.append({
            "Sample ID": f"P{i+1}",
            "Coordinate (X, Y)": f"({xi:.2f}, {yi:.2f})",
            "True Class": sample_labels[i],
            "Distance Formula": formula_str,
            "Distance": round(float(dist), 4),
        })

    # 2. Sort by distance
    dist_df = pd.DataFrame(rows).sort_values("Distance").reset_index(drop=True)
    dist_df["Rank"] = range(1, len(dist_df) + 1)

    # 3. Select top K neighbors
    top_k = dist_df.head(k).copy()
    vote_counts = top_k["True Class"].value_counts().to_dict()

    # 4. Majority vote
    predicted_class = max(vote_counts, key=vote_counts.get)
    confidence = (vote_counts[predicted_class] / k) * 100

    return {
        "points": sample_points,
        "labels": sample_labels,
        "query": q,
        "k": k,
        "metric": metric,
        "all_distances_table": dist_df,
        "top_k_table": top_k,
        "vote_counts": vote_counts,
        "predicted_class": predicted_class,
        "confidence": confidence,
    }


# -----------------------------------------------------------------------------
# 2. Decision Tree X-Ray Stepwise Engine
# -----------------------------------------------------------------------------
def calculate_impurity(labels: List[str], criterion: str = "gini") -> float:
    """Calculates Gini Impurity or Shannon Entropy."""
    if len(labels) == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / len(labels)
    if criterion == "entropy":
        # Shannon entropy
        return float(-np.sum([p * np.log2(p) for p in probs if p > 0]))
    else:
        # Gini impurity
        return float(1.0 - np.sum(probs**2))


def run_decision_tree_xray(
    criterion: str = "gini",
    custom_df: Any = None,
    target_col: Any = None,
) -> Dict[str, Any]:
    """
    Examines parent node impurity, evaluates all candidate feature splits,
    calculates child impurities and Information Gain, and selects the optimal root split.
    Accepts default 10-sample toy data or user custom DataFrame.
    """
    if custom_df is not None and isinstance(custom_df, pd.DataFrame) and len(custom_df) >= 3:
        data = custom_df.copy()
        if target_col and target_col in data.columns:
            target_name = target_col
        else:
            target_name = data.columns[-1]
        feature_cols = [c for c in data.columns if c != target_name and pd.api.types.is_numeric_dtype(data[c])]
        if not feature_cols:
            feature_cols = [data.columns[0]]
    else:
        # Small educational dataset: 10 samples, 2 features (Study Hours, Sleep Hours), Target: Exam Result
        data = pd.DataFrame({
            "Study_Hours": [1.5, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0, 6.5, 7.5, 8.0],
            "Sleep_Hours": [6.0, 7.5, 5.0, 8.0, 7.0, 6.5, 8.5, 7.0, 8.0, 6.0],
            "Pass_Exam": ["Fail", "Fail", "Fail", "Pass", "Pass", "Pass", "Pass", "Pass", "Pass", "Pass"],
        })
        target_name = "Pass_Exam"
        feature_cols = ["Study_Hours", "Sleep_Hours"]

    parent_labels = [str(x) for x in data[target_name].tolist()]
    parent_impurity = calculate_impurity(parent_labels, criterion)

    candidate_splits = []

    # Evaluate candidate split thresholds for each numerical feature
    for feature in feature_cols:
        values = sorted(data[feature].dropna().unique())
        if len(values) < 2:
            continue
        thresholds = [(values[i] + values[i + 1]) / 2.0 for i in range(len(values) - 1)]

        for thresh in thresholds:
            left_mask = data[feature] <= thresh
            right_mask = ~left_mask

            left_labels = [str(x) for x in data.loc[left_mask, target_name].tolist()]
            right_labels = [str(x) for x in data.loc[right_mask, target_name].tolist()]

            if len(left_labels) == 0 or len(right_labels) == 0:
                continue

            left_imp = calculate_impurity(left_labels, criterion)
            right_imp = calculate_impurity(right_labels, criterion)

            n_total = len(data)
            n_left = len(left_labels)
            n_right = len(right_labels)

            weighted_imp = (n_left / n_total) * left_imp + (n_right / n_total) * right_imp
            info_gain = parent_impurity - weighted_imp

            candidate_splits.append({
                "Feature": feature,
                "Threshold": round(thresh, 2),
                "Left Count (<=)": n_left,
                "Right Count (>)": n_right,
                "Left Impurity": round(left_imp, 4),
                "Right Impurity": round(right_imp, 4),
                "Weighted Impurity": round(weighted_imp, 4),
                "Information Gain": round(info_gain, 4),
            })

    split_df = pd.DataFrame(candidate_splits).sort_values("Information Gain", ascending=False).reset_index(drop=True)
    best_split = split_df.iloc[0].to_dict()

    return {
        "dataset": data,
        "criterion": criterion,
        "parent_impurity": round(parent_impurity, 4),
        "split_table": split_df,
        "best_split": best_split,
    }


# -----------------------------------------------------------------------------
# 3. K-Means X-Ray Stepwise Engine
# -----------------------------------------------------------------------------
def run_kmeans_xray(
    initial_k: int = 2,
    custom_points: Any = None,
    custom_centroids: Any = None,
) -> Dict[str, Any]:
    """
    Exposes authentic step-by-step arithmetic for K-Means:
    Coordinates -> Distance Matrix -> Cluster Assignment -> New Centroid Mean.
    Supports either the default 6 educational points or custom user points & centroids.
    """
    if custom_points is not None and len(custom_points) >= initial_k:
        points = np.asarray(custom_points, dtype=float)
        if custom_centroids is not None and len(custom_centroids) == initial_k:
            init_centroids = np.asarray(custom_centroids, dtype=float)
        else:
            # Pick first initial_k distinct points or quantile spread
            init_centroids = points[:initial_k].copy()
    else:
        # 6 points on 2D plane for clean arithmetic
        points = np.array([
            [1.0, 1.0],
            [1.5, 2.0],
            [2.0, 1.5],
            [6.0, 5.0],
            [7.0, 6.0],
            [6.5, 7.0],
        ])
        # Initial centroids picked explicitly for deterministic educational clarity
        init_centroids = np.array([[1.0, 1.0], [7.0, 6.0]]) if initial_k == 2 else np.array([[1.0, 1.0], [2.0, 1.5], [7.0, 6.0]])

    # Distance computation for Step 1
    dist_matrix = np.linalg.norm(points[:, np.newaxis, :] - init_centroids[np.newaxis, :, :], axis=2)
    assigned_clusters = np.argmin(dist_matrix, axis=1)

    # Recompute centroids as arithmetic mean
    new_centroids = np.zeros_like(init_centroids)
    recompute_steps = []
    for k in range(len(init_centroids)):
        cluster_pts = points[assigned_clusters == k]
        if len(cluster_pts) > 0:
            mean_pt = np.mean(cluster_pts, axis=0)
            new_centroids[k] = mean_pt
            coords_str = " + ".join([f"({p[0]}, {p[1]})" for p in cluster_pts])
            calc_str = f"Mean of {len(cluster_pts)} points: [{coords_str}] / {len(cluster_pts)} = ({mean_pt[0]:.2f}, {mean_pt[1]:.2f})"
        else:
            new_centroids[k] = init_centroids[k]
            calc_str = "No points assigned (centroid unchanged)"

        recompute_steps.append({
            "Cluster": f"Cluster {k}",
            "Points Assigned": len(cluster_pts),
            "Calculation Formula": calc_str,
            "New Centroid": f"({new_centroids[k, 0]:.2f}, {new_centroids[k, 1]:.2f})",
        })

    # Distance table for display
    dist_rows = []
    for i, pt in enumerate(points):
        row = {"Point ID": f"P{i+1}", "Coord (X, Y)": f"({pt[0]:.1f}, {pt[1]:.1f})"}
        for k in range(len(init_centroids)):
            row[f"Dist to μ_{k}"] = round(float(dist_matrix[i, k]), 3)
        row["Assigned Cluster"] = f"Cluster {assigned_clusters[i]}"
        dist_rows.append(row)

    dist_table = pd.DataFrame(dist_rows)
    recompute_table = pd.DataFrame(recompute_steps)

    return {
        "points": points,
        "init_centroids": init_centroids,
        "dist_table": dist_table,
        "recompute_table": recompute_table,
        "new_centroids": new_centroids,
    }


# -----------------------------------------------------------------------------
# 4. Linear Regression OLS X-Ray Stepwise Engine
# -----------------------------------------------------------------------------
def run_linear_regression_xray(
    custom_x: Any = None,
    custom_y: Any = None,
) -> Dict[str, Any]:
    """
    Exposes authentic Ordinary Least Squares (OLS) closed-form calculation:
    x̄, ȳ, SS_xx, SS_xy, slope m, intercept c, predictions ŷ, residuals e, and RSS.
    Supports either the default 6 educational points or custom user (X, Y) series.
    """
    if custom_x is not None and custom_y is not None and len(custom_x) >= 2 and len(custom_x) == len(custom_y):
        x = np.asarray(custom_x, dtype=float)
        y = np.asarray(custom_y, dtype=float)
    else:
        # 6 clean educational points
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        y = np.array([2.5, 3.8, 5.1, 7.2, 8.9, 10.4])

    n = len(x)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))

    dx = x - x_mean
    dy = y - y_mean

    ss_xx = float(np.sum(dx**2))
    ss_xy = float(np.sum(dx * dy))
    ss_yy = float(np.sum(dy**2))

    slope_m = ss_xy / ss_xx
    intercept_c = y_mean - slope_m * x_mean

    # Predictions and residuals
    y_pred = slope_m * x + intercept_c
    residuals = y - y_pred
    squared_residuals = residuals**2
    rss = float(np.sum(squared_residuals))
    r2 = 1.0 - (rss / ss_yy)

    # Stepwise calculation table
    step_rows = []
    for i in range(n):
        step_rows.append({
            "i": i + 1,
            "x_i": x[i],
            "y_i": y[i],
            "(x_i - x̄)": round(dx[i], 2),
            "(y_i - ȳ)": round(dy[i], 2),
            "(x_i - x̄)²": round(dx[i] ** 2, 2),
            "(x_i - x̄)(y_i - ȳ)": round(dx[i] * dy[i], 2),
            "ŷ_i (Predicted)": round(y_pred[i], 3),
            "e_i = (y - ŷ)": round(residuals[i], 3),
            "e_i² (Squared Error)": round(squared_residuals[i], 3),
        })

    calc_df = pd.DataFrame(step_rows)

    return {
        "n": n,
        "x": x,
        "y": y,
        "x_mean": x_mean,
        "y_mean": y_mean,
        "ss_xx": ss_xx,
        "ss_xy": ss_xy,
        "ss_yy": ss_yy,
        "slope_m": slope_m,
        "intercept_c": intercept_c,
        "rss": rss,
        "r2": r2,
        "table": calc_df,
    }
