"""
AlgoPlay - High-Speed Flask Backend & REST API
Serves the interactive 3D single-page frontend and executes ML algorithms,
Plotly figure generation, X-Ray traces, Battle Arena benchmarks, and Quiz persistence.
"""

import os
import io
import json
import time
import tempfile
from typing import Any, Dict, List, Optional, Tuple

# Configure thread/cache environment early before importing NumPy/Matplotlib/Sklearn
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "algoplay_mpl"))

import numpy as np
import pandas as pd
import plotly
from flask import Flask, jsonify, render_template, request, send_file
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from algorithms.classification import (
    train_decision_tree_classifier,
    train_knn,
    train_logistic_regression,
    train_naive_bayes,
    train_random_forest_classifier,
    train_svm,
)
from algorithms.clustering import simulate_kmeans_steps, train_dbscan
from algorithms.educational_steps import (
    run_decision_tree_xray,
    run_kmeans_xray,
    run_knn_xray,
    run_linear_regression_xray,
)
from algorithms.regression import (
    train_decision_tree_regressor,
    train_linear_regression,
    train_polynomial_regression,
    train_random_forest_regressor,
)
from algorithms.tree_step_engine import (
    compute_root_candidates,
    diagnose_tree_fit,
    extract_tree_steps,
)
from preprocessing.data_loader import (
    load_classification_dataset,
    load_clustering_dataset,
    load_regression_dataset,
)
from preprocessing.transformers import prepare_supervised_data
from utils.db import get_overall_stats, get_quiz_history, init_db, record_quiz_result
from utils.metrics import compute_classification_metrics, compute_regression_metrics
from utils.quiz_bank import (
    find_question_by_id,
    get_quiz_algorithms,
    get_quiz_questions_filtered,
    get_topic_names,
    get_topic_quiz,
)
from utils.validation import (
    authenticate_comparison_dataset,
    validate_unlabeled_clustering_data,
)
from visualization.classification_plots import (
    plot_decision_boundary_3b1b,
    plot_knn_ripples,
    plot_logistic_sigmoid,
    plot_naive_bayes_densities,
    plot_svm_3d_kernel_trick,
    plot_svm_margin_ribbon,
)
from visualization.clustering_plots import plot_dbscan_points, plot_kmeans_step
from visualization.evaluation_plots import plot_arena_comparison
from visualization.regression_plots import plot_cost_function_valley, plot_regression_3b1b
from visualization.tree_plots import (
    plot_animated_tree_and_partition,
    plot_fit_diagnosis_curve,
    plot_root_candidate_splits,
    plot_tree_snapshot_at_step,
)

app = Flask(__name__, template_folder="templates", static_folder="static")
init_db()


def _fig_to_dict(fig) -> Dict[str, Any]:
    """Converts a Plotly Figure safely into JSON-serializable dict via Plotly JSON."""
    return json.loads(fig.to_json())


def _to_python_scalar(val: Any) -> Any:
    """Normalizes NumPy scalars and arrays for Flask JSON responses."""
    if isinstance(val, np.ndarray):
        return [_to_python_scalar(v) for v in val.tolist()]
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, dict):
        return {str(k): _to_python_scalar(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_python_scalar(v) for v in val]
    return val


def _df_to_records(df: pd.DataFrame, max_rows: int = 200) -> List[Dict[str, Any]]:
    """Converts a DataFrame slice into clean JSON records with no NaN objects."""
    clean = df.head(max_rows).where(pd.notnull(df.head(max_rows)), None)
    return _to_python_scalar(clean.to_dict(orient="records"))


def _split_arrays(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.25, classify: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Splits arrays reproducibly, stratifying classification targets when valid."""
    strat = None
    if classify:
        _, counts = np.unique(y, return_counts=True)
        if len(counts) > 1 and np.min(counts) >= 2:
            strat = y
    try:
        return train_test_split(X, y, test_size=test_size, random_state=42, stratify=strat)
    except ValueError:
        return train_test_split(X, y, test_size=test_size, random_state=42)


@app.route("/")
def index():
    """Serves the AlgoPlay single-page interface."""
    return render_template("index.html")


@app.route("/vendor/plotly.min.js")
def serve_plotly_js():
    """Streams bundled Plotly.js directly from installed plotly package for instant offline rendering."""
    plotly_js_path = os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js")
    if not os.path.exists(plotly_js_path):
        return jsonify({"error": "Local plotly.min.js not found"}), 404
    return send_file(plotly_js_path, mimetype="application/javascript", max_age=86400)


@app.route("/api/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "app": "AlgoPlay"})


# -----------------------------------------------------------------------------
# REGRESSION LAB API
# -----------------------------------------------------------------------------
@app.route("/api/regression", methods=["POST"])
def api_regression():
    payload = request.get_json(silent=True) or {}
    source = payload.get("source", "sandbox")
    model_type = payload.get("model_type", "Linear Regression")
    degree = int(payload.get("degree", 2))
    preset_name = payload.get("preset", "Synthetic Linear")
    noise = float(payload.get("noise", 2.0))
    manual_slope = payload.get("manual_slope", None)

    if source == "csv" and payload.get("csv_text"):
        df = pd.read_csv(io.StringIO(payload["csv_text"])).dropna()
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if len(num_cols) < 2:
            return jsonify({"error": "CSV must contain at least 2 numeric columns for regression."}), 400
        target_col = payload.get("target_col") or num_cols[-1]
        feature_cols = payload.get("feature_cols") or [c for c in num_cols if c != target_col]
        feature_name = feature_cols[0]
        X = df[[feature_name]].values.astype(float)
        y = df[target_col].values.astype(float)
    elif source == "preset":
        df, target_col = load_regression_dataset(preset_name, n_samples=120, noise=noise)
        num_cols = [c for c in df.columns if c != target_col]
        feature_name = num_cols[0]
        X = df[[feature_name]].values.astype(float)
        y = df[target_col].values.astype(float)
    else:
        raw_pts = payload.get("points") or [
            [1.0, 2.2],
            [2.0, 4.1],
            [3.0, 5.8],
            [4.0, 8.3],
            [5.0, 9.7],
            [6.0, 12.4],
            [7.0, 13.8],
        ]
        arr = np.array([[float(p[0]), float(p[1])] for p in raw_pts], dtype=float)
        if len(arr) < 3:
            return jsonify({"error": "Please provide at least 3 data points."}), 400
        X = arr[:, [0]]
        y = arr[:, 1]
        feature_name = "Study Hours (X)"
        target_col = "Exam Score (Y)"

    if len(X) >= 6:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    else:
        X_train, X_test, y_train, y_test = X, X, y, y

    if model_type == "Polynomial Regression":
        res = train_polynomial_regression(X_train, y_train, X_test, y_test, degree=max(2, min(6, degree)))
        coef_list = [float(c) for c in np.ravel(res["coef"])]
        terms = [f"{coef_list[i]:+.2f}x^{i+1}" for i in range(len(coef_list))]
        equation = f"y = {res['intercept']:.2f} " + " ".join(terms)
        optimal_slope = coef_list[0] if coef_list else 1.0
    else:
        res = train_linear_regression(X_train, y_train, X_test, y_test, fit_intercept=True)
        optimal_slope = float(np.ravel(res["coef"])[0])
        equation = f"y = {optimal_slope:.2f}x + {res['intercept']:.2f}"

    inspected_slope = float(manual_slope) if manual_slope is not None else optimal_slope

    fig_fit = plot_regression_3b1b(
        X,
        y,
        res["model"],
        feature_name=feature_name,
        target_name=target_col,
        title=f"{model_type} Fit & Squared Residual Boxes",
        show_error_squares=True,
        show_residuals=True,
    )
    fig_valley = plot_cost_function_valley(current_slope=inspected_slope, optimal_slope=optimal_slope)

    return jsonify(
        _to_python_scalar(
            {
                "equation": equation,
                "optimal_slope": round(optimal_slope, 4),
                "intercept": round(res["intercept"], 4),
                "train_time_ms": round(res["train_time_ms"], 3),
                "train_metrics": res["train_metrics"],
                "test_metrics": res["test_metrics"],
                "points": [[float(X[i, 0]), float(y[i])] for i in range(len(X))],
                "fig_fit": _fig_to_dict(fig_fit),
                "fig_valley": _fig_to_dict(fig_valley),
            }
        )
    )


# -----------------------------------------------------------------------------
# CLASSIFICATION LAB API (Logistic, KNN, SVM, Naive Bayes)
# -----------------------------------------------------------------------------
@app.route("/api/classification", methods=["POST"])
def api_classification():
    payload = request.get_json(silent=True) or {}
    algo = payload.get("algo", "knn").lower()
    source = payload.get("source", "sandbox")
    dataset_name = payload.get("dataset", "Synthetic Moons")
    noise = float(payload.get("noise", 0.18))

    if source == "csv" and payload.get("csv_text"):
        df = pd.read_csv(io.StringIO(payload["csv_text"])).dropna()
        if len(df.columns) < 2:
            return jsonify({"error": "CSV must contain at least 1 feature column and 1 target column."}), 400
        target_col = payload.get("target_col") or df.columns[-1]
        num_cols = [c for c in df.columns if c != target_col and pd.api.types.is_numeric_dtype(df[c])]
        if len(num_cols) < 1:
            return jsonify({"error": "CSV must have at least 1 numeric feature column."}), 400
        feat_cols = num_cols[:2] if len(num_cols) >= 2 else [num_cols[0], num_cols[0]]
        X = df[feat_cols].values.astype(float)
        y_raw = df[target_col].values
        unique_lbls = list(dict.fromkeys(y_raw.tolist()))
        lbl_to_int = {lbl: idx for idx, lbl in enumerate(unique_lbls)}
        y = np.array([lbl_to_int[v] for v in y_raw], dtype=int)
        class_names = [str(u) for u in unique_lbls]
        feature_names = feat_cols
    elif source == "preset":
        df, target_col = load_classification_dataset(dataset_name, n_samples=180, noise=noise)
        num_cols = [c for c in df.columns if c != target_col and pd.api.types.is_numeric_dtype(df[c])]
        feat_cols = num_cols[:2]
        X = df[feat_cols].values.astype(float)
        y_raw = df[target_col].values
        # Ensure clean integer class encoding for plotting & thresholds
        unique_lbls = list(dict.fromkeys(y_raw.tolist()))
        lbl_to_int = {lbl: idx for idx, lbl in enumerate(unique_lbls)}
        y = np.array([lbl_to_int[v] for v in y_raw], dtype=int)
        class_names = [str(u) for u in unique_lbls]
        feature_names = feat_cols
    else:
        raw_pts = payload.get("points") or [
            [-2.2, -1.4, 0], [-1.8, -0.8, 0], [-1.5, -1.9, 0], [-0.9, -1.2, 0], [-1.2, 0.2, 0], [-2.5, -0.4, 0],
            [1.6, 1.4, 1], [2.1, 0.9, 1], [1.2, 2.0, 1], [2.4, 1.8, 1], [0.9, 1.3, 1], [1.9, 2.3, 1],
        ]
        X = np.array([[float(p[0]), float(p[1])] for p in raw_pts], dtype=float)
        y = np.array([int(p[2]) for p in raw_pts], dtype=int)
        class_names = ["Class 0", "Class 1"]
        feature_names = ["Feature X₁", "Feature X₂"]

    if len(np.unique(y)) < 2 or len(X) < 6:
        return jsonify({"error": "Need at least 6 points across 2 classes."}), 400

    X_train, X_test, y_train, y_test = _split_arrays(X, y, test_size=0.25, classify=True)

    extra_fig = None
    extra_info: Dict[str, Any] = {}

    if algo == "logistic":
        C_val = float(payload.get("C", 1.0))
        threshold = float(payload.get("threshold", 0.5))
        res = train_logistic_regression(X_train, y_train, X_test, y_test, C=C_val, threshold=threshold)
        fig_main = plot_decision_boundary_3b1b(
            X, y, res["model"], feature_names=feature_names, title=f"Logistic Regression Boundary (C={C_val})"
        )
        extra_fig = plot_logistic_sigmoid(
            X, y, res["model"], feature_name=feature_names[0], threshold=threshold
        )

    elif algo == "svm":
        kernel = payload.get("kernel", "rbf")
        C_val = float(payload.get("C", 1.0))
        res = train_svm(X_train, y_train, X_test, y_test, kernel=kernel, C=C_val)
        fig_main = plot_svm_margin_ribbon(
            X_train, y_train, res["model"], feature_names=feature_names
        )
        extra_fig = plot_svm_3d_kernel_trick(X, y, feature_names=feature_names)
        extra_info["n_support_vectors"] = res.get("n_support_vectors", 0)

    elif algo == "naive_bayes":
        res = train_naive_bayes(X_train, y_train, X_test, y_test)
        fig_main = plot_decision_boundary_3b1b(
            X, y, res["model"], feature_names=feature_names, title="Gaussian Naive Bayes Decision Regions"
        )
        extra_fig = plot_naive_bayes_densities(X, y, feature_names=feature_names)

    else:  # Default: KNN
        k_val = max(1, min(len(X_train), int(payload.get("n_neighbors", 3))))
        metric = payload.get("metric", "euclidean")
        probe_x = float(payload.get("probe_x", float(np.mean(X[:, 0]))))
        probe_y = float(payload.get("probe_y", float(np.mean(X[:, 1]))))
        probe = np.array([probe_x, probe_y], dtype=float)

        res = train_knn(X_train, y_train, X_test, y_test, n_neighbors=k_val, metric=metric)
        fig_main = plot_knn_ripples(
            X_train, y_train, res["model"], probe, k_neighbors=k_val, feature_names=feature_names
        )
        pred_cls = int(res["model"].predict(probe.reshape(1, -1))[0])
        dists, idxs = res["model"].kneighbors(probe.reshape(1, -1), n_neighbors=k_val)
        neighbor_votes = [int(y_train[i]) for i in idxs[0]]
        extra_info = {
            "probe_prediction": pred_cls,
            "probe_label": class_names[pred_cls] if pred_cls < len(class_names) else str(pred_cls),
            "neighbor_votes": neighbor_votes,
            "nearest_distances": [round(float(d), 3) for d in dists[0]],
        }

    return jsonify(
        _to_python_scalar(
            {
                "algo": algo,
                "train_accuracy": round(res["train_metrics"]["Accuracy"] * 100.0, 2),
                "test_accuracy": round(res["test_metrics"]["Accuracy"] * 100.0, 2),
                "f1_score": round(res["test_metrics"]["F1"] * 100.0, 2),
                "train_time_ms": round(res["train_time_ms"], 3),
                "class_names": class_names,
                "points": [[float(X[i, 0]), float(X[i, 1]), int(y[i])] for i in range(len(X))],
                "fig_main": _fig_to_dict(fig_main),
                "fig_extra": _fig_to_dict(extra_fig) if extra_fig is not None else None,
                "extra_info": extra_info,
            }
        )
    )


# -----------------------------------------------------------------------------
# DECISION TREE STUDIO API
# -----------------------------------------------------------------------------
@app.route("/api/decision-tree", methods=["POST"])
def api_decision_tree():
    payload = request.get_json(silent=True) or {}
    source = payload.get("source", "preset")
    mode = payload.get("mode", "Classification")
    dataset_name = payload.get("dataset", "Synthetic Moons")
    criterion = payload.get("criterion", "gini" if mode == "Classification" else "squared_error")
    max_depth = int(payload.get("max_depth", 3))
    min_samples_split = int(payload.get("min_samples_split", 2))
    min_samples_leaf = int(payload.get("min_samples_leaf", 1))
    ccp_alpha = float(payload.get("ccp_alpha", 0.0))

    if source == "csv" and payload.get("csv_text"):
        df = pd.read_csv(io.StringIO(payload["csv_text"])).dropna()
        target_col = payload.get("target_col") or df.columns[-1]
        feature_cols = payload.get("feature_cols") or [c for c in df.columns if c != target_col][:2]
        if not feature_cols:
            return jsonify({"error": "CSV needs at least 1 feature column and 1 target column."}), 400
        # Auto-detect classification vs regression safely (handles pandas StringDtype)
        target_series = df[target_col]
        is_numeric = pd.api.types.is_numeric_dtype(target_series)
        if not is_numeric or target_series.nunique() <= 8:
            mode = "Classification"
            X_tr, X_te, y_tr_raw, y_te_raw, _, feat_names = prepare_supervised_data(
                df, feature_cols, target_col, test_size=0.25, stratify=False
            )
            X_all = np.vstack([X_tr, X_te])
            y_all_raw = np.concatenate([np.asarray(y_tr_raw), np.asarray(y_te_raw)])
            uniq = list(dict.fromkeys(y_all_raw.tolist()))
            m_map = {u: idx for idx, u in enumerate(uniq)}
            y_all = np.array([m_map[v] for v in y_all_raw], dtype=int)
            feature_names = feat_names[:2]
            X_all = X_all[:, : len(feature_names)]
        else:
            mode = "Regression"
            X_tr, X_te, y_tr, y_te, _, feat_names = prepare_supervised_data(
                df, feature_cols, target_col, test_size=0.25, stratify=False
            )
            X_all = np.vstack([X_tr, X_te])[:, :2]
            y_all = np.concatenate([np.asarray(y_tr, dtype=float), np.asarray(y_te, dtype=float)])
            feature_names = feat_names[:2]
    elif source == "sandbox" and payload.get("points"):
        pts = payload["points"]
        if len(pts) < 6:
            return jsonify({"error": "Need at least 6 points in sandbox."}), 400
        if mode == "Classification":
            X_all = np.array([[float(p[0]), float(p[1])] for p in pts], dtype=float)
            y_all = np.array([int(p[2]) for p in pts], dtype=int)
            feature_names = ["Feature X₁", "Feature X₂"]
        else:
            X_all = np.array([[float(p[0])] for p in pts], dtype=float)
            y_all = np.array([float(p[1]) for p in pts], dtype=float)
            feature_names = ["Feature X"]
    else:
        # Presets
        if mode == "Classification":
            df, tcol = load_classification_dataset(dataset_name, n_samples=180, noise=0.22)
            num_cols = [c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c])]
            feature_names = num_cols[:2]
            X_all = df[feature_names].values.astype(float)
            y_raw = df[tcol].values
            uniq = list(dict.fromkeys(y_raw.tolist()))
            m_map = {u: idx for idx, u in enumerate(uniq)}
            y_all = np.array([m_map[v] for v in y_raw], dtype=int)
        else:
            reg_name = "Synthetic Linear" if dataset_name not in ["Curved (Non-Linear)", "Diabetes"] else dataset_name
            df, tcol = load_regression_dataset(reg_name, n_samples=140, noise=2.0)
            num_cols = [c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c])]
            feature_names = num_cols[:1] if len(num_cols) == 1 else num_cols[:1]
            X_all = df[feature_names].values.astype(float)
            y_all = df[tcol].values.astype(float)

    if mode == "Classification" and criterion not in ["gini", "entropy"]:
        criterion = "gini"
    if mode == "Regression" and criterion not in ["squared_error", "absolute_error", "friedman_mse"]:
        criterion = "squared_error"

    X_train, X_test, y_train, y_test = _split_arrays(
        X_all, y_all, test_size=0.25, classify=(mode == "Classification")
    )

    if mode == "Classification":
        model = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            ccp_alpha=ccp_alpha,
            random_state=42,
        )
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_ms = (time.perf_counter() - t0) * 1000.0
        train_metrics = compute_classification_metrics(y_train, model.predict(X_train), model.predict_proba(X_train))
        test_metrics = compute_classification_metrics(y_test, model.predict(X_test), model.predict_proba(X_test))
        score_label = "Accuracy"
        train_score = train_metrics["Accuracy"]
        test_score = test_metrics["Accuracy"]
    else:
        model = DecisionTreeRegressor(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            ccp_alpha=ccp_alpha,
            random_state=42,
        )
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_ms = (time.perf_counter() - t0) * 1000.0
        train_metrics = compute_regression_metrics(y_train, model.predict(X_train))
        test_metrics = compute_regression_metrics(y_test, model.predict(X_test))
        score_label = "R² Score"
        train_score = train_metrics["R2"]
        test_score = test_metrics["R2"]

    # 1. Root Node Split Competition
    root_info = compute_root_candidates(X_train, y_train, feature_names, mode=mode, criterion=criterion)
    fig_root = plot_root_candidate_splits(root_info["candidates_df"], root_info["metric_label"])

    # 2. Step-by-Step Tree Structure & Animated + Instant Snapshots
    tree_steps = extract_tree_steps(model, X_train, feature_names, mode=mode)
    total_steps = len(tree_steps["split_order"])
    fig_animated = plot_animated_tree_and_partition(
        X_train, y_train, model, tree_steps, feature_names, mode=mode
    )

    # Precompute individual step snapshots (capped at 16 steps for fast sub-second response)
    max_precompute = min(total_steps, 16)
    step_figures = []
    step_narrations = []
    for k in range(max_precompute + 1):
        snap_fig = plot_tree_snapshot_at_step(X_train, y_train, model, tree_steps, feature_names, mode, k)
        step_figures.append(_fig_to_dict(snap_fig))
        if k == 0:
            step_narrations.append(
                f"Step 0 (Root Only): All {len(X_train)} training samples sit in Node #0 before any question is asked."
            )
        else:
            nid = tree_steps["split_order"][k - 1]
            info = tree_steps["nodes"][nid]
            q_text = f"{info['feature_name']} <= {info['threshold']:.2f}?"
            step_narrations.append(
                f"Step {k}/{total_steps}: Node #{nid} asks '{q_text}' "
                f"(Gain +{info['gain']:.4f}) -> sends {info['n_samples']} pts into YES (left) vs NO (right)."
            )

    # 3. Overfitting / Underfitting Doctor
    diag = diagnose_tree_fit(
        X_all,
        y_all,
        mode=mode,
        criterion=criterion,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        ccp_alpha=ccp_alpha,
    )
    fig_diag = plot_fit_diagnosis_curve(diag["sweep_df"], max_depth, metric_name=score_label)

    # Build lightweight readable step table for UI
    step_cards = []
    for idx_s, nid in enumerate(tree_steps["split_order"], start=1):
        info = tree_steps["nodes"][nid]
        step_cards.append(
            {
                "step": idx_s,
                "node_id": nid,
                "depth": info["depth"],
                "question": f"{info['feature_name']} <= {info['threshold']:.2f}?",
                "gain": round(float(info["gain"]), 4),
                "n_samples": int(info["n_samples"]),
                "impurity": round(float(info["impurity"]), 4),
            }
        )

    return jsonify(
        _to_python_scalar(
            {
                "mode": mode,
                "criterion": criterion,
                "feature_names": feature_names,
                "n_nodes": int(model.tree_.node_count),
                "n_leaves": int(model.get_n_leaves()),
                "actual_depth": int(model.get_depth()),
                "total_steps": total_steps,
                "train_time_ms": round(train_ms, 3),
                "score_label": score_label,
                "train_score": round(float(train_score), 4),
                "test_score": round(float(test_score), 4),
                "root_winner": root_info.get("winning_rule", ""),
                "root_impurity": round(float(root_info.get("root_impurity", 0.0)), 4),
                "root_candidates": _df_to_records(root_info["candidates_df"], max_rows=10),
                "fig_root": _fig_to_dict(fig_root),
                "fig_animated": _fig_to_dict(fig_animated),
                "step_figures": step_figures,
                "step_narrations": step_narrations,
                "step_cards": step_cards,
                "diagnosis": {
                    "status": diag["status"],
                    "badge": diag["headline"],
                    "why_happening": diag["why_happening"],
                    "solutions": diag["solutions"],
                    "gap": round(float(diag.get("gap", 0.0)), 4),
                    "recommended_params": diag["recommended_params"],
                },
                "fig_diagnosis": _fig_to_dict(fig_diag),
            }
        )
    )


# -----------------------------------------------------------------------------
# CLUSTERING LAB API (K-Means & DBSCAN)
# -----------------------------------------------------------------------------
@app.route("/api/clustering", methods=["POST"])
def api_clustering():
    payload = request.get_json(silent=True) or {}
    algo = payload.get("algo", "kmeans").lower()
    source = payload.get("source", "preset")
    dataset_name = payload.get("dataset", "Synthetic Blobs")
    n_samples = int(payload.get("n_samples", 180))

    if source == "csv":
        if not payload.get("csv_text"):
            return jsonify({"error": "No CSV content provided for clustering."}), 400
        try:
            df_raw = pd.read_csv(io.StringIO(payload["csv_text"]))
        except Exception as exc:
            return jsonify({"error": f"Invalid CSV format: {exc}"}), 400
        ok_unlabeled, err_unlabeled = validate_unlabeled_clustering_data(df=df_raw)
        if not ok_unlabeled:
            return jsonify({"error": err_unlabeled}), 400
        df = df_raw.dropna()
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        feature_names = num_cols[:2]
        X = df[feature_names].values.astype(float)
    elif source == "sandbox":
        pts = payload.get("points")
        if not pts or len(pts) < 5:
            return jsonify({"error": "Need at least 5 points for clustering."}), 400
        X = np.array([[float(p[0]), float(p[1])] for p in pts], dtype=float)
        feature_names = ["Coordinate X", "Coordinate Y"]
    else:
        ok_preset, err_preset = validate_unlabeled_clustering_data(dataset_name=dataset_name)
        if not ok_preset:
            return jsonify({"error": err_preset}), 400
        df = load_clustering_dataset(dataset_name, n_samples=n_samples)
        feature_names = df.columns.tolist()[:2]
        X = df[feature_names].values.astype(float)

    if algo == "dbscan":
        eps = float(payload.get("eps", 0.45))
        min_samples = int(payload.get("min_samples", 5))
        res = train_dbscan(X, eps=eps, min_samples=min_samples)
        fig = plot_dbscan_points(
            X,
            res["labels"],
            res["point_types"],
            eps=eps,
            min_samples=min_samples,
            feature_names=feature_names,
        )
        n_clusters = len([c for c in set(res["labels"].tolist()) if c != -1])
        n_border = int(np.sum(res["point_types"] == "Border"))
        raw_sil = res["metrics"].get("Silhouette_Score", 0.0)
        safe_sil = 0.0 if (raw_sil is None or np.isnan(raw_sil)) else float(raw_sil)
        return jsonify(
            _to_python_scalar(
                {
                    "algo": "dbscan",
                    "n_clusters": n_clusters,
                    "n_core": res["n_core"],
                    "n_border": n_border,
                    "n_noise": res["n_noise"],
                    "silhouette": round(safe_sil, 3),
                    "points": [[float(X[i, 0]), float(X[i, 1])] for i in range(len(X))],
                    "fig_main": _fig_to_dict(fig),
                }
            )
        )

    # K-Means: precompute all step figures once so client scrubbing is 0 ms instant
    n_clusters = max(2, min(len(X) - 1, int(payload.get("n_clusters", 3))))
    max_iter = max(2, min(15, int(payload.get("max_iter", 8))))
    steps = simulate_kmeans_steps(X, n_clusters=n_clusters, max_iter=max_iter, random_state=42)

    step_figures = []
    step_meta = []
    for idx_s, sdata in enumerate(steps):
        fig_s = plot_kmeans_step(X, sdata, steps[: idx_s + 1], feature_names=feature_names)
        step_figures.append(_fig_to_dict(fig_s))
        step_meta.append(
            {
                "iteration": int(sdata["iteration"]),
                "wcss": round(float(sdata["wcss"]), 2),
                "converged": bool(sdata.get("converged", False)),
            }
        )

    return jsonify(
        _to_python_scalar(
            {
                "algo": "kmeans",
                "n_clusters": n_clusters,
                "total_steps": len(steps),
                "step_meta": step_meta,
                "step_figures": step_figures,
                "points": [[float(X[i, 0]), float(X[i, 1])] for i in range(len(X))],
            }
        )
    )


# -----------------------------------------------------------------------------
# BATTLE ARENA API
# -----------------------------------------------------------------------------
@app.route("/api/battle-arena", methods=["POST"])
def api_battle_arena():
    payload = request.get_json(silent=True) or {}
    task = payload.get("task", "Classification")
    source = payload.get("source", "preset")
    dataset_name = payload.get("dataset", "Synthetic Moons" if task == "Classification" else "Synthetic Linear")
    noise = float(payload.get("noise", 0.2))
    test_size = float(payload.get("test_size", 0.25))
    selected_models = payload.get("selected_models")
    num_models = payload.get("num_models")

    if task not in ("Classification", "Regression"):
        return jsonify({"error": f"Unsupported task '{task}'. Choose Classification or Regression."}), 400

    # 1. Authenticate Dataset Before Running Benchmark
    if source == "csv":
        csv_text = payload.get("csv_text")
        if not csv_text:
            return jsonify({"error": "No CSV dataset uploaded for comparison.", "authentic": False}), 400
        try:
            df_raw = pd.read_csv(io.StringIO(csv_text))
        except Exception as exc:
            return jsonify({"error": f"Corrupted or unreadable CSV dataset: {exc}", "authentic": False}), 400
        raw_count = len(df_raw)
        df = df_raw.dropna()
        target_col = payload.get("target_col") or (df.columns[-1] if len(df.columns) else None)
        authentic, auth_err, auth_meta = authenticate_comparison_dataset(
            df, task=task, raw_row_count=raw_count, target_col=target_col
        )
        if not authentic:
            return jsonify({"error": auth_err, "authentic": False}), 400
        dataset_label = payload.get("dataset_label") or f"Custom CSV ({auth_meta['n_rows']} rows)"
    else:
        authentic, auth_err, auth_meta = authenticate_comparison_dataset(
            None, task=task, dataset_name=dataset_name
        )
        if not authentic:
            return jsonify({"error": auth_err, "authentic": False}), 400
        if task == "Classification":
            df, target_col = load_classification_dataset(dataset_name, n_samples=220, noise=noise)
        else:
            loader_name = "Synthetic Polynomial" if dataset_name == "Curved (Non-Linear)" else dataset_name
            df, target_col = load_regression_dataset(loader_name, n_samples=180, noise=noise * 8.0)
        dataset_label = dataset_name

    feature_cols = [c for c in df.columns if c != target_col]
    rows = []

    if task == "Classification":
        X_train, X_test, y_train, y_test, _, _ = prepare_supervised_data(
            df, feature_cols, target_col, test_size=test_size, stratify=True
        )
        all_contenders = [
            ("Logistic Regression", lambda: train_logistic_regression(X_train, y_train, X_test, y_test)),
            ("k-Nearest Neighbors", lambda: train_knn(X_train, y_train, X_test, y_test, n_neighbors=min(5, len(X_train)))),
            ("Decision Tree", lambda: train_decision_tree_classifier(X_train, y_train, X_test, y_test, max_depth=4)),
            ("Random Forest", lambda: train_random_forest_classifier(X_train, y_train, X_test, y_test, n_estimators=40)),
            ("Support Vector Machine", lambda: train_svm(X_train, y_train, X_test, y_test, kernel="rbf")),
            ("Naive Bayes", lambda: train_naive_bayes(X_train, y_train, X_test, y_test)),
        ]
        metric_label = "Accuracy"
    else:
        X_train, X_test, y_train, y_test, _, _ = prepare_supervised_data(
            df, feature_cols, target_col, test_size=test_size, stratify=False
        )
        all_contenders = [
            ("Linear Regression", lambda: train_linear_regression(X_train, y_train, X_test, y_test)),
            ("Polynomial (Deg 2)", lambda: train_polynomial_regression(X_train, y_train, X_test, y_test, degree=2)),
            ("Decision Tree", lambda: train_decision_tree_regressor(X_train, y_train, X_test, y_test, max_depth=4)),
            ("Random Forest", lambda: train_random_forest_regressor(X_train, y_train, X_test, y_test, n_estimators=40)),
        ]
        metric_label = "R² Score"

    # 2. Filter Selected Models & Validate Model Count
    contender_map = dict(all_contenders)
    if selected_models is not None:
        if not isinstance(selected_models, list) or len(selected_models) < 2:
            return jsonify({"error": "Please select at least 2 models to compare.", "authentic": True}), 400
        unknown = [m for m in selected_models if m not in contender_map]
        if unknown:
            return jsonify({"error": f"Unknown model(s) for {task}: {', '.join(unknown)}", "authentic": True}), 400
        if num_models is not None and int(num_models) != len(selected_models):
            return jsonify({
                "error": f"Selected {len(selected_models)} model(s), but you asked to compare {int(num_models)} models.",
                "authentic": True,
            }), 400
        contenders = [(name, contender_map[name]) for name in selected_models]
    elif num_models is not None:
        n_req = int(num_models)
        if n_req < 2 or n_req > len(all_contenders):
            return jsonify({
                "error": f"Choose between 2 and {len(all_contenders)} models for {task}.",
                "authentic": True,
            }), 400
        contenders = all_contenders[:n_req]
    else:
        contenders = all_contenders

    for name, runner in contenders:
        res = runner()
        if task == "Classification":
            rows.append(
                {
                    "Algorithm": name,
                    "Train Score": round(float(res["train_metrics"]["Accuracy"]), 4),
                    "Test Score": round(float(res["test_metrics"]["Accuracy"]), 4),
                    "F1 Score": round(float(res["test_metrics"]["F1"]), 4),
                    "Time (ms)": round(float(res["train_time_ms"]), 2),
                }
            )
        else:
            rows.append(
                {
                    "Algorithm": name,
                    "Train Score": round(float(res["train_metrics"]["R2"]), 4),
                    "Test Score": round(float(res["test_metrics"]["R2"]), 4),
                    "RMSE": round(float(res["test_metrics"]["RMSE"]), 3),
                    "Time (ms)": round(float(res["train_time_ms"]), 2),
                }
            )

    rows.sort(key=lambda r: r["Test Score"], reverse=True)
    champion = rows[0] if rows else {}
    fig = plot_arena_comparison(
        algo_names=[r["Algorithm"] for r in rows],
        train_scores=[r["Train Score"] for r in rows],
        test_scores=[r["Test Score"] for r in rows],
        times_ms=[r["Time (ms)"] for r in rows],
        metric_label=metric_label,
    )

    return jsonify(
        _to_python_scalar(
            {
                "authentic": True,
                "task": task,
                "dataset": dataset_label,
                "dataset_info": {
                    "rows": int(len(df)),
                    "features": int(len(feature_cols)),
                    "target": str(target_col),
                    "compared_count": len(rows),
                },
                "metric_label": metric_label,
                "champion": champion,
                "leaderboard": rows,
                "fig_comparison": _fig_to_dict(fig),
            }
        )
    )


# -----------------------------------------------------------------------------
# ALGORITHM X-RAY & CSV UPLOAD API
# -----------------------------------------------------------------------------
@app.route("/api/xray", methods=["POST"])
def api_xray():
    payload = request.get_json(silent=True) or {}
    algo = payload.get("algo", "knn").lower()

    if algo == "decision_tree":
        criterion = payload.get("criterion", "gini")
        custom_df = None
        if payload.get("csv_text"):
            try:
                custom_df = pd.read_csv(io.StringIO(payload["csv_text"]))
            except Exception:
                custom_df = None
        out = run_decision_tree_xray(criterion=criterion, custom_df=custom_df)
        best = out.get("best_split", {})
        return jsonify(
            _to_python_scalar(
                {
                    "algo": "decision_tree",
                    "root_impurity": round(float(out["parent_impurity"]), 4),
                    "winning_split": best,
                    "explanation": f"Winning root rule: {best.get('Feature', 'Rule')} <= {best.get('Threshold', '')} (Gain +{best.get('Information Gain', 0)})",
                    "dataset": _df_to_records(out["dataset"], 25),
                    "candidates": _df_to_records(out["split_table"], 20),
                }
            )
        )
    if algo == "kmeans":
        k = int(payload.get("initial_k", 2))
        custom_pts = payload.get("points")
        custom_centroids = payload.get("centroids")
        out = run_kmeans_xray(initial_k=k, custom_points=custom_pts, custom_centroids=custom_centroids)
        return jsonify(
            _to_python_scalar(
                {
                    "algo": "kmeans",
                    "initial_centroids": out["init_centroids"],
                    "new_centroids": out["new_centroids"],
                    "step_table": _df_to_records(out["dist_table"], 25),
                    "recompute_table": _df_to_records(out["recompute_table"], 10),
                    "explanation": "Euclidean distances to each centroid and recalculated cluster means.",
                }
            )
        )
    if algo == "linear_regression":
        custom_x = payload.get("custom_x")
        custom_y = payload.get("custom_y")
        if payload.get("csv_text"):
            try:
                df = pd.read_csv(io.StringIO(payload["csv_text"]))
                num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                if len(num_cols) >= 2:
                    custom_x = df[num_cols[0]].dropna().values[:50].tolist()
                    custom_y = df[num_cols[1]].dropna().values[:50].tolist()
            except Exception:
                pass
        out = run_linear_regression_xray(custom_x=custom_x, custom_y=custom_y)
        return jsonify(
            _to_python_scalar(
                {
                    "algo": "linear_regression",
                    "x_mean": round(float(out["x_mean"]), 4),
                    "y_mean": round(float(out["y_mean"]), 4),
                    "slope_m": round(float(out["slope_m"]), 4),
                    "intercept_b": round(float(out["intercept_c"]), 4),
                    "sum_xx": round(float(out["ss_xx"]), 4),
                    "sum_xy": round(float(out["ss_xy"]), 4),
                    "step_table": _df_to_records(out["table"], 25),
                    "explanation": f"OLS Closed-Form Fit: R² = {out['r2']:.4f}, RSS = {out['rss']:.3f}",
                }
            )
        )

    # Default: KNN X-Ray
    qx = float(payload.get("query_x", 3.5))
    qy = float(payload.get("query_y", 4.0))
    k = int(payload.get("k", 3))
    metric = payload.get("metric", "Euclidean")
    custom_pts = payload.get("points")
    custom_lbls = payload.get("labels")
    out = run_knn_xray(qx, qy, k=k, metric=metric, custom_points=custom_pts, custom_labels=custom_lbls)
    return jsonify(
        _to_python_scalar(
            {
                "algo": "knn",
                "predicted_class": out["predicted_class"],
                "vote_counts": out["vote_counts"],
                "confidence": round(float(out["confidence"]), 1),
                "step_table": _df_to_records(out["all_distances_table"], 25),
            }
        )
    )


@app.route("/api/upload-csv", methods=["POST"])
def api_upload_csv():
    csv_text = None
    scope = "general"
    if "file" in request.files and request.files["file"].filename:
        csv_text = request.files["file"].read().decode("utf-8", errors="replace")
        scope = request.form.get("scope", "general")
    else:
        payload = request.get_json(silent=True) or {}
        csv_text = payload.get("csv_text")
        scope = payload.get("scope", "general")

    if not csv_text:
        return jsonify({"error": "No CSV content received."}), 400

    try:
        df_raw = pd.read_csv(io.StringIO(csv_text))
        df = df_raw.dropna()
    except Exception as exc:
        return jsonify({"error": f"Invalid CSV: {exc}"}), 400

    if scope == "unsupervised":
        ok_unlabeled, err_unlabeled = validate_unlabeled_clustering_data(df=df_raw)
        if not ok_unlabeled:
            return jsonify({"error": err_unlabeled}), 400
        columns = df.columns.tolist()
        numeric_features = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
        return jsonify(
            _to_python_scalar(
                {
                    "columns": columns,
                    "numeric_features": numeric_features,
                    "suggested_target": None,
                    "suggested_mode": "Clustering",
                    "n_rows": len(df),
                    "preview": _df_to_records(df, 8),
                    "csv_text": csv_text,
                }
            )
        )

    if len(df) < 6 or len(df.columns) < 2:
        return jsonify({"error": "CSV must have at least 6 clean rows and 2 columns."}), 400

    columns = df.columns.tolist()
    target_col = columns[-1]
    is_num = pd.api.types.is_numeric_dtype(df[target_col])
    suggested_mode = "Classification" if (not is_num or df[target_col].nunique() <= 8) else "Regression"
    numeric_features = [c for c in columns if c != target_col and pd.api.types.is_numeric_dtype(df[c])]

    return jsonify(
        _to_python_scalar(
            {
                "columns": columns,
                "numeric_features": numeric_features,
                "suggested_target": target_col,
                "suggested_mode": suggested_mode,
                "n_rows": len(df),
                "raw_n_rows": len(df_raw),
                "preview": _df_to_records(df, 8),
                "csv_text": csv_text,
            }
        )
    )


# -----------------------------------------------------------------------------
# CHALLENGE MODE / TOPIC QUIZ API
# -----------------------------------------------------------------------------
@app.route("/api/quiz/topics", methods=["GET"])
def api_quiz_topics():
    topics = []
    for name in get_topic_names():
        meta = get_topic_quiz(name)
        topics.append(
            {
                "name": name,
                "subtitle": meta.get("description", ""),
                "icon": name.split()[0] if name else "🎯",
                "n_questions": len(meta.get("questions", [])),
                "practice_nav": meta.get("default_nav", "Decision Tree"),
            }
        )
    stats = get_overall_stats()
    history = get_quiz_history(limit=8)
    algorithms = get_quiz_algorithms()
    return jsonify(_to_python_scalar({"topics": topics, "algorithms": algorithms, "stats": stats, "history": history}))


@app.route("/api/quiz/multi-questions", methods=["POST"])
def api_quiz_multi_questions():
    payload = request.get_json(silent=True) or {}
    topics = payload.get("topics") or []
    algorithms = payload.get("algorithms") or []
    limit = payload.get("limit")

    if not topics and not algorithms:
        return jsonify({"error": "Please select at least one topic or algorithm to take a quiz on."}), 400

    limit_int = int(limit) if limit else None
    matched = get_quiz_questions_filtered(topics=topics, algorithms=algorithms, limit=limit_int)
    if not matched:
        return jsonify({"error": "No quiz questions matched your selected topics/algorithms."}), 404

    sanitized_qs = [
        {
            "index": idx,
            "qid": q["id"],
            "source_topic": q.get("source_topic", ""),
            "practice_nav": q.get("practice_nav", ""),
            "question": q["question"],
            "options": q["options"],
            "difficulty": q.get("difficulty", "Core"),
        }
        for idx, q in enumerate(matched)
    ]

    parts = list(topics) + list(algorithms)
    label = parts[0] if len(parts) == 1 else f"Custom Quiz ({len(parts)} selections)"
    return jsonify(
        _to_python_scalar(
            {
                "topic": label,
                "subtitle": f"{len(sanitized_qs)} questions drawn from your selected topics & algorithms.",
                "questions": sanitized_qs,
            }
        )
    )


@app.route("/api/quiz/questions", methods=["GET"])
def api_quiz_questions():
    topic_name = request.args.get("topic") or get_topic_names()[0]
    try:
        quiz_meta = get_topic_quiz(topic_name)
    except KeyError:
        return jsonify({"error": f"Unknown topic: {topic_name}"}), 404

    sanitized_qs = [
        {
            "index": idx,
            "question": q["question"],
            "options": q["options"],
            "difficulty": q.get("difficulty", "Core"),
        }
        for idx, q in enumerate(quiz_meta["questions"])
    ]
    return jsonify(
        _to_python_scalar(
            {
                "topic": topic_name,
                "subtitle": quiz_meta.get("description", ""),
                "practice_nav": quiz_meta.get("default_nav", "Decision Tree"),
                "questions": sanitized_qs,
            }
        )
    )


@app.route("/api/quiz/submit", methods=["POST"])
def api_quiz_submit():
    payload = request.get_json(silent=True) or {}
    topic_name = payload.get("topic") or get_topic_names()[0]
    answers = payload.get("answers") or {}
    qids = payload.get("qids")

    default_nav = "Decision Tree"
    if qids and isinstance(qids, list):
        questions = []
        for qid in qids:
            try:
                questions.append(find_question_by_id(qid))
            except KeyError:
                return jsonify({"error": f"Unknown question ID: {qid}"}), 404
        mode_label = f"Multi-Selection ({len(questions)} Qs)"
    else:
        try:
            quiz_meta = get_topic_quiz(topic_name)
        except KeyError:
            return jsonify({"error": f"Unknown topic: {topic_name}"}), 404
        questions = quiz_meta["questions"]
        default_nav = quiz_meta.get("default_nav", "Decision Tree")
        mode_label = "Topic Mastery (10 Qs)"

    total = len(questions)
    score = 0
    review = []

    for idx, q in enumerate(questions):
        chosen = answers.get(str(idx), answers.get(idx))
        options = q["options"]
        correct_idx = int(q["correct_idx"])
        correct = options[correct_idx]
        is_right = chosen == correct
        if is_right:
            score += 1

        wrong_reasons = q.get("wrong_reasons", [])
        if chosen in options:
            c_idx = options.index(chosen)
            why_wrong = wrong_reasons[c_idx] if c_idx < len(wrong_reasons) else "Check the concept explanation below."
        else:
            why_wrong = "You skipped this question — let's review the concept below!"

        review.append(
            {
                "index": idx,
                "qid": q.get("id", ""),
                "question": q["question"],
                "chosen": chosen,
                "correct": correct,
                "is_correct": is_right,
                "why_wrong": "" if is_right else why_wrong,
                "concept_lesson": q.get("concept_lesson", ""),
                "practice_nav": q.get("practice_nav", default_nav),
            }
        )

    accuracy = record_quiz_result(topic_name, mode_label, score, total)
    stats = get_overall_stats()
    history = get_quiz_history(limit=8)

    return jsonify(
        _to_python_scalar(
            {
                "topic": topic_name,
                "score": score,
                "total": total,
                "accuracy": round(float(accuracy), 1),
                "review": review,
                "stats": stats,
                "history": history,
            }
        )
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"AlgoPlay Flask Server starting -> http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
