"""
AlgoPlay - Decision Tree Stepwise Growth & Fit Diagnostics Engine
Computes root node candidate splits, BFS node-by-node expansion steps with 2D cut segments,
partial tree predictions for animations, and real-time Overfitting/Underfitting diagnosis.
"""

from collections import deque
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split, LeaveOneOut


def _impurity_from_values(values: np.ndarray, mode: str, criterion: str) -> float:
    """Computes impurity (Gini/Entropy) for classification or error (MSE/MAE) for regression."""
    n = len(values)
    if n == 0:
        return 0.0
    if mode == "Classification":
        _, counts = np.unique(values, return_counts=True)
        probs = counts / n
        if criterion == "entropy":
            return float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
        return float(1.0 - np.sum(probs ** 2))
    else:
        y_num = values.astype(float)
        if criterion == "absolute_error":
            med = np.median(y_num)
            return float(np.mean(np.abs(y_num - med)))
        mean_val = np.mean(y_num)
        return float(np.mean((y_num - mean_val) ** 2))


def compute_root_candidates(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    mode: str = "Classification",
    criterion: str = "gini",
    max_candidates: int = 8,
) -> Dict[str, Any]:
    """
    Evaluates candidate split thresholds across features at the root node to show
    how the Decision Tree mathematically selects its very first Root split.
    """
    parent_imp = _impurity_from_values(y, mode, criterion)
    n_total = len(y)
    candidates = []

    for f_idx, f_name in enumerate(feature_names):
        col_vals = np.unique(np.sort(X[:, f_idx]))
        if len(col_vals) < 2:
            continue
        midpoints = (col_vals[:-1] + col_vals[1:]) / 2.0
        # Subsample evenly if many continuous thresholds exist
        if len(midpoints) > 25:
            indices = np.linspace(0, len(midpoints) - 1, 25, dtype=int)
            midpoints = midpoints[indices]

        for thresh in midpoints:
            left_mask = X[:, f_idx] <= thresh
            right_mask = ~left_mask
            n_left = int(np.sum(left_mask))
            n_right = int(np.sum(right_mask))
            if n_left == 0 or n_right == 0:
                continue

            left_imp = _impurity_from_values(y[left_mask], mode, criterion)
            right_imp = _impurity_from_values(y[right_mask], mode, criterion)
            weighted_imp = (n_left / n_total) * left_imp + (n_right / n_total) * right_imp
            gain = parent_imp - weighted_imp

            candidates.append({
                "Question": f"{f_name} ≤ {thresh:.2f}",
                "Feature": f_name,
                "Threshold": round(float(thresh), 3),
                "Left Count (YES)": n_left,
                "Right Count (NO)": n_right,
                "Left Impurity": round(left_imp, 4),
                "Right Impurity": round(right_imp, 4),
                "Weighted Child Impurity": round(weighted_imp, 4),
                "Gain (Improvement)": round(gain, 4),
            })

    if not candidates:
        empty_df = pd.DataFrame(columns=["Question", "Feature", "Threshold", "Gain (Improvement)"])
        return {
            "parent_impurity": round(parent_imp, 4),
            "metric_label": criterion.upper(),
            "candidates_df": empty_df,
            "best_candidate": None,
        }

    cand_df = pd.DataFrame(candidates).sort_values("Gain (Improvement)", ascending=False).reset_index(drop=True)
    # Keep top distinct best cuts across features plus top overall
    top_df = cand_df.head(max_candidates).copy()

    metric_map = {
        "gini": "Gini Impurity",
        "entropy": "Shannon Entropy",
        "squared_error": "Mean Squared Error (MSE)",
        "absolute_error": "Mean Absolute Error (MAE)",
    }

    return {
        "parent_impurity": round(parent_imp, 4),
        "metric_label": metric_map.get(criterion, criterion.upper()),
        "candidates_df": top_df,
        "best_candidate": top_df.iloc[0].to_dict(),
    }


def _assign_tree_layout_positions(tree_, node_id: int, depth: int, leaf_counter: List[int], positions: Dict[int, Tuple[float, float]]):
    """Assigns non-overlapping (x, y) coordinates via post-order leaf indexing."""
    left = int(tree_.children_left[node_id])
    right = int(tree_.children_right[node_id])

    if left == -1 and right == -1:
        x = float(leaf_counter[0])
        leaf_counter[0] += 1
        positions[node_id] = (x, float(-depth))
        return x

    lx = _assign_tree_layout_positions(tree_, left, depth + 1, leaf_counter, positions)
    rx = _assign_tree_layout_positions(tree_, right, depth + 1, leaf_counter, positions)
    x = (lx + rx) / 2.0
    positions[node_id] = (x, float(-depth))
    return x


def extract_tree_steps(
    model,
    X: np.ndarray,
    feature_names: List[str],
    mode: str = "Classification",
) -> Dict[str, Any]:
    """
    Extracts BFS node-by-node growth steps, non-overlapping diagram positions,
    and 2D/1D split boundary line segments for synchronized visual animation.
    """
    tree_ = model.tree_
    positions: Dict[int, Tuple[float, float]] = {}
    _assign_tree_layout_positions(tree_, 0, 0, [0], positions)

    # Normalize X positions into [0, 1] for crisp layout scaling
    all_x = [pos[0] for pos in positions.values()]
    min_x, max_x = min(all_x), max(all_x)
    span_x = max(1e-6, max_x - min_x)
    if span_x > 1e-6:
        positions = {nid: ((px - min_x) / span_x, py) for nid, (px, py) in positions.items()}
    else:
        positions = {nid: (0.5, py) for nid, (_, py) in positions.items()}

    # Bounds for 2D / 1D split segments
    x0_min, x0_max = float(X[:, 0].min() - 0.6), float(X[:, 0].max() + 0.6)
    x1_min, x1_max = (float(X[:, 1].min() - 0.6), float(X[:, 1].max() + 0.6)) if X.shape[1] >= 2 else (0.0, 1.0)

    # BFS traversal to build step-by-step growth sequence and region bounding boxes
    nodes_info: Dict[int, Dict[str, Any]] = {}
    split_order: List[int] = []
    queue = deque([(0, 0, None, None, (x0_min, x0_max, x1_min, x1_max))])

    while queue:
        nid, depth, parent_id, branch_dir, bbox = queue.popleft()
        left = int(tree_.children_left[nid])
        right = int(tree_.children_right[nid])
        f_idx = int(tree_.feature[nid])
        is_leaf = (f_idx == -2)
        thresh = float(tree_.threshold[nid]) if not is_leaf else None
        imp = float(tree_.impurity[nid])
        n_samples = int(tree_.n_node_samples[nid])

        if mode == "Classification":
            cls_idx = int(np.argmax(tree_.value[nid][0]))
            pred_val = str(model.classes_[cls_idx]) if hasattr(model, "classes_") else str(cls_idx)
        else:
            pred_val = f"{float(tree_.value[nid][0][0]):.2f}"

        f_name = feature_names[f_idx] if (not is_leaf and f_idx < len(feature_names)) else None

        # Compute child bounding boxes & exact cut segment for 2D/1D rendering
        segment = None
        if not is_leaf:
            split_order.append(nid)
            bx0, bx1, by0, by1 = bbox
            if f_idx == 0:
                segment = (thresh, by0, thresh, by1)
                left_box = (bx0, min(bx1, thresh), by0, by1)
                right_box = (max(bx0, thresh), bx1, by0, by1)
            else:
                segment = (bx0, thresh, bx1, thresh)
                left_box = (bx0, bx1, by0, min(by1, thresh))
                right_box = (bx0, bx1, max(by0, thresh), by1)

            queue.append((left, depth + 1, nid, "YES", left_box))
            queue.append((right, depth + 1, nid, "NO", right_box))

        # Gain calculation if internal split
        gain = 0.0
        if not is_leaf:
            n_l = int(tree_.n_node_samples[left])
            n_r = int(tree_.n_node_samples[right])
            imp_l = float(tree_.impurity[left])
            imp_r = float(tree_.impurity[right])
            gain = imp - ((n_l / max(1, n_samples)) * imp_l + (n_r / max(1, n_samples)) * imp_r)

        nodes_info[nid] = {
            "node_id": nid,
            "depth": depth,
            "parent_id": parent_id,
            "branch_dir": branch_dir,
            "is_leaf": is_leaf,
            "feature_idx": f_idx,
            "feature_name": f_name,
            "threshold": thresh,
            "impurity": imp,
            "n_samples": n_samples,
            "left_child": left,
            "right_child": right,
            "prediction": pred_val,
            "gain": max(0.0, float(gain)),
            "pos": positions[nid],
            "segment": segment,
        }

    return {
        "nodes": nodes_info,
        "split_order": split_order,
        "bounds": (x0_min, x0_max, x1_min, x1_max),
    }


def predict_partial_tree(model, active_splits: set, X_grid: np.ndarray, mode: str) -> np.ndarray:
    """
    Predicts classes (as integer indices into model.classes_) or regression values
    using only internal nodes unlocked in `active_splits`.
    """
    tree_ = model.tree_
    n_pts = len(X_grid)
    preds = np.zeros(n_pts, dtype=float)

    for i in range(n_pts):
        node = 0
        row = X_grid[i]
        while node in active_splits and tree_.feature[node] != -2:
            f_idx = int(tree_.feature[node])
            if row[f_idx] <= tree_.threshold[node]:
                node = int(tree_.children_left[node])
            else:
                node = int(tree_.children_right[node])

        if mode == "Classification":
            preds[i] = int(np.argmax(tree_.value[node][0]))
        else:
            preds[i] = float(tree_.value[node][0][0])

    return preds


def diagnose_tree_fit(
    X: np.ndarray,
    y: np.ndarray,
    mode: str = "Classification",
    criterion: str = "gini",
    max_depth: int = 3,
    min_samples_leaf: int = 1,
    ccp_alpha: float = 0.0,
) -> Dict[str, Any]:
    """
    Evaluates Train vs Validation generalization across depths 1..7 and detects
    Underfitting, Overfitting, or Balanced Fit with actionable solutions.
    """
    n_samples = len(X)
    depth_sweep = list(range(1, 8))
    sweep_rows = []

    # Prepare train/val split safely
    use_holdout = n_samples >= 12
    if use_holdout:
        strat = None
        if mode == "Classification":
            _, counts = np.unique(y, return_counts=True)
            if len(counts) >= 2 and np.min(counts) >= 2:
                strat = y
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.25, random_state=42, stratify=strat)
    else:
        X_tr, y_tr = X, y
        X_val, y_val = X, y

    def _build_tree(d: int, msl: int, alpha: float):
        if mode == "Classification":
            return DecisionTreeClassifier(
                max_depth=d, min_samples_leaf=msl, ccp_alpha=alpha, criterion=criterion, random_state=42
            )
        return DecisionTreeRegressor(
            max_depth=d, min_samples_leaf=msl, ccp_alpha=alpha, criterion=criterion, random_state=42
        )

    # Current tree metrics
    cur_model = _build_tree(max_depth, min_samples_leaf, ccp_alpha)
    cur_model.fit(X_tr, y_tr)
    cur_train = float(cur_model.score(X_tr, y_tr))

    if use_holdout:
        cur_test = float(cur_model.score(X_val, y_val))
    elif n_samples >= 5:
        # Leave-one-out proxy for tiny sandboxes
        loo = LeaveOneOut()
        correct = 0
        y_preds = []
        y_trues = []
        for tr_i, te_i in loo.split(X):
            m = _build_tree(max_depth, min_samples_leaf, ccp_alpha)
            m.fit(X[tr_i], y[tr_i])
            if mode == "Classification":
                if m.predict(X[te_i])[0] == y[te_i][0]:
                    correct += 1
            else:
                y_preds.append(float(m.predict(X[te_i])[0]))
                y_trues.append(float(y[te_i][0]))
        if mode == "Classification":
            cur_test = correct / n_samples
        else:
            ss_res = np.sum((np.array(y_trues) - np.array(y_preds)) ** 2)
            ss_tot = np.sum((np.array(y_trues) - np.mean(y_trues)) ** 2)
            cur_test = float(1.0 - ss_res / max(1e-8, ss_tot))
    else:
        cur_test = cur_train

    # Sweep depths 1..7 for complexity curve
    for d in depth_sweep:
        m = _build_tree(d, min_samples_leaf, ccp_alpha)
        m.fit(X_tr, y_tr)
        tr_sc = float(m.score(X_tr, y_tr))
        te_sc = float(m.score(X_val, y_val)) if use_holdout else tr_sc
        sweep_rows.append({"Depth": d, "Train Score": round(tr_sc, 4), "Validation Score": round(te_sc, 4)})

    sweep_df = pd.DataFrame(sweep_rows)

    # Find best validation depth
    best_row = sweep_df.loc[sweep_df["Validation Score"].idxmax()]
    best_depth = int(best_row["Depth"])
    best_val_score = float(best_row["Validation Score"])

    # Check leaf anomaly (1-sample leaves indicating noise memorization)
    tree_ = cur_model.tree_
    actual_depth = int(cur_model.get_depth())
    n_leaves = int(cur_model.get_n_leaves())
    tiny_leaves = sum(
        1 for nid in range(tree_.node_count)
        if tree_.children_left[nid] == -1 and tree_.n_node_samples[nid] == 1
    )

    gap = cur_train - cur_test
    low_thresh = 0.72 if mode == "Classification" else 0.55

    # Diagnosis decision
    if (actual_depth <= 1 and best_val_score > cur_test + 0.04) or (cur_train < low_thresh and cur_test < low_thresh):
        status = "underfitting"
        headline = "❄️ Underfitting Detected (Tree is Too Simple)"
        why = (
            f"Your tree is too shallow (`depth = {actual_depth}`, only `{n_leaves}` leaves). "
            f"Both Train score (`{cur_train*100:.1f}%`) and Test score (`{cur_test*100:.1f}%`) are low because the tree barely asked 1 simple question — "
            f"it drew too few straight cuts and missed the real pattern in the data!"
        )
        rec_depth = min(5, max(2, best_depth))
        solutions = [
            f"<strong>1. Increase Max Depth:</strong> Let the tree grow deeper (try <code>Depth = {rec_depth}</code>) so it can ask follow-up questions.",
            "<strong>2. Lower Min Samples per Leaf:</strong> If <code>min_samples_leaf</code> is too large, branches cannot split — try setting it to <code>1</code> or <code>2</code>.",
            "<strong>3. Reduce Pruning (ccp_alpha):</strong> Strong pruning chops off useful branches before they can learn.",
        ]
        recommended_params = {"max_depth": rec_depth, "min_samples_leaf": 1, "ccp_alpha": 0.0}

    elif gap > 0.10 or (actual_depth >= 4 and tiny_leaves >= 2 and cur_train >= 0.90) or (tiny_leaves >= 1 and n_samples < 15 and actual_depth >= 3):
        status = "overfitting"
        headline = "🔥 Overfitting Detected (Tree Memorized Noise!)"
        why = (
            f"Your tree grew too deep (`depth = {actual_depth}`, creating `{n_leaves}` leaves — `{tiny_leaves}` of which wrap around just 1 single lonely point!). "
            f"Train score is very high (`{cur_train*100:.1f}%`), while unseen Test score dropped (`{cur_test*100:.1f}%`, Gap = `{gap*100:.1f}%`). "
            "That means the tree memorized noisy outliers instead of learning the general rule!"
        )
        rec_depth = max(2, min(3, best_depth))
        rec_msl = max(2, min(4, n_samples // 10 + 1))
        solutions = [
            f"<strong>1. Pre-Pruning (Limit Max Depth):</strong> Cap depth at <code>{rec_depth}</code> so the tree stops before creating tiny noise boxes.",
            f"<strong>2. Increase Min Samples per Leaf:</strong> Raise it to <code>{rec_msl}</code> — now no leaf can trap just 1 stray outlier point!",
            "<strong>3. Post-Pruning (ccp_alpha):</strong> Add gentle pruning like <code>ccp_alpha = 0.015</code> to trim weak noisy branches automatically.",
        ]
        recommended_params = {"max_depth": rec_depth, "min_samples_leaf": rec_msl, "ccp_alpha": 0.01}

    else:
        status = "optimal"
        headline = "✅ Balanced Sweet Spot (Just Right!)"
        why = (
            f"Nice balance! Both Train score (`{cur_train*100:.1f}%`) and Test score (`{cur_test*100:.1f}%`) are strong and close together (`depth = {actual_depth}`, `{n_leaves}` leaves). "
            "Your tree learned the real pattern while ignoring random noise!"
        )
        solutions = [
            "Try a live experiment: drag <strong>Max Depth</strong> down to <code>1</code> to trigger <em>Underfitting</em>, or push it up to <code>7</code> with small leaf size to see <em>Overfitting</em> appear!"
        ]
        recommended_params = {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf, "ccp_alpha": ccp_alpha}

    return {
        "status": status,
        "headline": headline,
        "why_happening": why,
        "solutions": solutions,
        "recommended_params": recommended_params,
        "train_score": cur_train,
        "test_score": cur_test,
        "gap": gap,
        "actual_depth": actual_depth,
        "n_leaves": n_leaves,
        "tiny_leaves": tiny_leaves,
        "best_depth": best_depth,
        "sweep_df": sweep_df,
        "metric_name": "Accuracy" if mode == "Classification" else "R² Score",
    }
