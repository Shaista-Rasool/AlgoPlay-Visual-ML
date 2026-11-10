"""
ML LAB - Model Evaluation Metrics Calculator
Computes genuine evaluation metrics from actual predictions using scikit-learn.
"""

from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    silhouette_score,
    davies_bouldin_score,
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes genuine regression evaluation metrics: MAE, MSE, RMSE, R-squared.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes genuine classification metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, and ROC-AUC.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = float(accuracy_score(y_true, y_pred))
    classes = np.unique(y_true)
    is_binary = len(classes) == 2

    if is_binary:
        # Binary classification
        pos_label = classes[1] if isinstance(classes[0], (int, np.integer)) else classes[-1]
        try:
            prec = float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
            rec = float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
            f1 = float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
        except Exception:
            prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
            rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
            f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    else:
        # Multi-class classification (use weighted averages)
        prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred)

    auc_val = None
    roc_data = None
    if y_prob is not None:
        try:
            if is_binary:
                # Use probabilities for positive class
                prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                fpr, tpr, thresholds = roc_curve(y_true, prob_pos, pos_label=pos_label)
                auc_val = float(roc_auc_score(y_true, prob_pos))
                roc_data = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thresholds.tolist()}
            else:
                if y_prob.ndim == 2 and y_prob.shape[1] == len(classes):
                    auc_val = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
        except Exception:
            auc_val = None
            roc_data = None

    result = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "Confusion_Matrix": cm,
        "Classes": classes,
        "Is_Binary": is_binary,
        "AUC": auc_val,
        "ROC_Data": roc_data,
    }

    # Extract TP, FP, TN, FN for binary tasks
    if is_binary and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        result.update({"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})

    return result


def compute_clustering_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    Computes genuine clustering metrics: Silhouette Score, Davies-Bouldin Index.
    """
    X = np.asarray(X)
    labels = np.asarray(labels)

    unique_labels = set(labels)
    # Ignore noise cluster (-1) in DBSCAN for silhouette calculation if noise exists
    non_noise_mask = labels != -1
    n_clusters = len(unique_labels - {-1})

    metrics = {
        "n_clusters": n_clusters,
        "n_noise_points": int(np.sum(labels == -1)),
    }

    if n_clusters >= 2 and np.sum(non_noise_mask) > n_clusters:
        try:
            sil = float(silhouette_score(X[non_noise_mask], labels[non_noise_mask]))
            metrics["Silhouette_Score"] = sil
        except Exception:
            metrics["Silhouette_Score"] = float("nan")

        try:
            db = float(davies_bouldin_score(X[non_noise_mask], labels[non_noise_mask]))
            metrics["Davies_Bouldin_Index"] = db
        except Exception:
            metrics["Davies_Bouldin_Index"] = float("nan")
    else:
        metrics["Silhouette_Score"] = float("nan")
        metrics["Davies_Bouldin_Index"] = float("nan")

    return metrics
