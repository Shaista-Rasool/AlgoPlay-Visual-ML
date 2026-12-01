"""
ML LAB - Data and Input Validation Utilities
Validates user-uploaded datasets and algorithm parameter combinations.
"""

from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np


def validate_uploaded_csv(df: pd.DataFrame) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """
    Validates uploaded CSV data structure and extracts metadata.
    Returns: (is_valid, error_message, summary_stats)
    """
    if df is None:
        return False, "Uploaded file is empty or could not be parsed.", {}

    n_rows, n_cols = df.shape

    if n_rows < 10:
        return False, f"Dataset has only {n_rows} rows. A minimum of 10 samples is required for train/test splitting.", {}

    if n_cols < 2:
        return False, f"Dataset has only {n_cols} column. At least 2 columns (1 feature + 1 target) are required.", {}

    # Identify column data types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    missing_counts = df.isnull().sum().to_dict()
    total_missing = sum(missing_counts.values())

    stats = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "columns": df.columns.tolist(),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "missing_counts": missing_counts,
        "total_missing": total_missing,
        "has_missing": total_missing > 0,
    }

    return True, None, stats


def validate_supervised_inputs(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    task_type: str = "classification",
) -> Tuple[bool, Optional[str]]:
    """
    Validates feature and target configuration for supervised tasks.
    """
    if not feature_cols:
        return False, "At least one feature column must be selected."

    if not target_col:
        return False, "A target column must be selected."

    if target_col in feature_cols:
        return False, f"Target column '{target_col}' cannot also be included in the feature set (prevents target leakage)."

    y = df[target_col].dropna()
    if len(y) == 0:
        return False, f"Target column '{target_col}' contains only missing values."

    if task_type == "classification":
        n_unique = y.nunique()
        if n_unique < 2:
            return False, f"Classification target requires at least 2 distinct classes, but '{target_col}' has only {n_unique}."
        if n_unique > 20:
            return False, f"Target '{target_col}' has {n_unique} distinct values. Classification in AlgoPlay supports up to 20 classes."

    elif task_type == "regression":
        if not pd.api.types.is_numeric_dtype(df[target_col]):
            return False, f"Target column '{target_col}' must be numeric for regression tasks."
        if y.nunique() < 5:
            return False, f"Target column '{target_col}' has only {y.nunique()} distinct values. A continuous numerical target is recommended for regression."

    return True, None


LABEL_COLUMN_NAMES = {
    "label",
    "labels",
    "target",
    "targets",
    "class",
    "classes",
    "species",
    "diagnosis",
    "category",
    "categories",
    "y",
    "outcome",
    "cultivar",
    "truth",
    "ground_truth",
    "cluster",
    "cluster_id",
    "churn",
    "purchased",
    "survived",
    "spam",
    "fraud",
    "default",
    "sentiment",
    "result",
    "prediction",
    "output",
    "group",
}

KNOWN_LABELED_DATASETS = {
    "iris",
    "breast cancer",
    "wine",
    "diabetes",
    "synthetic moons",
    "synthetic circles",
    "synthetic linearly separable",
    "synthetic linear",
    "curved (non-linear)",
    "synthetic polynomial",
    "synthetic sine wave",
    "synthetic multi-feature",
}

AUTHENTIC_CLUSTERING_PRESETS = {
    "Synthetic Blobs",
    "Synthetic Anisotropic Blobs",
    "Synthetic Interleaved Moons",
    "Synthetic Concentric Circles",
    "Synthetic Varied Density",
}

AUTHENTIC_ARENA_CLASSIFICATION_PRESETS = {
    "Synthetic Moons",
    "Iris",
    "Breast Cancer",
    "Wine",
    "Synthetic Circles",
    "Synthetic Linearly Separable",
}

AUTHENTIC_ARENA_REGRESSION_PRESETS = {
    "Synthetic Linear",
    "Curved (Non-Linear)",
    "Synthetic Polynomial",
    "Synthetic Sine Wave",
    "Diabetes",
}


def validate_unlabeled_clustering_data(
    df: Optional[pd.DataFrame] = None, dataset_name: Optional[str] = None
) -> Tuple[bool, Optional[str]]:
    """
    Enforces that unsupervised clustering algorithms never receive a labeled dataset.
    Returns: (is_valid, error_message)
    """
    if dataset_name is not None and df is None:
        normalized = dataset_name.strip().lower()
        if normalized in KNOWN_LABELED_DATASETS or dataset_name not in AUTHENTIC_CLUSTERING_PRESETS:
            return (
                False,
                f"Dataset '{dataset_name}' is labeled or not a valid unlabeled clustering dataset. "
                "Unsupervised algorithms must not be given labeled datasets.",
            )
        return True, None

    if df is None or len(df) == 0:
        return False, "Uploaded dataset is empty or unreadable."

    # Check for categorical / non-numeric columns (typical label columns)
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        return (
            False,
            f"Labeled dataset detected (non-numeric label column: '{non_numeric[0]}'). "
            "Unsupervised algorithms require unlabeled numeric feature data only.",
        )

    # Check column names for explicit label/target identifiers
    for col in df.columns:
        col_norm = str(col).strip().lower()
        if col_norm in LABEL_COLUMN_NAMES or col_norm.endswith("_label") or col_norm.endswith("_target"):
            return (
                False,
                f"Labeled dataset detected (column '{col}' appears to be a target/label). "
                "Please remove label columns before running unsupervised clustering.",
            )

    clean_df = df.dropna()
    if len(clean_df) < 5:
        return False, f"Dataset has only {len(clean_df)} complete rows. Need at least 5 unlabeled rows for clustering."

    if len(clean_df.columns) < 2:
        return False, "Unsupervised clustering requires at least 2 numeric feature columns."

    if clean_df.nunique().max() < 2:
        return False, "Dataset features have constant values with zero variation."

    return True, None


def authenticate_comparison_dataset(
    df: Optional[pd.DataFrame],
    task: str,
    dataset_name: Optional[str] = None,
    raw_row_count: Optional[int] = None,
    target_col: Optional[str] = None,
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """
    Authenticates datasets for model comparison in the Challenge Arena.
    Rejects corrupted, insufficient, constant, unlabeled, or task-mismatched datasets.
    """
    if df is None:
        if dataset_name is None:
            return False, "No dataset provided for comparison.", {}
        if task == "Classification" and dataset_name not in AUTHENTIC_ARENA_CLASSIFICATION_PRESETS:
            return (
                False,
                f"Dataset '{dataset_name}' is not authentic for Classification model comparison.",
                {},
            )
        if task == "Regression" and dataset_name not in AUTHENTIC_ARENA_REGRESSION_PRESETS:
            return (
                False,
                f"Dataset '{dataset_name}' is not authentic for Regression model comparison.",
                {},
            )
        return True, None, {"source": "preset", "dataset": dataset_name}

    if raw_row_count is not None and raw_row_count > 0:
        missing_ratio = 1.0 - (len(df) / float(raw_row_count))
        if missing_ratio > 0.40:
            return (
                False,
                f"Dataset failed authenticity check: {int(missing_ratio * 100)}% of rows contain missing or corrupted values.",
                {},
            )

    if len(df) < 12:
        return (
            False,
            f"Unauthentic dataset for comparison: only {len(df)} clean rows found (minimum 12 required for reliable train/test benchmarking).",
            {},
        )

    if len(df.columns) < 2:
        return (
            False,
            "Unauthentic dataset for supervised comparison: unlabeled or single-column data cannot benchmark supervised models.",
            {},
        )

    t_col = target_col or df.columns[-1]
    if t_col not in df.columns:
        return False, f"Target column '{t_col}' not found in dataset.", {}

    feature_cols = [c for c in df.columns if c != t_col]
    numeric_feats = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_feats:
        return (
            False,
            "Unauthentic dataset: no numeric feature columns found for model training.",
            {},
        )

    # Check feature variance (reject constant/fake dummy tables)
    if df[numeric_feats].std(numeric_only=True).fillna(0).max() <= 1e-12:
        return (
            False,
            "Unauthentic dataset: all numeric feature columns are constant (zero variance).",
            {},
        )

    if df[numeric_feats].drop_duplicates().shape[0] < 4:
        return (
            False,
            "Unauthentic dataset: features contain too many duplicate rows (< 4 unique samples).",
            {},
        )

    task_norm = "classification" if task == "Classification" else "regression"
    ok_sup, err_sup = validate_supervised_inputs(df, feature_cols, t_col, task_type=task_norm)
    if not ok_sup:
        return False, f"Unauthentic dataset for {task}: {err_sup}", {}

    if task_norm == "classification":
        if pd.api.types.is_float_dtype(df[t_col]):
            # Reject continuous floating-point coordinate columns masquerading as discrete class labels
            non_int_floats = bool(np.any(np.abs(df[t_col].values - np.round(df[t_col].values)) > 1e-6))
            if non_int_floats and df[t_col].nunique() > 6:
                return (
                    False,
                    f"Unauthentic dataset for Classification: target column '{t_col}' contains continuous floating-point values rather than discrete classes.",
                    {},
                )
        counts = df[t_col].value_counts()
        if int(counts.min()) < 2:
            return (
                False,
                "Unauthentic dataset: every class must have at least 2 samples to authenticate train/test comparison.",
                {},
            )
    else:
        if float(df[t_col].std()) <= 1e-12:
            return False, "Unauthentic dataset: regression target has zero variance.", {}

    return (
        True,
        None,
        {
            "source": "csv",
            "n_rows": int(len(df)),
            "n_features": int(len(feature_cols)),
            "target_col": str(t_col),
        },
    )
