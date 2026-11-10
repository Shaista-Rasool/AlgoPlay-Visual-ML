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
