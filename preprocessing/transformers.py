"""
ML LAB - Preprocessing & Leak-Free Transformer Pipelines
Constructs Scikit-learn pipelines with strict train-only fitting,
categorical encoding, missing value imputation, and feature scaling.
"""

from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder


def prepare_supervised_data(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    test_size: float = 0.25,
    random_state: int = 42,
    stratify: bool = False,
    impute_strategy: str = "mean",
    scaling_type: str = "StandardScaler",
    categorical_encoding: str = "OneHot",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Pipeline, List[str]]:
    """
    Splits data and fits preprocessing strictly on the training set.
    Prevents data leakage.
    Returns: (X_train, X_test, y_train, y_test, preprocessor_pipeline, transformed_feature_names)
    """
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Identify numeric vs categorical columns among selected features
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Stratified split check
    stratify_labels = None
    if stratify:
        # Check minimum class frequency
        class_counts = y.value_counts()
        if class_counts.min() >= 2:
            stratify_labels = y

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_labels
    )

    transformers = []

    # 1. Numeric pipeline
    if numeric_features:
        num_steps = []
        if impute_strategy in ["mean", "median"]:
            num_steps.append(("imputer", SimpleImputer(strategy=impute_strategy)))
        elif impute_strategy == "most_frequent":
            num_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))

        if scaling_type == "StandardScaler":
            num_steps.append(("scaler", StandardScaler()))
        elif scaling_type == "MinMaxScaler":
            num_steps.append(("scaler", MinMaxScaler()))
        # If None, no scaling step added

        numeric_pipeline = Pipeline(num_steps) if num_steps else "passthrough"
        transformers.append(("num", numeric_pipeline, numeric_features))

    # 2. Categorical pipeline
    if categorical_features:
        cat_steps = [("imputer", SimpleImputer(strategy="most_frequent"))]
        if categorical_encoding == "OneHot":
            cat_steps.append(("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
        elif categorical_encoding == "Ordinal":
            cat_steps.append(("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))

        cat_pipeline = Pipeline(cat_steps)
        transformers.append(("cat", cat_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    # Fit exclusively on training data to prevent data leakage!
    X_train_processed = preprocessor.fit_transform(X_train_raw)
    X_test_processed = preprocessor.transform(X_test_raw)

    # Derive feature names
    transformed_feature_names = []
    if numeric_features:
        transformed_feature_names.extend(numeric_features)
    if categorical_features:
        if categorical_encoding == "OneHot":
            cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
            cat_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
            transformed_feature_names.extend(cat_names)
        else:
            transformed_feature_names.extend(categorical_features)

    return (
        np.asarray(X_train_processed, dtype=float),
        np.asarray(X_test_processed, dtype=float),
        np.asarray(y_train),
        np.asarray(y_test),
        preprocessor,
        transformed_feature_names,
    )


def prepare_clustering_data(
    df: pd.DataFrame,
    feature_cols: List[str],
    scaling_type: str = "StandardScaler",
    impute_strategy: str = "mean",
) -> Tuple[np.ndarray, Pipeline]:
    """
    Preprocesses unsupervised clustering data (no target labels).
    """
    X = df[feature_cols].copy()
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()

    steps = [("imputer", SimpleImputer(strategy=impute_strategy))]
    if scaling_type == "StandardScaler":
        steps.append(("scaler", StandardScaler()))
    elif scaling_type == "MinMaxScaler":
        steps.append(("scaler", MinMaxScaler()))

    pipeline = Pipeline(steps)
    X_processed = pipeline.fit_transform(X[numeric_features])
    return np.asarray(X_processed, dtype=float), pipeline
