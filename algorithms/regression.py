"""
ML LAB - Regression Algorithms Module
Wrappers and trainers for Scikit-learn regression models with timing and inspection.
"""

import time
from typing import Dict, Any, Tuple, Optional
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from utils.metrics import compute_regression_metrics


def train_linear_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fit_intercept: bool = True,
) -> Dict[str, Any]:
    """
    Trains an Ordinary Least Squares Linear Regression model.
    """
    model = LinearRegression(fit_intercept=fit_intercept)
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    coef = model.coef_
    intercept = float(model.intercept_) if fit_intercept else 0.0

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "coef": coef,
        "intercept": intercept,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def train_polynomial_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    degree: int = 2,
    include_bias: bool = False,
) -> Dict[str, Any]:
    """
    Trains Polynomial Regression using a Pipeline(PolynomialFeatures, LinearRegression).
    """
    poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
    linear = LinearRegression()
    pipeline = Pipeline([("poly", poly), ("linear", linear)])

    start_time = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    return {
        "model": pipeline,
        "train_time_ms": train_time_ms,
        "degree": degree,
        "coef": linear.coef_,
        "intercept": float(linear.intercept_),
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def train_decision_tree_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    max_depth: Optional[int] = 3,
    min_samples_split: int = 2,
    criterion: str = "squared_error",
) -> Dict[str, Any]:
    """
    Trains a DecisionTreeRegressor.
    """
    model = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        criterion=criterion,
        random_state=42,
    )
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "max_depth": max_depth,
        "n_nodes": model.tree_.node_count,
        "n_leaves": model.get_n_leaves(),
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def train_random_forest_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_estimators: int = 50,
    max_depth: Optional[int] = 5,
) -> Dict[str, Any]:
    """
    Trains a RandomForestRegressor and captures individual tree predictions.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    # Capture individual tree predictions for first 5 estimators on test set
    individual_preds = [tree.predict(X_test) for tree in model.estimators_[:min(5, n_estimators)]]

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "n_estimators": n_estimators,
        "individual_preds": individual_preds,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }
