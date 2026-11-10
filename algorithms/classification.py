"""
ML LAB - Classification Algorithms Module
Wrappers and trainers for Scikit-learn classification models.
"""

import time
from typing import Dict, Any, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from utils.metrics import compute_classification_metrics


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    C: float = 1.0,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Trains Logistic Regression with tunable C regularization and probability threshold."""
    model = LogisticRegression(C=C, max_iter=1000, random_state=42)
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_prob = model.predict_proba(X_train)
    y_test_prob = model.predict_proba(X_test)

    # For binary classification, apply custom threshold
    classes = model.classes_
    if len(classes) == 2:
        y_train_pred = np.where(y_train_prob[:, 1] >= threshold, classes[1], classes[0])
        y_test_pred = np.where(y_test_prob[:, 1] >= threshold, classes[1], classes[0])
    else:
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

    train_metrics = compute_classification_metrics(y_train, y_train_pred, y_train_prob)
    test_metrics = compute_classification_metrics(y_test, y_test_pred, y_test_prob)

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "C": C,
        "threshold": threshold,
        "coef": model.coef_,
        "intercept": model.intercept_,
        "classes": classes,
        "y_train_prob": y_train_prob,
        "y_test_prob": y_test_prob,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def train_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_neighbors: int = 5,
    metric: str = "euclidean",
) -> Dict[str, Any]:
    """Trains K-Nearest Neighbors Classifier."""
    model = KNeighborsClassifier(n_neighbors=n_neighbors, metric=metric)
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_prob = model.predict_proba(X_train)
    y_test_prob = model.predict_proba(X_test)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_classification_metrics(y_train, y_train_pred, y_train_prob)
    test_metrics = compute_classification_metrics(y_test, y_test_pred, y_test_prob)

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "n_neighbors": n_neighbors,
        "metric": metric,
        "classes": model.classes_,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def train_decision_tree_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    max_depth: Optional[int] = 4,
    criterion: str = "gini",
    min_samples_split: int = 2,
) -> Dict[str, Any]:
    """Trains Decision Tree Classifier."""
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        criterion=criterion,
        min_samples_split=min_samples_split,
        random_state=42,
    )
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_prob = model.predict_proba(X_train)
    y_test_prob = model.predict_proba(X_test)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_classification_metrics(y_train, y_train_pred, y_train_prob)
    test_metrics = compute_classification_metrics(y_test, y_test_pred, y_test_prob)

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "max_depth": max_depth,
        "criterion": criterion,
        "n_nodes": model.tree_.node_count,
        "n_leaves": model.get_n_leaves(),
        "classes": model.classes_,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def train_random_forest_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_estimators: int = 50,
    max_depth: Optional[int] = 5,
) -> Dict[str, Any]:
    """Trains Random Forest Classifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_prob = model.predict_proba(X_train)
    y_test_prob = model.predict_proba(X_test)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_classification_metrics(y_train, y_train_pred, y_train_prob)
    test_metrics = compute_classification_metrics(y_test, y_test_pred, y_test_prob)

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "n_estimators": n_estimators,
        "classes": model.classes_,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    kernel: str = "rbf",
    C: float = 1.0,
    gamma: str = "scale",
) -> Dict[str, Any]:
    """Trains Support Vector Classifier."""
    model = SVC(kernel=kernel, C=C, gamma=gamma, probability=True, random_state=42)
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_prob = model.predict_proba(X_train)
    y_test_prob = model.predict_proba(X_test)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_classification_metrics(y_train, y_train_pred, y_train_prob)
    test_metrics = compute_classification_metrics(y_test, y_test_pred, y_test_prob)

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "kernel": kernel,
        "C": C,
        "gamma": gamma,
        "n_support": int(np.sum(model.n_support_)),
        "support_vectors": model.support_vectors_,
        "support_indices": model.support_,
        "classes": model.classes_,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def train_naive_bayes(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Trains Gaussian Naive Bayes."""
    model = GaussianNB()
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_prob = model.predict_proba(X_train)
    y_test_prob = model.predict_proba(X_test)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_classification_metrics(y_train, y_train_pred, y_train_prob)
    test_metrics = compute_classification_metrics(y_test, y_test_pred, y_test_prob)

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "classes": model.classes_,
        "class_prior": model.class_prior_,
        "theta": model.theta_,
        "var": model.var_,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }
