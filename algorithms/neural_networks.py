"""
ML LAB - Artificial Neural Networks Module
Implements the Single-Neuron Perceptron / Adaline and Multi-Layer Perceptron (MLP).
"""

import time
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from utils.metrics import compute_classification_metrics


def train_single_neuron_perceptron(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    learning_rate: float = 0.01,
    max_iter: int = 100,
) -> Dict[str, Any]:
    """
    Trains a classic Rosenblatt Perceptron / Adaline single neuron.
    """
    model = Perceptron(eta0=learning_rate, max_iter=max_iter, random_state=42)
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_classification_metrics(y_train, y_train_pred)
    test_metrics = compute_classification_metrics(y_test, y_test_pred)

    weights = model.coef_[0] if model.coef_.ndim == 2 else model.coef_
    intercept = float(model.intercept_[0]) if hasattr(model.intercept_, "__len__") else float(model.intercept_)

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "weights": weights,
        "bias": intercept,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


def train_mlp_network(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hidden_layer_sizes: Tuple[int, ...] = (8, 4),
    activation: str = "relu",
    learning_rate_init: float = 0.01,
    max_iter: int = 300,
) -> Dict[str, Any]:
    """
    Trains a Multi-Layer Perceptron (MLP) deep neural network.
    """
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        random_state=42,
    )
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_test_prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    train_metrics = compute_classification_metrics(y_train, y_train_pred)
    test_metrics = compute_classification_metrics(y_test, y_test_pred, y_test_prob)

    return {
        "model": model,
        "train_time_ms": train_time_ms,
        "loss_curve": model.loss_curve_ if hasattr(model, "loss_curve_") else [],
        "n_layers": model.n_layers_,
        "n_iter": model.n_iter_,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }
