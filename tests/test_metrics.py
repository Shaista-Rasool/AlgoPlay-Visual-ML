"""
ML LAB - Unit Tests for Evaluation Metrics
"""

import unittest
import numpy as np
from utils.metrics import (
    compute_regression_metrics,
    compute_classification_metrics,
    compute_clustering_metrics,
)


class TestMetrics(unittest.TestCase):

    def test_regression_metrics(self):
        y_true = np.array([3.0, -0.5, 2.0, 7.0])
        y_pred = np.array([2.5, 0.0, 2.0, 8.0])

        metrics = compute_regression_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics["MAE"], 0.5, places=4)
        self.assertAlmostEqual(metrics["MSE"], 0.375, places=4)
        self.assertAlmostEqual(metrics["RMSE"], np.sqrt(0.375), places=4)
        self.assertGreater(metrics["R2"], 0.9)

    def test_classification_metrics(self):
        # Binary
        y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0])
        y_pred = np.array([1, 0, 1, 0, 0, 1, 1, 0])
        y_prob = np.array([
            [0.1, 0.9],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.6, 0.4],
            [0.9, 0.1],
            [0.3, 0.7],
            [0.4, 0.6],
            [0.85, 0.15],
        ])

        metrics = compute_classification_metrics(y_true, y_pred, y_prob)
        self.assertEqual(metrics["Accuracy"], 0.75)
        self.assertIn("Confusion_Matrix", metrics)
        self.assertIn("AUC", metrics)
        self.assertIsNotNone(metrics["AUC"])
        self.assertEqual(metrics["TP"], 3)
        self.assertEqual(metrics["TN"], 3)
        self.assertEqual(metrics["FP"], 1)
        self.assertEqual(metrics["FN"], 1)

    def test_clustering_metrics(self):
        X = np.array([
            [1.0, 1.0], [1.2, 1.1], [0.9, 0.8],
            [10.0, 10.0], [10.2, 9.9], [9.8, 10.1]
        ])
        labels = np.array([0, 0, 0, 1, 1, 1])

        metrics = compute_clustering_metrics(X, labels)
        self.assertEqual(metrics["n_clusters"], 2)
        self.assertGreater(metrics["Silhouette_Score"], 0.8)
        self.assertLess(metrics["Davies_Bouldin_Index"], 0.5)


if __name__ == "__main__":
    unittest.main()
