"""
ML LAB - Unit Tests for Core Machine Learning Algorithms
"""

import unittest
import numpy as np
from algorithms.regression import (
    train_linear_regression,
    train_polynomial_regression,
    train_decision_tree_regressor,
    train_random_forest_regressor,
)
from algorithms.classification import (
    train_logistic_regression,
    train_knn,
    train_decision_tree_classifier,
    train_random_forest_classifier,
    train_svm,
    train_naive_bayes,
)
from algorithms.clustering import (
    train_kmeans,
    simulate_kmeans_steps,
    train_hierarchical,
    train_dbscan,
)


class TestAlgorithms(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        # Synthetic regression data
        self.X_reg_train = np.linspace(-3, 3, 40).reshape(-1, 1)
        self.y_reg_train = 2.0 * self.X_reg_train.ravel() + 1.0 + np.random.normal(0, 0.2, 40)
        self.X_reg_test = np.linspace(-2.5, 2.5, 10).reshape(-1, 1)
        self.y_reg_test = 2.0 * self.X_reg_test.ravel() + 1.0

        # Synthetic classification data (2 classes)
        self.X_clf_train = np.vstack([np.random.randn(20, 2) - 1.5, np.random.randn(20, 2) + 1.5])
        self.y_clf_train = np.array([0] * 20 + [1] * 20)
        self.X_clf_test = np.vstack([np.random.randn(10, 2) - 1.5, np.random.randn(10, 2) + 1.5])
        self.y_clf_test = np.array([0] * 10 + [1] * 10)

        # Synthetic clustering data
        self.X_clust = np.vstack([np.random.randn(25, 2) - 3.0, np.random.randn(25, 2) + 3.0])

    def test_regression_models(self):
        # Linear Regression
        res_lr = train_linear_regression(self.X_reg_train, self.y_reg_train, self.X_reg_test, self.y_reg_test)
        self.assertAlmostEqual(res_lr["coef"][0], 2.0, delta=0.2)
        self.assertGreater(res_lr["test_metrics"]["R2"], 0.95)

        # Polynomial Regression
        res_poly = train_polynomial_regression(self.X_reg_train, self.y_reg_train, self.X_reg_test, self.y_reg_test, degree=2)
        self.assertGreater(res_poly["test_metrics"]["R2"], 0.95)

        # Decision Tree Regressor
        res_dt = train_decision_tree_regressor(self.X_reg_train, self.y_reg_train, self.X_reg_test, self.y_reg_test, max_depth=3)
        self.assertIn("train_metrics", res_dt)

        # Random Forest Regressor
        res_rf = train_random_forest_regressor(self.X_reg_train, self.y_reg_train, self.X_reg_test, self.y_reg_test, n_estimators=10)
        self.assertIn("individual_preds", res_rf)

    def test_classification_models(self):
        # Logistic Regression
        res_log = train_logistic_regression(self.X_clf_train, self.y_clf_train, self.X_clf_test, self.y_clf_test)
        self.assertGreater(res_log["test_metrics"]["Accuracy"], 0.8)

        # KNN
        res_knn = train_knn(self.X_clf_train, self.y_clf_train, self.X_clf_test, self.y_clf_test, n_neighbors=3)
        self.assertGreater(res_knn["test_metrics"]["Accuracy"], 0.8)

        # Decision Tree
        res_dt = train_decision_tree_classifier(self.X_clf_train, self.y_clf_train, self.X_clf_test, self.y_clf_test)
        self.assertIn("classes", res_dt)

        # Random Forest
        res_rf = train_random_forest_classifier(self.X_clf_train, self.y_clf_train, self.X_clf_test, self.y_clf_test, n_estimators=10)
        self.assertGreater(res_rf["test_metrics"]["Accuracy"], 0.8)

        # SVM
        res_svm = train_svm(self.X_clf_train, self.y_clf_train, self.X_clf_test, self.y_clf_test, kernel="rbf")
        self.assertGreater(res_svm["test_metrics"]["Accuracy"], 0.8)

        # Naive Bayes
        res_nb = train_naive_bayes(self.X_clf_train, self.y_clf_train, self.X_clf_test, self.y_clf_test)
        self.assertGreater(res_nb["test_metrics"]["Accuracy"], 0.8)

    def test_clustering_models(self):
        # KMeans
        res_km = train_kmeans(self.X_clust, n_clusters=2)
        self.assertEqual(len(res_km["centroids"]), 2)
        self.assertGreater(res_km["metrics"]["Silhouette_Score"], 0.7)

        # KMeans step simulation
        steps = simulate_kmeans_steps(self.X_clust, n_clusters=2, max_iter=5)
        self.assertGreaterEqual(len(steps), 2)
        self.assertEqual(steps[0]["iteration"], 0)

        # Hierarchical
        res_hier = train_hierarchical(self.X_clust, n_clusters=2)
        self.assertIn("linkage_matrix", res_hier)

        # DBSCAN
        res_db = train_dbscan(self.X_clust, eps=1.5, min_samples=3)
        self.assertIn("point_types", res_db)


if __name__ == "__main__":
    unittest.main()
