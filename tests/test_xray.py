"""
ML LAB - Unit Tests for Algorithm X-Ray Mathematical Integrity
Verifies that manual X-Ray equations perfectly match Scikit-Learn's estimators.
"""

import unittest
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from algorithms.educational_steps import (
    run_knn_xray,
    run_decision_tree_xray,
    run_kmeans_xray,
    run_linear_regression_xray,
    calculate_impurity,
)


class TestAlgorithmXRay(unittest.TestCase):

    def test_linear_regression_ols_exact_match(self):
        res = run_linear_regression_xray()
        x = res["x"].reshape(-1, 1)
        y = res["y"]

        # Fit Scikit-Learn LinearRegression on identical data
        lr = LinearRegression()
        lr.fit(x, y)

        self.assertAlmostEqual(res["slope_m"], float(lr.coef_[0]), places=5)
        self.assertAlmostEqual(res["intercept_c"], float(lr.intercept_), places=5)
        self.assertAlmostEqual(res["r2"], float(lr.score(x, y)), places=5)

    def test_knn_xray_exact_match(self):
        query_x, query_y = 2.2, 2.8
        res = run_knn_xray(query_x, query_y, k=3, metric="Euclidean")

        # Fit Scikit-learn KNN on same points
        knn = KNeighborsClassifier(n_neighbors=3, metric="euclidean")
        knn.fit(res["points"], res["labels"])
        sklearn_pred = knn.predict([[query_x, query_y]])[0]

        self.assertEqual(res["predicted_class"], sklearn_pred)
        # Check that top K table has K rows
        self.assertEqual(len(res["top_k_table"]), 3)

    def test_decision_tree_impurity(self):
        # Pure node
        self.assertAlmostEqual(calculate_impurity(["A", "A", "A"], "gini"), 0.0)
        self.assertAlmostEqual(calculate_impurity(["A", "A", "A"], "entropy"), 0.0)

        # 50-50 split
        self.assertAlmostEqual(calculate_impurity(["A", "B"], "gini"), 0.5)
        self.assertAlmostEqual(calculate_impurity(["A", "B"], "entropy"), 1.0)

        # Full X-Ray run
        res = run_decision_tree_xray("gini")
        self.assertIn("best_split", res)
        self.assertGreater(res["best_split"]["Information Gain"], 0.0)

    def test_kmeans_xray(self):
        res = run_kmeans_xray(initial_k=2)
        self.assertEqual(len(res["new_centroids"]), 2)
        self.assertEqual(len(res["dist_table"]), 6)

    def test_custom_data_xray_engines(self):
        # 1. Custom Linear Regression
        cx = [10.0, 20.0, 30.0, 40.0]
        cy = [15.0, 25.0, 35.0, 45.0]
        res_lr = run_linear_regression_xray(custom_x=cx, custom_y=cy)
        self.assertAlmostEqual(res_lr["slope_m"], 1.0, places=4)
        self.assertAlmostEqual(res_lr["intercept_c"], 5.0, places=4)

        # 2. Custom KNN
        cpts = [[0.0, 0.0], [0.5, 0.5], [10.0, 10.0], [10.5, 10.5]]
        clbls = ["Group1", "Group1", "Group2", "Group2"]
        res_knn = run_knn_xray(0.2, 0.2, k=2, custom_points=cpts, custom_labels=clbls)
        self.assertEqual(res_knn["predicted_class"], "Group1")

        # 3. Custom KMeans
        res_km = run_kmeans_xray(initial_k=2, custom_points=cpts)
        self.assertEqual(len(res_km["dist_table"]), 4)

        # 4. Custom Decision Tree
        import pandas as pd
        df = pd.DataFrame({
            "feature1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "feature2": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "label": ["A", "A", "A", "B", "B", "B"]
        })
        res_dt = run_decision_tree_xray(criterion="gini", custom_df=df)
        self.assertIn("best_split", res_dt)
        self.assertIn(res_dt["best_split"]["Feature"], ["feature1", "feature2"])


if __name__ == "__main__":
    unittest.main()
