"""
ML LAB - Unit Tests for Data Preprocessing and Leak-Free Transformers
"""

import unittest
import numpy as np
import pandas as pd
from preprocessing.data_loader import (
    load_classification_dataset,
    load_regression_dataset,
    load_clustering_dataset,
    get_dataset_summary,
)
from preprocessing.transformers import prepare_supervised_data, prepare_clustering_data
from utils.validation import validate_uploaded_csv, validate_supervised_inputs


class TestPreprocessing(unittest.TestCase):

    def test_load_sample_datasets(self):
        # Classification
        df_iris, target_iris = load_classification_dataset("Iris")
        self.assertEqual(len(df_iris), 150)
        self.assertEqual(target_iris, "species")

        df_cancer, target_cancer = load_classification_dataset("Breast Cancer")
        self.assertEqual(len(df_cancer), 569)
        self.assertEqual(target_cancer, "diagnosis")

        df_moons, target_moons = load_classification_dataset("Synthetic Moons")
        self.assertEqual(len(df_moons), 250)

        # Regression
        df_lin, target_lin = load_regression_dataset("Synthetic Linear")
        self.assertGreater(len(df_lin), 50)
        self.assertIn(target_lin, df_lin.columns)

        df_diab, target_diab = load_regression_dataset("Diabetes")
        self.assertEqual(len(df_diab), 442)

        # Clustering
        df_clust = load_clustering_dataset("Synthetic Blobs")
        self.assertEqual(len(df_clust), 300)
        self.assertEqual(df_clust.shape[1], 2)

    def test_leak_free_pipeline(self):
        # Create dataset with intentional outlier in test set to verify scaler is fitted on train only
        df = pd.DataFrame({
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 100.0],
            "cat": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
            "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        })

        X_train, X_test, y_train, y_test, pipe, feat_names = prepare_supervised_data(
            df=df,
            feature_cols=["f1", "cat"],
            target_col="target",
            test_size=0.3,
            random_state=42,
            scaling_type="StandardScaler",
            categorical_encoding="OneHot",
        )

        self.assertEqual(len(y_train), 7)
        self.assertEqual(len(y_test), 3)
        self.assertEqual(X_train.shape[0], 7)
        self.assertEqual(X_test.shape[0], 3)
        # Check that scaling was applied
        self.assertAlmostEqual(np.mean(X_train[:, 0]), 0.0, places=5)

    def test_validation_rules(self):
        # Too few samples
        small_df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        valid, msg, _ = validate_uploaded_csv(small_df)
        self.assertFalse(valid)
        self.assertIn("minimum of 10 samples", msg)

        # Valid dataset
        good_df = pd.DataFrame({
            "x1": np.random.randn(20),
            "x2": np.random.randn(20),
            "y": [0, 1] * 10,
        })
        valid, msg, stats = validate_uploaded_csv(good_df)
        self.assertTrue(valid)
        self.assertEqual(stats["n_rows"], 20)

        # Supervised input check
        sup_valid, sup_err = validate_supervised_inputs(good_df, ["x1", "x2"], "y", "classification")
        self.assertTrue(sup_valid)

        # Target in features error (target leakage check)
        leak_valid, leak_err = validate_supervised_inputs(good_df, ["x1", "y"], "y", "classification")
        self.assertFalse(leak_valid)
        self.assertIn("prevents target leakage", leak_err)


if __name__ == "__main__":
    unittest.main()
