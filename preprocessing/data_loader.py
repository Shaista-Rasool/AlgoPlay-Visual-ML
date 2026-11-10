"""
ML LAB - Data Loader Module
Loads real built-in scientific datasets, generates labeled synthetic datasets,
and safely parses user-uploaded CSV files.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_iris,
    load_breast_cancer,
    load_wine,
    load_diabetes,
    make_classification,
    make_moons,
    make_circles,
    make_blobs,
    make_regression,
)


def load_classification_dataset(name: str = "Iris", n_samples: int = 250, noise: float = 0.2) -> Tuple[pd.DataFrame, str]:
    """
    Loads or generates a classification dataset.
    Returns: (df, target_column_name)
    """
    if name == "Iris":
        data = load_iris(as_frame=True)
        df = data.frame.copy()
        # Ensure target column is a clean string name
        df["species"] = data.target_names[df["target"]]
        df = df.drop(columns=["target"])
        return df, "species"

    elif name == "Breast Cancer":
        data = load_breast_cancer(as_frame=True)
        df = data.frame.copy()
        # Keep top 6 most informative features for educational clarity
        selected_cols = [
            "mean radius",
            "mean texture",
            "mean perimeter",
            "mean area",
            "mean smoothness",
            "mean concavity",
            "target",
        ]
        df = df[selected_cols]
        df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})
        df = df.drop(columns=["target"])
        return df, "diagnosis"

    elif name == "Wine":
        data = load_wine(as_frame=True)
        df = data.frame.copy()
        selected_cols = ["alcohol", "malic_acid", "ash", "flavanoids", "color_intensity", "target"]
        df = df[selected_cols]
        df["cultivar"] = df["target"].map({0: "Class 0", 1: "Class 1", 2: "Class 2"})
        df = df.drop(columns=["target"])
        return df, "cultivar"

    elif name == "Synthetic Moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
        df = pd.DataFrame(X, columns=["Feature 1", "Feature 2"])
        df["Class"] = pd.Series(y).map({0: "Cluster A", 1: "Cluster B"})
        return df, "Class"

    elif name == "Synthetic Circles":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=42)
        df = pd.DataFrame(X, columns=["Feature 1", "Feature 2"])
        df["Class"] = pd.Series(y).map({0: "Inner Ring", 1: "Outer Ring"})
        return df, "Class"

    elif name == "Synthetic Blobs":
        X, y = make_blobs(n_samples=n_samples, centers=3, n_features=2, random_state=42)
        df = pd.DataFrame(X, columns=["Feature 1", "Feature 2"])
        df["Class"] = pd.Series(y).map({0: "Group 0", 1: "Group 1", 2: "Group 2"})
        return df, "Class"

    elif name == "Synthetic Linearly Separable":
        X, y = make_classification(
            n_samples=n_samples,
            n_features=2,
            n_redundant=0,
            n_informative=2,
            n_clusters_per_class=1,
            random_state=42,
        )
        df = pd.DataFrame(X, columns=["Feature 1", "Feature 2"])
        df["Class"] = pd.Series(y).map({0: "Negative", 1: "Positive"})
        return df, "Class"

    else:
        # Default fallback to Iris
        return load_classification_dataset("Iris")


def load_regression_dataset(name: str = "Synthetic Linear", n_samples: int = 150, noise: float = 2.0) -> Tuple[pd.DataFrame, str]:
    """
    Loads or generates a regression dataset.
    Returns: (df, target_column_name)
    """
    np.random.seed(42)

    if name == "Diabetes":
        data = load_diabetes(as_frame=True)
        df = data.frame.copy()
        # Keep key predictive features
        selected_cols = ["bmi", "bp", "s5", "s3", "target"]
        df = df[selected_cols].rename(columns={"target": "disease_progression"})
        return df, "disease_progression"

    elif name == "Synthetic Linear":
        x = np.random.uniform(-5.0, 5.0, size=n_samples)
        y = 3.2 * x + 4.5 + np.random.normal(0, noise, size=n_samples)
        df = pd.DataFrame({"Feature (X)": np.round(x, 3), "Target (Y)": np.round(y, 3)})
        return df, "Target (Y)"

    elif name == "Synthetic Polynomial":
        x = np.random.uniform(-3.0, 3.0, size=n_samples)
        y = 0.6 * (x**3) - 1.2 * (x**2) - 2.5 * x + 3.0 + np.random.normal(0, noise * 1.5, size=n_samples)
        df = pd.DataFrame({"Feature (X)": np.round(x, 3), "Target (Y)": np.round(y, 3)})
        return df, "Target (Y)"

    elif name == "Synthetic Sine Wave":
        x = np.random.uniform(0.0, 6.28, size=n_samples)
        y = 3.0 * np.sin(x) + np.random.normal(0, noise * 0.4, size=n_samples)
        df = pd.DataFrame({"Feature (X)": np.round(x, 3), "Target (Y)": np.round(y, 3)})
        return df, "Target (Y)"

    elif name == "Synthetic Multi-Feature":
        X, y = make_regression(n_samples=n_samples, n_features=3, noise=noise * 4.0, random_state=42)
        df = pd.DataFrame(X, columns=["Feature 1", "Feature 2", "Feature 3"])
        df["Target (Y)"] = np.round(y, 3)
        return df, "Target (Y)"

    else:
        return load_regression_dataset("Synthetic Linear")


def load_clustering_dataset(name: str = "Synthetic Blobs", n_samples: int = 300) -> pd.DataFrame:
    """
    Loads or generates an unsupervised clustering dataset (no label column).
    """
    if name == "Synthetic Blobs":
        X, _ = make_blobs(n_samples=n_samples, centers=4, cluster_std=0.8, random_state=42)
        return pd.DataFrame(X, columns=["Coordinate X", "Coordinate Y"])

    elif name == "Synthetic Anisotropic Blobs":
        X, _ = make_blobs(n_samples=n_samples, centers=3, random_state=42)
        transformation = [[0.6, -0.6], [-0.4, 0.8]]
        X_aniso = np.dot(X, transformation)
        return pd.DataFrame(X_aniso, columns=["Coordinate X", "Coordinate Y"])

    elif name == "Synthetic Interleaved Moons":
        X, _ = make_moons(n_samples=n_samples, noise=0.08, random_state=42)
        return pd.DataFrame(X, columns=["Coordinate X", "Coordinate Y"])

    elif name == "Synthetic Concentric Circles":
        X, _ = make_circles(n_samples=n_samples, factor=0.5, noise=0.06, random_state=42)
        return pd.DataFrame(X, columns=["Coordinate X", "Coordinate Y"])

    elif name == "Synthetic Varied Density":
        X, _ = make_blobs(
            n_samples=n_samples,
            centers=[(-5, -5), (0, 0), (5, 5)],
            cluster_std=[0.5, 1.4, 0.8],
            random_state=42,
        )
        return pd.DataFrame(X, columns=["Coordinate X", "Coordinate Y"])

    else:
        return load_clustering_dataset("Synthetic Blobs")


def parse_uploaded_csv(uploaded_file) -> Optional[pd.DataFrame]:
    """Safely parses an uploaded CSV file from Streamlit file_uploader."""
    if uploaded_file is None:
        return None
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        return None


def get_dataset_summary(df: pd.DataFrame, target_col: Optional[str] = None) -> Dict[str, Any]:
    """Extracts summary statistics, data preview, and column breakdowns."""
    summary = {
        "n_samples": len(df),
        "n_features": len(df.columns) - (1 if target_col and target_col in df.columns else 0),
        "column_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "describe": df.describe(),
        "preview_head": df.head(8),
    }

    if target_col and target_col in df.columns:
        summary["class_distribution"] = df[target_col].value_counts().to_dict()

    return summary
