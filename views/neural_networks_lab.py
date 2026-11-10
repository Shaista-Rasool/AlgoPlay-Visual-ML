"""
ML LAB - Artificial Neural Networks Laboratory
Interactive Single-Neuron Perceptron / Adaline & Multi-Layer Perceptron (MLP).
"""

import streamlit as st
import numpy as np
import pandas as pd
from utils.helpers import render_header, track_algorithm_visit
from preprocessing.data_loader import load_classification_dataset
from preprocessing.transformers import prepare_supervised_data
from algorithms.neural_networks import train_single_neuron_perceptron, train_mlp_network
from visualization.neural_rl_plots import plot_perceptron_decision_line, plot_activation_functions
from visualization.classification_plots import plot_decision_boundary_3b1b


def render_neural_networks_lab():
    render_header(
        title="🧠 Neural Networks Studio",
        subtitle="Explore the Artificial Neuron, Rosenblatt's Perceptron, activation functions, and deep Multi-Layer Perceptrons.",
        badge="Neural Models",
    )
    track_algorithm_visit("Neural Networks")

    nn_choice = st.radio(
        "Select Architecture to Experiment With:",
        ["Single Neuron: The Perceptron / Adaline", "Multi-Layer Perceptron (MLP Deep Network)"],
        horizontal=True,
    )

    st.markdown("---")

    if "Single Neuron" in nn_choice:
        st.markdown(
            """
            <div class="visual-callout">
                <strong>💡 Visual Geometric Intuition:</strong> A single artificial neuron computes a weighted sum of inputs 
                <code>z = w₁x₁ + w₂x₂ + b</code> and passes it through an activation threshold. 
                Geometrically, the decision boundary is the line where <code>w₁x₁ + w₂x₂ + b = 0</code>!
            </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("#### ⚙️ Data & Learning Rate")
            ds_name = st.selectbox("Dataset:", ["Synthetic Linearly Separable", "Synthetic Blobs", "Synthetic Moons"])
            df, target_col = load_classification_dataset(ds_name)
            features = [c for c in df.columns if c != target_col][:2]

            lr = st.slider("Learning Rate (η):", 0.001, 0.5, 0.05, 0.01)
            epochs = st.slider("Training Epochs (Max Iterations):", 10, 300, 80, 10)

            X_train, X_test, y_train, y_test, _, _ = prepare_supervised_data(
                df, features, target_col, test_size=0.25, random_state=42, scaling_type="StandardScaler"
            )
            res = train_single_neuron_perceptron(X_train, y_train, X_test, y_test, learning_rate=lr, max_iter=epochs)

            st.markdown("#### 📐 Learned Neuron Weights")
            w = res["weights"]
            b = res["bias"]
            st.write(f"- **Synaptic Weight w₁:** `{w[0]:.3f}`")
            st.write(f"- **Synaptic Weight w₂:** `{w[1]:.3f}`")
            st.write(f"- **Neuron Bias b:** `{b:.3f}`")
            st.success(f"**Test Accuracy:** `{res['test_metrics']['Accuracy']*100:.1f}%`")

        with col2:
            st.markdown("#### 🎯 Live Perceptron Dividing Line")
            p_fig = plot_perceptron_decision_line(X_train, y_train, w, b, feature_names=features)
            st.plotly_chart(p_fig, use_container_width=True)

        st.markdown("#### ⚡ Activation Functions Comparison")
        act_fig = plot_activation_functions()
        st.plotly_chart(act_fig, use_container_width=True)

    else:
        st.markdown(
            """
            <div class="visual-callout">
                <strong>💡 Visual Geometric Intuition:</strong> While a single neuron can only draw a straight line, 
                stacking neurons into hidden layers with non-linear activation functions (ReLU, Tanh) allows the network 
                to warp space and wrap boundaries around arbitrary non-linear shapes!
            </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("#### ⚙️ MLP Network Hyperparameters")
            ds_name = st.selectbox("Complex Non-Linear Dataset:", ["Synthetic Moons", "Synthetic Circles", "Iris"])
            df, target_col = load_classification_dataset(ds_name)
            features = [c for c in df.columns if c != target_col][:2]

            activation_fn = st.selectbox("Activation Function (f):", ["relu", "tanh", "logistic"])
            hidden_nodes = st.slider("Hidden Layer 1 Nodes:", 2, 32, 12, 2)
            epochs = st.slider("Training Iterations:", 50, 600, 250, 50)

            X_train, X_test, y_train, y_test, _, _ = prepare_supervised_data(
                df, features, target_col, test_size=0.25, random_state=42, scaling_type="StandardScaler"
            )
            res = train_mlp_network(
                X_train, y_train, X_test, y_test, hidden_layer_sizes=(hidden_nodes, max(2, hidden_nodes // 2)), activation=activation_fn, max_iter=epochs
            )

            st.metric("Test Accuracy", f"{res['test_metrics']['Accuracy']*100:.1f}%")
            st.write(f"- **Converged in:** `{res['n_iter']}` epochs")
            st.write(f"- **Hidden Architecture:** `[{hidden_nodes}, {max(2, hidden_nodes // 2)}]`")

        with col2:
            st.markdown("#### 🔮 Learned Non-Linear Decision Space")
            mlp_fig = plot_decision_boundary_3b1b(X_train, y_train, res["model"], feature_names=features, title=f"MLP Classification Boundary ({activation_fn.upper()})")
            st.plotly_chart(mlp_fig, use_container_width=True)
