"""
ML LAB - About the Project
Educational principles, design architecture, and developer notes.
"""

import streamlit as st
from utils.helpers import render_header


def render_about_page():
    render_header(
        title="About AlgoPlay",
        subtitle="Designed for interactive, visually intuitive, and mathematically sound machine learning education.",
        badge="Architecture & Design",
    )

    st.markdown(
        """
        ### 🎯 Core Principles
        
        1. **Zero Fake Computations:** Every number, line, contour, and metric displayed in AlgoPlay is computed dynamically using real Scikit-learn estimators and standard numerical libraries.
        2. **Strict Leak-Free Preprocessing:** To instill sound engineering practices, feature scalers and imputers are strictly fitted on the training split only and transformed on the test split.
        3. **Glass-Box Educational Models:** Algorithms shouldn't be mystical black boxes. The **Algorithm X-Ray** displays exact step-by-step arithmetic (e.g. Euclidean distance tables, impurity reductions, OLS sums of squares).
        4. **Responsive Visualizations:** Using Plotly, every decision boundary, residual plot, and surface is fully interactive with zooming, panning, and responsive hover data.
        5. **Visual Intuition First:** Replaces dry walls of text with direct interactive geometric intuition.
        
        ---
        
        ### 🛠️ Technical Stack
        
        - **Core ML Framework:** `scikit-learn` (v1.4+)
        - **Data Handling:** `numpy` & `pandas`
        - **Interactive Plotting:** `plotly` & `matplotlib` / `seaborn`
        - **Web Application & State:** `streamlit`
        - **Local Persistence:** `sqlite3`
        
        ---
        
        ### 👥 Developed For
        
        Students, machine learning educators, researchers, and curious developers seeking deep intuitive understanding of algorithmic mechanics beyond theoretical slide decks.
        """
    )
