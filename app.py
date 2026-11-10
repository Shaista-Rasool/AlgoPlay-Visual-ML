"""
AlgoPlay — Visual Machine Learning Playground
Main Streamlit Application Entrypoint & Navigation Orchestrator.
Interactive point sandboxes, 3D animated backgrounds, and step-by-step visual intuition.
"""

import streamlit as st
from utils.helpers import inject_custom_theme, init_session_state
from views.home import render_home_page
from views.regression_lab import render_regression_studio
from views.decision_tree_view import render_decision_tree_studio
from views.classification_lab import render_classification_studio
from views.clustering_lab import render_clustering_studio
from views.challenge_mode import render_challenge_mode
from views.algorithm_xray import render_algorithm_xray
from views.battle_arena import render_battle_arena

# Set top-level page configuration
st.set_page_config(
    page_title="AlgoPlay — Visual Machine Learning Playground",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply 3D animated theme and session state
inject_custom_theme()
init_session_state()

# Core studied models & interactive modes
NAV_OPTIONS = [
    "🏠 Home Dashboard",
    "📈 Linear Regression",
    "📊 Logistic Regression",
    "🌲 Decision Tree",
    "📍 k-Nearest Neighbors",
    "⚡ Support Vector Machine",
    "🎲 Naive Bayes",
    "🎯 k-Means Clustering",
    "🔍 DBSCAN",
    "⚔️ Model Battle Arena",
    "🏆 Challenge Mode (Arcade)",
    "🔍 Algorithm X-Ray",
]


def _on_sidebar_nav_change():
    """Syncs user sidebar radio clicks into nav_selection."""
    st.session_state["nav_selection"] = st.session_state["sidebar_nav_radio"]


# Ensure nav_selection and sidebar_nav_radio stay cleanly synchronized
current_nav = st.session_state.get("nav_selection", "🏠 Home Dashboard")
if current_nav not in NAV_OPTIONS:
    current_nav = "🏠 Home Dashboard"
    st.session_state["nav_selection"] = current_nav

if st.session_state.get("sidebar_nav_radio") != current_nav:
    st.session_state["sidebar_nav_radio"] = current_nav

# Sidebar Navigation
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 10px 0 16px 0; border-bottom: 1px solid #1E293B; margin-bottom: 12px;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.8rem;">⚡</span>
                <div>
                    <h2 style="margin: 0; color: #FFFFFF; font-size: 1.35rem; font-weight: 800; letter-spacing: -0.01em;">AlgoPlay</h2>
                    <span style="color: #38BDF8; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 700;">Visual ML Playground</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.radio(
        "Navigation",
        NAV_OPTIONS,
        label_visibility="collapsed",
        key="sidebar_nav_radio",
        on_change=_on_sidebar_nav_change,
    )

    st.markdown("---")
    st.markdown(
        """
        <div style="color: #64748B; font-size: 0.78rem; line-height: 1.5;">
            <p style="margin: 0; color: #94A3B8;"><strong>Interactive Features:</strong></p>
            <p style="margin: 4px 0 0 0; color: #CBD5E1;">• Custom point & outlier sandboxes</p>
            <p style="margin: 2px 0 0 0; color: #CBD5E1;">• Animated node-by-node Trees</p>
            <p style="margin: 2px 0 0 0; color: #CBD5E1;">• 3D Kernel Trick & Cost Valleys</p>
            <p style="margin: 2px 0 0 0; color: #CBD5E1;">• Head-to-head Model Battle Arena</p>
            <p style="margin: 2px 0 0 0; color: #CBD5E1;">• 10-Q Topic Quiz & Concept Tutor</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Page Routing
nav = st.session_state.get("nav_selection", "🏠 Home Dashboard")

if nav == "🏠 Home Dashboard":
    render_home_page()
elif nav == "📈 Linear Regression":
    render_regression_studio()
elif nav == "📊 Logistic Regression":
    render_classification_studio(default_algo="Logistic Regression")
elif nav == "🌲 Decision Tree":
    render_decision_tree_studio()
elif nav == "📍 k-Nearest Neighbors":
    render_classification_studio(default_algo="KNN")
elif nav == "⚡ Support Vector Machine":
    render_classification_studio(default_algo="SVM")
elif nav == "🎲 Naive Bayes":
    render_classification_studio(default_algo="Naive Bayes")
elif nav == "🎯 k-Means Clustering":
    render_clustering_studio(default_mode="k-Means")
elif nav == "🔍 DBSCAN":
    render_clustering_studio(default_mode="DBSCAN")
elif nav == "⚔️ Model Battle Arena":
    render_battle_arena()
elif nav == "🏆 Challenge Mode (Arcade)":
    render_challenge_mode()
elif nav == "🔍 Algorithm X-Ray":
    render_algorithm_xray()
