"""
AlgoPlay - Utility Helpers & Theme Styling
Interactive visual AI playground with 3D ambient perspective backgrounds,
beginner-friendly chat guide callouts, and clean state management.
Zero academic jargon.
"""

import os
import tempfile
import streamlit as st
import numpy as np
import pandas as pd

# Prevent matplotlib sandbox permissions warnings
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "algoplay_matplotlib"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")


def inject_custom_theme():
    """Injects sleek dark theme with an animated 3D perspective cyber grid & high-contrast widget styling."""
    custom_css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    @keyframes gridMove3D {
        0% { background-position: 0 0, 0 0; }
        100% { background-position: 0 72px, 0 72px; }
    }

    @keyframes auroraDrift3D {
        0%   { transform: translate3d(-2%, -1%, 0) scale(1); opacity: 0.85; }
        50%  { transform: translate3d(2%, 2%, 0) scale(1.08); opacity: 1.0; }
        100% { transform: translate3d(-2%, -1%, 0) scale(1); opacity: 0.85; }
    }

    /* Base Deep Cosmic Canvas */
    .stApp {
        background: radial-gradient(ellipse at 50% 0%, #0F1A3D 0%, #060B1E 52%, #02040B 100%) !important;
        color: #E2E8F0 !important;
        overflow-x: hidden;
    }

    /* Force Streamlit inner containers transparent so 3D animated scene shines through! */
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    [data-testid="stHeader"] {
        background: transparent !important;
        background-color: transparent !important;
        position: relative;
        z-index: 1;
    }

    /* Animated 3D Perspective Neon Horizon Grid */
    .stApp::before {
        content: "";
        position: fixed;
        inset: -10% -35% -25% -35%;
        z-index: 0;
        pointer-events: none;
        background-image:
            linear-gradient(rgba(56, 189, 248, 0.34) 1.5px, transparent 1.5px),
            linear-gradient(90deg, rgba(167, 139, 250, 0.28) 1.5px, transparent 1.5px);
        background-size: 72px 72px;
        transform: perspective(480px) rotateX(66deg) translateY(24%);
        transform-origin: center center;
        -webkit-mask-image: linear-gradient(to top, rgba(0,0,0,0.95) 0%, rgba(0,0,0,0.52) 48%, transparent 86%);
        mask-image: linear-gradient(to top, rgba(0,0,0,0.95) 0%, rgba(0,0,0,0.52) 48%, transparent 86%);
        animation: gridMove3D 2.8s linear infinite;
    }

    /* Animated 3D Floating Aurora Orbs & Subtle Depth Stars */
    .stApp::after {
        content: "";
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        background:
            radial-gradient(circle at 18% 18%, rgba(56, 189, 248, 0.24) 0%, transparent 42%),
            radial-gradient(circle at 82% 22%, rgba(167, 139, 250, 0.22) 0%, transparent 44%),
            radial-gradient(circle at 50% 85%, rgba(52, 211, 153, 0.16) 0%, transparent 48%),
            radial-gradient(2px 2px at 14% 28%, rgba(255,255,255,0.50), transparent),
            radial-gradient(2px 2px at 76% 18%, rgba(56,189,248,0.65), transparent),
            radial-gradient(1.8px 1.8px at 38% 42%, rgba(167,139,250,0.50), transparent),
            radial-gradient(2px 2px at 62% 34%, rgba(255,255,255,0.45), transparent),
            radial-gradient(1.5px 1.5px at 88% 58%, rgba(52,211,153,0.55), transparent);
        animation: auroraDrift3D 9s ease-in-out infinite;
    }

    /* Keep sidebar clean & clickable on top */
    section[data-testid="stSidebar"] {
        z-index: 5 !important;
    }

    iframe {
        border: none !important;
        background: transparent !important;
    }

    /* Crisp High-Contrast Labels Across All Widgets (Fixes visibility over 3D bg) */
    .stApp label,
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stWidgetLabel"] span,
    .stApp .stRadio label span,
    .stApp .stCheckbox label span,
    .stApp [data-testid="stMetricLabel"] p,
    .stApp [data-testid="stMetricValue"],
    .stApp .stTabs [data-baseweb="tab"] {
        color: #F1F5F9 !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.6);
    }

    .stApp [data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 12px 16px;
        backdrop-filter: blur(8px);
    }

    code, pre, .stCodeBlock {
        font-family: 'Fira Code', monospace !important;
    }

    /* Block Padding */
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1450px;
    }

    /* Sidebar 3D Glass Effect */
    section[data-testid="stSidebar"] {
        background-color: rgba(8, 13, 26, 0.94) !important;
        backdrop-filter: blur(14px) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.18) !important;
        box-shadow: 4px 0 28px rgba(0, 0, 0, 0.6) !important;
        z-index: 2 !important;
    }

    section[data-testid="stSidebar"] .stMarkdown, 
    section[data-testid="stSidebar"] p, 
    section[data-testid="stSidebar"] span, 
    section[data-testid="stSidebar"] label {
        color: #94A3B8 !important;
        font-size: 0.88rem;
    }

    section[data-testid="stSidebar"] .stRadio > div {
        background: transparent;
        gap: 5px;
    }

    section[data-testid="stSidebar"] .stRadio label {
        background: rgba(17, 24, 39, 0.7);
        padding: 9px 13px;
        border-radius: 8px;
        border: 1px solid #1F2937;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        color: #CBD5E1 !important;
        font-weight: 500;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
    }

    section[data-testid="stSidebar"] .stRadio label:hover {
        background: #1E293B;
        border-color: #38BDF8;
        color: #38BDF8 !important;
        transform: translateX(3px);
    }

    /* Minimalist Glowing 3D Hero Header */
    .algo-hero {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.85) 0%, rgba(11, 17, 32, 0.95) 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 14px;
        padding: 20px 28px;
        margin-bottom: 22px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5), 0 0 15px rgba(56, 189, 248, 0.1);
        display: flex;
        align-items: center;
        justify-content: space-between;
        position: relative;
        overflow: hidden;
    }
    .algo-hero::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, #38BDF8, #818CF8, transparent);
    }
    .algo-hero h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #F8FAFC 0%, #38BDF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .algo-hero p {
        margin: 5px 0 0 0;
        font-size: 0.92rem;
        color: #94A3B8;
    }

    /* Friendly Step-by-Step Guide Bubble (ChatGPT-for-beginners style) */
    .step-guide-bubble {
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 18px;
        color: #E2E8F0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
    }
    .step-guide-bubble .bubble-title {
        font-weight: 700;
        font-size: 1.05rem;
        color: #38BDF8;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 8px;
    }
    .step-guide-bubble p {
        margin: 4px 0;
        font-size: 0.93rem;
        line-height: 1.5;
        color: #CBD5E1;
    }
    .step-guide-bubble .step-num {
        display: inline-block;
        background: #0284C7;
        color: #FFFFFF;
        border-radius: 50%;
        width: 22px;
        height: 22px;
        text-align: center;
        line-height: 22px;
        font-weight: 700;
        font-size: 0.78rem;
        margin-right: 6px;
    }

    /* Cards matching user reference image */
    .algo-ref-card {
        border-radius: 16px;
        padding: 22px 24px;
        margin-bottom: 14px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        min-height: 155px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .algo-ref-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 24px -6px rgba(0, 0, 0, 0.35);
    }

    .card-blue {
        background: #EFF6FF !important;
        border: 1.5px solid #BFDBFE !important;
    }
    .card-blue h3 { color: #1D4ED8 !important; }
    .card-blue p { color: #2563EB !important; }

    .card-green {
        background: #F0FDF4 !important;
        border: 1.5px solid #BBF7D0 !important;
    }
    .card-green h3 { color: #15803D !important; }
    .card-green p { color: #16A34A !important; }

    .card-purple {
        background: #FAF5FF !important;
        border: 1.5px solid #E9D5FF !important;
    }
    .card-purple h3 { color: #7E22CE !important; }
    .card-purple p { color: #9333EA !important; }

    .card-orange {
        background: #FFF7ED !important;
        border: 1.5px solid #FED7AA !important;
    }
    .card-orange h3 { color: #C2410C !important; }
    .card-orange p { color: #EA580C !important; }

    .card-indigo {
        background: #EEF2FF !important;
        border: 1.5px solid #C7D2FE !important;
    }
    .card-indigo h3 { color: #4338CA !important; }
    .card-indigo p { color: #4F46E5 !important; }

    .card-pink {
        background: #FDF2F8 !important;
        border: 1.5px solid #FBCFE8 !important;
    }
    .card-pink h3 { color: #BE185D !important; }
    .card-pink p { color: #DB2777 !important; }

    .card-amber {
        background: #FFFBEB !important;
        border: 1.5px solid #FDE68A !important;
    }
    .card-amber h3 { color: #B45309 !important; }
    .card-amber p { color: #D97706 !important; }

    .glass-card {
        background: rgba(15, 23, 42, 0.78);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 14px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }

    .visual-callout {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 10px 0 16px 0;
        color: #E2E8F0;
    }

    .mint-chip, .stat-chip, .purple-chip {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .mint-chip { background: rgba(52, 211, 153, 0.15); color: #34D399; border: 1px solid rgba(52, 211, 153, 0.35); }
    .stat-chip { background: rgba(56, 189, 248, 0.15); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.35); }
    .purple-chip { background: rgba(129, 140, 248, 0.15); color: #A5B4FC; border: 1px solid rgba(129, 140, 248, 0.35); }

    .quiz-wrong-card {
        background: rgba(30, 15, 25, 0.88);
        border: 1px solid rgba(244, 63, 94, 0.35);
        border-left: 5px solid #F43F5E;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
    }
    .quiz-concept-box {
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 8px;
        padding: 12px 16px;
        margin-top: 10px;
        color: #E2E8F0;
    }

    .algo-ref-card .card-icon {
        font-size: 2.1rem;
        margin-bottom: 8px;
        line-height: 1;
    }
    .algo-ref-card h3 {
        margin: 0 0 6px 0;
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    .algo-ref-card p {
        margin: 0;
        font-size: 0.90rem;
        line-height: 1.45;
        font-weight: 400;
    }

    /* Custom Streamlit Buttons */
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        padding: 7px 18px;
        background: #1E293B;
        color: #F8FAFC;
        border: 1px solid #334155;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background: #0284C7;
        border-color: #38BDF8;
        color: #FFFFFF;
        box-shadow: 0 0 14px rgba(56, 189, 248, 0.4);
    }
    div.stButton > button[kind="primary"] {
        background: #0284C7;
        border-color: #38BDF8;
    }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def init_session_state():
    """Initializes session state variables for custom points and navigation."""
    if "recent_algorithms" not in st.session_state:
        st.session_state["recent_algorithms"] = []
    if "total_experiments_run" not in st.session_state:
        st.session_state["total_experiments_run"] = 0
    if "quiz_scores" not in st.session_state:
        st.session_state["quiz_scores"] = {}
    if "nav_selection" not in st.session_state:
        st.session_state["nav_selection"] = "🏠 Home Dashboard"

    # Custom sandbox points store
    if "custom_regression_points" not in st.session_state:
        st.session_state["custom_regression_points"] = pd.DataFrame({
            "Feature (X)": [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
            "Target (Y)": [-5.5, -3.8, -1.9, 0.2, 2.4, 4.1, 6.2],
        })

    if "custom_classification_points" not in st.session_state:
        st.session_state["custom_classification_points"] = pd.DataFrame({
            "Feature 1": [-2.0, -1.5, -2.2, 1.5, 2.0, 2.5],
            "Feature 2": [-1.0, -1.8, -0.5, 1.2, 2.1, 1.8],
            "Class": ["Class 0", "Class 0", "Class 0", "Class 1", "Class 1", "Class 1"],
        })

    if "custom_clustering_points" not in st.session_state:
        st.session_state["custom_clustering_points"] = pd.DataFrame({
            "Coordinate X": [-2.0, -1.8, -2.2, 2.5, 2.8, 2.2, 0.0, 0.2],
            "Coordinate Y": [-1.5, -1.2, -2.0, 2.0, 1.7, 2.4, 0.5, -0.2],
        })


def track_algorithm_visit(algo_name: str):
    """Tracks recently explored algorithms."""
    init_session_state()
    st.session_state["total_experiments_run"] += 1
    recent = st.session_state["recent_algorithms"]
    if algo_name in recent:
        recent.remove(algo_name)
    recent.insert(0, algo_name)
    st.session_state["recent_algorithms"] = recent[:5]


def render_header(title: str, subtitle: str, badge: str = "AlgoPlay Interactive"):
    """Renders a clean glowing 3D hero header."""
    st.markdown(
        f"""
        <div class="algo-hero">
            <div>
                <span style="display: inline-block; padding: 3px 10px; border-radius: 6px; font-size: 0.8rem; font-weight: 600; background: rgba(56, 189, 248, 0.12); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.35);">{badge}</span>
                <h1>{title}</h1>
                <p>{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_step_guide(title: str, steps: list):
    """Renders beginner-friendly, step-by-step guidance like ChatGPT for beginners."""
    steps_html = "".join([f"<p><span class='step-num'>{i+1}</span> {step}</p>" for i, step in enumerate(steps)])
    st.markdown(
        f"""
        <div class="step-guide-bubble">
            <div class="bubble-title">💡 How this works — Step-by-Step:</div>
            {steps_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
