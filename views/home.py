"""
AlgoPlay - Frameless 3D Holographic Home Experience
Centered CSS 3D gyroscope floating directly over the live 3D cyber-grid cosmos,
clean 2-line project intro, translucent frosted-glass steps, and zero algorithm clutter.
"""

import streamlit as st
from utils.helpers import init_session_state


def render_home_page():
    init_session_state()

    st.markdown(
        """
        <style>
        @keyframes spinOrbit1 {
            0%   { transform: rotateX(68deg) rotateY(14deg) rotateZ(0deg); }
            100% { transform: rotateX(68deg) rotateY(14deg) rotateZ(360deg); }
        }
        @keyframes spinOrbit2 {
            0%   { transform: rotateX(56deg) rotateY(-48deg) rotateZ(0deg); }
            100% { transform: rotateX(56deg) rotateY(-48deg) rotateZ(-360deg); }
        }
        @keyframes spinOrbit3 {
            0%   { transform: rotateX(-64deg) rotateY(32deg) rotateZ(0deg); }
            100% { transform: rotateX(-64deg) rotateY(32deg) rotateZ(360deg); }
        }
        @keyframes coreBreathe {
            0%, 100% { transform: scale(1); box-shadow: 0 0 36px rgba(56, 189, 248, 0.85), 0 0 75px rgba(139, 92, 246, 0.45); }
            50%      { transform: scale(1.12); box-shadow: 0 0 54px rgba(56, 189, 248, 1.0), 0 0 110px rgba(52, 211, 153, 0.55); }
        }
        @keyframes waveBar {
            0%, 100% { transform: scaleY(0.35); opacity: 0.45; }
            50%      { transform: scaleY(1.0); opacity: 1.0; }
        }

        .holo-wrap {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            padding: 18px 16px 10px 16px;
        }

        /* True 3D CSS Holographic Gyroscope */
        .gyro-scene {
            width: 150px;
            height: 150px;
            perspective: 900px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 18px;
            position: relative;
        }
        .gyro-space {
            width: 100%;
            height: 100%;
            position: relative;
            transform-style: preserve-3d;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .gyro-core {
            width: 28px;
            height: 28px;
            border-radius: 50%;
            background: radial-gradient(circle at 30% 30%, #FFFFFF, #38BDF8 55%, #6366F1 100%);
            animation: coreBreathe 3.2s ease-in-out infinite;
            position: relative;
            z-index: 3;
        }
        .gyro-ring {
            position: absolute;
            width: 136px;
            height: 136px;
            border-radius: 50%;
            transform-style: preserve-3d;
        }
        .gyro-ring::after {
            content: "";
            position: absolute;
            top: -4px;
            left: 50%;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            transform: translateX(-50%);
        }
        .ring-cyan {
            border: 2px solid rgba(56, 189, 248, 0.72);
            box-shadow: 0 0 18px rgba(56, 189, 248, 0.28);
            animation: spinOrbit1 6.5s linear infinite;
        }
        .ring-cyan::after {
            background: #38BDF8;
            box-shadow: 0 0 12px #38BDF8;
        }
        .ring-violet {
            width: 118px;
            height: 118px;
            border: 2px solid rgba(167, 139, 250, 0.72);
            box-shadow: 0 0 18px rgba(167, 139, 250, 0.28);
            animation: spinOrbit2 8.2s linear infinite;
        }
        .ring-violet::after {
            background: #A78BFA;
            box-shadow: 0 0 12px #A78BFA;
        }
        .ring-mint {
            width: 150px;
            height: 150px;
            border: 1.5px dashed rgba(52, 211, 153, 0.65);
            animation: spinOrbit3 11s linear infinite;
        }
        .ring-mint::after {
            background: #34D399;
            box-shadow: 0 0 12px #34D399;
        }

        .vibe-kicker {
            display: inline-block;
            padding: 5px 16px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.22em;
            text-transform: uppercase;
            color: #7DD3FC;
            background: rgba(56, 189, 248, 0.10);
            border: 1px solid rgba(56, 189, 248, 0.30);
            backdrop-filter: blur(10px);
            margin-bottom: 12px;
        }

        .vibe-title {
            font-size: 4.1rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            line-height: 1.02;
            margin: 0 0 12px 0;
            background: linear-gradient(95deg, #FFFFFF 0%, #38BDF8 48%, #C4B5FD 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            filter: drop-shadow(0 6px 24px rgba(56, 189, 248, 0.25));
        }

        .vibe-sub {
            max-width: 640px;
            font-size: 1.08rem;
            line-height: 1.65;
            color: #CBD5E1;
            margin: 0 auto 22px auto;
        }

        /* Subtle Ambient Audio/Data Pulse Equalizer */
        .pulse-eq {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            height: 24px;
            margin-bottom: 26px;
        }
        .eq-bar {
            width: 3px;
            height: 22px;
            border-radius: 999px;
            background: linear-gradient(180deg, #38BDF8, #A78BFA);
            animation: waveBar 1.4s ease-in-out infinite;
        }

        /* Translucent Floating Glass Steps */
        .glass-step-card {
            background: rgba(10, 17, 36, 0.48);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 16px;
            padding: 20px 22px;
            transition: all 0.25s ease;
            min-height: 122px;
        }
        .glass-step-card:hover {
            transform: translateY(-4px);
            border-color: rgba(56, 189, 248, 0.45);
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4), 0 0 20px rgba(56, 189, 248, 0.12);
        }
        .step-code {
            font-family: 'Fira Code', monospace;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            margin-bottom: 6px;
        }
        </style>

        <div class="holo-wrap">
            <div class="gyro-scene">
                <div class="gyro-space">
                    <div class="gyro-ring ring-mint"></div>
                    <div class="gyro-ring ring-cyan"></div>
                    <div class="gyro-ring ring-violet"></div>
                    <div class="gyro-core"></div>
                </div>
            </div>

            <div class="vibe-kicker">✦ Visual Intelligence Playground ✦</div>
            <h1 class="vibe-title">AlgoPlay</h1>
            <p class="vibe-sub">
                Turn abstract data into living 3D motion — place points with your own hands, watch visual logic unfold step-by-step, and master core intuition through effortless play.
            </p>

            <div class="pulse-eq">
                <div class="eq-bar" style="animation-delay: 0.0s;"></div>
                <div class="eq-bar" style="animation-delay: 0.15s;"></div>
                <div class="eq-bar" style="animation-delay: 0.30s;"></div>
                <div class="eq-bar" style="animation-delay: 0.45s;"></div>
                <div class="eq-bar" style="animation-delay: 0.60s;"></div>
                <div class="eq-bar" style="animation-delay: 0.45s;"></div>
                <div class="eq-bar" style="animation-delay: 0.30s;"></div>
                <div class="eq-bar" style="animation-delay: 0.15s;"></div>
                <div class="eq-bar" style="animation-delay: 0.0s;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3 Frosted Translucent Pillars Floating Over the 3D Grid (Zero Algorithm Names!)
    g1, g2, g3 = st.columns(3, gap="medium")

    with g1:
        st.markdown(
            """
            <div class="glass-step-card">
                <div class="step-code" style="color: #38BDF8;">01 · SHAPE</div>
                <h4 style="margin: 0 0 6px 0; color: #F8FAFC;">Live Point Sandboxes</h4>
                <p style="margin: 0; color: #94A3B8; font-size: 0.90rem; line-height: 1.5;">
                    Drop coordinates, inject outliers, or upload CSVs to see geometry bend in real time.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with g2:
        st.markdown(
            """
            <div class="glass-step-card">
                <div class="step-code" style="color: #34D399;">02 · UNDERSTAND</div>
                <h4 style="margin: 0 0 6px 0; color: #F8FAFC;">Animated Step Clarity</h4>
                <p style="margin: 0; color: #94A3B8; font-size: 0.90rem; line-height: 1.5;">
                    Watch patterns grow node-by-node with friendly explanations instead of heavy formulas.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with g3:
        st.markdown(
            """
            <div class="glass-step-card">
                <div class="step-code" style="color: #A78BFA;">03 · MASTER</div>
                <h4 style="margin: 0 0 6px 0; color: #F8FAFC;">Arena & Quests</h4>
                <p style="margin: 0; color: #94A3B8; font-size: 0.90rem; line-height: 1.5;">
                    Compare ideas head-to-head and sharpen instincts with guided 10-question challenges.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.write("")

    # Centered Launch Dock
    _, b1, b2, b3, _ = st.columns([0.4, 1.1, 1.1, 1.1, 0.4], gap="medium")
    with b1:
        if st.button("✨ Enter Playground", type="primary", use_container_width=True, key="vibe_btn_play"):
            st.session_state["nav_selection"] = "🌲 Decision Tree"
            st.rerun()
    with b2:
        if st.button("⚔️ Battle Arena", use_container_width=True, key="vibe_btn_arena"):
            st.session_state["nav_selection"] = "⚔️ Model Battle Arena"
            st.rerun()
    with b3:
        if st.button("🏆 Challenge Mode", use_container_width=True, key="vibe_btn_quiz"):
            st.session_state["nav_selection"] = "🏆 Challenge Mode (Arcade)"
            st.rerun()
