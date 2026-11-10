"""
AlgoPlay - Interactive 3D Vibe Dashboard
A futuristic, zero-clutter landing experience featuring a 60-FPS mouse-reactive 3D particle
stage (Cosmos, 3D Wave, Helix), brief intro lines, and clean navigation launchers.
No algorithm list walls.
"""

import streamlit as st
from utils.helpers import init_session_state


def _render_3d_interactive_hero():
    """Renders a self-contained 60-FPS 3D interactive particle stage with AlgoPlay hero typography."""
    hero_html = """
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        html, body {
            width: 100%;
            height: 100%;
            overflow: hidden;
            background: transparent;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            user-select: none;
        }
        .stage {
            position: relative;
            width: 100%;
            height: 410px;
            border-radius: 20px;
            overflow: hidden;
            background:
                radial-gradient(circle at 75% 45%, rgba(56, 189, 248, 0.14) 0%, transparent 50%),
                radial-gradient(circle at 20% 80%, rgba(139, 92, 246, 0.16) 0%, transparent 50%),
                linear-gradient(135deg, rgba(10, 16, 34, 0.92) 0%, rgba(6, 10, 22, 0.96) 100%);
            border: 1px solid rgba(56, 189, 248, 0.30);
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55), inset 0 0 35px rgba(56, 189, 248, 0.08);
        }
        canvas {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            display: block;
            cursor: crosshair;
        }
        .overlay {
            position: relative;
            z-index: 2;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: center;
            padding: 36px 44px;
            max-width: 58%;
            pointer-events: none;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            width: fit-content;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            backdrop-filter: blur(8px);
            margin-bottom: 16px;
        }
        .dot-live {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #34D399;
            box-shadow: 0 0 10px #34D399;
            animation: pulse 1.8s infinite;
        }
        @keyframes pulse {
            0%, 100% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.45); opacity: 0.55; }
        }
        h1 {
            font-size: 56px;
            font-weight: 800;
            line-height: 1.02;
            letter-spacing: -0.03em;
            margin-bottom: 14px;
            background: linear-gradient(95deg, #FFFFFF 0%, #38BDF8 55%, #A78BFA 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .desc {
            font-size: 16px;
            line-height: 1.65;
            color: #CBD5E1;
            text-shadow: 0 2px 10px rgba(0, 0, 0, 0.7);
            max-width: 520px;
        }
        .hint {
            margin-top: 20px;
            font-size: 12px;
            color: #94A3B8;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .controls {
            position: absolute;
            right: 22px;
            bottom: 20px;
            z-index: 3;
            display: flex;
            gap: 8px;
            background: rgba(15, 23, 42, 0.70);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            backdrop-filter: blur(10px);
        }
        .mode-btn {
            background: transparent;
            border: 1px solid transparent;
            color: #94A3B8;
            font-size: 12px;
            font-weight: 600;
            padding: 7px 13px;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s ease;
        }
        .mode-btn:hover {
            color: #F8FAFC;
            background: rgba(56, 189, 248, 0.14);
        }
        .mode-btn.active {
            color: #FFFFFF;
            background: rgba(2, 132, 199, 0.85);
            border-color: rgba(56, 189, 248, 0.65);
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.35);
        }
        @media (max-width: 780px) {
            .overlay { max-width: 100%; padding: 24px; }
            h1 { font-size: 40px; }
            .desc { font-size: 14px; }
        }
    </style>
    </head>
    <body>
    <div class="stage" id="stage">
        <canvas id="canvas3d"></canvas>
        <div class="overlay">
            <div class="pill"><span class="dot-live"></span> Interactive Visual Experience</div>
            <h1>AlgoPlay</h1>
            <p class="desc">
                Where abstract data ideas turn into living 3D motion. Shape raw points with your own hands, watch logic think step-by-step, and explore hidden patterns through pure play.
            </p>
            <div class="hint">✨ Move cursor to tilt 3D space &nbsp;•&nbsp; Click anywhere to emit an energy wave</div>
        </div>
        <div class="controls">
            <button class="mode-btn active" onclick="setShape('cosmos', this)">🌌 Cosmos</button>
            <button class="mode-btn" onclick="setShape('wave', this)">🌊 3D Wave</button>
            <button class="mode-btn" onclick="setShape('helix', this)">🧬 Helix</button>
        </div>
    </div>

    <script>
        const canvas = document.getElementById('canvas3d');
        const ctx = canvas.getContext('2d');
        const stage = document.getElementById('stage');

        let W = 0, H = 0, dpr = 1;
        function resize() {
            dpr = window.devicePixelRatio || 1;
            W = stage.clientWidth;
            H = stage.clientHeight;
            canvas.width = W * dpr;
            canvas.height = H * dpr;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }
        window.addEventListener('resize', resize);
        resize();

        const N = 190;
        const PALETTE = ['#38BDF8', '#818CF8', '#34D399', '#F43F5E', '#A78BFA'];
        const particles = [];
        let currentShape = 'cosmos';
        let time = 0;
        let mouseX = 0, mouseY = 0;
        let targetRotX = 0.25, targetRotY = 0;
        let rotX = 0.25, rotY = 0;
        let pulseStrength = 0;

        for (let i = 0; i < N; i++) {
            particles.push({
                i: i,
                x: (Math.random() - 0.5) * 300,
                y: (Math.random() - 0.5) * 300,
                z: (Math.random() - 0.5) * 300,
                tx: 0, ty: 0, tz: 0,
                color: PALETTE[i % PALETTE.length],
                size: 1.8 + (i % 4) * 0.75
            });
        }

        function computeTargets(shape, t) {
            const goldenAngle = Math.PI * (3 - Math.sqrt(5));
            for (let i = 0; i < N; i++) {
                const p = particles[i];
                if (shape === 'cosmos') {
                    if (i < N - 35) {
                        const k = i / (N - 35);
                        const y = 1 - k * 2;
                        const radius = Math.sqrt(Math.max(0, 1 - y * y));
                        const theta = goldenAngle * i;
                        const r = 135;
                        p.tx = Math.cos(theta) * radius * r;
                        p.ty = y * r;
                        p.tz = Math.sin(theta) * radius * r;
                    } else {
                        const ringIdx = i - (N - 35);
                        const angle = (ringIdx / 35) * Math.PI * 2;
                        const r = 190;
                        p.tx = Math.cos(angle) * r;
                        p.ty = Math.sin(angle * 2) * 18;
                        p.tz = Math.sin(angle) * r;
                    }
                } else if (shape === 'wave') {
                    const cols = 19, rows = 10;
                    const c = i % cols;
                    const r = Math.floor(i / cols);
                    const wx = (c - (cols - 1) / 2) * 24;
                    const wz = (r - (rows - 1) / 2) * 28;
                    const dist = Math.sqrt(wx * wx + wz * wz);
                    const wy = Math.sin(dist * 0.045 - t * 2.4) * 46;
                    p.tx = wx;
                    p.ty = wy;
                    p.tz = wz;
                } else {
                    // 3D Double Helix
                    const strand = i % 2 === 0 ? 1 : -1;
                    const frac = (i / N) - 0.5;
                    const angle = frac * Math.PI * 5.5 + (strand === -1 ? Math.PI : 0);
                    const r = 98;
                    p.tx = Math.cos(angle) * r;
                    p.ty = frac * 280;
                    p.tz = Math.sin(angle) * r;
                }
            }
        }

        window.setShape = function(shape, btnEl) {
            currentShape = shape;
            document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
            if (btnEl) btnEl.classList.add('active');
            pulseStrength = 1.0;
        };

        stage.addEventListener('mousemove', (e) => {
            const rect = stage.getBoundingClientRect();
            const nx = ((e.clientX - rect.left) / rect.width) - 0.5;
            const ny = ((e.clientY - rect.top) / rect.height) - 0.5;
            mouseX = nx;
            mouseY = ny;
        });

        stage.addEventListener('click', (e) => {
            if (e.target.classList.contains('mode-btn')) return;
            pulseStrength = 1.4;
        });

        function project(x, y, z) {
            const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
            const cosX = Math.cos(rotX), sinX = Math.sin(rotX);

            let x1 = x * cosY - z * sinY;
            let z1 = z * cosY + x * sinY;
            let y2 = y * cosX - z1 * sinX;
            let z2 = z1 * cosX + y * sinX;

            const fov = 480;
            const scale = fov / Math.max(80, fov + z2 + 120);
            const centerX = W > 780 ? W * 0.72 : W * 0.50;
            const centerY = H * 0.50;
            return {
                sx: centerX + x1 * scale,
                sy: centerY + y2 * scale,
                scale: scale,
                depth: z2
            };
        }

        function animate() {
            if (W === 0 || H === 0) resize();
            time += 0.016;
            pulseStrength *= 0.93;
            targetRotY += 0.0045 + mouseX * 0.012;
            targetRotX = 0.25 + mouseY * 0.55;
            rotY += (targetRotY - rotY) * 0.08;
            rotX += (targetRotX - rotX) * 0.08;

            computeTargets(currentShape, time);
            ctx.clearRect(0, 0, W, H);

            const projected = [];
            for (let i = 0; i < N; i++) {
                const p = particles[i];
                const boost = 1 + pulseStrength * 0.28;
                p.x += (p.tx * boost - p.x) * 0.075;
                p.y += (p.ty * boost - p.y) * 0.075;
                p.z += (p.tz * boost - p.z) * 0.075;

                const proj = project(p.x, p.y, p.z);
                projected.push({ p, ...proj });
            }

            // Sort back-to-front for crisp 3D depth
            projected.sort((a, b) => b.depth - a.depth);

            // Draw subtle glowing energy connections between nearby front particles
            ctx.lineWidth = 0.75;
            for (let i = 0; i < projected.length; i++) {
                const a = projected[i];
                if (a.depth > 140) continue;
                for (let j = i + 1; j < Math.min(i + 10, projected.length); j++) {
                    const b = projected[j];
                    const dx = a.sx - b.sx;
                    const dy = a.sy - b.sy;
                    const d2 = dx * dx + dy * dy;
                    if (d2 < 3200) {
                        const alpha = (1 - d2 / 3200) * 0.26 * Math.min(1, a.scale);
                        ctx.strokeStyle = `rgba(56, 189, 248, ${alpha.toFixed(3)})`;
                        ctx.beginPath();
                        ctx.moveTo(a.sx, a.sy);
                        ctx.lineTo(b.sx, b.sy);
                        ctx.stroke();
                    }
                }
            }

            // Draw glowing 3D particles
            for (let i = 0; i < projected.length; i++) {
                const item = projected[i];
                const r = Math.max(0.8, item.p.size * item.scale * 1.15);
                const alpha = Math.max(0.18, Math.min(0.95, item.scale * 0.95));

                ctx.beginPath();
                ctx.arc(item.sx, item.sy, r, 0, Math.PI * 2);
                ctx.fillStyle = item.p.color;
                ctx.globalAlpha = alpha;
                ctx.fill();

                if (r > 2.2) {
                    ctx.beginPath();
                    ctx.arc(item.sx, item.sy, r * 2.2, 0, Math.PI * 2);
                    ctx.fillStyle = item.p.color;
                    ctx.globalAlpha = alpha * 0.14;
                    ctx.fill();
                }
            }
            ctx.globalAlpha = 1.0;

            requestAnimationFrame(animate);
        }

        animate();
    </script>
    </body>
    </html>
    """
    st.iframe(hero_html, height=420, alt="AlgoPlay 3D Interactive Stage")


def render_home_page():
    init_session_state()

    # 1. Interactive 60-FPS 3D Cosmic Hero Stage (Zero algorithm jargon!)
    _render_3d_interactive_hero()

    st.write("")

    # 2. Three Minimal Experience Pillars (Pure Vibe — No Algorithm List Wall!)
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(
            """
            <div class="glass-card" style="min-height: 165px; border-top: 3px solid #38BDF8;">
                <span class="stat-chip">Interactive Canvas</span>
                <h3 style="color: #F8FAFC; margin: 12px 0 8px 0;">🎨 Shape & Experiment</h3>
                <p style="color: #CBD5E1; font-size: 0.93rem; line-height: 1.55; margin: 0;">
                    Drop custom points, upload your own data, and watch visual patterns adapt live step-by-step.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("✨ Open Visual Playground →", type="primary", use_container_width=True, key="home_launch_studio"):
            st.session_state["nav_selection"] = "🌲 Decision Tree"
            st.rerun()

    with c2:
        st.markdown(
            """
            <div class="glass-card" style="min-height: 165px; border-top: 3px solid #34D399;">
                <span class="mint-chip">Live Comparison</span>
                <h3 style="color: #F8FAFC; margin: 12px 0 8px 0;">⚔️ Battle Arena</h3>
                <p style="color: #CBD5E1; font-size: 0.93rem; line-height: 1.55; margin: 0;">
                    Pit competing strategies head-to-head on identical data splits and crown the strongest performer.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("⚔️ Enter Battle Arena →", use_container_width=True, key="home_launch_arena"):
            st.session_state["nav_selection"] = "⚔️ Model Battle Arena"
            st.rerun()

    with c3:
        st.markdown(
            """
            <div class="glass-card" style="min-height: 165px; border-top: 3px solid #A78BFA;">
                <span class="purple-chip">Play & Learn</span>
                <h3 style="color: #F8FAFC; margin: 12px 0 8px 0;">🏆 Challenge Mode</h3>
                <p style="color: #CBD5E1; font-size: 0.93rem; line-height: 1.55; margin: 0;">
                    Test your intuition with 10-question topic quests and get instant explanations whenever you miss one.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🏆 Start Quiz Challenge →", use_container_width=True, key="home_launch_quiz"):
            st.session_state["nav_selection"] = "🏆 Challenge Mode (Arcade)"
            st.rerun()
