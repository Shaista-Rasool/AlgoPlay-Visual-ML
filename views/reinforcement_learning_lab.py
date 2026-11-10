"""
ML LAB - Reinforcement Learning Laboratory (Q-Learning Gridworld)
Interactive MDP game where an agent learns to navigate around hazards to reach the goal.
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from utils.helpers import render_header, track_algorithm_visit
from algorithms.reinforcement_learning import train_q_learning
from visualization.neural_rl_plots import plot_q_learning_gridworld


def render_reinforcement_learning_lab():
    render_header(
        title="🎮 Q-Learning Gridworld Playground",
        subtitle="Watch an autonomous agent discover the optimal policy in a hazard-filled GridWorld using Bellman's Q-Learning.",
        badge="Reinforcement Learning",
    )
    track_algorithm_visit("Reinforcement Learning")

    st.markdown(
        """
        <div class="visual-callout">
            <strong>💡 Visual Geometric Intuition:</strong> Reinforcement Learning is learning through trial and error. 
            The agent doesn't know the map in advance. By balancing <strong>Exploration</strong> (trying random paths) 
            with <strong>Exploitation</strong> (following current best guesses), the Bellman Equation propagates positive 
            rewards back from the goal like heat spreading through the tiles!
        </div>
        """,
        unsafe_allow_html=True,
    )

    ctrl_col, view_col = st.columns([1, 2])

    with ctrl_col:
        st.markdown("#### 🕹️ Agent Training Controls")
        episodes = st.slider("Training Episodes (Experience):", 10, 400, 150, 10, help="More episodes allow the agent to explore thoroughly.")
        epsilon = st.slider("Exploration Rate (ε-greedy):", 0.05, 0.90, 0.25, 0.05, help="High ε = high exploration; Low ε = exploitation.")
        alpha = st.slider("Learning Rate (α):", 0.05, 0.8, 0.25, 0.05)
        gamma = st.slider("Future Reward Discount (γ):", 0.5, 0.99, 0.90, 0.05)

        train_btn = st.button("🚀 Train Agent / Re-simulate", type="primary")

        # Run Q-learning
        results = train_q_learning(episodes=episodes, alpha=alpha, gamma=gamma, epsilon=epsilon, grid_size=4)

        st.markdown("#### 🏆 Mission Status")
        if results["goal_reached"]:
            st.success("🎯 **Goal Reached!** Agent found an optimal, hazard-free route to the trophy.")
        else:
            st.warning("⚠️ **Agent got trapped or timed out!** Increase episodes or adjust exploration.")

        st.write(f"- **Steps Taken in Test Run:** `{len(results['optimal_path']) - 1}` steps")
        st.write(f"- **Path Visited:** `{results['optimal_path']}`")

    with view_col:
        st.markdown("#### 🗺️ Learned Value Landscape & Optimal Path")
        grid_fig = plot_q_learning_gridworld(results["value_map"], results["optimal_path"], grid_size=4)
        st.plotly_chart(grid_fig, use_container_width=True)

        # Learning curve
        st.markdown("#### 📈 Episode Reward Progression (Learning Curve)")
        curve_fig = go.Figure()
        curve_fig.add_trace(
            go.Scatter(
                y=results["episode_rewards"],
                mode="lines",
                line=dict(color="#38BDF8", width=1.5),
                name="Episode Total Reward",
            )
        )
        curve_fig.update_layout(
            xaxis=dict(title="Episode", gridcolor="#1E293B"),
            yaxis=dict(title="Total Reward", gridcolor="#1E293B"),
            plot_bgcolor="#0A0E17",
            paper_bgcolor="#0A0E17",
            margin=dict(l=40, r=20, t=20, b=30),
            height=200,
        )
        st.plotly_chart(curve_fig, use_container_width=True)
