"""
AlgoPlay - Topic-Based Challenge & Concept Tutor Arcade
Users pick a topic, answer 10 conceptual/visual questions, get graded immediately,
and receive deep misconception diagnostics + beginner-friendly concept lessons for every mistake.
"""

import streamlit as st
from utils.helpers import render_header, track_algorithm_visit, init_session_state
from utils.db import record_quiz_result, get_quiz_history, get_overall_stats
from utils.quiz_bank import get_topic_names, get_topic_quiz


def _render_scoreboard():
    """Renders aggregate SQLite arcade statistics."""
    stats = get_overall_stats()
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.markdown(
            f"""
            <div class="glass-card" style="text-align: center;">
                <span class="mint-chip">Quizzes Completed</span>
                <h2 style="margin: 6px 0 0 0; color: #34D399;">{stats['total_attempts']}</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sc2:
        st.markdown(
            f"""
            <div class="glass-card" style="text-align: center;">
                <span class="stat-chip">Personal Best</span>
                <h2 style="margin: 6px 0 0 0; color: #38BDF8;">{stats['high_score']}%</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sc3:
        st.markdown(
            f"""
            <div class="glass-card" style="text-align: center;">
                <span class="purple-chip">Average Score</span>
                <h2 style="margin: 6px 0 0 0; color: #A5B4FC;">{stats['avg_score']}%</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_quiz_results(topic_name: str, quiz_data: dict, result_state: dict):
    """Displays score banner, wrong-answer misconception diagnostics, concept lessons, and practice links."""
    questions = quiz_data["questions"]
    user_answers = result_state["answers"]
    score = result_state["score"]
    total = result_state["total"]
    pct = result_state["pct"]

    if pct >= 80:
        rank_badge, rank_col = "🏆 Grandmaster Intuition!", "#34D399"
    elif pct >= 50:
        rank_badge, rank_col = "⚡ Rising ML Explorer!", "#38BDF8"
    else:
        rank_badge, rank_col = "🌱 Concept Builder (Review Below!)", "#F59E0B"

    st.markdown(
        f"""
        <div class="algo-hero" style="margin-top: 12px; justify-content: center; text-align: center;">
            <div style="width: 100%;">
                <span class="stat-chip" style="margin-bottom: 8px;">{topic_name}</span>
                <h1 style="margin: 4px 0;">Score: {score} / {total} ({pct}%)</h1>
                <p style="color: {rank_col}; font-weight: 700; font-size: 1.05rem; margin: 6px 0 0 0;">{rank_badge}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_retake, c_next = st.columns(2)
    with c_retake:
        if st.button("🔄 Retake This Topic Quiz (Fresh Answers)", use_container_width=True, key="btn_quiz_retake"):
            st.session_state.pop("quiz_last_result", None)
            st.session_state["quiz_attempt"] = st.session_state.get("quiz_attempt", 0) + 1
            st.rerun()
    with c_next:
        if st.button("➡️ Next Topic Quiz", type="primary", use_container_width=True, key="btn_quiz_next_topic"):
            topics = get_topic_names()
            cur_i = topics.index(topic_name) if topic_name in topics else 0
            next_topic = topics[(cur_i + 1) % len(topics)]
            st.session_state["quiz_pending_topic"] = next_topic
            st.session_state.pop("quiz_last_result", None)
            st.session_state["quiz_attempt"] = st.session_state.get("quiz_attempt", 0) + 1
            st.rerun()

    # Separate Wrong vs Correct
    wrong_items = []
    correct_items = []
    for idx, item in enumerate(questions):
        chosen = user_answers.get(item["id"])
        correct_str = item["options"][item["correct_idx"]]
        if chosen == correct_str:
            correct_items.append((idx + 1, item, chosen))
        else:
            wrong_items.append((idx + 1, item, chosen))

    # -------------------------------------------------------------------------
    # DEEP CONCEPT REMEDIATION FOR WRONG ANSWERS
    # -------------------------------------------------------------------------
    st.markdown("---")
    if not wrong_items:
        st.success("🎉 **Flawless 10/10!** You answered every single question correctly — zero misconceptions found!")
    else:
        st.markdown(f"### 🔍 Wrong Answers & Concept Tutor ({len(wrong_items)} to Master)")
        st.caption("Let's break down **why** your selected answer missed the mark and build the intuition step-by-step:")

        for q_num, item, chosen in wrong_items:
            correct_str = item["options"][item["correct_idx"]]
            if chosen is not None and chosen in item["options"]:
                chosen_idx = item["options"].index(chosen)
                why_wrong_text = item["wrong_reasons"][chosen_idx]
                chosen_display = chosen
            else:
                why_wrong_text = "You skipped this question before submitting — always take your best intuitive guess!"
                chosen_display = "No answer selected"

            st.markdown(
                f"""
                <div class="quiz-wrong-card">
                    <div style="font-size: 0.82rem; font-weight: 700; color: #FDA4AF; text-transform: uppercase; letter-spacing: 0.05em;">
                        Question {q_num} — Needs Review
                    </div>
                    <h4 style="margin: 6px 0 12px 0; color: #F8FAFC;">{item['question']}</h4>
                    <p style="margin: 4px 0; color: #FDA4AF;"><strong>❌ Your Choice:</strong> {chosen_display}</p>
                    <p style="margin: 4px 0 10px 0; color: #6EE7B7;"><strong>✅ Correct Answer:</strong> {correct_str}</p>
                    <div style="background: rgba(244, 63, 94, 0.12); border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; color: #FECDD3;">
                        <strong>🤔 Why your choice was wrong:</strong> {why_wrong_text}
                    </div>
                    <div class="quiz-concept-box">
                        <strong style="color: #38BDF8;">💡 Easy Concept Breakdown:</strong><br/>
                        <span style="color: #CBD5E1; line-height: 1.55;">{item['concept_lesson']}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # One-click jump to practice this exact concept visually!
            target_studio = item.get("practice_nav", "🏠 Home Dashboard")
            if target_studio != "🏠 Home Dashboard":
                if st.button(f"🔬 Visualize & Practice This in '{target_studio}' →", key=f"btn_prac_{item['id']}"):
                    st.session_state["nav_selection"] = target_studio
                    st.rerun()

    # Correct Answers collapsed cleanly
    if correct_items:
        with st.expander(f"✅ Review Your Correct Answers ({len(correct_items)}/{total})", expanded=False):
            for q_num, item, chosen in correct_items:
                st.markdown(f"**Q{q_num}:** {item['question']}")
                st.success(f"✅ `{chosen}` — *{item['concept_lesson']}*")


def render_challenge_mode():
    init_session_state()
    track_algorithm_visit("Quiz Arcade")

    render_header(
        title="🏆 Interactive Topic Quiz & Concept Tutor",
        subtitle="Pick any Machine Learning topic, tackle 10 visual questions, and get clear explanations for every mistake.",
        badge="Gamified Mastery Arena",
    )

    _render_scoreboard()
    st.markdown("---")

    topics = get_topic_names()
    pending_topic = st.session_state.pop("quiz_pending_topic", None)
    if pending_topic and pending_topic in topics:
        st.session_state["quiz_topic_selector"] = pending_topic
        st.session_state["quiz_active_topic"] = pending_topic

    if "quiz_active_topic" not in st.session_state or st.session_state["quiz_active_topic"] not in topics:
        st.session_state["quiz_active_topic"] = topics[0]
    if "quiz_attempt" not in st.session_state:
        st.session_state["quiz_attempt"] = 0

    st.markdown("### 📚 Step 1: Select Your Quiz Topic (10 Questions Each)")
    selected_topic = st.selectbox(
        "Choose Topic:",
        topics,
        index=topics.index(st.session_state["quiz_active_topic"]),
        key="quiz_topic_selector",
    )

    # Clear old result if user switches to a different topic
    if selected_topic != st.session_state["quiz_active_topic"]:
        st.session_state["quiz_active_topic"] = selected_topic
        st.session_state.pop("quiz_last_result", None)
        st.rerun()

    quiz_data = get_topic_quiz(selected_topic)
    questions = quiz_data["questions"]
    st.info(f"🎯 **{selected_topic}:** {quiz_data['description']} (**{len(questions)} Questions**)")

    # If quiz was already submitted for this topic, render results & remediation!
    last_res = st.session_state.get("quiz_last_result")
    if last_res and last_res.get("topic") == selected_topic:
        _render_quiz_results(selected_topic, quiz_data, last_res)
    else:
        attempt = st.session_state["quiz_attempt"]
        st.markdown("### ✏️ Step 2: Answer All 10 Questions")
        with st.form(key=f"quiz_form_{attempt}_{selected_topic}"):
            user_answers = {}
            for idx, item in enumerate(questions):
                st.markdown(
                    f"""
                    <div style="background: rgba(15, 23, 42, 0.65); border: 1px solid #1E293B; border-radius: 10px; padding: 14px 18px; margin-bottom: 6px;">
                        <span class="stat-chip">Question {idx + 1} of {len(questions)}</span>
                        <p style="margin: 8px 0 0 0; color: #F8FAFC; font-weight: 600; font-size: 1.02rem;">{item['question']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                user_answers[item["id"]] = st.radio(
                    f"Select answer for Question {idx + 1}:",
                    item["options"],
                    key=f"qradio_{attempt}_{selected_topic}_{item['id']}",
                    index=None,
                    label_visibility="collapsed",
                )
                st.write("")

            submitted = st.form_submit_button("🚀 Submit & Grade My 10-Question Quiz", type="primary", use_container_width=True)

        if submitted:
            score = 0
            total = len(questions)
            for item in questions:
                if user_answers.get(item["id"]) == item["options"][item["correct_idx"]]:
                    score += 1

            pct = record_quiz_result(selected_topic, "10-Q Topic Quiz", score, total)
            st.session_state["quiz_last_result"] = {
                "topic": selected_topic,
                "answers": user_answers,
                "score": score,
                "total": total,
                "pct": pct,
            }
            if pct >= 70:
                st.balloons()
            st.rerun()

    history = get_quiz_history(limit=8)
    if history:
        st.markdown("---")
        with st.expander("📜 Recent Quiz History (SQLite)", expanded=False):
            st.dataframe(history, use_container_width=True)
