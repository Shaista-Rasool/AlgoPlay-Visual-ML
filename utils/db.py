"""
ML LAB - SQLite Database Manager for Quiz Scores & Learning Records
Stores student challenge results, scores, and streak tracking locally.
"""

import sqlite3
import os
from datetime import datetime
from typing import List, Dict, Any

DB_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "ml_lab_records.db")


def get_connection():
    """Initializes and returns an SQLite database connection."""
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Creates the challenge_scores table if it does not already exist."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS challenge_scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                score INTEGER NOT NULL,
                total_questions INTEGER NOT NULL,
                percentage REAL NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.commit()


def record_quiz_result(topic: str, difficulty: str, score: int, total_questions: int) -> float:
    """Saves a quiz attempt and returns percentage."""
    init_db()
    pct = round((score / max(1, total_questions)) * 100, 1)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO challenge_scores (topic, difficulty, score, total_questions, percentage, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (topic, difficulty, score, total_questions, pct, timestamp),
        )
        conn.commit()
    return pct


def get_quiz_history(limit: int = 10) -> List[Dict[str, Any]]:
    """Retrieves the most recent quiz attempts."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT topic, difficulty, score, total_questions, percentage, timestamp
            FROM challenge_scores
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_overall_stats() -> Dict[str, Any]:
    """Computes aggregate user quiz statistics."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT 
                COUNT(*) as total_attempts,
                COALESCE(AVG(percentage), 0) as avg_score,
                COALESCE(MAX(percentage), 0) as high_score
            FROM challenge_scores
            """
        )
        row = cursor.fetchone()
        return {
            "total_attempts": row["total_attempts"],
            "avg_score": round(row["avg_score"], 1),
            "high_score": round(row["high_score"], 1),
        }
