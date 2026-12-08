"""SQLite persistence layer for AdaptLearn.

The original project used SQLite and exposed a small set of helper
functions. This module keeps those helpers backwards compatible while adding
the tables required by Bayesian Knowledge Tracing.

Migrations are additive: columns are added with ALTER TABLE when they are
missing, existing rows are preserved, and no table is dropped.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import bkt


DB_PATH = Path(__file__).with_name("adaptive_learning.db")


# ---------------------------------------------------------------------------
# Connection / migration helpers
# ---------------------------------------------------------------------------

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _table_columns(cursor: sqlite3.Cursor, table: str) -> set:
    cursor.execute(f"PRAGMA table_info({table})")
    return {row[1] for row in cursor.fetchall()}


def _add_column(
    cursor: sqlite3.Cursor,
    table: str,
    column: str,
    definition: str,
) -> None:
    if column not in _table_columns(cursor, table):
        cursor.execute(
            f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
        )


def _row_get(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    if key in row.keys():
        return row[key]
    return default


# ---------------------------------------------------------------------------
# Initialization / safe migrations
# ---------------------------------------------------------------------------

def init_db() -> None:
    conn = get_connection()
    cursor = conn.cursor()

    # TABLE 1: STUDENT KNOWLEDGE
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS student_knowledge (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            skill TEXT NOT NULL,
            subject TEXT,
            mastery_probability REAL DEFAULT 0.20,
            initial_probability REAL DEFAULT 0.20,
            p_l0 REAL DEFAULT 0.20,
            p_t REAL DEFAULT 0.30,
            p_g REAL DEFAULT 0.20,
            p_s REAL DEFAULT 0.10,
            attempts INTEGER DEFAULT 0,
            correct_count INTEGER DEFAULT 0,
            incorrect_count INTEGER DEFAULT 0,
            mastery_status TEXT,
            updated_at TEXT,
            UNIQUE(student_id, skill)
        )
        """
    )

    # TABLE 2: QUESTION ATTEMPTS
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS question_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            question TEXT NOT NULL,
            skill TEXT NOT NULL,
            user_answer TEXT,
            correct INTEGER NOT NULL,
            attempted_at TEXT,
            is_repeated INTEGER DEFAULT 0,
            learned INTEGER DEFAULT 0,
            subject TEXT,
            topic TEXT,
            quiz_attempt_id INTEGER,
            question_id TEXT,
            elapsed_seconds INTEGER DEFAULT 0,
            bkt_probability_after REAL,
            bkt_posterior REAL
        )
        """
    )

    # TABLE 3: QUIZ HISTORY
    # The original init_db() forgot to create this table, which made a fresh
    # installation fail on the first quiz submission.
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS quiz_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER DEFAULT 1,
            quiz_uid TEXT,
            subject TEXT NOT NULL,
            topic TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            date TEXT NOT NULL,
            results TEXT NOT NULL,
            review TEXT NOT NULL,
            total_time INTEGER DEFAULT 0
        )
        """
    )

    # TABLE 4: MASTERY HISTORY (one row per observed answer)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS mastery_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            skill TEXT NOT NULL,
            subject TEXT,
            question_id TEXT,
            quiz_attempt_id INTEGER,
            is_correct INTEGER,
            prior_probability REAL NOT NULL,
            posterior_probability REAL NOT NULL,
            new_probability REAL NOT NULL,
            p_l0 REAL,
            p_t REAL,
            p_g REAL,
            p_s REAL,
            mastery_status TEXT,
            source TEXT DEFAULT 'quiz',
            created_at TEXT NOT NULL,
            FOREIGN KEY (quiz_attempt_id)
                REFERENCES quiz_history(id) ON DELETE SET NULL
        )
        """
    )

    # TABLE 5: LEARNING PROGRESS SNAPSHOTS
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS learning_progress (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            skill TEXT NOT NULL,
            subject TEXT,
            quiz_attempt_id INTEGER,
            previous_mastery REAL NOT NULL,
            current_mastery REAL NOT NULL,
            mastery_status TEXT,
            attempts INTEGER DEFAULT 0,
            correct_count INTEGER DEFAULT 0,
            incorrect_count INTEGER DEFAULT 0,
            recorded_at TEXT NOT NULL,
            UNIQUE(student_id, skill, quiz_attempt_id),
            FOREIGN KEY (quiz_attempt_id)
                REFERENCES quiz_history(id) ON DELETE SET NULL
        )
        """
    )

    # TABLE 6: TOPIC PREREQUISITES (used to suggest foundational topics)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS topic_prerequisites (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT NOT NULL,
            topic TEXT NOT NULL,
            prerequisite_topic TEXT NOT NULL,
            UNIQUE(subject, topic, prerequisite_topic)
        )
        """
    )

    # TABLE 7: LEARNING RESOURCES (curated per subject/topic)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS learning_resources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT NOT NULL DEFAULT '*',
            topic TEXT NOT NULL DEFAULT '*',
            title TEXT NOT NULL,
            resource_type TEXT NOT NULL DEFAULT 'reference',
            description TEXT,
            url TEXT,
            min_mastery REAL DEFAULT 0.0,
            max_mastery REAL DEFAULT 1.0,
            UNIQUE(subject, topic, title)
        )
        """
    )

    # TABLE 8: PERSONALIZED LEARNING PLANS (one row per version)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS learning_plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            scope_key TEXT NOT NULL DEFAULT '*',
            subject TEXT,
            title TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            version INTEGER NOT NULL DEFAULT 1,
            previous_plan_id INTEGER,
            generated_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            duration_days INTEGER NOT NULL DEFAULT 7,
            daily_minutes INTEGER NOT NULL DEFAULT 45,
            total_estimated_minutes INTEGER DEFAULT 0,
            target_topic_count INTEGER DEFAULT 0,
            mastered_threshold REAL NOT NULL DEFAULT 0.80,
            developing_threshold REAL NOT NULL DEFAULT 0.50,
            summary TEXT,
            generation_reason TEXT,
            source_data TEXT,
            completed_at TEXT,
            UNIQUE(student_id, scope_key, version),
            FOREIGN KEY (previous_plan_id)
                REFERENCES learning_plans(id) ON DELETE SET NULL
        )
        """
    )

    # TABLE 9: TARGET TOPICS FOR EACH PLAN VERSION
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS learning_plan_topics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id INTEGER NOT NULL,
            student_id INTEGER NOT NULL,
            topic TEXT NOT NULL,
            subject TEXT,
            mastery_probability REAL NOT NULL,
            mastery_status TEXT,
            priority TEXT,
            priority_rank INTEGER DEFAULT 3,
            reason TEXT,
            recommended_difficulty TEXT,
            target_mastery REAL DEFAULT 0.80,
            outcome TEXT,
            estimated_minutes INTEGER DEFAULT 0,
            attempts INTEGER DEFAULT 0,
            correct_count INTEGER DEFAULT 0,
            incorrect_count INTEGER DEFAULT 0,
            prerequisite_for TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(plan_id, topic),
            FOREIGN KEY (plan_id)
                REFERENCES learning_plans(id) ON DELETE CASCADE
        )
        """
    )

    # TABLE 10: SCHEDULED ACTIVITIES FOR EACH PLAN VERSION
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS learning_plan_activities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id INTEGER NOT NULL,
            student_id INTEGER NOT NULL,
            topic TEXT NOT NULL,
            subject TEXT,
            activity_type TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            resource_id INTEGER,
            resource_url TEXT,
            scheduled_date TEXT,
            day_number INTEGER DEFAULT 1,
            week_number INTEGER DEFAULT 1,
            sequence INTEGER DEFAULT 0,
            estimated_minutes INTEGER DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'pending',
            completed_at TEXT,
            actual_minutes INTEGER DEFAULT 0,
            score REAL,
            attempted_questions INTEGER DEFAULT 0,
            correct_questions INTEGER DEFAULT 0,
            metadata TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (plan_id)
                REFERENCES learning_plans(id) ON DELETE CASCADE
        )
        """
    )

    # TABLE 11: APPEND-ONLY ACTUAL PROGRESS SNAPSHOTS
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS learning_plan_progress (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id INTEGER NOT NULL,
            student_id INTEGER NOT NULL,
            topic TEXT NOT NULL,
            subject TEXT,
            baseline_mastery REAL NOT NULL,
            current_mastery REAL NOT NULL,
            mastery_delta REAL DEFAULT 0,
            activities_total INTEGER DEFAULT 0,
            activities_completed INTEGER DEFAULT 0,
            estimated_minutes INTEGER DEFAULT 0,
            actual_minutes INTEGER DEFAULT 0,
            status TEXT DEFAULT 'not_started',
            last_activity_at TEXT,
            recorded_at TEXT NOT NULL,
            FOREIGN KEY (plan_id)
                REFERENCES learning_plans(id) ON DELETE CASCADE
        )
        """
    )

    # TABLE 12: VERSION / ADAPTATION HISTORY WITH SNAPSHOTS
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS learning_plan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id INTEGER NOT NULL,
            student_id INTEGER NOT NULL,
            event_type TEXT NOT NULL,
            version INTEGER,
            trigger_source TEXT,
            summary TEXT,
            changes TEXT,
            snapshot TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (plan_id)
                REFERENCES learning_plans(id) ON DELETE CASCADE
        )
        """
    )

    # ---- additive migrations for existing databases ----

    for column, definition in (
        ("subject", "TEXT"),
        ("initial_probability", "REAL"),
        ("p_l0", "REAL"),
        ("p_t", "REAL"),
        ("p_g", "REAL"),
        ("p_s", "REAL"),
        ("correct_count", "INTEGER DEFAULT 0"),
        ("incorrect_count", "INTEGER DEFAULT 0"),
        ("mastery_status", "TEXT"),
    ):
        _add_column(cursor, "student_knowledge", column, definition)

    for column, definition in (
        ("subject", "TEXT"),
        ("topic", "TEXT"),
        ("quiz_attempt_id", "INTEGER"),
        ("question_id", "TEXT"),
        ("elapsed_seconds", "INTEGER DEFAULT 0"),
        ("bkt_probability_after", "REAL"),
        ("bkt_posterior", "REAL"),
    ):
        _add_column(cursor, "question_attempts", column, definition)

    for column, definition in (
        ("student_id", "INTEGER DEFAULT 1"),
        ("quiz_uid", "TEXT"),
        ("total_time", "INTEGER DEFAULT 0"),
    ):
        _add_column(cursor, "quiz_history", column, definition)

    # Indexes keep per-student lookups fast as history grows.
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_student_knowledge_student
        ON student_knowledge(student_id, skill)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_question_attempts_student_skill
        ON question_attempts(student_id, skill, attempted_at)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_question_attempts_quiz
        ON question_attempts(quiz_attempt_id)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_quiz_history_student
        ON quiz_history(student_id, subject, topic)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_mastery_history_student_skill
        ON mastery_history(student_id, skill, created_at)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_learning_progress_student
        ON learning_progress(student_id, skill, recorded_at)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_learning_plans_student
        ON learning_plans(student_id, scope_key, status)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_learning_plan_topics_plan
        ON learning_plan_topics(plan_id, priority_rank)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_learning_plan_activities_plan
        ON learning_plan_activities(plan_id, day_number, sequence)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_learning_plan_activities_student
        ON learning_plan_activities(student_id, scheduled_date, status)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_learning_plan_progress_plan
        ON learning_plan_progress(plan_id, topic, recorded_at)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_learning_plan_history_plan
        ON learning_plan_history(plan_id, created_at)
        """
    )

    # Backfill legacy rows without overwriting any existing progress.
    parameters = bkt.get_default_parameters()
    thresholds = bkt.get_thresholds()

    cursor.execute(
        """
        UPDATE student_knowledge
        SET p_l0 = COALESCE(p_l0, ?),
            p_t = COALESCE(p_t, ?),
            p_g = COALESCE(p_g, ?),
            p_s = COALESCE(p_s, ?)
        """,
        (
            parameters["p_l0"],
            parameters["p_t"],
            parameters["p_g"],
            parameters["p_s"],
        ),
    )
    cursor.execute(
        """
        UPDATE student_knowledge
        SET initial_probability = COALESCE(
                initial_probability, mastery_probability
            ),
            mastery_status = CASE
                WHEN COALESCE(mastery_probability, 0) >= ? THEN ?
                WHEN COALESCE(mastery_probability, 0) >= ? THEN ?
                ELSE ?
            END
        """,
        (
            thresholds["mastered"],
            bkt.MASTERED,
            thresholds["developing"],
            bkt.DEVELOPING,
            bkt.KNOWLEDGE_GAP,
        ),
    )

    _seed_reference_data(cursor)

    conn.commit()
    conn.close()

    print("Database initialized successfully!")


def _seed_reference_data(cursor: sqlite3.Cursor) -> None:
    prerequisites = [
        ("Mathematics", "Algebra", "Arithmetic"),
        ("Mathematics", "Geometry", "Arithmetic"),
        ("Mathematics", "Trigonometry", "Geometry"),
        ("Mathematics", "Calculus", "Algebra"),
        ("Science", "Physics", "Arithmetic"),
        ("Science", "Chemistry", "Arithmetic"),
        ("Science", "Biology", "Chemistry"),
        ("Computer Science", "Programming", "Algebra"),
    ]

    cursor.executemany(
        """
        INSERT OR IGNORE INTO topic_prerequisites
        (subject, topic, prerequisite_topic)
        VALUES (?, ?, ?)
        """,
        prerequisites,
    )

    resources = [
        (
            "Mathematics",
            "Arithmetic",
            "Arithmetic foundations",
            "concept_review",
            "Review place value, operations, fractions and order of operations.",
            "https://www.khanacademy.org/math/arithmetic",
            0.0,
            0.50,
        ),
        (
            "Mathematics",
            "Algebra",
            "Algebra concept review",
            "concept_review",
            "Revise variables, expressions, linear equations and factorisation.",
            "https://www.khanacademy.org/math/algebra",
            0.0,
            0.80,
        ),
        (
            "Mathematics",
            "Geometry",
            "Geometry concept review",
            "concept_review",
            "Review angles, triangles, perimeter, area and circle properties.",
            "https://www.khanacademy.org/math/geometry",
            0.0,
            0.80,
        ),
        (
            "Mathematics",
            "*",
            "Mathematics practice pathway",
            "practice",
            "Work through progressively harder mathematics practice questions.",
            "https://www.khanacademy.org/math",
            0.0,
            1.0,
        ),
        (
            "Science",
            "*",
            "Science concept pathway",
            "concept_review",
            "Review the core concept, then attempt targeted practice questions.",
            "https://www.khanacademy.org/science",
            0.0,
            0.80,
        ),
        (
            "English",
            "Grammar",
            "Grammar revision guide",
            "concept_review",
            "Review sentence structure, tenses, agreement and punctuation.",
            "https://www.khanacademy.org/humanities/grammar",
            0.0,
            0.80,
        ),
        (
            "English",
            "*",
            "English skills practice",
            "practice",
            "Practise reading, grammar and writing with targeted exercises.",
            "https://www.khanacademy.org/humanities/grammar",
            0.0,
            1.0,
        ),
        (
            "Computer Science",
            "Programming",
            "Programming fundamentals",
            "practice",
            "Practise variables, control flow, functions and problem solving.",
            "https://www.freecodecamp.org/learn",
            0.0,
            0.80,
        ),
        (
            "Computer Science",
            "*",
            "Computer science practice pathway",
            "practice",
            "Build understanding through short coding exercises.",
            "https://www.freecodecamp.org/learn",
            0.0,
            1.0,
        ),
        (
            "General Knowledge",
            "*",
            "General knowledge review",
            "reference",
            "Read around the topic, then test yourself with short quizzes.",
            "https://www.britannica.com",
            0.0,
            1.0,
        ),
        (
            "*",
            "*",
            "Targeted practice set",
            "practice",
            "Attempt a short set of practice questions focused on this topic.",
            None,
            0.0,
            1.0,
        ),
    ]

    cursor.executemany(
        """
        INSERT OR IGNORE INTO learning_resources
        (subject, topic, title, resource_type, description, url,
         min_mastery, max_mastery)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        resources,
    )


# ---------------------------------------------------------------------------
# Mastery state helpers
# ---------------------------------------------------------------------------

def _mastery_row_to_state(row: sqlite3.Row) -> dict:
    parameters = bkt.get_default_parameters()

    p_l0 = _row_get(row, "p_l0", parameters["p_l0"])
    p_t = _row_get(row, "p_t", parameters["p_t"])
    p_g = _row_get(row, "p_g", parameters["p_g"])
    p_s = _row_get(row, "p_s", parameters["p_s"])

    probability = bkt.clamp_probability(
        _row_get(row, "mastery_probability", p_l0),
        p_l0,
    )
    initial = bkt.clamp_probability(
        _row_get(row, "initial_probability", p_l0),
        p_l0,
    )
    attempts = int(_row_get(row, "attempts", 0) or 0)

    return {
        "id": _row_get(row, "id"),
        "student_id": _row_get(row, "student_id"),
        "skill": _row_get(row, "skill"),
        "subject": _row_get(row, "subject"),
        "mastery_probability": probability,
        "initial_probability": initial,
        "p_l0": bkt.clamp_probability(p_l0, 0.20),
        "p_t": bkt.clamp_probability(p_t, 0.30),
        "p_g": bkt.clamp_probability(p_g, 0.20),
        "p_s": bkt.clamp_probability(p_s, 0.10),
        "attempts": attempts,
        "correct_count": int(_row_get(row, "correct_count", 0) or 0),
        "incorrect_count": int(_row_get(row, "incorrect_count", 0) or 0),
        "mastery_status": bkt.classify_mastery(probability),
        "updated_at": _row_get(row, "updated_at"),
        "has_data": attempts > 0,
    }


def _empty_mastery_state(
    student_id: int,
    skill: str,
    subject: Optional[str] = None,
) -> dict:
    parameters = bkt.get_default_parameters()
    probability = parameters["p_l0"]

    return {
        "id": None,
        "student_id": int(student_id),
        "skill": skill,
        "subject": subject,
        "mastery_probability": probability,
        "initial_probability": probability,
        "p_l0": parameters["p_l0"],
        "p_t": parameters["p_t"],
        "p_g": parameters["p_g"],
        "p_s": parameters["p_s"],
        "attempts": 0,
        "correct_count": 0,
        "incorrect_count": 0,
        "mastery_status": bkt.classify_mastery(probability),
        "updated_at": None,
        "has_data": False,
    }


def get_mastery_state(
    student_id: int,
    skill: str,
    subject: Optional[str] = None,
) -> dict:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM student_knowledge
        WHERE student_id = ? AND skill = ?
        """,
        (int(student_id), skill),
    )
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return _empty_mastery_state(student_id, skill, subject)

    return _mastery_row_to_state(row)


def get_mastery(student_id: int, skill: str) -> float:
    """Return current mastery, defaulting to the configured P(L0)."""

    return get_mastery_state(student_id, skill)["mastery_probability"]


def get_all_mastery(
    student_id: int,
    subject: Optional[str] = None,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    if subject:
        cursor.execute(
            """
            SELECT *
            FROM student_knowledge
            WHERE student_id = ? AND subject = ?
            ORDER BY mastery_probability ASC, skill ASC
            """,
            (int(student_id), subject),
        )
    else:
        cursor.execute(
            """
            SELECT *
            FROM student_knowledge
            WHERE student_id = ?
            ORDER BY mastery_probability ASC, skill ASC
            """,
            (int(student_id),),
        )

    rows = cursor.fetchall()
    conn.close()

    return [_mastery_row_to_state(row) for row in rows]


def save_mastery(
    student_id: int,
    skill: str,
    mastery: float,
    subject: Optional[str] = None,
    p_l0: Optional[float] = None,
    p_t: Optional[float] = None,
    p_g: Optional[float] = None,
    p_s: Optional[float] = None,
    mastery_status: Optional[str] = None,
    correct_count: Optional[int] = None,
    incorrect_count: Optional[int] = None,
    attempts: Optional[int] = None,
) -> dict:
    """Backwards-compatible upsert used by older code paths.

    New code should use ``record_mastery_observation`` so the full BKT
    calculation and history are stored atomically.
    """

    state = get_mastery_state(student_id, skill, subject)
    parameters = bkt.validate_parameters(
        {
            "p_l0": p_l0 if p_l0 is not None else state["p_l0"],
            "p_t": p_t if p_t is not None else state["p_t"],
            "p_g": p_g if p_g is not None else state["p_g"],
            "p_s": p_s if p_s is not None else state["p_s"],
        }
    )

    probability = bkt.clamp_probability(mastery, parameters["p_l0"])
    status = mastery_status or bkt.classify_mastery(probability)
    new_attempts = (
        state["attempts"] + 1 if attempts is None else int(attempts)
    )
    correct = (
        state["correct_count"]
        if correct_count is None
        else int(correct_count)
    )
    incorrect = (
        state["incorrect_count"]
        if incorrect_count is None
        else int(incorrect_count)
    )
    now = _now()

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO student_knowledge
        (
            student_id, skill, subject, mastery_probability,
            initial_probability, p_l0, p_t, p_g, p_s,
            attempts, correct_count, incorrect_count,
            mastery_status, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(student_id, skill)
        DO UPDATE SET
            subject = COALESCE(
                excluded.subject, student_knowledge.subject
            ),
            mastery_probability = excluded.mastery_probability,
            p_l0 = excluded.p_l0,
            p_t = excluded.p_t,
            p_g = excluded.p_g,
            p_s = excluded.p_s,
            attempts = excluded.attempts,
            correct_count = excluded.correct_count,
            incorrect_count = excluded.incorrect_count,
            mastery_status = excluded.mastery_status,
            updated_at = excluded.updated_at,
            initial_probability = COALESCE(
                student_knowledge.initial_probability,
                excluded.initial_probability
            )
        """,
        (
            int(student_id),
            skill,
            subject,
            probability,
            state["initial_probability"],
            parameters["p_l0"],
            parameters["p_t"],
            parameters["p_g"],
            parameters["p_s"],
            new_attempts,
            correct,
            incorrect,
            status,
            now,
        ),
    )

    conn.commit()
    conn.close()

    return get_mastery_state(student_id, skill, subject)


def record_mastery_observation(
    student_id: int,
    skill: str,
    subject: Optional[str],
    prior_probability: float,
    posterior_probability: float,
    new_probability: float,
    is_correct: Optional[bool],
    parameters: dict,
    mastery_status: str,
    source: str = "quiz",
    quiz_attempt_id: Optional[int] = None,
    question_id: Optional[str] = None,
) -> dict:
    """Atomically persist a mastery update, its history and its snapshot."""

    parameters = bkt.validate_parameters(parameters)
    now = _now()

    correct_increment = 1 if is_correct is True else 0
    incorrect_increment = 1 if is_correct is False else 0
    observed_value = (
        None if is_correct is None else int(bool(is_correct))
    )

    conn = get_connection()
    cursor = conn.cursor()

    try:
        if quiz_attempt_id is not None:
            cursor.execute(
                "SELECT id FROM quiz_history WHERE id = ?",
                (int(quiz_attempt_id),),
            )
            if cursor.fetchone() is None:
                quiz_attempt_id = None

        cursor.execute(
            """
            INSERT INTO student_knowledge
            (
                student_id, skill, subject, mastery_probability,
                initial_probability, p_l0, p_t, p_g, p_s,
                attempts, correct_count, incorrect_count,
                mastery_status, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
            ON CONFLICT(student_id, skill)
            DO UPDATE SET
                subject = COALESCE(
                    excluded.subject, student_knowledge.subject
                ),
                mastery_probability = excluded.mastery_probability,
                p_l0 = excluded.p_l0,
                p_t = excluded.p_t,
                p_g = excluded.p_g,
                p_s = excluded.p_s,
                attempts = student_knowledge.attempts + 1,
                correct_count = student_knowledge.correct_count
                    + excluded.correct_count,
                incorrect_count = student_knowledge.incorrect_count
                    + excluded.incorrect_count,
                mastery_status = excluded.mastery_status,
                updated_at = excluded.updated_at,
                initial_probability = COALESCE(
                    student_knowledge.initial_probability,
                    excluded.initial_probability
                )
            """,
            (
                int(student_id),
                skill,
                subject,
                bkt.clamp_probability(
                    new_probability, parameters["p_l0"]
                ),
                parameters["p_l0"],
                parameters["p_l0"],
                parameters["p_t"],
                parameters["p_g"],
                parameters["p_s"],
                correct_increment,
                incorrect_increment,
                mastery_status,
                now,
            ),
        )

        cursor.execute(
            """
            INSERT INTO mastery_history
            (
                student_id, skill, subject, question_id, quiz_attempt_id,
                is_correct, prior_probability, posterior_probability,
                new_probability, p_l0, p_t, p_g, p_s,
                mastery_status, source, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(student_id),
                skill,
                subject,
                question_id,
                int(quiz_attempt_id)
                if quiz_attempt_id is not None
                else None,
                observed_value,
                bkt.clamp_probability(
                    prior_probability, parameters["p_l0"]
                ),
                bkt.clamp_probability(
                    posterior_probability, parameters["p_l0"]
                ),
                bkt.clamp_probability(
                    new_probability, parameters["p_l0"]
                ),
                parameters["p_l0"],
                parameters["p_t"],
                parameters["p_g"],
                parameters["p_s"],
                mastery_status,
                source,
                now,
            ),
        )

        if quiz_attempt_id is not None:
            cursor.execute(
                """
                INSERT INTO learning_progress
                (
                    student_id, skill, subject, quiz_attempt_id,
                    previous_mastery, current_mastery, mastery_status,
                    attempts, correct_count, incorrect_count, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                ON CONFLICT(student_id, skill, quiz_attempt_id)
                DO UPDATE SET
                    current_mastery = excluded.current_mastery,
                    mastery_status = excluded.mastery_status,
                    attempts = learning_progress.attempts + 1,
                    correct_count = learning_progress.correct_count
                        + excluded.correct_count,
                    incorrect_count = learning_progress.incorrect_count
                        + excluded.incorrect_count,
                    recorded_at = excluded.recorded_at
                """,
                (
                    int(student_id),
                    skill,
                    subject,
                    int(quiz_attempt_id),
                    bkt.clamp_probability(
                        prior_probability, parameters["p_l0"]
                    ),
                    bkt.clamp_probability(
                        new_probability, parameters["p_l0"]
                    ),
                    mastery_status,
                    correct_increment,
                    incorrect_increment,
                    now,
                ),
            )
        else:
            cursor.execute(
                """
                INSERT INTO learning_progress
                (
                    student_id, skill, subject, quiz_attempt_id,
                    previous_mastery, current_mastery, mastery_status,
                    attempts, correct_count, incorrect_count, recorded_at
                )
                VALUES (?, ?, ?, NULL, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    int(student_id),
                    skill,
                    subject,
                    bkt.clamp_probability(
                        prior_probability, parameters["p_l0"]
                    ),
                    bkt.clamp_probability(
                        new_probability, parameters["p_l0"]
                    ),
                    mastery_status,
                    correct_increment,
                    incorrect_increment,
                    now,
                ),
            )

        conn.commit()

        cursor.execute(
            """
            SELECT *
            FROM student_knowledge
            WHERE student_id = ? AND skill = ?
            """,
            (int(student_id), skill),
        )
        row = cursor.fetchone()
        state = (
            _mastery_row_to_state(row)
            if row is not None
            else _empty_mastery_state(student_id, skill, subject)
        )
        state["previous_mastery"] = bkt.clamp_probability(
            prior_probability, parameters["p_l0"]
        )
        state["posterior_probability"] = bkt.clamp_probability(
            posterior_probability, parameters["p_l0"]
        )
        return state

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Question attempt persistence
# ---------------------------------------------------------------------------

def save_question_attempt(
    student_id: int,
    question: str,
    skill: str,
    user_answer: str,
    correct: bool,
    is_repeated: bool = False,
    subject: Optional[str] = None,
    topic: Optional[str] = None,
    quiz_attempt_id: Optional[int] = None,
    question_id: Optional[str] = None,
    elapsed_seconds: int = 0,
    bkt_probability_after: Optional[float] = None,
    bkt_posterior: Optional[float] = None,
) -> int:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO question_attempts
        (
            student_id, question, skill, user_answer, correct,
            attempted_at, is_repeated, learned, subject, topic,
            quiz_attempt_id, question_id, elapsed_seconds,
            bkt_probability_after, bkt_posterior
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(student_id),
            question,
            skill,
            str(user_answer) if user_answer is not None else "",
            int(bool(correct)),
            _now(),
            int(bool(is_repeated)),
            subject,
            topic or skill,
            int(quiz_attempt_id)
            if quiz_attempt_id is not None
            else None,
            question_id,
            max(0, int(elapsed_seconds or 0)),
            bkt_probability_after,
            bkt_posterior,
        ),
    )

    attempt_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return int(attempt_id)


def get_wrong_questions(
    student_id: int,
    skill: Optional[str] = None,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    if skill:
        cursor.execute(
            """
            SELECT *
            FROM question_attempts
            WHERE student_id = ?
            AND skill = ?
            AND correct = 0
            AND learned = 0
            ORDER BY attempted_at ASC
            """,
            (int(student_id), skill),
        )
    else:
        cursor.execute(
            """
            SELECT *
            FROM question_attempts
            WHERE student_id = ?
            AND correct = 0
            AND learned = 0
            ORDER BY attempted_at ASC
            """,
            (int(student_id),),
        )

    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def mark_question_learned(attempt_id: int) -> None:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE question_attempts
        SET learned = 1
        WHERE id = ?
        """,
        (int(attempt_id),),
    )

    conn.commit()
    conn.close()


def get_question_history(student_id: int) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM question_attempts
        WHERE student_id = ?
        ORDER BY attempted_at DESC
        """,
        (int(student_id),),
    )

    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Quiz history
# ---------------------------------------------------------------------------

def save_quiz_history(attempt: dict) -> int:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO quiz_history
        (
            student_id, quiz_uid, subject, topic, difficulty, date,
            results, review, total_time
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(attempt.get("student_id", 1) or 1),
            attempt.get("quiz_uid"),
            attempt["subject"],
            attempt["topic"],
            attempt["difficulty"],
            attempt["date"],
            json.dumps(attempt["results"]),
            json.dumps(attempt["review"]),
            int(attempt.get("total_time", 0) or 0),
        ),
    )

    attempt_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return int(attempt_id)


def _quiz_row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": _row_get(row, "id"),
        "student_id": _row_get(row, "student_id", 1),
        "quiz_uid": _row_get(row, "quiz_uid"),
        "subject": row["subject"],
        "topic": row["topic"],
        "difficulty": row["difficulty"],
        "date": row["date"],
        "results": json.loads(row["results"]),
        "review": json.loads(row["review"]),
        "total_time": _row_get(row, "total_time", 0) or 0,
    }


def load_quiz_history(
    student_id: Optional[int] = None,
    limit: Optional[int] = None,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    query = """
        SELECT *
        FROM quiz_history
    """
    parameters = []

    if student_id is not None:
        query += " WHERE student_id = ?"
        parameters.append(int(student_id))

    query += " ORDER BY id ASC"

    if limit is not None:
        query += " LIMIT ?"
        parameters.append(int(limit))

    cursor.execute(query, tuple(parameters))
    rows = cursor.fetchall()
    conn.close()

    return [_quiz_row_to_dict(row) for row in rows]


def get_latest_attempt(
    subject: str,
    topic: str,
    student_id: Optional[int] = None,
) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()

    query = """
        SELECT *
        FROM quiz_history
        WHERE subject = ? AND topic = ?
    """
    parameters = [subject, topic]

    if student_id is not None:
        query += " AND student_id = ?"
        parameters.append(int(student_id))

    query += " ORDER BY id DESC LIMIT 1"

    cursor.execute(query, tuple(parameters))
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return None

    return _quiz_row_to_dict(row)


def get_quiz_attempt(attempt_id: int) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM quiz_history WHERE id = ?",
        (int(attempt_id),),
    )
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return None

    return _quiz_row_to_dict(row)


# ---------------------------------------------------------------------------
# Mastery / learning progress history
# ---------------------------------------------------------------------------

def get_mastery_history(
    student_id: int,
    skill: Optional[str] = None,
    subject: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    query = """
        SELECT *
        FROM mastery_history
        WHERE student_id = ?
    """
    parameters = [int(student_id)]

    if skill:
        query += " AND skill = ?"
        parameters.append(skill)

    if subject:
        query += " AND subject = ?"
        parameters.append(subject)

    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    parameters.extend([max(1, int(limit)), max(0, int(offset))])

    cursor.execute(query, tuple(parameters))
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def get_learning_progress_history(
    student_id: int,
    skill: Optional[str] = None,
    subject: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    query = """
        SELECT *
        FROM learning_progress
        WHERE student_id = ?
    """
    parameters = [int(student_id)]

    if skill:
        query += " AND skill = ?"
        parameters.append(skill)

    if subject:
        query += " AND subject = ?"
        parameters.append(subject)

    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    parameters.extend([max(1, int(limit)), max(0, int(offset))])

    cursor.execute(query, tuple(parameters))
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Recommendation reference data
# ---------------------------------------------------------------------------

def get_prerequisites(topic: str, subject: Optional[str] = None) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    if subject:
        cursor.execute(
            """
            SELECT prerequisite_topic
            FROM topic_prerequisites
            WHERE topic = ?
            AND (subject = ? OR subject = '*')
            ORDER BY id ASC
            """,
            (topic, subject),
        )
    else:
        cursor.execute(
            """
            SELECT prerequisite_topic
            FROM topic_prerequisites
            WHERE topic = ?
            ORDER BY id ASC
            """,
            (topic,),
        )

    rows = cursor.fetchall()
    conn.close()

    return [row["prerequisite_topic"] for row in rows]


def get_learning_resources(
    subject: Optional[str],
    topic: str,
    mastery_probability: Optional[float] = None,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM learning_resources
        WHERE (subject = ? OR subject = '*')
        AND (topic = ? OR topic = '*')
        ORDER BY
            CASE
                WHEN subject = ? AND topic = ? THEN 0
                WHEN topic = ? THEN 1
                WHEN subject = ? THEN 2
                ELSE 3
            END,
            min_mastery ASC,
            id ASC
        """,
        (
            subject or "*",
            topic,
            subject or "*",
            topic,
            topic,
            subject or "*",
        ),
    )

    rows = cursor.fetchall()
    conn.close()

    resources = [dict(row) for row in rows]

    if mastery_probability is None:
        return resources

    probability = bkt.clamp_probability(mastery_probability, 0.0)

    return [
        resource
        for resource in resources
        if float(resource.get("min_mastery") or 0.0)
        <= probability
        <= float(resource.get("max_mastery") or 1.0)
    ]


# ---------------------------------------------------------------------------
# Personalized learning plan persistence
# ---------------------------------------------------------------------------

def _json_load(value: Any, default: Any) -> Any:
    if value in (None, ""):
        return default

    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _learning_plan_row_to_dict(row: sqlite3.Row) -> dict:
    plan = dict(row)
    plan["source_data"] = _json_load(plan.get("source_data"), {})
    return plan


def _plan_topic_row_to_dict(row: sqlite3.Row) -> dict:
    return dict(row)


def _plan_activity_row_to_dict(row: sqlite3.Row) -> dict:
    activity = dict(row)
    activity["metadata"] = _json_load(activity.get("metadata"), {})
    return activity


def _plan_progress_row_to_dict(row: sqlite3.Row) -> dict:
    return dict(row)


def _plan_history_row_to_dict(row: sqlite3.Row) -> dict:
    entry = dict(row)
    entry["changes"] = _json_load(entry.get("changes"), {})
    entry["snapshot"] = _json_load(entry.get("snapshot"), {})
    return entry


def create_learning_plan(plan: dict) -> int:
    conn = get_connection()
    cursor = conn.cursor()

    now = plan.get("generated_at") or _now()

    cursor.execute(
        """
        INSERT INTO learning_plans
        (
            student_id, scope_key, subject, title, status, version,
            previous_plan_id, generated_at, updated_at, start_date,
            end_date, duration_days, daily_minutes,
            total_estimated_minutes, target_topic_count,
            mastered_threshold, developing_threshold, summary,
            generation_reason, source_data, completed_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(plan["student_id"]),
            plan.get("scope_key") or "*",
            plan.get("subject"),
            plan["title"],
            plan.get("status", "active"),
            int(plan.get("version", 1) or 1),
            plan.get("previous_plan_id"),
            now,
            plan.get("updated_at") or now,
            plan["start_date"],
            plan["end_date"],
            int(plan.get("duration_days", 7) or 7),
            int(plan.get("daily_minutes", 45) or 45),
            int(plan.get("total_estimated_minutes", 0) or 0),
            int(plan.get("target_topic_count", 0) or 0),
            float(plan.get("mastered_threshold", 0.80)),
            float(plan.get("developing_threshold", 0.50)),
            plan.get("summary"),
            plan.get("generation_reason"),
            json.dumps(plan.get("source_data") or {}),
            plan.get("completed_at"),
        ),
    )

    plan_id = int(cursor.lastrowid)
    conn.commit()
    conn.close()

    return plan_id


def get_next_learning_plan_version(
    student_id: int,
    scope_key: str,
) -> int:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT COALESCE(MAX(version), 0) AS version
        FROM learning_plans
        WHERE student_id = ? AND scope_key = ?
        """,
        (int(student_id), scope_key or "*"),
    )
    row = cursor.fetchone()
    conn.close()

    return int(row["version"] or 0) + 1


def get_active_learning_plan(
    student_id: int,
    scope_key: str = "*",
) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM learning_plans
        WHERE student_id = ? AND scope_key = ? AND status = 'active'
        ORDER BY version DESC, id DESC
        LIMIT 1
        """,
        (int(student_id), scope_key or "*"),
    )
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return None

    return _learning_plan_row_to_dict(row)


def get_latest_learning_plan(
    student_id: int,
    scope_key: str = "*",
) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM learning_plans
        WHERE student_id = ? AND scope_key = ?
        ORDER BY version DESC, id DESC
        LIMIT 1
        """,
        (int(student_id), scope_key or "*"),
    )
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return None

    return _learning_plan_row_to_dict(row)


def get_learning_plan(
    plan_id: int,
    student_id: Optional[int] = None,
    include_children: bool = True,
) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM learning_plans WHERE id = ?"
    parameters = [int(plan_id)]

    if student_id is not None:
        query += " AND student_id = ?"
        parameters.append(int(student_id))

    cursor.execute(query, tuple(parameters))
    row = cursor.fetchone()

    if row is None:
        conn.close()
        return None

    plan = _learning_plan_row_to_dict(row)

    if include_children:
        cursor.execute(
            """
            SELECT *
            FROM learning_plan_topics
            WHERE plan_id = ?
            ORDER BY priority_rank ASC, mastery_probability ASC, topic ASC
            """,
            (int(plan_id),),
        )
        plan["topics"] = [
            _plan_topic_row_to_dict(item) for item in cursor.fetchall()
        ]

        cursor.execute(
            """
            SELECT *
            FROM learning_plan_activities
            WHERE plan_id = ?
            ORDER BY day_number ASC, sequence ASC, id ASC
            """,
            (int(plan_id),),
        )
        plan["activities"] = [
            _plan_activity_row_to_dict(item)
            for item in cursor.fetchall()
        ]

        plan["progress"] = get_latest_learning_plan_progress(
            int(plan_id), conn=conn
        )
        plan["history_count"] = _count_plan_history(
            int(plan_id), cursor
        )

    conn.close()

    return plan


def list_learning_plans(
    student_id: int,
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM learning_plans WHERE student_id = ?"
    parameters = [int(student_id)]

    if status:
        query += " AND status = ?"
        parameters.append(status)

    query += " ORDER BY version DESC, id DESC LIMIT ? OFFSET ?"
    parameters.extend([max(1, int(limit)), max(0, int(offset))])

    cursor.execute(query, tuple(parameters))
    rows = cursor.fetchall()
    conn.close()

    return [_learning_plan_row_to_dict(row) for row in rows]


def update_learning_plan_status(
    plan_id: int,
    status: str,
    completed_at: Optional[str] = None,
) -> None:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE learning_plans
        SET status = ?, completed_at = COALESCE(?, completed_at),
            updated_at = ?
        WHERE id = ?
        """,
        (status, completed_at, _now(), int(plan_id)),
    )

    conn.commit()
    conn.close()


def save_learning_plan_topics(plan_id: int, topics: list) -> None:
    if not topics:
        return

    conn = get_connection()
    cursor = conn.cursor()

    cursor.executemany(
        """
        INSERT OR REPLACE INTO learning_plan_topics
        (
            plan_id, student_id, topic, subject, mastery_probability,
            mastery_status, priority, priority_rank, reason,
            recommended_difficulty, target_mastery, outcome,
            estimated_minutes, attempts, correct_count, incorrect_count,
            prerequisite_for, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                int(plan_id),
                int(topic.get("student_id", 0) or 0),
                topic["topic"],
                topic.get("subject"),
                float(topic.get("mastery_probability", 0.0)),
                topic.get("mastery_status"),
                topic.get("priority"),
                int(topic.get("priority_rank"))
                if topic.get("priority_rank") is not None
                else 3,
                topic.get("reason"),
                topic.get("recommended_difficulty"),
                float(topic.get("target_mastery", 0.80)),
                topic.get("outcome"),
                int(topic.get("estimated_minutes", 0) or 0),
                int(topic.get("attempts", 0) or 0),
                int(topic.get("correct_count", 0) or 0),
                int(topic.get("incorrect_count", 0) or 0),
                topic.get("prerequisite_for"),
                topic.get("created_at") or _now(),
            )
            for topic in topics
        ],
    )

    conn.commit()
    conn.close()


def save_learning_plan_activities(plan_id: int, activities: list) -> None:
    if not activities:
        return

    conn = get_connection()
    cursor = conn.cursor()

    cursor.executemany(
        """
        INSERT INTO learning_plan_activities
        (
            plan_id, student_id, topic, subject, activity_type, title,
            description, resource_id, resource_url, scheduled_date,
            day_number, week_number, sequence, estimated_minutes,
            status, completed_at, actual_minutes, score,
            attempted_questions, correct_questions, metadata,
            created_at, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?)
        """,
        [
            (
                int(plan_id),
                int(activity.get("student_id", 0) or 0),
                activity["topic"],
                activity.get("subject"),
                activity["activity_type"],
                activity["title"],
                activity.get("description"),
                activity.get("resource_id"),
                activity.get("resource_url"),
                activity.get("scheduled_date"),
                int(activity.get("day_number", 1) or 1),
                int(activity.get("week_number", 1) or 1),
                int(activity.get("sequence", 0) or 0),
                int(activity.get("estimated_minutes", 0) or 0),
                activity.get("status", "pending"),
                activity.get("completed_at"),
                int(activity.get("actual_minutes", 0) or 0),
                activity.get("score"),
                int(activity.get("attempted_questions", 0) or 0),
                int(activity.get("correct_questions", 0) or 0),
                json.dumps(activity.get("metadata") or {}),
                activity.get("created_at") or _now(),
                activity.get("updated_at") or _now(),
            )
            for activity in activities
        ],
    )

    conn.commit()
    conn.close()


def add_learning_plan_progress(plan_id: int, progress: list) -> None:
    if not progress:
        return

    conn = get_connection()
    cursor = conn.cursor()

    cursor.executemany(
        """
        INSERT INTO learning_plan_progress
        (
            plan_id, student_id, topic, subject, baseline_mastery,
            current_mastery, mastery_delta, activities_total,
            activities_completed, estimated_minutes, actual_minutes,
            status, last_activity_at, recorded_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                int(plan_id),
                int(item.get("student_id", 0) or 0),
                item["topic"],
                item.get("subject"),
                float(item.get("baseline_mastery", 0.0)),
                float(item.get("current_mastery", 0.0)),
                float(item.get("mastery_delta", 0.0)),
                int(item.get("activities_total", 0) or 0),
                int(item.get("activities_completed", 0) or 0),
                int(item.get("estimated_minutes", 0) or 0),
                int(item.get("actual_minutes", 0) or 0),
                item.get("status", "not_started"),
                item.get("last_activity_at"),
                item.get("recorded_at") or _now(),
            )
            for item in progress
        ],
    )

    conn.commit()
    conn.close()


def get_learning_plan_topics(plan_id: int) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM learning_plan_topics
        WHERE plan_id = ?
        ORDER BY priority_rank ASC, mastery_probability ASC, topic ASC
        """,
        (int(plan_id),),
    )
    rows = cursor.fetchall()
    conn.close()

    return [_plan_topic_row_to_dict(row) for row in rows]


def get_learning_plan_activities(
    plan_id: int,
    status: Optional[str] = None,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    query = """
        SELECT *
        FROM learning_plan_activities
        WHERE plan_id = ?
    """
    parameters = [int(plan_id)]

    if status:
        query += " AND status = ?"
        parameters.append(status)

    query += " ORDER BY day_number ASC, sequence ASC, id ASC"

    cursor.execute(query, tuple(parameters))
    rows = cursor.fetchall()
    conn.close()

    return [_plan_activity_row_to_dict(row) for row in rows]


def get_learning_plan_activity(
    plan_id: int,
    activity_id: int,
) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM learning_plan_activities
        WHERE id = ? AND plan_id = ?
        """,
        (int(activity_id), int(plan_id)),
    )
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return None

    return _plan_activity_row_to_dict(row)


def complete_learning_plan_activity(
    plan_id: int,
    activity_id: int,
    actual_minutes: int = 0,
    score: Optional[float] = None,
    attempted_questions: int = 0,
    correct_questions: int = 0,
) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()

    now = _now()

    cursor.execute(
        """
        UPDATE learning_plan_activities
        SET status = 'completed', completed_at = ?, actual_minutes = ?,
            score = ?, attempted_questions = ?, correct_questions = ?,
            updated_at = ?
        WHERE id = ? AND plan_id = ?
        """,
        (
            now,
            max(0, int(actual_minutes or 0)),
            score,
            max(0, int(attempted_questions or 0)),
            max(0, int(correct_questions or 0)),
            now,
            int(activity_id),
            int(plan_id),
        ),
    )

    conn.commit()
    conn.close()

    return get_learning_plan_activity(int(plan_id), int(activity_id))


def get_learning_plan_progress(
    plan_id: int,
    topic: Optional[str] = None,
    limit: int = 500,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    query = """
        SELECT *
        FROM learning_plan_progress
        WHERE plan_id = ?
    """
    parameters = [int(plan_id)]

    if topic:
        query += " AND topic = ?"
        parameters.append(topic)

    query += " ORDER BY id DESC LIMIT ?"
    parameters.append(max(1, int(limit)))

    cursor.execute(query, tuple(parameters))
    rows = cursor.fetchall()
    conn.close()

    return [_plan_progress_row_to_dict(row) for row in rows]


def get_latest_learning_plan_progress(
    plan_id: int,
    conn: Optional[sqlite3.Connection] = None,
) -> list:
    owns_connection = conn is None

    if owns_connection:
        conn = get_connection()

    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT p.*
        FROM learning_plan_progress AS p
        INNER JOIN (
            SELECT topic, MAX(id) AS latest_id
            FROM learning_plan_progress
            WHERE plan_id = ?
            GROUP BY topic
        ) AS latest ON latest.latest_id = p.id
        ORDER BY p.topic ASC
        """,
        (int(plan_id),),
    )
    rows = cursor.fetchall()

    if owns_connection:
        conn.close()

    return [_plan_progress_row_to_dict(row) for row in rows]


def add_learning_plan_history(
    plan_id: int,
    student_id: int,
    event_type: str,
    version: Optional[int] = None,
    trigger_source: Optional[str] = None,
    summary: Optional[str] = None,
    changes: Optional[dict] = None,
    snapshot: Optional[dict] = None,
) -> int:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO learning_plan_history
        (
            plan_id, student_id, event_type, version, trigger_source,
            summary, changes, snapshot, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(plan_id),
            int(student_id),
            event_type,
            version,
            trigger_source,
            summary,
            json.dumps(changes or {}),
            json.dumps(snapshot or {}, default=str),
            _now(),
        ),
    )

    history_id = int(cursor.lastrowid)
    conn.commit()
    conn.close()

    return history_id


def get_learning_plan_history(
    plan_id: int,
    limit: int = 100,
) -> list:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM learning_plan_history
        WHERE plan_id = ?
        ORDER BY id DESC LIMIT ?
        """,
        (int(plan_id), max(1, int(limit))),
    )
    rows = cursor.fetchall()
    conn.close()

    return [_plan_history_row_to_dict(row) for row in rows]


def _count_plan_history(
    plan_id: int,
    cursor: sqlite3.Cursor,
) -> int:
    cursor.execute(
        """
        SELECT COUNT(*) AS count
        FROM learning_plan_history
        WHERE plan_id = ?
        """,
        (int(plan_id),),
    )
    row = cursor.fetchone()

    return int(row["count"] if row is not None else 0)
