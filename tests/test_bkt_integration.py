"""Integration tests for BKT persistence, adaptive learning and the API."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from flask import Flask

import adaptive_learning
import bkt
import database
from bkt_api import bkt_bp


class DatabaseTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "test.db"
        database.init_db()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def _record(self, **kwargs):
        defaults = {
            "student_id": 1,
            "subject": "Mathematics",
            "topic": "Algebra",
            "question": "Sample question",
            "is_correct": True,
        }
        defaults.update(kwargs)
        return adaptive_learning.record_attempt(**defaults)

    def test_correct_answers_persist_and_become_mastered(self):
        for index in range(3):
            result = self._record(
                question=f"Question {index}",
                is_correct=True,
            )

        self.assertAlmostEqual(result["initial_probability"], 0.20)
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["correct_count"], 3)
        self.assertEqual(result["incorrect_count"], 0)
        self.assertEqual(result["mastery_status"], bkt.MASTERED)

        state = database.get_mastery_state(1, "Algebra", "Mathematics")
        self.assertAlmostEqual(
            state["mastery_probability"],
            result["mastery_probability"],
        )
        self.assertEqual(state["attempts"], 3)

        history = database.get_mastery_history(1, skill="Algebra")
        self.assertEqual(len(history), 3)

        question_attempts = database.get_question_history(1)
        self.assertEqual(len(question_attempts), 3)
        self.assertTrue(all(row["correct"] == 1 for row in question_attempts))

    def test_incorrect_answers_create_and_report_a_knowledge_gap(self):
        result = self._record(
            topic="Geometry",
            is_correct=False,
        )

        self.assertEqual(result["mastery_status"], bkt.KNOWLEDGE_GAP)
        self.assertEqual(result["incorrect_count"], 1)

        gaps = adaptive_learning.identify_knowledge_gaps(1)

        self.assertEqual(gaps["gap_count"], 1)
        self.assertEqual(gaps["gaps"][0]["skill"], "Geometry")
        self.assertEqual(gaps["needs_practice_count"], 1)

    def test_multiple_students_learn_the_same_topic_independently(self):
        self._record(student_id=1, is_correct=True)
        self._record(student_id=1, is_correct=True)
        self._record(student_id=2, is_correct=False)

        student_one = database.get_mastery_state(1, "Algebra")
        student_two = database.get_mastery_state(2, "Algebra")

        self.assertEqual(student_one["attempts"], 2)
        self.assertEqual(student_one["mastery_status"], bkt.MASTERED)
        self.assertEqual(student_two["attempts"], 1)
        self.assertEqual(
            student_two["mastery_status"], bkt.KNOWLEDGE_GAP
        )
        self.assertNotAlmostEqual(
            student_one["mastery_probability"],
            student_two["mastery_probability"],
        )

    def test_repeated_attempts_use_one_mastery_row(self):
        for index in range(5):
            self._record(
                question=f"Question {index}",
                is_correct=index % 2 == 0,
            )

        rows = database.get_all_mastery(1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["attempts"], 5)
        self.assertEqual(rows[0]["correct_count"], 3)
        self.assertEqual(rows[0]["incorrect_count"], 2)

    def test_quiz_submission_saves_attempts_and_progress_snapshots(self):
        attempt_id = database.save_quiz_history(
            {
                "student_id": 1,
                "quiz_uid": "quiz-123",
                "subject": "Mathematics",
                "topic": "Mixed topics",
                "difficulty": "Beginner",
                "date": "07 Dec 2026, 10:00 AM",
                "total_time": 120,
                "results": [
                    {
                        "topic": "Algebra",
                        "score": 100,
                        "correct": 1,
                        "total": 1,
                    },
                    {
                        "topic": "Geometry",
                        "score": 0,
                        "correct": 0,
                        "total": 1,
                    },
                ],
                "review": [],
            }
        )

        review = [
            {
                "text": "Solve x + 1 = 2",
                "selected": "1",
                "answer": "1",
                "correct": True,
                "time_taken": 20,
                "topic": "Algebra",
                "question_id": "q1",
            },
            {
                "text": "Area of a circle",
                "selected": "12",
                "answer": "36",
                "correct": False,
                "time_taken": 30,
                "topic": "Geometry",
                "question_id": "q2",
            },
        ]

        summary = adaptive_learning.process_quiz_submission(
            1,
            "Mathematics",
            review,
            quiz_attempt_id=attempt_id,
        )

        self.assertEqual(len(summary["updates"]), 2)
        self.assertEqual(
            summary["knowledge_gaps"]["gap_count"], 1
        )

        history = database.get_question_history(1)
        self.assertEqual(len(history), 2)
        self.assertEqual(
            {row["quiz_attempt_id"] for row in history},
            {attempt_id},
        )

        mastery_history = database.get_mastery_history(1)
        self.assertEqual(len(mastery_history), 2)

        progress = database.get_learning_progress_history(1)
        self.assertEqual(len(progress), 2)
        self.assertEqual(
            {row["quiz_attempt_id"] for row in progress},
            {attempt_id},
        )

        quiz_history = database.load_quiz_history(student_id=1)
        self.assertEqual(len(quiz_history), 1)
        self.assertEqual(quiz_history[0]["quiz_uid"], "quiz-123")
        self.assertEqual(quiz_history[0]["total_time"], 120)

    def test_recommendations_exclude_mastered_topics(self):
        self._record(topic="Algebra", is_correct=True)
        self._record(topic="Algebra", is_correct=True)
        self._record(topic="Geometry", is_correct=False)

        recommendations = adaptive_learning.build_recommendations(1)
        topics = [item["topic"] for item in recommendations]

        self.assertNotIn("Algebra", topics)
        self.assertIn("Geometry", topics)

        geometry = next(
            item
            for item in recommendations
            if item["topic"] == "Geometry"
        )
        self.assertEqual(geometry["priority"], "High")
        self.assertEqual(
            geometry["mastery_status"], bkt.KNOWLEDGE_GAP
        )
        self.assertEqual(geometry["recommended_difficulty"], "Beginner")
        self.assertTrue(geometry["learning_materials"])

    def test_prerequisite_is_suggested_before_dependent_topic(self):
        # Algebra is mastered, but Geometry is weak and depends on
        # Arithmetic, which has never been attempted.
        self._record(topic="Algebra", is_correct=True)
        self._record(topic="Algebra", is_correct=True)
        self._record(topic="Geometry", is_correct=False)

        recommendations = adaptive_learning.build_recommendations(
            1, limit=10
        )
        topics = [item["topic"] for item in recommendations]

        self.assertIn("Arithmetic", topics)
        arithmetic = next(
            item
            for item in recommendations
            if item["topic"] == "Arithmetic"
        )
        self.assertEqual(arithmetic["prerequisite_for"], "Geometry")

    def test_custom_bkt_parameters_are_stored(self):
        parameters = {
            "p_l0": 0.40,
            "p_t": 0.20,
            "p_g": 0.10,
            "p_s": 0.05,
        }

        result = self._record(
            parameters=parameters,
            is_correct=True,
        )

        expected = bkt.update_mastery_detailed(
            0.40,
            True,
            **parameters,
        )

        self.assertAlmostEqual(
            result["mastery_probability"],
            expected["new_probability"],
        )

        state = database.get_mastery_state(1, "Algebra")

        self.assertAlmostEqual(state["p_l0"], 0.40)
        self.assertAlmostEqual(state["p_t"], 0.20)
        self.assertAlmostEqual(state["p_g"], 0.10)
        self.assertAlmostEqual(state["p_s"], 0.05)
        self.assertAlmostEqual(state["initial_probability"], 0.40)

    def test_progress_tracks_improvement(self):
        self._record(is_correct=False)
        self._record(is_correct=True)
        progress = adaptive_learning.get_progress(1)

        self.assertEqual(progress["topic_count"], 1)
        self.assertEqual(progress["developing_count"], 1)
        algebra = progress["topics"][0]
        self.assertGreater(algebra["improvement"], 0)
        self.assertEqual(algebra["attempts"], 2)

    def test_missing_response_is_recorded_without_changing_mastery(self):
        before = database.get_mastery_state(1, "Algebra")
        result = self._record(is_correct=None)
        after = database.get_mastery_state(1, "Algebra")

        self.assertFalse(result["updated"])
        self.assertAlmostEqual(
            before["mastery_probability"],
            after["mastery_probability"],
        )
        self.assertEqual(result["attempts"], 0)


class LegacyMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "legacy.db"
        self._create_legacy_database()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def _create_legacy_database(self):
        conn = sqlite3.connect(database.DB_PATH)
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE quiz_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                date TEXT NOT NULL,
                results TEXT NOT NULL,
                review TEXT NOT NULL
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE student_knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                skill TEXT NOT NULL,
                mastery_probability REAL DEFAULT 0.20,
                attempts INTEGER DEFAULT 0,
                updated_at TEXT,
                UNIQUE(student_id, skill)
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE question_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                skill TEXT NOT NULL,
                user_answer TEXT,
                correct INTEGER NOT NULL,
                attempted_at TEXT,
                is_repeated INTEGER DEFAULT 0,
                learned INTEGER DEFAULT 0
            )
            """
        )
        cursor.execute(
            """
            INSERT INTO quiz_history
            (subject, topic, difficulty, date, results, review)
            VALUES ('Mathematics', 'Algebra', 'Beginner',
                    '01 Dec 2026', '[]', '[]')
            """
        )
        cursor.execute(
            """
            INSERT INTO student_knowledge
            (student_id, skill, mastery_probability, attempts, updated_at)
            VALUES (1, 'Algebra', 0.75, 4, '2026-12-01T10:00:00')
            """
        )
        cursor.execute(
            """
            INSERT INTO question_attempts
            (student_id, question, skill, user_answer, correct,
             attempted_at, is_repeated, learned)
            VALUES (1, '2 + 2', 'Algebra', '4', 1,
                    '2026-12-01T10:00:00', 0, 0)
            """
        )

        conn.commit()
        conn.close()

    def test_migration_adds_columns_without_losing_records(self):
        database.init_db()

        conn = database.get_connection()
        self.addCleanup(conn.close)
        cursor = conn.cursor()

        cursor.execute("PRAGMA table_info(student_knowledge)")
        knowledge_columns = {row[1] for row in cursor.fetchall()}
        self.assertIn("p_l0", knowledge_columns)
        self.assertIn("mastery_status", knowledge_columns)
        self.assertIn("correct_count", knowledge_columns)

        cursor.execute(
            """
            SELECT mastery_probability, attempts, p_l0,
                   initial_probability, mastery_status
            FROM student_knowledge
            WHERE student_id = 1 AND skill = 'Algebra'
            """
        )
        row = cursor.fetchone()
        self.assertAlmostEqual(row["mastery_probability"], 0.75)
        self.assertEqual(row["attempts"], 4)
        self.assertAlmostEqual(row["p_l0"], 0.20)
        self.assertAlmostEqual(row["initial_probability"], 0.75)
        self.assertEqual(row["mastery_status"], bkt.DEVELOPING)

        cursor.execute("SELECT COUNT(*) AS count FROM quiz_history")
        self.assertEqual(cursor.fetchone()["count"], 1)

        cursor.execute(
            "SELECT student_id, subject FROM quiz_history LIMIT 1"
        )
        quiz_row = cursor.fetchone()
        self.assertEqual(quiz_row["student_id"], 1)
        self.assertEqual(quiz_row["subject"], "Mathematics")

        cursor.execute("SELECT COUNT(*) AS count FROM question_attempts")
        self.assertEqual(cursor.fetchone()["count"], 1)

        conn.close()

    def test_migration_is_idempotent(self):
        database.init_db()
        database.init_db()

        conn = database.get_connection()
        self.addCleanup(conn.close)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) AS count FROM student_knowledge")
        self.assertEqual(cursor.fetchone()["count"], 1)

        cursor.execute("SELECT COUNT(*) AS count FROM quiz_history")
        self.assertEqual(cursor.fetchone()["count"], 1)

        cursor.execute(
            "SELECT COUNT(*) AS count FROM learning_resources"
        )
        resource_count = cursor.fetchone()["count"]
        conn.close()

        database.init_db()

        conn = database.get_connection()
        self.addCleanup(conn.close)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT COUNT(*) AS count FROM learning_resources"
        )
        self.assertEqual(cursor.fetchone()["count"], resource_count)
        conn.close()


class BKTApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "api.db"
        database.init_db()

        self.app = Flask(__name__)
        self.app.secret_key = "bkt-test-secret"
        self.app.register_blueprint(bkt_bp)
        self.client = self.app.test_client()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def _submit(self, payload):
        return self.client.post("/api/bkt/answers", json=payload)

    def test_submit_answer_and_read_all_views(self):
        response = self._submit(
            {
                "subject": "Mathematics",
                "answers": [
                    {
                        "topic": "Algebra",
                        "question": "2 + 2",
                        "question_id": "q1",
                        "selected": "4",
                        "answer": "4",
                        "time_taken": 12,
                    }
                ],
            }
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "success")
        self.assertEqual(len(payload["updates"]), 1)
        self.assertEqual(
            payload["updates"][0]["mastery_status"], bkt.DEVELOPING
        )

        mastery = self.client.get(
            "/api/bkt/mastery?topic=Algebra"
        ).get_json()
        self.assertEqual(mastery["mastery"]["skill"], "Algebra")
        self.assertTrue(mastery["mastery"]["has_data"])

        topic = self.client.get(
            "/api/bkt/mastery/Linear%20Algebra"
        ).get_json()
        self.assertEqual(topic["mastery"]["skill"], "Linear Algebra")
        self.assertFalse(topic["mastery"]["has_data"])

        gaps = self.client.get("/api/bkt/gaps").get_json()
        self.assertEqual(gaps["gap_count"], 0)
        self.assertEqual(gaps["needs_practice_count"], 1)

        recommendations = self.client.get(
            "/api/bkt/recommendations"
        ).get_json()
        self.assertEqual(recommendations["count"], 1)
        self.assertEqual(
            recommendations["recommendations"][0]["topic"], "Algebra"
        )

        progress = self.client.get("/api/bkt/progress").get_json()
        self.assertAlmostEqual(progress["overall_mastery"], 0.6706, 4)
        self.assertEqual(progress["topic_count"], 1)

        history = self.client.get("/api/bkt/history").get_json()
        self.assertEqual(len(history["mastery_history"]), 1)
        self.assertEqual(len(history["learning_progress"]), 1)

        config = self.client.get("/api/bkt/config").get_json()
        self.assertIn("correct", config["formulas"])
        self.assertIn("transition", config["formulas"])

    def test_single_answer_endpoint(self):
        response = self.client.post(
            "/api/bkt/answer",
            json={
                "subject": "Mathematics",
                "topic": "Geometry",
                "question": "Triangle sides",
                "is_correct": False,
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(
            payload["updates"][0]["mastery_status"],
            bkt.KNOWLEDGE_GAP,
        )

    def test_invalid_payloads_are_rejected(self):
        self.assertEqual(
            self._submit({}).status_code,
            400,
        )
        self.assertEqual(
            self._submit(
                {"answers": [{"topic": "Algebra"}]}
            ).status_code,
            400,
        )
        self.assertEqual(
            self._submit(
                {
                    "topic": "Algebra",
                    "is_correct": True,
                    "p_g": 1.0,
                }
            ).status_code,
            400,
        )

    def test_students_cannot_read_another_students_progress(self):
        with self.client.session_transaction() as session_data:
            session_data["student_id"] = 2

        response = self.client.get(
            "/api/bkt/mastery?student_id=1"
        )
        self.assertEqual(response.status_code, 403)

        with self.client.session_transaction() as session_data:
            session_data["role"] = "teacher"

        response = self.client.get(
            "/api/bkt/mastery?student_id=1"
        )
        self.assertEqual(response.status_code, 200)

    def test_quiz_attempt_id_creates_progress_snapshot(self):
        attempt_id = database.save_quiz_history(
            {
                "student_id": 1,
                "subject": "Mathematics",
                "topic": "Mixed topics",
                "difficulty": "Beginner",
                "date": "07 Dec 2026",
                "total_time": 60,
                "results": [],
                "review": [],
            }
        )

        response = self._submit(
            {
                "subject": "Mathematics",
                "quiz_attempt_id": attempt_id,
                "answers": [
                    {
                        "topic": "Algebra",
                        "is_correct": True,
                    }
                ],
            }
        )

        self.assertEqual(response.status_code, 200)
        progress = database.get_learning_progress_history(1)
        self.assertEqual(len(progress), 1)
        self.assertEqual(progress[0]["quiz_attempt_id"], attempt_id)


if __name__ == "__main__":
    unittest.main()
