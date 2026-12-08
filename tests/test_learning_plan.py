"""Tests for personalized learning-plan generation and adaptation."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from flask import Flask

import adaptive_learning
import bkt
import database
import learning_plan
from learning_plan_api import learning_plan_bp


class LearningPlanTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "plans.db"
        database.init_db()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def _record(
        self,
        topic,
        subject="Mathematics",
        correct=True,
        student_id=1,
        question=None,
    ):
        return adaptive_learning.record_attempt(
            student_id=student_id,
            subject=subject,
            topic=topic,
            question=question or f"{topic} sample question",
            is_correct=correct,
        )

    def _topic_names(self, plan):
        return [topic["topic"] for topic in plan["topics"]]

    def test_plan_uses_real_stored_data_and_excludes_mastered_topics(self):
        self._record("Geometry", correct=False, question="Find the area")
        self._record("Fractions", correct=True)
        self._record("Algebra", correct=True)
        self._record("Algebra", correct=True)

        plan = learning_plan.generate_plan(1)

        self.assertEqual(plan["student_id"], 1)
        self.assertEqual(plan["version"], 1)
        self.assertEqual(plan["status"], "active")
        self.assertFalse(plan.get("reused"))
        self.assertGreaterEqual(plan["target_topic_count"], 2)
        self.assertGreater(plan["estimated_minutes"], 0)
        self.assertTrue(plan["summary"])

        names = self._topic_names(plan)
        self.assertIn("Geometry", names)
        self.assertIn("Fractions", names)
        self.assertNotIn("Algebra", names)

        geometry = next(
            topic for topic in plan["topics"] if topic["topic"] == "Geometry"
        )
        self.assertEqual(geometry["mastery_status"], bkt.KNOWLEDGE_GAP)
        self.assertEqual(geometry["priority"], "High")
        self.assertAlmostEqual(geometry["target_mastery"], 0.80)
        self.assertTrue(geometry["outcome"])
        self.assertEqual(
            geometry["mastery_probability"],
            database.get_mastery_state(1, "Geometry")["mastery_probability"],
        )

        activity_types = {
            activity["activity_type"] for activity in plan["activities"]
        }
        self.assertTrue(activity_types.issubset(set(learning_plan.ACTIVITY_TYPES)))
        self.assertIn("practice_questions", activity_types)
        self.assertIn("topic_quiz", activity_types)
        self.assertIn("progress_assessment", activity_types)

        geometry_study = next(
            activity
            for activity in plan["activities"]
            if activity["topic"] == "Geometry"
            and activity["activity_type"] == "study_material"
        )
        self.assertEqual(
            geometry_study["resource_url"],
            "https://www.khanacademy.org/math/geometry",
        )

        geometry_practice = next(
            activity
            for activity in plan["activities"]
            if activity["topic"] == "Geometry"
            and activity["activity_type"] == "practice_questions"
        )
        self.assertTrue(geometry_practice["metadata"]["questions"])
        self.assertEqual(
            geometry_practice["metadata"]["questions"][0]["text"],
            "Find the area",
        )

        for activity in plan["activities"]:
            self.assertTrue(activity["scheduled_date"])
            self.assertGreaterEqual(activity["day_number"], 1)
            self.assertGreaterEqual(activity["week_number"], 1)
            self.assertGreater(activity["estimated_minutes"], 0)

        self.assertEqual(len(plan["progress"]), plan["target_topic_count"])
        self.assertTrue(plan["outcomes"])
        self.assertEqual(plan["schedule"]["duration_days"], 7)
        self.assertEqual(len(learning_plan.get_plan_history(plan["id"])), 1)

    def test_duplicate_generation_reuses_active_plan_and_force_versions(self):
        self._record("Geometry", correct=False)

        first = learning_plan.generate_plan(1)
        second = learning_plan.generate_plan(1)

        self.assertEqual(first["id"], second["id"])
        self.assertTrue(second["reused"])
        self.assertEqual(
            len(learning_plan.list_plans(1, status="active")), 1
        )

        third = learning_plan.generate_plan(1, force=True)

        self.assertNotEqual(third["id"], first["id"])
        self.assertEqual(third["version"], 2)
        self.assertEqual(third["previous_plan_id"], first["id"])
        self.assertEqual(
            len(learning_plan.list_plans(1, status="active")), 1
        )

        old = database.get_learning_plan(first["id"])
        self.assertEqual(old["status"], "superseded")
        history = learning_plan.get_plan_history(first["id"])
        self.assertTrue(
            any(row["event_type"] == "superseded" for row in history)
        )

    def test_plans_for_different_students_are_independent(self):
        self._record("Geometry", correct=False, student_id=1)
        self._record("Fractions", correct=False, student_id=2)

        plan_one = learning_plan.generate_plan(1)
        plan_two = learning_plan.generate_plan(2)

        self.assertNotEqual(plan_one["id"], plan_two["id"])
        self.assertEqual(plan_one["student_id"], 1)
        self.assertEqual(plan_two["student_id"], 2)
        self.assertIn("Geometry", self._topic_names(plan_one))
        self.assertIn("Fractions", self._topic_names(plan_two))
        self.assertNotIn("Fractions", self._topic_names(plan_one))
        self.assertNotIn("Geometry", self._topic_names(plan_two))

    def test_activity_completion_updates_actual_progress(self):
        self._record("Geometry", correct=False)
        plan = learning_plan.generate_plan(1)
        activity = next(
            item
            for item in plan["activities"]
            if item["topic"] == "Geometry"
            and item["activity_type"] == "study_material"
        )

        result = learning_plan.complete_activity(
            1,
            plan["id"],
            activity["id"],
            actual_minutes=12,
            score=75,
            attempted_questions=5,
            correct_questions=4,
        )

        self.assertEqual(result["activity"]["status"], "completed")
        self.assertEqual(result["activity"]["actual_minutes"], 12)
        self.assertEqual(result["activity"]["score"], 75.0)

        current_plan = learning_plan.get_plan(
            result["plan"]["id"], student_id=1
        )
        completed = next(
            item
            for item in current_plan["activities"]
            if item["title"] == activity["title"]
            and item["status"] == "completed"
        )
        self.assertEqual(completed["actual_minutes"], 12)
        self.assertEqual(completed["correct_questions"], 4)

        geometry_progress = next(
            row
            for row in current_plan["progress"]
            if row["topic"] == "Geometry"
        )
        self.assertGreaterEqual(geometry_progress["actual_minutes"], 12)
        self.assertGreaterEqual(geometry_progress["activities_completed"], 1)

    def test_improvement_preserves_completed_activities_in_new_version(self):
        self._record("Geometry", correct=False)
        plan = learning_plan.generate_plan(1)
        activity = next(
            item
            for item in plan["activities"]
            if item["topic"] == "Geometry"
            and item["activity_type"] == "study_material"
        )

        learning_plan.complete_activity(
            1, plan["id"], activity["id"], actual_minutes=18
        )

        # One correct response moves this strong gap well above the 10%
        # improvement band.
        self._record("Geometry", correct=True)

        adapted = learning_plan.adapt_plan(
            1, plan["id"], trigger_source="quiz"
        )

        self.assertTrue(adapted["adapted"])
        self.assertEqual(adapted["version"], 2)
        self.assertEqual(adapted["previous_plan_id"], plan["id"])
        self.assertEqual(adapted["status"], "active")

        old = database.get_learning_plan(plan["id"])
        self.assertEqual(old["status"], "superseded")
        old_completed = [
            item for item in old["activities"] if item["status"] == "completed"
        ]
        self.assertTrue(old_completed)

        new_completed = [
            item
            for item in adapted["activities"]
            if item["status"] == "completed"
        ]
        self.assertTrue(
            any(item["title"] == activity["title"] for item in new_completed)
        )
        self.assertTrue(
            any(
                change["classification"] == "improved"
                for change in adapted["changes"]
            )
        )

        history = learning_plan.get_plan_history(adapted["id"])
        self.assertTrue(
            any(row["event_type"] == "adapted" for row in history)
        )
        self.assertTrue(database.get_learning_plan_history(plan["id"]))

    def test_continued_struggle_adds_revision_after_planned_work(self):
        self._record("Geometry", correct=False)
        plan = learning_plan.generate_plan(1)

        geometry_activities = [
            item
            for item in plan["activities"]
            if item["topic"] == "Geometry"
        ]
        result = None
        for activity in geometry_activities:
            result = learning_plan.complete_activity(
                1, plan["id"], activity["id"], actual_minutes=10
            )

        self.assertIsNotNone(result)
        self.assertTrue(result["adapted"])
        adapted = result["plan"]
        self.assertEqual(adapted["version"], 2)

        revision = [
            item
            for item in adapted["activities"]
            if item["topic"] == "Geometry"
            and item["activity_type"] == "revision"
        ]
        self.assertTrue(revision)
        self.assertTrue(
            any(
                change["topic"] == "Geometry"
                and change["classification"] == "continued_struggle"
                for change in adapted["changes"]
            )
        )

    def test_partial_improvement_adds_targeted_practice(self):
        self._record("Fractions", correct=True)
        plan = learning_plan.generate_plan(1)

        # Simulate a small, realistic mastery gain between plan versions.
        conn = database.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE learning_plan_topics
            SET mastery_probability = ?
            WHERE plan_id = ? AND topic = ?
            """,
            (0.70, plan["id"], "Fractions"),
        )
        cursor.execute(
            """
            UPDATE student_knowledge
            SET mastery_probability = ?, mastery_status = ?
            WHERE student_id = ? AND skill = ?
            """,
            (0.75, bkt.DEVELOPING, 1, "Fractions"),
        )
        conn.commit()
        conn.close()

        adapted = learning_plan.adapt_plan(
            1, plan["id"], trigger_source="practice"
        )

        self.assertTrue(adapted["adapted"])
        self.assertTrue(
            any(
                change["topic"] == "Fractions"
                and change["classification"] == "partial_improvement"
                for change in adapted["changes"]
            )
        )
        types = {
            item["activity_type"]
            for item in adapted["activities"]
            if item["topic"] == "Fractions"
        }
        self.assertIn("practice_questions", types)
        self.assertIn("revision", types)
        self.assertIn("topic_quiz", types)

    def test_decline_adds_revision_and_keeps_old_version(self):
        self._record("Fractions", correct=True)
        plan = learning_plan.generate_plan(1)

        self._record("Fractions", correct=False)
        adapted = learning_plan.adapt_plan(
            1, plan["id"], trigger_source="quiz"
        )

        self.assertTrue(adapted["adapted"])
        self.assertTrue(
            any(
                change["topic"] == "Fractions"
                and change["classification"] == "declined"
                for change in adapted["changes"]
            )
        )
        self.assertTrue(
            any(
                item["topic"] == "Fractions"
                and item["activity_type"] == "revision"
                for item in adapted["activities"]
            )
        )
        self.assertEqual(
            database.get_learning_plan(plan["id"])["status"], "superseded"
        )


class LearningPlanClassificationTests(unittest.TestCase):
    def test_classification_bands(self):
        self.assertEqual(
            learning_plan.classify_topic_progress(0.50, 0.81, 0.80),
            "mastered",
        )
        self.assertEqual(
            learning_plan.classify_topic_progress(0.50, 0.65, 0.80),
            "improved",
        )
        self.assertEqual(
            learning_plan.classify_topic_progress(0.50, 0.55, 0.80),
            "partial_improvement",
        )
        self.assertEqual(
            learning_plan.classify_topic_progress(0.50, 0.51, 0.80),
            "continued_struggle",
        )
        self.assertEqual(
            learning_plan.classify_topic_progress(0.50, 0.45, 0.80),
            "declined",
        )


class LearningPlanApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "plan_api.db"
        database.init_db()

        self.app = Flask(__name__)
        self.app.secret_key = "plan-test-secret"
        self.app.register_blueprint(learning_plan_bp)
        self.client = self.app.test_client()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def _seed(self, student_id=1):
        adaptive_learning.record_attempt(
            student_id=student_id,
            subject="Mathematics",
            topic="Geometry",
            question="Geometry question",
            is_correct=False,
        )

    def test_generate_read_adapt_and_complete_through_api(self):
        self._seed()
        response = self.client.post(
            "/api/learning-plans/generate",
            json={"duration_days": 5, "daily_minutes": 40},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "success")
        plan = payload["plan"]
        self.assertEqual(plan["schedule"]["duration_days"], 5)

        active = self.client.get("/api/learning-plans/active").get_json()
        self.assertEqual(active["plan"]["id"], plan["id"])

        listing = self.client.get("/api/learning-plans/").get_json()
        self.assertEqual(listing["count"], 1)

        detail = self.client.get(
            f"/api/learning-plans/{plan['id']}"
        )
        self.assertEqual(detail.status_code, 200)

        history = self.client.get(
            f"/api/learning-plans/{plan['id']}/history"
        ).get_json()
        self.assertGreaterEqual(history["count"], 1)

        activity = next(
            item
            for item in plan["activities"]
            if item["topic"] == "Geometry"
        )
        completed = self.client.post(
            f"/api/learning-plans/{plan['id']}/activities/"
            f"{activity['id']}/complete",
            json={"actual_minutes": 9, "score": 80},
        )
        self.assertEqual(completed.status_code, 200)
        self.assertEqual(
            completed.get_json()["activity"]["status"], "completed"
        )

        adapted = self.client.post(
            f"/api/learning-plans/{plan['id']}/adapt",
            json={"trigger_source": "manual"},
        )
        self.assertEqual(adapted.status_code, 200)
        self.assertIn("plan", adapted.get_json())

    def test_students_cannot_access_another_students_plan(self):
        self._seed(student_id=1)
        plan = learning_plan.generate_plan(1)

        with self.client.session_transaction() as session_data:
            session_data["student_id"] = 2

        forbidden = self.client.get(
            f"/api/learning-plans/{plan['id']}"
        )
        self.assertEqual(forbidden.status_code, 403)

        forbidden_generate = self.client.post(
            "/api/learning-plans/generate",
            json={"student_id": 1},
        )
        self.assertEqual(forbidden_generate.status_code, 403)

        with self.client.session_transaction() as session_data:
            session_data["role"] = "teacher"

        allowed = self.client.get(
            f"/api/learning-plans/{plan['id']}?student_id=1"
        )
        self.assertEqual(allowed.status_code, 200)


class LearningPlanMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "migration.db"

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_plan_tables_are_additive_and_idempotent(self):
        database.init_db()
        adaptive_learning.record_attempt(
            student_id=1,
            subject="Mathematics",
            topic="Geometry",
            is_correct=False,
        )
        plan = learning_plan.generate_plan(1)

        database.init_db()

        conn = sqlite3.connect(database.DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
        tables = {row["name"] for row in cursor.fetchall()}
        conn.close()

        for table in (
            "learning_plans",
            "learning_plan_topics",
            "learning_plan_activities",
            "learning_plan_progress",
            "learning_plan_history",
        ):
            self.assertIn(table, tables)

        plans = learning_plan.list_plans(1)
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0]["id"], plan["id"])
        self.assertEqual(
            database.get_mastery_state(1, "Geometry")["attempts"], 1
        )


if __name__ == "__main__":
    unittest.main()
