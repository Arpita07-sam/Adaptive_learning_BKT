"""Personalized adaptive learning plan service.

The service turns the existing BKT mastery state, quiz history, prerequisite
reference data and curated resources into a scheduled, versioned learning
plan. It deliberately reuses :mod:`adaptive_learning` and :mod:`database`
rather than duplicating the learning analytics already in the project.

A plan is made of:

* metadata (version, subject scope, dates, duration, thresholds),
* target topics ranked from real mastery and mistake history,
* scheduled activities that point at real resources and questions,
* an append-only actual-progress history, and
* version/adaptation snapshots that never remove completed work.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from typing import Any, Optional

import adaptive_learning
import bkt
import database


ACTIVITY_TYPES = (
    "study_material",
    "watch_video",
    "read_notes",
    "practice_questions",
    "topic_quiz",
    "revision",
    "progress_assessment",
)

ACTIVITY_MINUTES = {
    "study_material": 20,
    "watch_video": 15,
    "read_notes": 10,
    "practice_questions": 20,
    "topic_quiz": 15,
    "revision": 15,
    "progress_assessment": 20,
}

STUDY_RESOURCE_TYPES = {
    "concept_review",
    "reference",
    "article",
    "reading",
    "lesson",
}
VIDEO_RESOURCE_TYPES = {"video", "lecture", "watch"}
NOTE_RESOURCE_TYPES = {"notes", "note", "summary"}
PRACTICE_RESOURCE_TYPES = {"practice", "exercise", "quiz", "problem_set"}

DEFAULT_DURATION_DAYS = 7
DEFAULT_DAILY_MINUTES = 45
DEFAULT_MAX_TOPICS = 6


# ---------------------------------------------------------------------------
# Configuration / validation helpers
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default

    return max(minimum, min(maximum, value))


def _as_student_id(value: Any) -> int:
    try:
        student_id = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("A valid student_id is required.") from exc

    if student_id <= 0:
        raise ValueError("student_id must be a positive integer.")

    return student_id


def _normalise_subject(subject: Optional[str]) -> Optional[str]:
    if subject is None:
        return None
    subject = str(subject).strip()
    return subject or None


def _scope_key(subject: Optional[str]) -> str:
    return subject or "*"


def _parse_start_date(value: Any) -> date:
    if value in (None, ""):
        return date.today()

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    try:
        return date.fromisoformat(str(value).strip())
    except ValueError as exc:
        raise ValueError("start_date must use YYYY-MM-DD format.") from exc


def _clamp_int(
    value: Any,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default

    return max(minimum, min(maximum, number))


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _round(value: Any, digits: int = 4) -> float:
    return round(float(value or 0.0), digits)


# ---------------------------------------------------------------------------
# Real data collection
# ---------------------------------------------------------------------------

def _recent_performance(
    student_id: int,
    subject: Optional[str] = None,
    quiz_limit: int = 5,
) -> dict:
    """Return topic accuracy from the most recent stored quiz reviews."""

    attempts = database.load_quiz_history(student_id=student_id)
    if subject:
        attempts = [
            attempt
            for attempt in attempts
            if (attempt.get("subject") or "") == subject
        ]

    recent = attempts[-quiz_limit:]
    performance = {}

    for attempt in reversed(recent):
        for item in attempt.get("review") or []:
            topic = (item.get("topic") or "").strip()
            if not topic:
                continue

            row = performance.setdefault(
                topic,
                {
                    "correct": 0,
                    "total": 0,
                    "last_attempt": None,
                    "last_correct": None,
                },
            )
            row["total"] += 1
            if item.get("correct"):
                row["correct"] += 1
            if row["last_attempt"] is None:
                row["last_attempt"] = attempt.get("date")
                row["last_correct"] = bool(item.get("correct"))

    for row in performance.values():
        row["accuracy"] = (
            row["correct"] / row["total"] if row["total"] else 0.0
        )

    return performance


def _real_questions(
    student_id: int,
    topic: str,
    subject: Optional[str] = None,
    limit: int = 4,
) -> list:
    """Collect real incorrect questions from quiz reviews and attempts."""

    questions = []
    seen = set()

    def add(question: dict) -> None:
        text = (question.get("text") or question.get("question") or "").strip()
        if not text or text in seen:
            return
        seen.add(text)
        question["text"] = text
        questions.append(question)

    attempts = database.load_quiz_history(student_id=student_id)

    for attempt in reversed(attempts):
        if subject and (attempt.get("subject") or "") != subject:
            continue

        for item in attempt.get("review") or []:
            if (item.get("topic") or "").strip() != topic:
                continue
            if item.get("correct"):
                continue
            add(
                {
                    "text": item.get("text"),
                    "selected": item.get("selected"),
                    "answer": item.get("answer"),
                    "explanation": item.get("explanation"),
                    "attempted_at": attempt.get("date"),
                    "source": "quiz_review",
                }
            )
            if len(questions) >= limit:
                return questions

    for row in database.get_wrong_questions(student_id, topic):
        add(
            {
                "text": row.get("question"),
                "selected": row.get("user_answer"),
                "answer": None,
                "explanation": None,
                "attempted_at": row.get("attempted_at"),
                "source": "question_attempts",
            }
        )
        if len(questions) >= limit:
            break

    return questions


def _resources_for(
    subject: Optional[str],
    topic: str,
    mastery_probability: float,
) -> list:
    return database.get_learning_resources(
        subject, topic, mastery_probability
    )


def _first_resource(resources: list, types: set) -> Optional[dict]:
    for resource in resources:
        resource_type = (resource.get("resource_type") or "").lower()
        if resource_type in types:
            return resource
    return None


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def _topic_reason(
    topic: str,
    mastery_probability: float,
    status: str,
    thresholds: dict,
    prerequisite_for: Optional[str],
    incorrect_count: int,
    recent: Optional[dict],
) -> str:
    percent = round(mastery_probability * 100, 1)

    if prerequisite_for:
        return (
            f"{topic} is a prerequisite for {prerequisite_for}. "
            f"Current mastery is {percent}%, so strengthening it first "
            "will unlock the dependent topic."
        )

    if status == bkt.KNOWLEDGE_GAP:
        reason = (
            f"Current mastery is {percent}%, below the "
            f"{round(thresholds['developing'] * 100)}% knowledge-gap "
            "threshold."
        )
    else:
        reason = (
            f"Current mastery is {percent}%, below the "
            f"{round(thresholds['mastered'] * 100)}% mastery threshold."
        )

    if incorrect_count:
        reason += (
            f" The stored history includes {incorrect_count} incorrect "
            "answer(s) for this topic."
        )

    if recent and recent.get("total"):
        reason += (
            f" Recent quiz accuracy is "
            f"{round(recent['accuracy'] * 100)}% "
            f"across {recent['total']} question(s)."
        )

    return reason


def _outcome_for(
    topic: str,
    status: str,
    thresholds: dict,
    prerequisite_for: Optional[str],
) -> str:
    mastered = round(thresholds["mastered"] * 100)
    developing = round(thresholds["developing"] * 100)

    if prerequisite_for:
        return (
            f"Reach {mastered}% mastery in {topic} to support "
            f"{prerequisite_for}."
        )

    if status == bkt.KNOWLEDGE_GAP:
        return (
            f"Move {topic} above {developing}% and then reach "
            f"{mastered}% mastery."
        )

    return f"Reach {mastered}% mastery in {topic}."


def rank_target_topics(
    student_id: Any,
    subject: Optional[str] = None,
    thresholds: Optional[dict] = None,
) -> list:
    """Rank real, non-mastered topics for a plan.

    Existing recommendations are the base so weak prerequisites are included.
    The ranking adds weight for knowledge gaps, incorrect-answer history,
    recent quiz accuracy and unmet prerequisites. Mastered topics are never
    included.
    """

    student_id = _as_student_id(student_id)
    subject = _normalise_subject(subject)
    thresholds = thresholds or bkt.get_thresholds()

    recommendations = adaptive_learning.build_recommendations(
        student_id,
        subject=subject,
        limit=50,
    )
    recent = _recent_performance(student_id, subject=subject)
    wrong_questions = database.get_wrong_questions(student_id)
    wrong_by_topic = {}

    for row in wrong_questions:
        topic = row.get("skill")
        if topic:
            wrong_by_topic[topic] = wrong_by_topic.get(topic, 0) + 1

    candidates = []

    for recommendation in recommendations:
        topic = recommendation["topic"]
        mastery_probability = float(
            recommendation.get("mastery_probability", 0.0)
        )

        if mastery_probability >= thresholds["mastered"]:
            continue

        status = recommendation.get("mastery_status") or (
            bkt.classify_mastery(mastery_probability)
        )
        topic_subject = (
            recommendation.get("subject") or subject
        )
        previous = recent.get(topic) or {}

        prereqs = database.get_prerequisites(topic, topic_subject)
        unmet_prerequisites = []

        for prerequisite in prereqs:
            state = database.get_mastery_state(
                student_id, prerequisite, topic_subject
            )
            if state["mastery_probability"] < thresholds["mastered"]:
                unmet_prerequisites.append(prerequisite)

        incorrect_count = int(
            recommendation.get("incorrect_count", 0) or 0
        )
        attempts = int(recommendation.get("attempts", 0) or 0)
        recent_accuracy = previous.get("accuracy")
        recent_wrong = wrong_by_topic.get(topic, 0)

        urgency = 1.0 - mastery_probability
        urgency += 1.0 if status == bkt.KNOWLEDGE_GAP else 0.55

        if attempts:
            urgency += (incorrect_count / attempts) * 0.35
        urgency += min(0.30, recent_wrong * 0.15)
        if recent_accuracy is not None:
            urgency += (1.0 - recent_accuracy) * 0.30
        if unmet_prerequisites:
            urgency += 0.25
        if recommendation.get("prerequisite_for"):
            urgency += 0.40

        priority = "High" if (
            status == bkt.KNOWLEDGE_GAP
            or recommendation.get("prerequisite_for")
        ) else "Medium"

        candidates.append(
            {
                "topic": topic,
                "subject": topic_subject,
                "mastery_probability": mastery_probability,
                "mastery_percent": round(mastery_probability * 100, 1),
                "mastery_status": status,
                "priority": priority,
                "priority_rank": 0 if priority == "High" else 1,
                "urgency": round(urgency, 6),
                "reason": _topic_reason(
                    topic,
                    mastery_probability,
                    status,
                    thresholds,
                    recommendation.get("prerequisite_for"),
                    incorrect_count,
                    previous,
                ),
                "recommended_difficulty": recommendation.get(
                    "recommended_difficulty"
                ) or bkt.recommended_difficulty(mastery_probability),
                "target_mastery": thresholds["mastered"],
                "outcome": _outcome_for(
                    topic,
                    status,
                    thresholds,
                    recommendation.get("prerequisite_for"),
                ),
                "attempts": attempts,
                "correct_count": int(
                    recommendation.get("correct_count", 0) or 0
                ),
                "incorrect_count": incorrect_count,
                "prerequisite_for": recommendation.get(
                    "prerequisite_for"
                ),
                "unmet_prerequisites": unmet_prerequisites,
            }
        )

    # Prerequisite topics first, then knowledge gaps, then urgency.
    candidates.sort(
        key=lambda item: (
            0 if item["prerequisite_for"] else 1,
            item["priority_rank"],
            -item["urgency"],
            item["mastery_probability"],
            item["topic"],
        )
    )

    return candidates


# ---------------------------------------------------------------------------
# Activity construction
# ---------------------------------------------------------------------------

def _activity(
    topic: str,
    subject: Optional[str],
    activity_type: str,
    title: str,
    description: str,
    minutes: Optional[int] = None,
    resource: Optional[dict] = None,
    metadata: Optional[dict] = None,
) -> dict:
    return {
        "topic": topic,
        "subject": subject,
        "activity_type": activity_type,
        "title": title,
        "description": description,
        "resource_id": resource.get("id") if resource else None,
        "resource_url": resource.get("url") if resource else None,
        "scheduled_date": None,
        "day_number": 1,
        "week_number": 1,
        "sequence": 0,
        "estimated_minutes": minutes
        if minutes is not None
        else ACTIVITY_MINUTES.get(activity_type, 15),
        "status": "pending",
        "completed_at": None,
        "actual_minutes": 0,
        "score": None,
        "attempted_questions": 0,
        "correct_questions": 0,
        "metadata": metadata or {},
    }


def _build_topic_activities(
    candidate: dict,
    mode: str = "initial",
) -> list:
    topic = candidate["topic"]
    subject = candidate.get("subject")
    mastery = candidate["mastery_probability"]
    status = candidate["mastery_status"]
    difficulty = candidate["recommended_difficulty"]
    questions = _real_questions(
        candidate["student_id"], topic, subject, limit=3
    )
    resources = _resources_for(subject, topic, mastery)

    study_resource = _first_resource(resources, STUDY_RESOURCE_TYPES)
    video_resource = _first_resource(resources, VIDEO_RESOURCE_TYPES)
    note_resource = _first_resource(resources, NOTE_RESOURCE_TYPES)
    practice_resource = _first_resource(
        resources, PRACTICE_RESOURCE_TYPES
    )

    if study_resource is None:
        study_resource = next(
            (
                resource
                for resource in resources
                if (resource.get("resource_type") or "").lower()
                not in PRACTICE_RESOURCE_TYPES
            ),
            None,
        )

    if practice_resource is None:
        practice_resource = next(
            (
                resource
                for resource in resources
                if (resource.get("resource_type") or "").lower()
                in PRACTICE_RESOURCE_TYPES
            ),
            resources[0] if resources else None,
        )

    activities = []

    if study_resource:
        activities.append(
            _activity(
                topic,
                subject,
                "study_material",
                f"Study {topic} material",
                study_resource.get("description")
                or f"Study the curated {topic} material.",
                resource=study_resource,
                metadata={
                    "resource_type": study_resource.get("resource_type"),
                    "min_mastery": study_resource.get("min_mastery"),
                    "max_mastery": study_resource.get("max_mastery"),
                },
            )
        )

    if video_resource:
        activities.append(
            _activity(
                topic,
                subject,
                "watch_video",
                f"Watch {topic} video",
                video_resource.get("description")
                or f"Watch the curated {topic} video.",
                resource=video_resource,
                metadata={
                    "resource_type": video_resource.get("resource_type")
                },
            )
        )

    if note_resource or questions:
        notes = [
            {
                "text": item.get("text"),
                "selected": item.get("selected"),
                "answer": item.get("answer"),
                "explanation": item.get("explanation"),
            }
            for item in questions
        ]
        description = (
            "Review your previously incorrect questions and the "
            "explanations before practising again."
            if notes
            else (
                note_resource.get("description")
                if note_resource
                else f"Review your {topic} notes."
            )
        )
        activities.append(
            _activity(
                topic,
                subject,
                "read_notes",
                f"Review {topic} notes and mistakes",
                description,
                resource=note_resource,
                metadata={"questions": notes},
            )
        )

    practice_metadata = {
        "questions": [
            {
                "text": item.get("text"),
                "selected": item.get("selected"),
                "answer": item.get("answer"),
                "explanation": item.get("explanation"),
                "attempted_at": item.get("attempted_at"),
                "source": item.get("source"),
            }
            for item in questions
        ],
        "question_count": max(5, len(questions)),
        "source_resource_id": practice_resource.get("id")
        if practice_resource
        else None,
    }
    description = (
        f"Complete targeted {topic} practice at {difficulty} level."
    )
    if questions:
        description += (
            f" Start with {len(questions)} question(s) you previously "
            "answered incorrectly."
        )
    activities.append(
        _activity(
            topic,
            subject,
            "practice_questions",
            f"Practice {topic} questions",
            description,
            resource=practice_resource,
            metadata=practice_metadata,
        )
    )

    if (
        status == bkt.KNOWLEDGE_GAP
        or candidate.get("prerequisite_for")
        or questions
        or mode in (
            "partial_improvement",
            "continued_struggle",
            "declined",
        )
    ):
        activities.append(
            _activity(
                topic,
                subject,
                "revision",
                f"Revise {topic} weak areas",
                (
                    "Revisit the concepts behind your incorrect answers, "
                    "then re-attempt a short revision set."
                ),
                metadata={
                    "incorrect_count": candidate.get("incorrect_count", 0),
                    "prerequisite_for": candidate.get("prerequisite_for"),
                },
            )
        )

    activities.append(
        _activity(
            topic,
            subject,
            "topic_quiz",
            f"{topic} topic quiz",
            (
                f"Take a {difficulty.lower()} topic quiz to measure "
                f"whether {topic} mastery has improved."
            ),
            metadata={
                "subject": subject,
                "topic": topic,
                "difficulty": difficulty,
                "count": 5,
                "route": "quiz",
            },
        )
    )

    allowed = {
        "improved": {"practice_questions", "topic_quiz"},
        "partial_improvement": {
            "study_material",
            "practice_questions",
            "revision",
            "topic_quiz",
        },
        "continued_struggle": None,
        "declined": None,
        "mastered": set(),
        "initial": None,
    }.get(mode)

    if allowed is not None:
        activities = [
            activity
            for activity in activities
            if activity["activity_type"] in allowed
        ]

    return activities


def _progress_assessment_activity(
    subject: Optional[str],
    target_topics: list,
) -> dict:
    topics = [item["topic"] for item in target_topics]
    return _activity(
        "Progress assessment",
        subject,
        "progress_assessment",
        "Progress assessment",
        (
            "Complete a short mixed quiz covering "
            + ", ".join(topics)
            + " to confirm the plan outcomes."
        ),
        metadata={
            "target_topics": topics,
            "subject": subject,
            "difficulty": "Mixed",
            "count": max(5, min(10, len(topics) * 2)),
            "route": "quiz",
        },
    )


def _schedule_activities(
    activities: list,
    start_date: date,
    duration_days: int,
    daily_minutes: int,
) -> list:
    day_number = 1
    used_minutes = 0

    for sequence, activity in enumerate(activities, 1):
        minutes = int(activity.get("estimated_minutes", 0) or 0)

        if (
            used_minutes
            and used_minutes + minutes > daily_minutes
            and day_number < duration_days
        ):
            day_number += 1
            used_minutes = 0

        if activity["activity_type"] == "progress_assessment":
            activity["day_number"] = duration_days
            activity["week_number"] = (duration_days - 1) // 7 + 1
            activity["scheduled_date"] = (
                start_date + timedelta(days=duration_days - 1)
            ).isoformat()
        else:
            activity["day_number"] = day_number
            activity["week_number"] = (day_number - 1) // 7 + 1
            activity["scheduled_date"] = (
                start_date + timedelta(days=day_number - 1)
            ).isoformat()

        activity["sequence"] = sequence
        used_minutes += minutes

    return activities


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def _plan_progress_rows(
    plan_id: int,
    student_id: int,
    topics: list,
    activities: list,
) -> list:
    rows = []

    for topic in topics:
        topic_activities = [
            activity
            for activity in activities
            if activity["topic"] == topic["topic"]
        ]
        completed = [
            activity
            for activity in topic_activities
            if activity.get("status") == "completed"
        ]
        current = database.get_mastery_state(
            student_id,
            topic["topic"],
            topic.get("subject"),
        )["mastery_probability"]
        baseline = float(topic.get("mastery_probability", 0.0))
        delta = current - baseline

        if current >= float(topic.get("target_mastery", 0.80)):
            status = "completed"
        elif completed or delta > 0.02:
            status = "in_progress"
        else:
            status = "not_started"

        last_activity = max(
            (
                activity.get("completed_at")
                or activity.get("updated_at")
                or ""
                for activity in completed
            ),
            default=None,
        )

        rows.append(
            {
                "student_id": student_id,
                "topic": topic["topic"],
                "subject": topic.get("subject"),
                "baseline_mastery": _round(baseline),
                "current_mastery": _round(current),
                "mastery_delta": _round(delta),
                "activities_total": len(topic_activities),
                "activities_completed": len(completed),
                "estimated_minutes": sum(
                    int(item.get("estimated_minutes", 0) or 0)
                    for item in topic_activities
                ),
                "actual_minutes": sum(
                    int(item.get("actual_minutes", 0) or 0)
                    for item in topic_activities
                ),
                "status": status,
                "last_activity_at": last_activity,
                "recorded_at": _now(),
            }
        )

    return rows


def _persist_plan(plan: dict, topics: list, activities: list) -> int:
    plan_id = database.create_learning_plan(plan)

    for topic in topics:
        topic["student_id"] = plan["student_id"]
        topic["created_at"] = _now()

    for activity in activities:
        activity["student_id"] = plan["student_id"]
        activity["created_at"] = _now()
        activity["updated_at"] = _now()

    database.save_learning_plan_topics(plan_id, topics)
    database.save_learning_plan_activities(plan_id, activities)

    progress = _plan_progress_rows(
        plan_id,
        plan["student_id"],
        topics,
        activities,
    )
    database.add_learning_plan_progress(plan_id, progress)

    snapshot = database.get_learning_plan(plan_id)
    database.add_learning_plan_history(
        plan_id=plan_id,
        student_id=plan["student_id"],
        event_type="generated",
        version=plan.get("version"),
        trigger_source=plan.get("generation_reason"),
        summary=plan.get("summary"),
        changes={
            "target_topics": [topic["topic"] for topic in topics],
            "activity_count": len(activities),
        },
        snapshot=snapshot,
    )

    return plan_id


def _decorate_plan(plan: dict) -> dict:
    topics = plan.get("topics") or []
    activities = plan.get("activities") or []
    progress = plan.get("progress") or []

    completed = [
        activity
        for activity in activities
        if activity.get("status") == "completed"
    ]
    total_minutes = sum(
        int(activity.get("estimated_minutes", 0) or 0)
        for activity in activities
    )
    actual_minutes = sum(
        int(activity.get("actual_minutes", 0) or 0)
        for activity in activities
    )
    progress_by_topic = {row["topic"]: row for row in progress}

    outcomes = []
    for topic in topics:
        row = progress_by_topic.get(topic["topic"], {})
        outcomes.append(
            {
                "topic": topic["topic"],
                "subject": topic.get("subject"),
                "baseline_mastery": topic.get("mastery_probability"),
                "current_mastery": row.get(
                    "current_mastery", topic.get("mastery_probability")
                ),
                "mastery_delta": row.get("mastery_delta", 0.0),
                "target_mastery": topic.get("target_mastery"),
                "outcome": topic.get("outcome"),
                "status": row.get("status", "not_started"),
                "activities_total": row.get("activities_total", 0),
                "activities_completed": row.get(
                    "activities_completed", 0
                ),
            }
        )

    plan["schedule"] = {
        "start_date": plan.get("start_date"),
        "end_date": plan.get("end_date"),
        "duration_days": plan.get("duration_days"),
        "daily_minutes": plan.get("daily_minutes"),
        "weeks": sorted(
            {
                int(activity.get("week_number", 1) or 1)
                for activity in activities
            }
        ),
    }
    plan["outcomes"] = outcomes
    plan["topic_count"] = len(topics)
    plan["activity_count"] = len(activities)
    plan["completed_activity_count"] = len(completed)
    plan["completion_percent"] = (
        round(len(completed) / len(activities) * 100, 1)
        if activities
        else 0.0
    )
    plan["estimated_minutes"] = total_minutes
    plan["actual_minutes"] = actual_minutes
    plan["progress_summary"] = {
        "topics_completed": sum(
            1 for row in progress if row.get("status") == "completed"
        ),
        "topics_in_progress": sum(
            1 for row in progress if row.get("status") == "in_progress"
        ),
        "topics_not_started": sum(
            1 for row in progress if row.get("status") == "not_started"
        ),
    }

    return plan


# ---------------------------------------------------------------------------
# Public read API
# ---------------------------------------------------------------------------

def get_plan(plan_id: Any, student_id: Optional[Any] = None) -> dict:
    plan_id = int(plan_id)
    scoped_student = (
        _as_student_id(student_id) if student_id is not None else None
    )
    plan = database.get_learning_plan(
        plan_id, student_id=scoped_student
    )

    if plan is None:
        raise LookupError("Learning plan not found.")

    return _decorate_plan(plan)


def get_active_plan(
    student_id: Any,
    subject: Optional[str] = None,
) -> Optional[dict]:
    student_id = _as_student_id(student_id)
    subject = _normalise_subject(subject)
    plan_row = database.get_active_learning_plan(
        student_id, _scope_key(subject)
    )

    if plan_row is None and subject is None:
        active = database.list_learning_plans(
            student_id, status="active", limit=1
        )
        plan_row = active[0] if active else None

    if plan_row is None:
        return None

    plan = database.get_learning_plan(plan_row["id"])
    if plan is None:
        return None

    return _decorate_plan(plan)


def list_plans(
    student_id: Any,
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> list:
    student_id = _as_student_id(student_id)
    return database.list_learning_plans(
        student_id,
        status=status,
        limit=limit,
        offset=offset,
    )


def get_plan_history(plan_id: Any, student_id: Optional[Any] = None) -> list:
    plan = get_plan(plan_id, student_id=student_id)
    return database.get_learning_plan_history(plan["id"])


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _build_plan_topics(
    student_id: int,
    candidates: list,
    duration_days: int,
    daily_minutes: int,
) -> list:
    capacity = max(
        1,
        min(
            _env_int(
                "LEARNING_PLAN_MAX_TOPICS",
                DEFAULT_MAX_TOPICS,
                1,
                20,
            ),
            (duration_days * daily_minutes) // 55,
        ),
    )

    selected = candidates[:capacity]

    for candidate in selected:
        candidate["student_id"] = student_id

    return selected


def generate_plan(
    student_id: Any,
    subject: Optional[str] = None,
    start_date: Optional[Any] = None,
    duration_days: Optional[Any] = None,
    daily_minutes: Optional[Any] = None,
    force: bool = False,
    reason: Optional[str] = None,
) -> dict:
    """Generate or reuse a personalized learning plan from stored data."""

    student_id = _as_student_id(student_id)
    subject = _normalise_subject(subject)
    scope_key = _scope_key(subject)
    thresholds = bkt.get_thresholds()

    duration_days = _clamp_int(
        duration_days
        if duration_days is not None
        else _env_int(
            "LEARNING_PLAN_DURATION_DAYS",
            DEFAULT_DURATION_DAYS,
            1,
            30,
        ),
        DEFAULT_DURATION_DAYS,
        1,
        30,
    )
    daily_minutes = _clamp_int(
        daily_minutes
        if daily_minutes is not None
        else _env_int(
            "LEARNING_PLAN_DAILY_MINUTES",
            DEFAULT_DAILY_MINUTES,
            15,
            240,
        ),
        DEFAULT_DAILY_MINUTES,
        15,
        240,
    )
    start = _parse_start_date(start_date)
    end = start + timedelta(days=duration_days - 1)

    existing = database.get_active_learning_plan(
        student_id, scope_key
    )

    if existing is not None and not force:
        plan = get_plan(existing["id"], student_id=student_id)
        plan["reused"] = True
        return plan

    if existing is None and not force:
        latest = database.get_latest_learning_plan(
            student_id, scope_key
        )
        if latest is not None and latest.get("status") == "completed":
            plan = get_plan(latest["id"], student_id=student_id)
            plan["reused"] = True
            return plan

    if existing is not None:
        database.update_learning_plan_status(existing["id"], "superseded")
        database.add_learning_plan_history(
            plan_id=existing["id"],
            student_id=student_id,
            event_type="superseded",
            version=existing.get("version"),
            trigger_source="regeneration",
            summary="A newer plan version replaced this plan.",
            changes={"replaced_by_request": True},
            snapshot=database.get_learning_plan(existing["id"]),
        )

    version = database.get_next_learning_plan_version(
        student_id, scope_key
    )

    mastery_rows = database.get_all_mastery(
        student_id, subject=subject
    )
    candidates = rank_target_topics(
        student_id, subject=subject, thresholds=thresholds
    )
    target_topics = _build_plan_topics(
        student_id,
        candidates,
        duration_days,
        daily_minutes,
    )

    activities = []

    for candidate in target_topics:
        topic_activities = _build_topic_activities(
            candidate, mode="initial"
        )
        candidate["estimated_minutes"] = sum(
            int(activity.get("estimated_minutes", 0) or 0)
            for activity in topic_activities
        )
        activities.extend(topic_activities)

    if activities:
        activities.append(
            _progress_assessment_activity(subject, target_topics)
        )
        _schedule_activities(
            activities,
            start,
            duration_days,
            daily_minutes,
        )

    total_estimated = sum(
        int(activity["estimated_minutes"] or 0)
        for activity in activities
    )

    if target_topics:
        summary = (
            f"{len(target_topics)} target topic(s) scheduled across "
            f"{duration_days} day(s), about {total_estimated} minutes "
            "in total, using stored mastery, quiz history, prerequisites "
            "and curated learning resources."
        )
    elif mastery_rows:
        summary = (
            "All tracked topics are already at or above the mastery "
            "threshold, so no remedial activities were scheduled."
        )
    else:
        summary = (
            "No mastery data is available yet. Complete a quiz first so "
            "the plan can be generated from real learner data."
        )

    title = (
        f"Personalized {subject} Learning Plan"
        if subject
        else "Personalized Adaptive Learning Plan"
    )
    plan_status = (
        "completed" if mastery_rows and not target_topics else "active"
    )

    plan = {
        "student_id": student_id,
        "scope_key": scope_key,
        "subject": subject,
        "title": title,
        "status": plan_status,
        "version": version,
        "previous_plan_id": existing["id"] if existing else None,
        "generated_at": _now(),
        "updated_at": _now(),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "duration_days": duration_days,
        "daily_minutes": daily_minutes,
        "total_estimated_minutes": total_estimated,
        "target_topic_count": len(target_topics),
        "mastered_threshold": thresholds["mastered"],
        "developing_threshold": thresholds["developing"],
        "summary": summary,
        "generation_reason": reason
        or (
            "Generated from BKT mastery, quiz history, prerequisites "
            "and curated learning resources."
        ),
        "source_data": {
            "mastery_topic_count": len(mastery_rows),
            "candidate_count": len(candidates),
            "target_topic_count": len(target_topics),
            "recent_quiz_attempts": len(
                database.load_quiz_history(student_id=student_id)
            ),
            "incorrect_attempt_count": len(
                database.get_wrong_questions(student_id)
            ),
            "thresholds": thresholds,
        },
        "completed_at": _now() if plan_status == "completed" else None,
    }

    plan_id = _persist_plan(plan, target_topics, activities)
    return get_plan(plan_id, student_id=student_id)


# ---------------------------------------------------------------------------
# Adaptation
# ---------------------------------------------------------------------------

def classify_topic_progress(
    baseline_mastery: Any,
    current_mastery: Any,
    target_mastery: Any = 0.80,
    activities_completed: int = 0,
    activities_total: int = 0,
) -> str:
    """Classify one topic after new observations.

    The labels drive adaptation without deleting completed activities.
    """

    baseline = bkt.clamp_probability(baseline_mastery, 0.0)
    current = bkt.clamp_probability(current_mastery, 0.0)
    target = bkt.clamp_probability(target_mastery, 0.80)

    if current >= target:
        return "mastered"

    delta = current - baseline

    if delta >= 0.10:
        return "improved"

    if delta > 0.02:
        return "partial_improvement"

    if delta <= -0.02:
        return "declined"

    return "continued_struggle"


def _copy_completed_activities(activities: list) -> list:
    copied = []

    for activity in activities:
        if activity.get("status") != "completed":
            continue

        copied.append(
            {
                "topic": activity["topic"],
                "subject": activity.get("subject"),
                "activity_type": activity["activity_type"],
                "title": activity["title"],
                "description": activity.get("description"),
                "resource_id": activity.get("resource_id"),
                "resource_url": activity.get("resource_url"),
                "scheduled_date": activity.get("scheduled_date"),
                "day_number": activity.get("day_number", 1),
                "week_number": activity.get("week_number", 1),
                "sequence": activity.get("sequence", 0),
                "estimated_minutes": activity.get(
                    "estimated_minutes", 0
                ),
                "status": "completed",
                "completed_at": activity.get("completed_at"),
                "actual_minutes": activity.get("actual_minutes", 0),
                "score": activity.get("score"),
                "attempted_questions": activity.get(
                    "attempted_questions", 0
                ),
                "correct_questions": activity.get(
                    "correct_questions", 0
                ),
                "metadata": activity.get("metadata") or {},
            }
        )

    return copied


def _copy_open_activities(
    activities: list,
    exclude_topics: set,
) -> list:
    """Carry unfinished work for topics that were not rebuilt."""

    copied = []

    for activity in activities:
        if activity.get("status") == "completed":
            continue
        if activity["topic"] in exclude_topics:
            continue

        copied.append(
            {
                "topic": activity["topic"],
                "subject": activity.get("subject"),
                "activity_type": activity["activity_type"],
                "title": activity["title"],
                "description": activity.get("description"),
                "resource_id": activity.get("resource_id"),
                "resource_url": activity.get("resource_url"),
                "scheduled_date": activity.get("scheduled_date"),
                "day_number": activity.get("day_number", 1),
                "week_number": activity.get("week_number", 1),
                "sequence": activity.get("sequence", 0),
                "estimated_minutes": activity.get(
                    "estimated_minutes", 0
                ),
                "status": activity.get("status", "pending"),
                "completed_at": activity.get("completed_at"),
                "actual_minutes": activity.get("actual_minutes", 0),
                "score": activity.get("score"),
                "attempted_questions": activity.get(
                    "attempted_questions", 0
                ),
                "correct_questions": activity.get(
                    "correct_questions", 0
                ),
                "metadata": activity.get("metadata") or {},
            }
        )

    return copied


def _adaptation_changes(plan: dict, student_id: int) -> list:
    activities = plan.get("activities") or []
    changes = []

    for topic in plan.get("topics") or []:
        topic_activities = [
            activity
            for activity in activities
            if activity["topic"] == topic["topic"]
        ]
        completed = [
            activity
            for activity in topic_activities
            if activity.get("status") == "completed"
        ]
        current = database.get_mastery_state(
            student_id,
            topic["topic"],
            topic.get("subject"),
        )["mastery_probability"]
        classification = classify_topic_progress(
            topic.get("mastery_probability", 0.0),
            current,
            topic.get("target_mastery", 0.80),
            activities_completed=len(completed),
            activities_total=len(topic_activities),
        )

        changes.append(
            {
                "topic": topic["topic"],
                "subject": topic.get("subject"),
                "baseline_mastery": _round(
                    topic.get("mastery_probability", 0.0)
                ),
                "current_mastery": _round(current),
                "mastery_delta": _round(
                    current
                    - float(topic.get("mastery_probability", 0.0))
                ),
                "classification": classification,
                "activities_total": len(topic_activities),
                "activities_completed": len(completed),
                "activities_remaining": len(topic_activities)
                - len(completed),
                "target_mastery": topic.get("target_mastery", 0.80),
                "recommended_difficulty": topic.get(
                    "recommended_difficulty"
                ),
            }
        )

    return changes


def _meaningful_changes(changes: list) -> list:
    meaningful = []

    for change in changes:
        if change["classification"] in (
            "mastered",
            "improved",
            "partial_improvement",
            "declined",
        ):
            meaningful.append(change)
        elif (
            change["classification"] == "continued_struggle"
            and change["activities_remaining"] == 0
        ):
            meaningful.append(change)

    return meaningful


def _topics_for_adaptation(
    plan: dict,
    changes: list,
    student_id: int,
) -> list:
    change_by_topic = {
        change["topic"]: change for change in changes
    }
    topics = []

    for topic in plan.get("topics") or []:
        change = change_by_topic.get(topic["topic"], {})
        current = float(
            change.get("current_mastery", topic["mastery_probability"])
        )
        item = dict(topic)
        item["student_id"] = student_id
        item["mastery_probability"] = current
        item["mastery_status"] = bkt.classify_mastery(current)
        item["reason"] = (
            f"Adapted after {change.get('classification', 'review')}: "
            f"{topic.get('reason') or ''}"
        ).strip()
        item["outcome"] = _outcome_for(
            topic["topic"],
            item["mastery_status"],
            bkt.get_thresholds(),
            topic.get("prerequisite_for"),
        )
        item["created_at"] = _now()
        topics.append(item)

    return topics


def adapt_plan(
    student_id: Any,
    plan_id: Optional[Any] = None,
    trigger_source: str = "quiz",
    reason: Optional[str] = None,
    subject: Optional[str] = None,
) -> dict:
    """Create an adapted version of a plan while keeping completed work."""

    student_id = _as_student_id(student_id)
    subject = _normalise_subject(subject)

    if plan_id is None:
        plan = get_active_plan(student_id, subject=subject)
        if plan is None:
            raise LookupError("No active learning plan to adapt.")
    else:
        plan = get_plan(plan_id, student_id=student_id)

    if plan.get("status") != "active":
        plan["adapted"] = False
        plan["adaptation_message"] = "Only an active plan can be adapted."
        return plan

    changes = _adaptation_changes(plan, student_id)
    meaningful = _meaningful_changes(changes)

    if not meaningful:
        database.add_learning_plan_history(
            plan_id=plan["id"],
            student_id=student_id,
            event_type="adaptation_checked",
            version=plan.get("version"),
            trigger_source=trigger_source,
            summary=(
                reason
                or "No plan change was required after the new evidence."
            ),
            changes={"topics": changes},
            snapshot=database.get_learning_plan(plan["id"]),
        )
        plan["adapted"] = False
        plan["adaptation_message"] = (
            "No plan change was required after the new evidence."
        )
        plan["changes"] = changes
        return plan

    if all(
        change["classification"] == "mastered" for change in changes
    ):
        database.update_learning_plan_status(
            plan["id"], "completed", completed_at=_now()
        )
        database.add_learning_plan_history(
            plan_id=plan["id"],
            student_id=student_id,
            event_type="completed",
            version=plan.get("version"),
            trigger_source=trigger_source,
            summary="All target topics reached the mastery threshold.",
            changes={"topics": changes},
            snapshot=database.get_learning_plan(plan["id"]),
        )
        completed = get_plan(plan["id"], student_id=student_id)
        completed["adapted"] = False
        completed["adaptation_message"] = (
            "All target topics reached the mastery threshold."
        )
        completed["changes"] = changes
        return completed

    thresholds = bkt.get_thresholds()
    topics = _topics_for_adaptation(plan, changes, student_id)
    change_by_topic = {
        change["topic"]: change for change in changes
    }
    meaningful_topics = {
        change["topic"] for change in meaningful
    }

    activities = _copy_completed_activities(
        plan.get("activities") or []
    )
    activities.extend(
        _copy_open_activities(
            plan.get("activities") or [],
            exclude_topics=meaningful_topics,
        )
    )
    new_activities = []

    for topic in topics:
        change = change_by_topic[topic["topic"]]
        if topic["topic"] not in meaningful_topics:
            continue
        if change["classification"] == "mastered":
            continue

        candidate = dict(topic)
        candidate["student_id"] = student_id
        candidate["mastery_probability"] = change["current_mastery"]
        candidate["mastery_status"] = bkt.classify_mastery(
            change["current_mastery"]
        )
        candidate["recommended_difficulty"] = change.get(
            "recommended_difficulty"
        ) or bkt.recommended_difficulty(change["current_mastery"])
        candidate["incorrect_count"] = topic.get("incorrect_count", 0)
        candidate["prerequisite_for"] = topic.get("prerequisite_for")

        topic_activities = _build_topic_activities(
            candidate,
            mode=change["classification"],
        )
        topic["estimated_minutes"] = sum(
            int(activity.get("estimated_minutes", 0) or 0)
            for activity in topic_activities
        )
        new_activities.extend(topic_activities)
    if new_activities:
        new_activities.append(
            _progress_assessment_activity(
                plan.get("subject") or subject,
                [
                    topic
                    for topic in topics
                    if change_by_topic[topic["topic"]]["classification"]
                    != "mastered"
                ],
            )
        )
        start = date.today()
        duration_days = int(plan.get("duration_days", 7) or 7)
        daily_minutes = int(plan.get("daily_minutes", 45) or 45)
        _schedule_activities(
            new_activities,
            start,
            duration_days,
            daily_minutes,
        )
        activities.extend(new_activities)

    version = database.get_next_learning_plan_version(
        student_id, plan.get("scope_key") or "*"
    )
    total_estimated = sum(
        int(activity.get("estimated_minutes", 0) or 0)
        for activity in activities
    )

    new_plan = {
        "student_id": student_id,
        "scope_key": plan.get("scope_key") or "*",
        "subject": plan.get("subject"),
        "title": plan.get("title"),
        "status": "active",
        "version": version,
        "previous_plan_id": plan["id"],
        "generated_at": _now(),
        "updated_at": _now(),
        "start_date": plan.get("start_date"),
        "end_date": plan.get("end_date"),
        "duration_days": plan.get("duration_days", 7),
        "daily_minutes": plan.get("daily_minutes", 45),
        "total_estimated_minutes": total_estimated,
        "target_topic_count": sum(
            1
            for change in changes
            if change["classification"] != "mastered"
        ),
        "mastered_threshold": thresholds["mastered"],
        "developing_threshold": thresholds["developing"],
        "summary": (
            reason
            or "Plan adapted from new quiz, practice or material evidence; "
            "completed activities were carried forward."
        ),
        "generation_reason": f"Adapted after {trigger_source}.",
        "source_data": {
            "adapted_from_plan_id": plan["id"],
            "trigger_source": trigger_source,
            "changes": changes,
        },
        "completed_at": None,
    }

    new_plan_id = _persist_plan(new_plan, topics, activities)

    database.update_learning_plan_status(plan["id"], "superseded")
    database.add_learning_plan_history(
        plan_id=plan["id"],
        student_id=student_id,
        event_type="adapted",
        version=plan.get("version"),
        trigger_source=trigger_source,
        summary=new_plan["summary"],
        changes={"topics": changes, "new_plan_id": new_plan_id},
        snapshot=database.get_learning_plan(plan["id"]),
    )

    database.add_learning_plan_history(
        plan_id=new_plan_id,
        student_id=student_id,
        event_type="adapted",
        version=version,
        trigger_source=trigger_source,
        summary=new_plan["summary"],
        changes={"topics": changes, "adapted_from_plan_id": plan["id"]},
        snapshot=database.get_learning_plan(new_plan_id),
    )

    adapted = get_plan(new_plan_id, student_id=student_id)
    adapted["adapted"] = True
    adapted["adaptation_message"] = new_plan["summary"]
    adapted["changes"] = changes
    adapted["previous_plan_id"] = plan["id"]
    return adapted


def adapt_active_plans(
    student_id: Any,
    trigger_source: str = "quiz",
    subject: Optional[str] = None,
    reason: Optional[str] = None,
) -> list:
    student_id = _as_student_id(student_id)
    subject = _normalise_subject(subject)
    active = database.list_learning_plans(
        student_id, status="active", limit=50
    )
    results = []

    for plan in active:
        scope = plan.get("scope_key") or "*"
        if scope not in ("*", subject) and subject is not None:
            continue
        try:
            results.append(
                adapt_plan(
                    student_id,
                    plan_id=plan["id"],
                    trigger_source=trigger_source,
                    reason=reason,
                    subject=subject,
                )
            )
        except LookupError:
            continue

    return results


# ---------------------------------------------------------------------------
# Activity completion / quiz hooks
# ---------------------------------------------------------------------------

def complete_activity(
    student_id: Any,
    plan_id: Any,
    activity_id: Any,
    actual_minutes: Any = 0,
    score: Optional[Any] = None,
    attempted_questions: Any = 0,
    correct_questions: Any = 0,
) -> dict:
    student_id = _as_student_id(student_id)
    plan = get_plan(plan_id, student_id=student_id)

    if plan.get("status") != "active":
        raise ValueError("Only an active learning plan can be updated.")

    activity = database.get_learning_plan_activity(
        plan["id"], int(activity_id)
    )

    if activity is None:
        raise LookupError("Learning plan activity not found.")

    score_value = None
    if score not in (None, ""):
        try:
            score_value = float(score)
        except (TypeError, ValueError) as exc:
            raise ValueError("score must be a number.") from exc

    updated = database.complete_learning_plan_activity(
        plan_id=plan["id"],
        activity_id=activity["id"],
        actual_minutes=actual_minutes,
        score=score_value,
        attempted_questions=attempted_questions,
        correct_questions=correct_questions,
    )

    database.add_learning_plan_history(
        plan_id=plan["id"],
        student_id=student_id,
        event_type="activity_completed",
        version=plan.get("version"),
        trigger_source=activity["activity_type"],
        summary=f"Completed activity: {activity['title']}.",
        changes={
            "activity_id": activity["id"],
            "activity_type": activity["activity_type"],
            "topic": activity["topic"],
            "actual_minutes": int(actual_minutes or 0),
            "score": score_value,
        },
        snapshot=database.get_learning_plan(plan["id"]),
    )

    # Append actual-progress snapshots for the current plan version.
    current = database.get_learning_plan(plan["id"])
    progress = _plan_progress_rows(
        plan["id"],
        student_id,
        current.get("topics") or [],
        current.get("activities") or [],
    )
    database.add_learning_plan_progress(plan["id"], progress)

    adapted_plan = adapt_plan(
        student_id,
        plan_id=plan["id"],
        trigger_source=activity["activity_type"],
        reason=(
            f"Plan reviewed after completing {activity['activity_type']} "
            f"for {activity['topic']}."
        ),
    )

    return {
        "activity": updated,
        "plan": adapted_plan,
        "adapted": bool(adapted_plan.get("adapted")),
    }


def on_quiz_submitted(
    student_id: Any,
    subject: Optional[str] = None,
    quiz_attempt_id: Optional[Any] = None,
) -> list:
    """Adapt every active plan affected by a completed quiz."""

    try:
        return adapt_active_plans(
            student_id,
            trigger_source="quiz",
            subject=subject,
            reason=(
                "Plan reviewed after quiz submission"
                + (
                    f" (attempt {quiz_attempt_id})"
                    if quiz_attempt_id is not None
                    else ""
                )
                + "."
            ),
        )
    except Exception:
        # A plan adaptation failure must never break quiz submission.
        return []


def build_dashboard_plan(student_id: Any) -> list:
    """Shape the active plan (or recommendations) for the dashboard."""

    student_id = _as_student_id(student_id)

    try:
        plan = get_active_plan(student_id)
    except Exception:
        plan = None

    if plan is None:
        # Generate the first plan from real mastery data when the dashboard is
        # opened. Empty learners still fall back to the recommendation panel.
        try:
            if database.get_all_mastery(student_id):
                plan = generate_plan(student_id)
        except Exception:
            plan = None

    if plan and plan.get("topics"):
        items = []

        for topic in plan["topics"]:
            topic_activities = [
                activity
                for activity in plan.get("activities") or []
                if activity.get("topic") == topic["topic"]
            ]
            items.append(
                {
                    "topic": topic["topic"],
                    "subject": topic.get("subject"),
                    "score": round(
                        float(topic.get("mastery_probability", 0.0))
                        * 100,
                        1,
                    ),
                    "action": topic.get("outcome")
                    or topic.get("reason")
                    or "Continue with the scheduled activities.",
                    "priority": topic.get("priority") or "Medium",
                    "mastery_status": topic.get("mastery_status"),
                    "recommended_difficulty": topic.get(
                        "recommended_difficulty"
                    ),
                    "estimated_minutes": sum(
                        int(item.get("estimated_minutes", 0) or 0)
                        for item in topic_activities
                    ),
                    "activity_count": len(topic_activities),
                    "plan_id": plan["id"],
                }
            )

        return items

    try:
        recommendations = adaptive_learning.build_recommendations(
            student_id, limit=10
        )
    except Exception:
        return []

    return [
        {
            "topic": item["topic"],
            "subject": item.get("subject"),
            "score": item["score"],
            "action": item["action"],
            "priority": item["priority"],
            "mastery_status": item["mastery_status"],
            "recommended_difficulty": item["recommended_difficulty"],
            "estimated_minutes": None,
            "activity_count": 0,
            "plan_id": None,
        }
        for item in recommendations
    ]
