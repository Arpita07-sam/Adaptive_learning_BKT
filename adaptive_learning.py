"""Adaptive learning services built on Bayesian Knowledge Tracing.

This module connects the pure BKT engine (``bkt.py``) to the SQLite
persistence layer (``database.py``) and produces knowledge-gap and
recommendation views. It is shared by the Flask routes and the JSON API.
"""

from __future__ import annotations

from typing import Any, Optional

import bkt
import database


def _as_student_id(value: Any) -> int:
    try:
        student_id = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("A valid student_id is required.") from exc

    if student_id <= 0:
        raise ValueError("student_id must be a positive integer.")

    return student_id


def _normalise_parameter_overrides(
    overrides: Optional[dict],
) -> dict:
    if not overrides:
        return {}

    normalised = {}

    for key in bkt.PARAMETER_KEYS:
        value = overrides.get(key)
        if value is None:
            value = overrides.get(key.upper())
        if value is not None:
            normalised[key] = value

    return normalised


def _parameters_for_state(
    state: dict,
    overrides: Optional[dict] = None,
) -> dict:
    parameters = {
        "p_l0": state.get("p_l0"),
        "p_t": state.get("p_t"),
        "p_g": state.get("p_g"),
        "p_s": state.get("p_s"),
    }

    parameters.update(_normalise_parameter_overrides(overrides))

    return bkt.resolve_parameters(parameters)


def _safe_time_taken(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def record_attempt(
    student_id: Any,
    subject: Optional[str],
    topic: str,
    question: str = "",
    question_id: Optional[str] = None,
    selected_answer: Optional[str] = None,
    is_correct: Any = False,
    time_taken: Any = 0,
    quiz_attempt_id: Optional[int] = None,
    source: str = "quiz",
    parameters: Optional[dict] = None,
) -> dict:
    """Apply one student response to the BKT state and persist it."""

    student_id = _as_student_id(student_id)

    skill = (topic or "").strip()
    if not skill:
        raise ValueError("A topic/skill is required.")

    subject = (subject or "").strip() or None

    state = database.get_mastery_state(student_id, skill, subject)
    effective_parameters = _parameters_for_state(state, parameters)

    # For a brand-new skill, the configured P(L0) (including any explicit
    # per-request override) is the starting knowledge probability.
    current_mastery = state["mastery_probability"]
    if not state.get("has_data"):
        current_mastery = effective_parameters["p_l0"]

    update = bkt.update_mastery_detailed(
        current_mastery,
        is_correct,
        **effective_parameters,
    )

    mastery_status = bkt.classify_mastery(update["new_probability"])

    if update["updated"]:
        saved = database.record_mastery_observation(
            student_id=student_id,
            skill=skill,
            subject=subject,
            prior_probability=update["prior"],
            posterior_probability=update["posterior"],
            new_probability=update["new_probability"],
            is_correct=update["observed"],
            parameters=effective_parameters,
            mastery_status=mastery_status,
            source=source,
            quiz_attempt_id=quiz_attempt_id,
            question_id=question_id,
        )
    else:
        # Missing responses are still recorded as question attempts, but
        # they are not treated as evidence for or against mastery.
        saved = dict(state)
        saved["previous_mastery"] = state["mastery_probability"]
        saved["posterior_probability"] = state["mastery_probability"]

    database.save_question_attempt(
        student_id=student_id,
        question=str(question or ""),
        skill=skill,
        user_answer=selected_answer
        if selected_answer is not None
        else "",
        correct=bool(update["observed"]),
        subject=subject,
        topic=skill,
        quiz_attempt_id=quiz_attempt_id,
        question_id=question_id,
        elapsed_seconds=_safe_time_taken(time_taken),
        bkt_probability_after=update["new_probability"],
        bkt_posterior=update["posterior"],
    )

    return {
        "student_id": student_id,
        "subject": subject,
        "topic": skill,
        "is_correct": update["observed"],
        "updated": update["updated"],
        "prior_probability": update["prior"],
        "posterior_probability": update["posterior"],
        "mastery_probability": update["new_probability"],
        "mastery_percent": round(update["new_probability"] * 100, 1),
        "mastery_status": mastery_status,
        "initial_probability": saved.get("initial_probability"),
        "attempts": saved.get("attempts", 0),
        "correct_count": saved.get("correct_count", 0),
        "incorrect_count": saved.get("incorrect_count", 0),
        "parameters": effective_parameters,
        "updated_at": saved.get("updated_at"),
    }


def process_quiz_submission(
    student_id: Any,
    subject: Optional[str],
    review_items: list,
    quiz_attempt_id: Optional[int] = None,
    source: str = "quiz",
) -> dict:
    """Update BKT for every reviewed question in a submitted quiz."""

    student_id = _as_student_id(student_id)
    updates = []

    for item in review_items or []:
        topic = (item.get("topic") or "").strip()
        if not topic:
            continue

        updates.append(
            record_attempt(
                student_id=student_id,
                subject=subject or item.get("subject"),
                topic=topic,
                question=item.get("text", ""),
                question_id=item.get("question_id"),
                selected_answer=item.get("selected"),
                is_correct=item.get("correct"),
                time_taken=item.get("time_taken", 0),
                quiz_attempt_id=quiz_attempt_id,
                source=source,
            )
        )

    # One summary row per topic for the response payload.
    by_topic = {}
    for update in updates:
        by_topic[update["topic"]] = update

    return {
        "updates": list(by_topic.values()),
        "recommendations": build_recommendations(student_id, subject=subject),
        "knowledge_gaps": identify_knowledge_gaps(
            student_id, subject=subject
        ),
    }


def get_topic_mastery(
    student_id: Any,
    topic: str,
    subject: Optional[str] = None,
) -> dict:
    student_id = _as_student_id(student_id)
    return database.get_mastery_state(student_id, topic, subject)


def get_mastery_overview(
    student_id: Any,
    subject: Optional[str] = None,
    topic: Optional[str] = None,
) -> list:
    student_id = _as_student_id(student_id)

    if topic:
        return [
            database.get_mastery_state(student_id, topic, subject)
        ]

    return database.get_all_mastery(student_id, subject=subject)


def identify_knowledge_gaps(
    student_id: Any,
    subject: Optional[str] = None,
) -> dict:
    """Classify all tracked topics into mastered/developing/knowledge gap."""

    student_id = _as_student_id(student_id)
    thresholds = bkt.get_thresholds()
    rows = database.get_all_mastery(student_id, subject=subject)

    gaps = []
    needs_practice = []
    mastered = []

    for row in rows:
        probability = row["mastery_probability"]
        status = bkt.classify_mastery(probability)

        enriched = dict(row)
        enriched["mastery_percent"] = round(probability * 100, 1)
        enriched["mastery_status"] = status

        if probability < thresholds["developing"]:
            enriched["gap_severity"] = (
                "critical"
                if probability < thresholds["developing"] / 2
                else "moderate"
            )
            enriched["reason"] = (
                "Mastery is below the knowledge-gap threshold. "
                "Additional instruction and practice are required."
            )
            gaps.append(enriched)

        if probability < thresholds["mastered"]:
            enriched["reason"] = (
                "Mastery is below the mastery threshold. "
                "Targeted practice is recommended."
            )
            needs_practice.append(enriched)
        else:
            mastered.append(enriched)

    gaps.sort(key=lambda item: item["mastery_probability"])
    needs_practice.sort(key=lambda item: item["mastery_probability"])

    return {
        "student_id": student_id,
        "thresholds": thresholds,
        "gaps": gaps,
        "needs_practice": needs_practice,
        "mastered": mastered,
        "gap_count": len(gaps),
        "needs_practice_count": len(needs_practice),
        "mastered_count": len(mastered),
    }


def _resource_summary(resources: list) -> list:
    return [
        {
            "title": resource.get("title"),
            "resource_type": resource.get("resource_type"),
            "description": resource.get("description"),
            "url": resource.get("url"),
        }
        for resource in resources[:3]
    ]


def _build_recommendation_item(
    student_id: int,
    state: dict,
    subject: Optional[str],
    thresholds: dict,
    reason: Optional[str] = None,
    prerequisite_for: Optional[str] = None,
) -> dict:
    probability = state["mastery_probability"]
    status = bkt.classify_mastery(probability)
    topic = state["skill"]

    if status == bkt.KNOWLEDGE_GAP:
        priority = "High"
        action = (
            "Review the foundational concepts, then complete a short "
            "guided practice set."
        )
        question_count = 5
    else:
        priority = "Medium"
        action = (
            "Review recent mistakes and complete targeted practice "
            "questions to strengthen mastery."
        )
        question_count = 5

    if prerequisite_for:
        priority = "High"
        action = (
            f"Build the prerequisite foundation in {topic} before "
            f"continuing with {prerequisite_for}."
        )

    resource_subject = state.get("subject") or subject
    resources = database.get_learning_resources(
        resource_subject,
        topic,
        probability,
    )

    return {
        "topic": topic,
        "subject": resource_subject,
        "score": round(probability * 100, 1),
        "mastery_probability": probability,
        "mastery_status": status,
        "priority": priority,
        "action": action,
        "practice_questions": question_count,
        "recommended_difficulty": bkt.recommended_difficulty(probability),
        "reason": reason
        or (
            f"Current mastery is {round(probability * 100, 1)}%. "
            f"The topic is classified as {status}."
        ),
        "prerequisite_for": prerequisite_for,
        "learning_materials": _resource_summary(resources),
        "attempts": state.get("attempts", 0),
        "correct_count": state.get("correct_count", 0),
        "incorrect_count": state.get("incorrect_count", 0),
    }


def build_recommendations(
    student_id: Any,
    subject: Optional[str] = None,
    limit: int = 10,
) -> list:
    """Generate recommendations from stored BKT mastery.

    Mastered topics are never recommended. Topics below the developing
    threshold receive the highest priority, and weak prerequisites are
    surfaced before dependent topics.
    """

    student_id = _as_student_id(student_id)
    thresholds = bkt.get_thresholds()
    rows = database.get_all_mastery(student_id, subject=subject)

    candidates = []
    recommended_topics = set()

    def add_candidate(
        state: dict,
        reason: Optional[str] = None,
        prerequisite_for: Optional[str] = None,
    ) -> None:
        topic = state.get("skill")
        if not topic or topic in recommended_topics:
            return

        if state["mastery_probability"] >= thresholds["mastered"]:
            return

        candidates.append(
            _build_recommendation_item(
                student_id=student_id,
                state=state,
                subject=subject,
                thresholds=thresholds,
                reason=reason,
                prerequisite_for=prerequisite_for,
            )
        )
        recommended_topics.add(topic)

    # Primary recommendations: every tracked topic that is not mastered.
    for row in rows:
        if row["mastery_probability"] < thresholds["mastered"]:
            add_candidate(row)

    # Add weak prerequisites for topics that are genuine knowledge gaps.
    # Developing topics keep their own recommendation without replacing it
    # with a prerequisite that may already be unnecessary.
    primary_topics = [
        candidate["topic"]
        for candidate in candidates
        if candidate["mastery_status"] == bkt.KNOWLEDGE_GAP
    ]

    for topic in primary_topics:
        topic_subject = subject
        for row in rows:
            if row["skill"] == topic:
                topic_subject = row.get("subject") or subject
                break

        for prerequisite in database.get_prerequisites(
            topic, topic_subject
        ):
            if prerequisite in recommended_topics:
                continue

            state = database.get_mastery_state(
                student_id,
                prerequisite,
                topic_subject,
            )

            if state["mastery_probability"] < thresholds["mastered"]:
                add_candidate(
                    state,
                    reason=(
                        f"{prerequisite} is a prerequisite for {topic}, "
                        "so strengthening it first will improve progress."
                    ),
                    prerequisite_for=topic,
                )

    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    candidates.sort(
        key=lambda item: (
            priority_rank.get(item["priority"], 3),
            item["mastery_probability"],
            item["topic"],
        )
    )

    try:
        limit = max(1, int(limit))
    except (TypeError, ValueError):
        limit = 10

    return candidates[:limit]


def get_progress(
    student_id: Any,
    subject: Optional[str] = None,
    topic: Optional[str] = None,
) -> dict:
    student_id = _as_student_id(student_id)
    rows = database.get_all_mastery(student_id, subject=subject)

    if topic:
        rows = [row for row in rows if row["skill"] == topic]

    topics = []
    for row in rows:
        improvement = (
            row["mastery_probability"] - row["initial_probability"]
        )
        topics.append(
            {
                "topic": row["skill"],
                "subject": row.get("subject"),
                "mastery_probability": row["mastery_probability"],
                "mastery_percent": round(
                    row["mastery_probability"] * 100, 1
                ),
                "initial_probability": row["initial_probability"],
                "improvement": round(improvement, 4),
                "improvement_percent": round(improvement * 100, 1),
                "mastery_status": bkt.classify_mastery(
                    row["mastery_probability"]
                ),
                "attempts": row["attempts"],
                "correct_count": row["correct_count"],
                "incorrect_count": row["incorrect_count"],
                "updated_at": row.get("updated_at"),
            }
        )

    average = (
        sum(item["mastery_probability"] for item in topics) / len(topics)
        if topics
        else 0.0
    )

    progress_history = database.get_learning_progress_history(
        student_id,
        skill=topic,
        subject=subject,
        limit=50,
    )

    return {
        "student_id": student_id,
        "topic_count": len(topics),
        "overall_mastery": round(average, 4),
        "overall_mastery_percent": round(average * 100, 1),
        "mastered_count": sum(
            1
            for item in topics
            if item["mastery_status"] == bkt.MASTERED
        ),
        "developing_count": sum(
            1
            for item in topics
            if item["mastery_status"] == bkt.DEVELOPING
        ),
        "gap_count": sum(
            1
            for item in topics
            if item["mastery_status"] == bkt.KNOWLEDGE_GAP
        ),
        "thresholds": bkt.get_thresholds(),
        "topics": topics,
        "history": progress_history,
    }


def get_mastery_history(
    student_id: Any,
    topic: Optional[str] = None,
    subject: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> list:
    student_id = _as_student_id(student_id)
    return database.get_mastery_history(
        student_id,
        skill=topic,
        subject=subject,
        limit=limit,
        offset=offset,
    )


def get_learning_progress_history(
    student_id: Any,
    topic: Optional[str] = None,
    subject: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> list:
    student_id = _as_student_id(student_id)
    return database.get_learning_progress_history(
        student_id,
        skill=topic,
        subject=subject,
        limit=limit,
        offset=offset,
    )


def get_config() -> dict:
    return {
        "parameters": bkt.get_default_parameters(),
        "thresholds": bkt.get_thresholds(),
        "environment_variables": {
            "p_l0": "BKT_P_L0",
            "p_t": "BKT_P_T",
            "p_g": "BKT_P_G",
            "p_s": "BKT_P_S",
            "mastered_threshold": "BKT_MASTERED_THRESHOLD",
            "developing_threshold": "BKT_DEVELOPING_THRESHOLD",
        },
        "formulas": {
            "correct": (
                "P(L|correct) = P(L)*(1-P(S)) / "
                "[P(L)*(1-P(S)) + (1-P(L))*P(G)]"
            ),
            "incorrect": (
                "P(L|incorrect) = P(L)*P(S) / "
                "[P(L)*P(S) + (1-P(L))*(1-P(G))]"
            ),
            "transition": (
                "P(L next) = P(L|obs) + "
                "(1-P(L|obs))*P(T)"
            ),
        },
    }
