"""JSON API for Bayesian Knowledge Tracing and adaptive learning.

The existing application has no user/role system, so the currently logged-in
student is read from ``session["student_id"]`` and defaults to student 1.
A teacher/admin role stored in the session may inspect another student's
progress, matching the project's existing demo-grade authorization model.
"""

from __future__ import annotations

from typing import Any, Optional

from flask import Blueprint, jsonify, request, session

import adaptive_learning
import bkt


bkt_bp = Blueprint("bkt_api", __name__, url_prefix="/api/bkt")


class ApiError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@bkt_bp.errorhandler(ApiError)
def handle_api_error(error: ApiError):
    return jsonify({"status": "error", "message": error.message}), (
        error.status_code
    )


@bkt_bp.errorhandler(ValueError)
def handle_value_error(error: ValueError):
    return jsonify({"status": "error", "message": str(error)}), 400


def _payload() -> dict:
    if request.is_json:
        data = request.get_json(silent=True)
        if isinstance(data, dict):
            return data
        raise ApiError("The request body must be a JSON object.")

    return request.form.to_dict()


def _current_student_id() -> int:
    try:
        student_id = int(session.get("student_id", 1))
    except (TypeError, ValueError):
        student_id = 1

    return student_id if student_id > 0 else 1


def _resolve_student_id(data: Optional[dict] = None) -> int:
    current = _current_student_id()

    raw = None
    if isinstance(data, dict) and data.get("student_id") not in (None, ""):
        raw = data.get("student_id")
    elif request.args.get("student_id") not in (None, ""):
        raw = request.args.get("student_id")

    if raw is None:
        return current

    try:
        requested = int(raw)
    except (TypeError, ValueError) as exc:
        raise ApiError("student_id must be an integer.") from exc

    if requested <= 0:
        raise ApiError("student_id must be a positive integer.")

    if requested != current and session.get("role") not in (
        "teacher",
        "admin",
    ):
        raise ApiError(
            "Students may only access their own learning progress.",
            403,
        )

    return requested


def _parse_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)

    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in ("true", "1", "yes", "y", "correct"):
            return True
        if normalised in ("false", "0", "no", "n", "incorrect", "wrong"):
            return False

    raise ApiError("is_correct must be a boolean value.")


def _parse_int(value: Any, default: int) -> int:
    if value in (None, ""):
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ApiError("Expected an integer value.") from exc


def _extract_parameters(data: dict) -> Optional[dict]:
    if not data:
        return None

    parameters = {}

    nested = data.get("parameters")
    if isinstance(nested, dict):
        for key in bkt.PARAMETER_KEYS:
            value = nested.get(key, nested.get(key.upper()))
            if value is not None:
                parameters[key] = value

    for key in bkt.PARAMETER_KEYS:
        value = data.get(key, data.get(key.upper()))
        if value is not None:
            parameters[key] = value

    return parameters or None


def _merge_parameters(
    base: Optional[dict],
    overrides: Optional[dict],
) -> Optional[dict]:
    if not base and not overrides:
        return None
    merged = dict(base or {})
    merged.update(overrides or {})
    return merged


def _handle_answers(data: dict):
    student_id = _resolve_student_id(data)

    answers = data.get("answers")

    if answers is None:
        answers = [data]
    elif not isinstance(answers, list) or not answers:
        raise ApiError("answers must be a non-empty list.")

    subject = data.get("subject")
    default_topic = data.get("topic")
    quiz_attempt_id = data.get("quiz_attempt_id")
    global_parameters = _extract_parameters(data)

    if quiz_attempt_id in (None, ""):
        quiz_attempt_id = None
    else:
        quiz_attempt_id = _parse_int(quiz_attempt_id, 0) or None

    updates = []

    for index, item in enumerate(answers):
        if not isinstance(item, dict):
            raise ApiError(f"answers[{index}] must be an object.")

        topic = item.get("topic") or default_topic
        if not topic or not str(topic).strip():
            raise ApiError(
                f"answers[{index}] requires a topic/skill."
            )

        observation = item.get(
            "is_correct", item.get("correct")
        )

        if observation is None:
            selected = item.get(
                "selected", item.get("selected_answer")
            )
            correct_answer = item.get("answer")
            if selected is not None and correct_answer is not None:
                observation = str(selected) == str(correct_answer)
            else:
                raise ApiError(
                    f"answers[{index}] requires is_correct (or both "
                    "selected and answer)."
                )

        observation = _parse_bool(observation)
        item_parameters = _merge_parameters(
            global_parameters,
            _extract_parameters(item),
        )

        update = adaptive_learning.record_attempt(
            student_id=student_id,
            subject=item.get("subject") or subject,
            topic=str(topic).strip(),
            question=item.get("question")
            or item.get("text")
            or "",
            question_id=item.get("question_id")
            or item.get("id"),
            selected_answer=item.get(
                "selected", item.get("selected_answer")
            ),
            is_correct=observation,
            time_taken=item.get(
                "time_taken", item.get("elapsed_seconds", 0)
            ),
            quiz_attempt_id=quiz_attempt_id,
            source=item.get("source", "api"),
            parameters=item_parameters,
        )
        updates.append(update)

    recommendations = adaptive_learning.build_recommendations(
        student_id,
        subject=subject,
        limit=10,
    )
    gaps = adaptive_learning.identify_knowledge_gaps(
        student_id,
        subject=subject,
    )

    return jsonify(
        {
            "status": "success",
            "student_id": student_id,
            "updates": updates,
            "recommendations": recommendations,
            "knowledge_gaps": gaps,
        }
    )


# ---------------------------------------------------------------------------
# Write endpoints
# ---------------------------------------------------------------------------

@bkt_bp.post("/answers")
def submit_answers():
    return _handle_answers(_payload())


@bkt_bp.post("/answer")
def submit_answer():
    data = _payload()
    if "answers" not in data:
        data = dict(data)
        data["answers"] = [data]
    return _handle_answers(data)


# ---------------------------------------------------------------------------
# Read endpoints
# ---------------------------------------------------------------------------

@bkt_bp.get("/mastery")
def get_mastery():
    student_id = _resolve_student_id()
    subject = request.args.get("subject")
    topic = request.args.get("topic")

    if topic:
        state = adaptive_learning.get_topic_mastery(
            student_id, topic, subject
        )
        return jsonify(
            {
                "student_id": student_id,
                "mastery": state,
                "thresholds": bkt.get_thresholds(),
            }
        )

    rows = adaptive_learning.get_mastery_overview(
        student_id, subject=subject
    )

    return jsonify(
        {
            "student_id": student_id,
            "count": len(rows),
            "thresholds": bkt.get_thresholds(),
            "mastery": rows,
        }
    )


@bkt_bp.get("/mastery/<path:topic>")
def get_topic_mastery(topic: str):
    student_id = _resolve_student_id()
    subject = request.args.get("subject")
    state = adaptive_learning.get_topic_mastery(
        student_id, topic, subject
    )

    return jsonify(
        {
            "student_id": student_id,
            "mastery": state,
            "thresholds": bkt.get_thresholds(),
        }
    )


@bkt_bp.get("/gaps")
def get_gaps():
    student_id = _resolve_student_id()
    subject = request.args.get("subject")
    return jsonify(adaptive_learning.identify_knowledge_gaps(
        student_id, subject=subject
    ))


@bkt_bp.get("/recommendations")
def get_recommendations():
    student_id = _resolve_student_id()
    subject = request.args.get("subject")
    limit = _parse_int(request.args.get("limit"), 10)
    recommendations = adaptive_learning.build_recommendations(
        student_id,
        subject=subject,
        limit=limit,
    )

    return jsonify(
        {
            "student_id": student_id,
            "thresholds": bkt.get_thresholds(),
            "count": len(recommendations),
            "recommendations": recommendations,
        }
    )


@bkt_bp.get("/progress")
def get_progress():
    student_id = _resolve_student_id()
    subject = request.args.get("subject")
    topic = request.args.get("topic")
    return jsonify(
        adaptive_learning.get_progress(
            student_id,
            subject=subject,
            topic=topic,
        )
    )


@bkt_bp.get("/history")
def get_history():
    student_id = _resolve_student_id()
    subject = request.args.get("subject")
    topic = request.args.get("topic")
    limit = _parse_int(request.args.get("limit"), 100)
    offset = _parse_int(request.args.get("offset"), 0)

    mastery_history = adaptive_learning.get_mastery_history(
        student_id,
        topic=topic,
        subject=subject,
        limit=limit,
        offset=offset,
    )
    progress_history = (
        adaptive_learning.get_learning_progress_history(
            student_id,
            topic=topic,
            subject=subject,
            limit=limit,
            offset=offset,
        )
    )

    return jsonify(
        {
            "student_id": student_id,
            "mastery_history": mastery_history,
            "learning_progress": progress_history,
        }
    )


@bkt_bp.get("/progress/history")
def get_progress_history():
    student_id = _resolve_student_id()
    subject = request.args.get("subject")
    topic = request.args.get("topic")
    limit = _parse_int(request.args.get("limit"), 100)
    offset = _parse_int(request.args.get("offset"), 0)

    history = adaptive_learning.get_learning_progress_history(
        student_id,
        topic=topic,
        subject=subject,
        limit=limit,
        offset=offset,
    )

    return jsonify(
        {
            "student_id": student_id,
            "count": len(history),
            "learning_progress": history,
        }
    )


@bkt_bp.get("/config")
def get_config():
    return jsonify(adaptive_learning.get_config())
