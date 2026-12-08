"""JSON API for personalized adaptive learning plans.

The endpoints follow the same session-based authorization convention as
``bkt_api.py``: the current student comes from ``session["student_id"]`` and a
teacher/admin may inspect another student. A plan id is always checked against
the resolved student before it is returned or modified.
"""

from __future__ import annotations

from typing import Any, Optional

from flask import Blueprint, jsonify, request

import database
import learning_plan
from bkt_api import (
    ApiError,
    _parse_bool,
    _parse_int,
    _payload,
    _resolve_student_id,
)


learning_plan_bp = Blueprint(
    "learning_plan_api",
    __name__,
    url_prefix="/api/learning-plans",
)


@learning_plan_bp.errorhandler(ApiError)
def handle_api_error(error: ApiError):
    return jsonify({"status": "error", "message": error.message}), (
        error.status_code
    )


@learning_plan_bp.errorhandler(LookupError)
def handle_lookup_error(error: LookupError):
    return jsonify({"status": "error", "message": str(error)}), 404


@learning_plan_bp.errorhandler(ValueError)
def handle_value_error(error: ValueError):
    return jsonify({"status": "error", "message": str(error)}), 400


def _parse_float(value: Any, name: str) -> Optional[float]:
    if value in (None, ""):
        return None

    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ApiError(f"{name} must be a number.") from exc


def _owned_plan(plan_id: int, student_id: int) -> dict:
    plan = database.get_learning_plan(plan_id)

    if plan is None:
        raise LookupError("Learning plan not found.")

    if int(plan["student_id"]) != int(student_id):
        raise ApiError(
            "Students may only access their own learning plans.",
            403,
        )

    return plan


# ---------------------------------------------------------------------------
# Write endpoints
# ---------------------------------------------------------------------------

@learning_plan_bp.post("/generate")
def generate_plan():
    data = _payload()
    student_id = _resolve_student_id(data)

    force = _parse_bool(data.get("force")) or False
    plan = learning_plan.generate_plan(
        student_id=student_id,
        subject=data.get("subject"),
        start_date=data.get("start_date"),
        duration_days=data.get("duration_days"),
        daily_minutes=data.get("daily_minutes"),
        force=force,
        reason=data.get("reason"),
    )

    return jsonify(
        {
            "status": "success",
            "student_id": student_id,
            "reused": bool(plan.get("reused")),
            "plan": plan,
        }
    )


@learning_plan_bp.post("/<int:plan_id>/adapt")
def adapt_plan(plan_id: int):
    data = _payload()
    student_id = _resolve_student_id(data)
    plan = _owned_plan(plan_id, student_id)

    adapted = learning_plan.adapt_plan(
        student_id=student_id,
        plan_id=plan["id"],
        trigger_source=data.get("trigger_source") or "manual",
        reason=data.get("reason"),
        subject=data.get("subject") or plan.get("subject"),
    )

    return jsonify(
        {
            "status": "success",
            "student_id": student_id,
            "adapted": bool(adapted.get("adapted")),
            "plan": adapted,
        }
    )


@learning_plan_bp.post(
    "/<int:plan_id>/activities/<int:activity_id>/complete"
)
def complete_activity(plan_id: int, activity_id: int):
    data = _payload()
    student_id = _resolve_student_id(data)
    plan = _owned_plan(plan_id, student_id)

    result = learning_plan.complete_activity(
        student_id=student_id,
        plan_id=plan["id"],
        activity_id=activity_id,
        actual_minutes=_parse_int(data.get("actual_minutes"), 0),
        score=_parse_float(data.get("score"), "score"),
        attempted_questions=_parse_int(
            data.get("attempted_questions"), 0
        ),
        correct_questions=_parse_int(
            data.get("correct_questions"), 0
        ),
    )

    return jsonify(
        {
            "status": "success",
            "student_id": student_id,
            **result,
        }
    )


# ---------------------------------------------------------------------------
# Read endpoints
# ---------------------------------------------------------------------------

@learning_plan_bp.get("/")
def list_plans():
    student_id = _resolve_student_id()
    status = request.args.get("status")
    limit = _parse_int(request.args.get("limit"), 50)
    offset = _parse_int(request.args.get("offset"), 0)

    plans = learning_plan.list_plans(
        student_id,
        status=status,
        limit=limit,
        offset=offset,
    )

    return jsonify(
        {
            "student_id": student_id,
            "count": len(plans),
            "plans": plans,
        }
    )


@learning_plan_bp.get("/active")
def get_active_plan():
    student_id = _resolve_student_id()
    subject = request.args.get("subject")
    plan = learning_plan.get_active_plan(student_id, subject=subject)

    return jsonify(
        {
            "student_id": student_id,
            "plan": plan,
        }
    )


@learning_plan_bp.get("/<int:plan_id>")
def get_plan(plan_id: int):
    student_id = _resolve_student_id()
    _owned_plan(plan_id, student_id)

    return jsonify(
        {
            "student_id": student_id,
            "plan": learning_plan.get_plan(
                plan_id, student_id=student_id
            ),
        }
    )


@learning_plan_bp.get("/<int:plan_id>/history")
def get_plan_history(plan_id: int):
    student_id = _resolve_student_id()
    _owned_plan(plan_id, student_id)
    history = learning_plan.get_plan_history(
        plan_id, student_id=student_id
    )

    return jsonify(
        {
            "student_id": student_id,
            "count": len(history),
            "history": history,
        }
    )


@learning_plan_bp.get("/<int:plan_id>/progress")
def get_plan_progress(plan_id: int):
    student_id = _resolve_student_id()
    plan = _owned_plan(plan_id, student_id)
    latest = database.get_latest_learning_plan_progress(plan["id"])
    history = database.get_learning_plan_progress(
        plan["id"], limit=500
    )

    return jsonify(
        {
            "student_id": student_id,
            "plan_id": plan["id"],
            "latest": latest,
            "history": history,
        }
    )
