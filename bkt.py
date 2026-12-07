"""Bayesian Knowledge Tracing (BKT) engine.

This module contains the pure BKT mathematics. It deliberately has no
database imports so that the formulas can be tested independently from
persistence.

The four standard BKT parameters are configurable through function
arguments or environment variables:

    P(L0) -> BKT_P_L0   initial probability of knowing a skill
    P(T)  -> BKT_P_T    probability of learning the skill after an attempt
    P(G)  -> BKT_P_G    probability of guessing a correct answer
    P(S)  -> BKT_P_S    probability of slipping/making a mistake

Mastery classification thresholds are configurable as well:

    BKT_MASTERED_THRESHOLD    (default 0.80)
    BKT_DEVELOPING_THRESHOLD  (default 0.50)
"""

from __future__ import annotations

import math
import os
from typing import Any, Mapping, Optional


DEFAULT_MASTERED_THRESHOLD = 0.80
DEFAULT_DEVELOPING_THRESHOLD = 0.50

MASTERED = "Mastered"
DEVELOPING = "Developing"
KNOWLEDGE_GAP = "Knowledge Gap"

PARAMETER_KEYS = ("p_l0", "p_t", "p_g", "p_s")

_EPSILON = 1e-12


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def _env_float(name: str, default: float) -> float:
    """Read a float from the environment, falling back to a safe default."""

    raw = os.getenv(name)

    if raw is None or str(raw).strip() == "":
        return float(default)

    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(default)

    if not math.isfinite(value):
        return float(default)

    return value


def _coerce_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc

    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")

    return number


def validate_parameters(parameters: Mapping[str, Any]) -> dict:
    """Validate and normalise the four BKT parameters.

    P(L0) and P(T) may be 0 or 1. P(G) and P(S) must be strictly less than
    1, otherwise the posterior denominators can become zero for valid
    observations.
    """

    validated = {}

    for key in PARAMETER_KEYS:
        if key not in parameters or parameters[key] is None:
            raise ValueError(f"Missing BKT parameter: {key}.")

        value = _coerce_float(parameters[key], key)

        if value < 0.0 or value > 1.0:
            raise ValueError(f"{key} must be between 0 and 1.")

        if key in ("p_g", "p_s") and value >= 1.0:
            raise ValueError(f"{key} must be less than 1.")

        validated[key] = value

    return validated


def get_default_parameters() -> dict:
    """Return the configured default BKT parameters.

    Invalid environment values are replaced with the safe defaults so a bad
    environment variable cannot take the whole application down.
    """

    raw = {
        "p_l0": _env_float("BKT_P_L0", 0.20),
        "p_t": _env_float("BKT_P_T", 0.30),
        "p_g": _env_float("BKT_P_G", 0.20),
        "p_s": _env_float("BKT_P_S", 0.10),
    }

    try:
        return validate_parameters(raw)
    except ValueError:
        return {
            "p_l0": 0.20,
            "p_t": 0.30,
            "p_g": 0.20,
            "p_s": 0.10,
        }


def resolve_parameters(overrides: Optional[Mapping[str, Any]] = None) -> dict:
    """Merge explicit parameter overrides with the configured defaults."""

    parameters = get_default_parameters()

    if overrides:
        for key in PARAMETER_KEYS:
            value = overrides.get(key)
            if value is None and key.upper() in overrides:
                value = overrides.get(key.upper())
            if value is not None:
                parameters[key] = value

    return validate_parameters(parameters)


def validate_thresholds(mastered: Any, developing: Any) -> tuple:
    mastered_value = _coerce_float(mastered, "mastered_threshold")
    developing_value = _coerce_float(developing, "developing_threshold")

    if not 0.0 <= developing_value < mastered_value <= 1.0:
        raise ValueError(
            "Thresholds must satisfy 0 <= developing < mastered <= 1."
        )

    return mastered_value, developing_value


def get_thresholds() -> dict:
    """Return the configured mastery classification thresholds."""

    raw_mastered = _env_float(
        "BKT_MASTERED_THRESHOLD", DEFAULT_MASTERED_THRESHOLD
    )
    raw_developing = _env_float(
        "BKT_DEVELOPING_THRESHOLD", DEFAULT_DEVELOPING_THRESHOLD
    )

    try:
        mastered, developing = validate_thresholds(
            raw_mastered, raw_developing
        )
    except ValueError:
        mastered = DEFAULT_MASTERED_THRESHOLD
        developing = DEFAULT_DEVELOPING_THRESHOLD

    return {
        "mastered": mastered,
        "developing": developing,
    }


def clamp_probability(value: Any, fallback: float = 0.0) -> float:
    """Clamp a probability into [0, 1], tolerating invalid input."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(fallback)

    if not math.isfinite(number):
        number = float(fallback)

    if number < 0.0:
        return 0.0
    if number > 1.0:
        return 1.0

    return number


def _coerce_observation(is_correct: Any) -> Optional[bool]:
    """Convert an observation into True/False/None.

    ``None`` means the response is missing and therefore should not update
    the knowledge state.
    """

    if is_correct is None:
        return None

    if isinstance(is_correct, bool):
        return is_correct

    if isinstance(is_correct, (int, float)):
        if is_correct in (0, 1):
            return bool(is_correct)
        raise ValueError("is_correct must be a boolean value.")

    if isinstance(is_correct, str):
        value = is_correct.strip().lower()
        if value in ("true", "1", "yes", "y", "correct"):
            return True
        if value in ("false", "0", "no", "n", "incorrect", "wrong"):
            return False

    raise ValueError("is_correct must be a boolean value.")


# ---------------------------------------------------------------------------
# BKT calculations
# ---------------------------------------------------------------------------

def update_mastery_detailed(
    current_mastery: Any,
    is_correct: Any,
    **parameter_overrides: Any,
) -> dict:
    """Apply one BKT observation and return the full calculation details.

    Steps:
        1. Start from P(L0) when no prior mastery exists.
        2. Apply the correct/incorrect posterior update.
        3. Apply the learning transition P(T).
    """

    parameters = resolve_parameters(parameter_overrides)

    p_l0 = parameters["p_l0"]
    p_t = parameters["p_t"]
    p_g = parameters["p_g"]
    p_s = parameters["p_s"]

    prior = (
        p_l0
        if current_mastery is None
        else clamp_probability(current_mastery, p_l0)
    )

    observation = _coerce_observation(is_correct)

    # A missing response is not evidence of knowledge or a knowledge gap, so
    # the state is left unchanged instead of dividing by zero or guessing.
    if observation is None:
        return {
            "prior": prior,
            "posterior": prior,
            "new_probability": prior,
            "observed": None,
            "updated": False,
            "parameters": parameters,
        }

    if observation:
        # P(L | correct)
        numerator = prior * (1.0 - p_s)
        denominator = numerator + (1.0 - prior) * p_g
    else:
        # P(L | incorrect)
        numerator = prior * p_s
        denominator = numerator + (1.0 - prior) * (1.0 - p_g)

    if denominator <= _EPSILON:
        # Only possible with an invalid/extreme parameter combination. Keep
        # the prior rather than raising a division error at runtime.
        posterior = prior
    else:
        posterior = numerator / denominator

    posterior = clamp_probability(posterior, prior)

    # Learning transition: P(L next) = P(L|obs) + (1 - P(L|obs)) * P(T)
    new_probability = posterior + (1.0 - posterior) * p_t
    new_probability = clamp_probability(new_probability, posterior)

    return {
        "prior": prior,
        "posterior": posterior,
        "new_probability": new_probability,
        "observed": observation,
        "updated": True,
        "parameters": parameters,
    }


def update_mastery(
    current_mastery: Any,
    is_correct: Any,
    **parameter_overrides: Any,
) -> float:
    """Backwards-compatible helper returning only the new probability."""

    return update_mastery_detailed(
        current_mastery,
        is_correct,
        **parameter_overrides,
    )["new_probability"]


def classify_mastery(
    probability: Any,
    mastered_threshold: Optional[float] = None,
    developing_threshold: Optional[float] = None,
) -> str:
    """Classify a mastery probability into the three configured bands."""

    thresholds = get_thresholds()

    mastered = (
        thresholds["mastered"]
        if mastered_threshold is None
        else _coerce_float(mastered_threshold, "mastered_threshold")
    )
    developing = (
        thresholds["developing"]
        if developing_threshold is None
        else _coerce_float(developing_threshold, "developing_threshold")
    )

    mastered, developing = validate_thresholds(mastered, developing)
    value = clamp_probability(probability, 0.0)

    if value >= mastered:
        return MASTERED

    if value >= developing:
        return DEVELOPING

    return KNOWLEDGE_GAP


def is_mastered(probability: Any) -> bool:
    return classify_mastery(probability) == MASTERED


def is_knowledge_gap(probability: Any) -> bool:
    return classify_mastery(probability) == KNOWLEDGE_GAP


# ---------------------------------------------------------------------------
# Convenience label used by the recommendation layer
# ---------------------------------------------------------------------------

def recommended_difficulty(probability: Any) -> str:
    """Map mastery to the application's existing difficulty labels."""

    value = clamp_probability(probability, 0.0)
    thresholds = get_thresholds()

    if value >= thresholds["mastered"]:
        return "Advanced"

    if value >= thresholds["developing"]:
        return "Intermediate"

    return "Beginner"
