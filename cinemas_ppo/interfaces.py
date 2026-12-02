"""Encode caller-provided director context and combine assessment scores."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np


QUALITY_DIMENSIONS = (
    "story_structure", "character_development", "thematic_expression",
    "dialogue_quality", "temporal_consistency", "text_video_alignment",
)
GENRES = ("fairy_tale", "science_fiction", "history", "suspense")
PERSONALITIES = (
    "analytical", "imaginative", "conservative", "detail_oriented", "risk_taking",
)
DIFFICULTY = {"easy": 0.0, "moderate": 0.5, "hard": 1.0}
ACTIONS = tuple("revise_" + name for name in QUALITY_DIMENSIONS) + ("stop",)
STOP_ACTION = 6
OVERALL_REWARD_WEIGHTS = (0.6, 0.4)
SCRIPT_REWARD_WEIGHTS = (0.2, 0.3, 0.5)


def _one_hot(categories: tuple[str, ...], value: str) -> np.ndarray:
    if value not in categories:
        raise ValueError(f"Unknown category: {value}")
    result = np.zeros(len(categories), dtype=np.float64)
    result[categories.index(value)] = 1.0
    return result


def encode_state(
    quality_scores: Sequence[float],
    step_count: int,
    revision_budget: int,
    genre: str,
    difficulty: str,
    personality: str,
    previous_action: int | None = None,
) -> np.ndarray:
    """Return the 25-dimensional observation from supplied scores and context.

    Scores follow QUALITY_DIMENSIONS and use a 1--5 scale. The calling
    application supplies assessments and manages the revision budget.
    """
    scores = np.asarray(quality_scores, dtype=np.float64)
    if scores.shape != (6,) or not np.isfinite(scores).all():
        raise ValueError("quality_scores must be six finite numbers")
    if np.any((scores < 1.0) | (scores > 5.0)):
        raise ValueError("quality_scores must lie in [1, 5]")
    for name, value in (("step_count", step_count), ("revision_budget", revision_budget)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer")
    if revision_budget < 1 or not 0 <= step_count <= revision_budget:
        raise ValueError("Use a positive revision budget and a step within that budget")
    if difficulty not in DIFFICULTY:
        raise ValueError(f"Unknown difficulty: {difficulty}")
    action_features = np.zeros(len(ACTIONS), dtype=np.float64)
    if previous_action is not None:
        if isinstance(previous_action, bool) or not isinstance(previous_action, Integral) or not 0 <= previous_action < len(ACTIONS):
            raise ValueError("previous_action must be None or an integer in [0, 6]")
        action_features[int(previous_action)] = 1.0
    return np.concatenate((
        scores / 5.0,
        np.array([step_count / revision_budget, (revision_budget - step_count) / revision_budget]),
        _one_hot(GENRES, genre),
        np.array([DIFFICULTY[difficulty]]),
        _one_hot(PERSONALITIES, personality),
        action_features,
    ))


def _weighted_score(values: tuple[float, ...], weights: tuple[float, ...]) -> float:
    scores = np.asarray(values, dtype=np.float64)
    if scores.shape != (len(weights),) or not np.isfinite(scores).all():
        raise ValueError("Reward components must be finite scalar scores")
    return float(np.dot(scores, np.asarray(weights, dtype=np.float64)))


def overall_reward(technical_quality: float, human_preference: float) -> float:
    """Combine caller-provided, comparable-scale components with weights 0.6/0.4."""
    return _weighted_score((technical_quality, human_preference), OVERALL_REWARD_WEIGHTS)


def script_reward(format_score: float, style_score: float, content_score: float) -> float:
    """Combine caller-provided script components with weights 0.2/0.3/0.5."""
    return _weighted_score((format_score, style_score, content_score), SCRIPT_REWARD_WEIGHTS)
