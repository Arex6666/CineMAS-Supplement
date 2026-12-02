"""Deterministic, bounded synthetic revision environment for PPO experiments."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .config import config_hash


@dataclass(frozen=True)
class PromptCase:
    """A synthetic prompt descriptor; it does not represent a real participant."""

    prompt_id: str
    text: str
    genre: str
    difficulty: str
    split: str


class RevisionEnvironment:
    """A seeded six-dimension synthetic quality-revision environment."""

    STOP_ACTION = 6

    def __init__(
        self,
        config: Mapping[str, Any],
        seed: int,
        personality_conditioning: bool = True,
    ) -> None:
        if config.get("data_origin") != "synthetic_simulation":
            raise ValueError("RevisionEnvironment accepts synthetic_simulation configuration only")
        self.config = dict(config)
        self.seed = int(seed)
        self.personality_conditioning = personality_conditioning
        self.config_digest = config_hash(config)
        self.genres = tuple(config["genres"])
        self.personalities = tuple(config["personalities"])
        self.thresholds = np.asarray(config["score_thresholds"], dtype=np.float64)
        self.action_effects = np.asarray(
            [entry["dimension_gains"] for entry in config["action_effects"]], dtype=np.float64
        )
        if self.thresholds.shape != (6,) or self.action_effects.ndim != 2 or self.action_effects.shape[1] != 6:
            raise ValueError("The environment requires exactly six quality dimensions")
        self.action_count = self.action_effects.shape[0] + 1
        if self.STOP_ACTION != self.action_count - 1:
            raise ValueError("STOP_ACTION must follow every configured revision action")
        self.max_revision_steps = int(config["max_revision_steps"])
        if self.max_revision_steps < 1:
            raise ValueError("max_revision_steps must be positive")
        self._rng: np.random.Generator | None = None
        self._case: PromptCase | None = None
        self._personality: str | None = None
        self._scores: np.ndarray | None = None
        self._previous_action: int | None = None
        self._action_uses = np.zeros(self.action_count, dtype=np.int64)
        self._step_count = 0
        self._done = False

    @property
    def state_dim(self) -> int:
        return 6 + 2 + len(self.genres) + 1 + len(self.personalities) + self.action_count

    def reset(self, case: PromptCase, personality: str) -> np.ndarray:
        """Initialize a deterministic episode and return its normalized state vector."""
        if case.genre not in self.genres:
            raise ValueError(f"Unknown genre: {case.genre}")
        if case.difficulty not in self.config["difficulty_parameters"]:
            raise ValueError(f"Unknown difficulty: {case.difficulty}")
        if personality not in self.personalities:
            raise ValueError(f"Unknown personality: {personality}")
        self._case = case
        self._personality = personality
        self._rng = np.random.default_rng(self._episode_seed(case, personality))
        simulator = self.config["simulator"]
        scores = self._rng.normal(
            float(simulator["initial_score_mean"]),
            float(simulator["initial_score_std"]),
            size=6,
        )
        scores += np.asarray(self.config["genre_parameters"][case.genre]["score_offset"], dtype=np.float64)
        scores += float(self.config["difficulty_parameters"][case.difficulty]["initial_score_offset"])
        if self.personality_conditioning:
            scores += np.asarray(
                self.config["personality_parameters"][personality]["score_offset"], dtype=np.float64
            )
        self._scores = np.clip(
            scores,
            float(simulator["initial_score_min"]),
            float(simulator["initial_score_max"]),
        )
        self._previous_action = None
        self._action_uses = np.zeros(self.action_count, dtype=np.int64)
        self._step_count = 0
        self._done = False
        return self._state()

    def expected_action_gain(self, action: int) -> np.ndarray:
        """Return the deterministic expected six-dimensional gain for an action."""
        self._require_active_episode()
        self._validate_action(action)
        if action == self.STOP_ACTION:
            return np.zeros(6, dtype=np.float64)
        assert self._case is not None and self._personality is not None and self._scores is not None
        simulator = self.config["simulator"]
        difficulty_multiplier = float(
            self.config["difficulty_parameters"][self._case.difficulty]["gain_multiplier"]
        )
        personality_multiplier = 1.0
        if self.personality_conditioning:
            personality_multiplier = float(
                self.config["personality_parameters"][self._personality]["gain_multiplier"]
            )
        genre_multiplier = float(self.config["genre_parameters"][self._case.genre]["gain_multiplier"])
        diminishing = 1.0 / (1.0 + float(simulator["diminishing_return_rate"]) * self._action_uses[action])
        headroom = np.maximum(
            float(simulator["score_headroom_floor"]), (5.0 - self._scores) / 4.0
        )
        return self.action_effects[action] * difficulty_multiplier * personality_multiplier * genre_multiplier * diminishing * headroom

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Apply a revision action, returning state, reward, terminal flag, and provenance."""
        self._require_active_episode()
        self._validate_action(action)
        assert self._rng is not None and self._case is not None and self._personality is not None
        assert self._scores is not None
        pre_scores = self._scores.copy()
        expected_gain = self.expected_action_gain(action)
        self._step_count += 1
        self._previous_action = action
        self._action_uses[action] += 1
        if action == self.STOP_ACTION:
            realized_gain = np.zeros(6, dtype=np.float64)
            termination_reason = "policy_stop"
            self._done = True
        else:
            noise_std = float(self.config["simulator"]["transition_noise_std"])
            noise = self._rng.normal(0.0, noise_std, size=6)
            self._scores = np.clip(pre_scores + expected_gain + noise, 1.0, 5.0)
            realized_gain = self._scores - pre_scores
            if np.all(self._scores >= self.thresholds):
                termination_reason = "quality_threshold_met"
                self._done = True
            elif self._step_count >= self.max_revision_steps:
                termination_reason = "max_revision_steps"
                self._done = True
            else:
                termination_reason = "in_progress"
                self._done = False
        post_scores = self._scores.copy()
        regression_applied = action != self.STOP_ACTION and float(np.mean(realized_gain)) < 0.0
        unnecessary_revision_applied = action != self.STOP_ACTION and bool(np.all(pre_scores >= self.thresholds))
        reward = self._reward(realized_gain, termination_reason, action, pre_scores)
        info = {
            "data_origin": "synthetic_simulation",
            "generator_version": self.config["generator_version"],
            "simulation_seed": self.seed,
            "config_hash": self.config_digest,
            "prompt_id": self._case.prompt_id,
            "prompt_text": self._case.text,
            "prompt_genre": self._case.genre,
            "prompt_difficulty": self._case.difficulty,
            "prompt_split": self._case.split,
            "personality": self._personality,
            "personality_conditioning": self.personality_conditioning,
            "action": action,
            "step": self._step_count,
            "pre_scores": pre_scores.tolist(),
            "post_scores": post_scores.tolist(),
            "expected_gain": expected_gain.tolist(),
            "realized_gain": realized_gain.tolist(),
            "regression_penalty_applied": regression_applied,
            "regression_penalty_amount": float(self.config["reward_parameters"]["regression_penalty"]) if regression_applied else 0.0,
            "unnecessary_revision_penalty_applied": unnecessary_revision_applied,
            "unnecessary_revision_penalty_amount": float(self.config["reward_parameters"]["unnecessary_revision_penalty"]) if unnecessary_revision_applied else 0.0,
            "termination_reason": termination_reason,
        }
        return self._state(), float(reward), self._done, info

    def _state(self) -> np.ndarray:
        if self._scores is None or self._case is None or self._personality is None:
            raise RuntimeError("Call reset before requesting state")
        scores = self._scores / 5.0
        scalar_features = np.array(
            [
                self._step_count / self.max_revision_steps,
                (self.max_revision_steps - self._step_count) / self.max_revision_steps,
            ],
            dtype=np.float64,
        )
        genre_features = self._one_hot(self.genres, self._case.genre)
        difficulty_feature = np.array(
            [float(self.config["difficulty_parameters"][self._case.difficulty]["state_value"])],
            dtype=np.float64,
        )
        personality_features = (
            self._one_hot(self.personalities, self._personality)
            if self.personality_conditioning
            else np.zeros(len(self.personalities), dtype=np.float64)
        )
        action_features = np.zeros(self.action_count, dtype=np.float64)
        if self._previous_action is not None:
            action_features[self._previous_action] = 1.0
        return np.concatenate(
            (scores, scalar_features, genre_features, difficulty_feature, personality_features, action_features)
        )

    def _reward(
        self,
        realized_gain: np.ndarray,
        termination_reason: str,
        action: int,
        pre_scores: np.ndarray,
    ) -> float:
        parameters = self.config["reward_parameters"]
        weights = np.asarray(parameters["dimension_weights"], dtype=np.float64)
        reward = float(np.dot(realized_gain, weights) / weights.sum())
        reward -= float(parameters["step_penalty"])
        if action != self.STOP_ACTION and float(np.mean(realized_gain)) < 0.0:
            reward -= float(parameters["regression_penalty"])
        if action != self.STOP_ACTION and np.all(pre_scores >= self.thresholds):
            reward -= float(parameters["unnecessary_revision_penalty"])
        if termination_reason == "quality_threshold_met":
            reward += float(parameters["threshold_bonus"])
        if self._done:
            assert self._scores is not None
            reward += float(parameters["terminal_quality_weight"]) * float(np.mean(self._scores / 5.0))
        return reward

    def _episode_seed(self, case: PromptCase, personality: str) -> int:
        identity = f"{self.seed}|{case.prompt_id}|{case.genre}|{case.difficulty}|{case.split}|{personality}"
        return int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest()[:8], "big")

    def _require_active_episode(self) -> None:
        if self._scores is None or self._done:
            if self._scores is None:
                raise RuntimeError("Call reset before requesting state or taking a step")
            raise RuntimeError("Episode is complete; call reset before taking another step")

    def _validate_action(self, action: int) -> None:
        if not isinstance(action, (int, np.integer)) or action < 0 or action >= self.action_count:
            raise ValueError(f"Action must be an integer in [0, {self.action_count - 1}]")

    @staticmethod
    def _one_hot(values: tuple[str, ...], selected: str) -> np.ndarray:
        encoded = np.zeros(len(values), dtype=np.float64)
        encoded[values.index(selected)] = 1.0
        return encoded
