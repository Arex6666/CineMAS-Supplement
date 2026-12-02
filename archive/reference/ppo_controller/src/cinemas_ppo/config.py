"""Configuration loading and provenance-safe validation for the supplement."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


QUALITY_DIMENSIONS = (
    "story_structure", "character_development", "thematic_expression", "dialogue_quality",
    "temporal_consistency", "text_video_alignment",
)
GENRES = ("fairy_tale", "science_fiction", "history", "suspense")
DIFFICULTIES = ("easy", "moderate", "hard")
PERSONALITIES = ("analytical", "imaginative", "conservative", "detail_oriented", "risk_taking")
THREE_RATER_CRITERIA = ("narrative_coherence", "character_consistency", "visual_quality", "overall_creativity")
TEN_RATER_CRITERIA = ("theme_consistency", "character_development", "plot_coherence", "creativity")
RATER_SYSTEMS = ("CineMAS", "without_prompt_optimization", "without_PPO_feedback", "OpenAI_o1", "GPT_4o_single_agent")
VIDEO_SYSTEMS = ("CineMAS", "without_PPO_feedback", "Keling_1_6", "Runway_Gen_3_Alpha", "Runway_Gen_3_Alpha_Turbo", "Pika_v4_0_0")
PROTOCOL = {
    "clip_checkpoint": "openai/clip-vit-large-patch14-336",
    "clip_aggregation": "per_generated_video_then_system_repetition_mean",
    "frame_sampling": "16_uniform_frames_per_clip",
    "temporal_method": "mean_adjacent_CLIP_frame_cosine",
    "niqe_preprocessing": "RGB_to_Y_channel_resize_short_side_256",
    "niqe_aggregation": "per_frame_then_video_then_system_repetition_mean",
    "fvd_feature_extractor": "I3D_Kinetics400_logits",
    "fvd_reference_scope": "same_30_prompt_reference_set",
    "frozen_preprocessing_specification": "16_uniform_frames;RGB_to_Y_short_side_256;I3D_Kinetics400_logits",
    "duration_seconds": 5,
    "resolution": "1280x720",
    "frame_rate": 24,
}


def _configuration_error(message: str) -> ValueError:
    return ValueError(f"Invalid configuration: {message}")


def _exact_keys(value: Any, keys: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise _configuration_error(f"{label} must contain exact keys {sorted(keys)}")
    return value


def _finite_sequence(value: Any, length: int, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise _configuration_error(f"{label} must be {length} finite numbers")
    return [_finite_scalar(item, f"{label} entry") for item in value]


def _finite_scalar(value: Any, label: str) -> float:
    """Return a finite JSON number while explicitly excluding bool, an int subclass."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise _configuration_error(f"{label} must be a finite non-boolean number")
    return float(value)


def _integer_scalar(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _configuration_error(f"{label} must be a non-boolean integer")
    return int(value)


def validate_config(config: Mapping[str, Any]) -> None:
    """Validate the exact versioned full/quick synthetic experiment contract."""
    top_keys = {
        "generator_version", "data_origin", "seeds", "genres", "personalities", "quality_dimensions",
        "score_thresholds", "max_revision_steps", "train_prompt_count", "validation_prompt_count",
        "test_prompt_count", "action_effects", "simulator", "genre_parameters", "difficulty_parameters",
        "personality_parameters", "reward_parameters", "participant_parameters", "rater_parameters",
        "video_proxy_parameters", "ppo",
    }
    _exact_keys(config, top_keys, "top-level configuration")
    if config["generator_version"] != "2.1.0" or config["data_origin"] != "synthetic_simulation":
        raise _configuration_error("generator_version/data_origin mismatch")
    if config["quality_dimensions"] != list(QUALITY_DIMENSIONS) or config["genres"] != list(GENRES) or config["personalities"] != list(PERSONALITIES):
        raise _configuration_error("ordered controller categories mismatch")
    thresholds = _finite_sequence(config["score_thresholds"], 6, "score_thresholds")
    if any(value < 1.0 or value > 5.0 for value in thresholds) or _integer_scalar(config["max_revision_steps"], "max_revision_steps") != 6:
        raise _configuration_error("threshold or revision-step range mismatch")
    actions = config["action_effects"]
    if not isinstance(actions, list) or len(actions) != 6:
        raise _configuration_error("exactly six revision actions are required")
    for action, dimension in zip(actions, QUALITY_DIMENSIONS, strict=True):
        _exact_keys(action, {"name", "dimension_gains"}, "action")
        if action["name"] != f"revise_{dimension}":
            raise _configuration_error("ordered action name mismatch")
        _finite_sequence(action["dimension_gains"], 6, "action dimension_gains")
    if set(config["genre_parameters"]) != set(GENRES):
        raise _configuration_error("genre coverage mismatch")
    for genre in GENRES:
        entry = _exact_keys(config["genre_parameters"][genre], {"score_offset", "gain_multiplier"}, f"genre {genre}")
        _finite_sequence(entry["score_offset"], 6, f"genre {genre} score_offset")
        if _finite_scalar(entry["gain_multiplier"], f"genre {genre} gain_multiplier") <= 0:
            raise _configuration_error("genre gain_multiplier must be positive finite")
    if set(config["difficulty_parameters"]) != set(DIFFICULTIES):
        raise _configuration_error("difficulty coverage mismatch")
    for level, state_value in zip(DIFFICULTIES, (0.0, 0.5, 1.0), strict=True):
        entry = _exact_keys(config["difficulty_parameters"][level], {"initial_score_offset", "gain_multiplier", "state_value"}, f"difficulty {level}")
        actual_state = _finite_scalar(entry["state_value"], f"difficulty {level} state_value")
        _finite_scalar(entry["initial_score_offset"], f"difficulty {level} initial_score_offset")
        gain_multiplier = _finite_scalar(entry["gain_multiplier"], f"difficulty {level} gain_multiplier")
        if actual_state != state_value or gain_multiplier <= 0:
            raise _configuration_error("difficulty values mismatch")
    if set(config["personality_parameters"]) != set(PERSONALITIES):
        raise _configuration_error("personality coverage mismatch")
    for personality in PERSONALITIES:
        entry = _exact_keys(config["personality_parameters"][personality], {"score_offset", "gain_multiplier"}, f"personality {personality}")
        _finite_sequence(entry["score_offset"], 6, f"personality {personality} score_offset")
        if _finite_scalar(entry["gain_multiplier"], f"personality {personality} gain_multiplier") <= 0:
            raise _configuration_error("personality gain_multiplier must be positive finite")
    simulator = _exact_keys(config["simulator"], {"initial_score_mean", "initial_score_std", "initial_score_min", "initial_score_max", "transition_noise_std", "diminishing_return_rate", "score_headroom_floor"}, "simulator")
    simulator_values = {key: _finite_scalar(value, f"simulator.{key}") for key, value in simulator.items()}
    if not (1 <= simulator_values["initial_score_min"] < simulator_values["initial_score_max"] <= 5) or simulator_values["initial_score_std"] < 0 or simulator_values["transition_noise_std"] < 0 or simulator_values["diminishing_return_rate"] < 0 or simulator_values["score_headroom_floor"] <= 0:
        raise _configuration_error("simulator numeric ranges mismatch")
    reward = _exact_keys(config["reward_parameters"], {"dimension_weights", "step_penalty", "regression_penalty", "unnecessary_revision_penalty", "threshold_bonus", "terminal_quality_weight"}, "reward_parameters")
    weights = _finite_sequence(reward["dimension_weights"], 6, "reward dimension_weights")
    reward_values = [_finite_scalar(reward[key], f"reward_parameters.{key}") for key in set(reward) - {"dimension_weights"}]
    if any(value <= 0 for value in weights) or any(value < 0 for value in reward_values):
        raise _configuration_error("reward ranges mismatch")
    participant = _exact_keys(config["participant_parameters"], {"synthetic_participant_count", "age_bands", "age_band_probabilities", "gender_categories", "gender_category_probabilities", "personality_assignment", "record_provenance"}, "participant_parameters")
    age = ("18_24", "25_34", "35_44", "45_plus")
    gender = ("woman", "man", "nonbinary_or_self_describe", "prefer_not_to_say")
    if _integer_scalar(participant["synthetic_participant_count"], "synthetic_participant_count") != 30 or participant["age_bands"] != list(age) or participant["gender_categories"] != list(gender):
        raise _configuration_error("participant count/support mismatch")
    for key, length in (("age_band_probabilities", 4), ("gender_category_probabilities", 4)):
        probabilities = _finite_sequence(participant[key], length, key)
        if any(value < 0 for value in probabilities) or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-12):
            raise _configuration_error(f"{key} must be nonnegative and sum to one")
    if participant["personality_assignment"] != "uniform_synthetic" or participant["record_provenance"] != "synthetic_simulation_only":
        raise _configuration_error("participant provenance labels mismatch")
    rater_keys = {"synthetic_rater_count", "three_rater_criteria", "three_rater_ordinal_thresholds", "ten_rater_criteria", "ten_rater_ordinal_thresholds", "system_conditions", "system_effects", "score_noise_std", "scale_min", "scale_max", "record_provenance"}
    rater = _exact_keys(config["rater_parameters"], rater_keys, "rater_parameters")
    if _integer_scalar(rater["synthetic_rater_count"], "synthetic_rater_count") != 3 or rater["three_rater_criteria"] != list(THREE_RATER_CRITERIA) or rater["ten_rater_criteria"] != list(TEN_RATER_CRITERIA) or rater["system_conditions"] != list(RATER_SYSTEMS) or _integer_scalar(rater["scale_min"], "rater scale_min") != 1 or _integer_scalar(rater["scale_max"], "rater scale_max") != 5 or rater["record_provenance"] != "synthetic_simulation_only" or _finite_scalar(rater["score_noise_std"], "rater score_noise_std") < 0:
        raise _configuration_error("rater schema/range mismatch")
    if set(rater["system_effects"]) != set(RATER_SYSTEMS):
        raise _configuration_error("rater system-effect keys/values mismatch")
    for system, value in rater["system_effects"].items():
        _finite_scalar(value, f"rater system effect {system}")
    for criteria, key in ((THREE_RATER_CRITERIA, "three_rater_ordinal_thresholds"), (TEN_RATER_CRITERIA, "ten_rater_ordinal_thresholds")):
        mapping = rater[key]
        if not isinstance(mapping, Mapping) or list(mapping) != list(criteria):
            raise _configuration_error(f"ordered {key} mismatch")
        vectors = []
        for criterion in criteria:
            vector = _finite_sequence(mapping[criterion], 4, f"{key}.{criterion}")
            if vector != sorted(vector) or len(set(vector)) != 4:
                raise _configuration_error("ordinal thresholds must be strictly increasing")
            vectors.append(tuple(vector))
        if len(set(vectors)) != len(vectors):
            raise _configuration_error("criterion-specific ordinal thresholds must differ")
    video = _exact_keys(config["video_proxy_parameters"], {"metric_mode", "implementation_status", "metrics", "system_conditions", "system_effects", "protocol"}, "video_proxy_parameters")
    if video["metric_mode"] != "synthetic_proxy" or video["implementation_status"] != "not_executed_on_video" or video["metrics"] != ["clip_score_proxy", "temporal_consistency_proxy", "fvd_proxy", "niqe_proxy"] or video["system_conditions"] != list(VIDEO_SYSTEMS) or video["protocol"] != PROTOCOL:
        raise _configuration_error("video schema/protocol mismatch")
    if set(video["system_effects"]) != set(VIDEO_SYSTEMS):
        raise _configuration_error("video system-effect keys/values mismatch")
    for system, value in video["system_effects"].items():
        _finite_scalar(value, f"video system effect {system}")
    ppo_keys = {"hidden_sizes", "gamma", "gae_lambda", "clip_ratio", "value_clip", "entropy_coef", "value_coef", "learning_rate", "gradient_clip_norm", "rollout_steps", "update_epochs", "minibatch_size", "training_episodes", "evaluation_episodes"}
    ppo = _exact_keys(config["ppo"], ppo_keys, "ppo")
    seeds = config["seeds"]
    if seeds not in ([11, 29, 47, 71, 101], [11]) or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds) or len(set(seeds)) != len(seeds):
        raise _configuration_error("seed declaration mismatch")
    quick = seeds == [11]
    if config["train_prompt_count"] != 160 or config["validation_prompt_count"] != 40 or config["test_prompt_count"] != (4 if quick else 40) or ppo["training_episodes"] != (40 if quick else 1200) or ppo["evaluation_episodes"] != (20 if quick else 200):
        raise _configuration_error("full/quick count contract mismatch")
    ppo_scalars = {key: _finite_scalar(ppo[key], f"ppo.{key}") for key in ("gamma", "gae_lambda", "clip_ratio", "value_clip", "entropy_coef", "value_coef", "learning_rate", "gradient_clip_norm")}
    ppo_integers = {key: _integer_scalar(ppo[key], f"ppo.{key}") for key in ("rollout_steps", "update_epochs", "minibatch_size", "training_episodes", "evaluation_episodes")}
    if ppo["hidden_sizes"] != [48, 32] or not (0 < ppo_scalars["gamma"] <= 1 and 0 < ppo_scalars["gae_lambda"] <= 1) or ppo_scalars["clip_ratio"] <= 0 or ppo_scalars["value_clip"] <= 0 or ppo_scalars["entropy_coef"] < 0 or ppo_scalars["value_coef"] <= 0 or ppo_scalars["learning_rate"] <= 0 or ppo_scalars["gradient_clip_norm"] <= 0 or any(value <= 0 for value in ppo_integers.values()) or ppo_integers["minibatch_size"] > ppo_integers["rollout_steps"]:
        raise _configuration_error("PPO numeric ranges mismatch")


def config_hash(config: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 digest for semantically equivalent mappings."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    """Load an explicit synthetic-simulation configuration and validate its exact schema."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise _configuration_error("top level must be an object")
    validate_config(config)
    return config
