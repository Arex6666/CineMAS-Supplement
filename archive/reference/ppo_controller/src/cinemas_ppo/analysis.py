"""Synthetic-only reliability, held-out evaluation, summaries, and figures."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import config_hash
from .environment import PromptCase, RevisionEnvironment
from .network import ActorCritic


PROVENANCE_COLUMNS = ("data_origin", "simulation_seed", "generator_version", "config_hash")
STUDY_SCOPE = "Synthetic Simulation"
ANALYSIS_SEED = 20260901
EVALUATION_SEED = ANALYSIS_SEED  # Backward-compatible fixed analysis/manifest seed.
EVALUATION_SEEDS = (1009, 2003, 3001, 4001, 5003)
_LAST_PLOT_TITLE = ""
_LAST_PLOT_METADATA: dict[str, Any] = {}


def _pyplot():
    """Load the plotting backend only for artifact generation, never for verification-only imports."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as pyplot

    return pyplot


def _integer_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    return int(seed)


def _validate_bootstrap(bootstrap: int, confidence: float) -> tuple[int, float]:
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, (int, np.integer)) or bootstrap < 1:
        raise ValueError("bootstrap must be a positive integer")
    if not np.isfinite(confidence) or not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be finite and strictly between zero and one")
    return int(bootstrap), float(confidence)


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray, seed: int, confidence: float = 0.95, bootstrap: int = 1000
) -> tuple[float, float, float]:
    """Return a mean and deterministic percentile interval from unit resampling."""
    count, confidence = _validate_bootstrap(bootstrap, confidence)
    rng = np.random.default_rng(_integer_seed(seed))
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("values must be a non-empty one-dimensional sequence of finite values")
    samples = rng.integers(0, array.size, size=(count, array.size))
    means = array[samples].mean(axis=1)
    lower, upper = np.quantile(means, [(1.0 - confidence) / 2.0, 1.0 - (1.0 - confidence) / 2.0])
    return float(array.mean()), float(lower), float(upper)


def _ordinal_structure(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return paired units and a fixed normalized ordinal distance matrix."""
    valid_rows = matrix[np.isfinite(matrix).sum(axis=1) >= 2]
    if valid_rows.size == 0:
        raise ValueError("ordinal alpha requires at least one unit with two ratings")
    categories = np.unique(valid_rows[np.isfinite(valid_rows)])
    ranks = np.linspace(0.0, 1.0, categories.size) if categories.size > 1 else np.array([0.0])
    return valid_rows, categories, (ranks[:, None] - ranks[None, :]) ** 2


def _ordinal_alpha_from_units(units: np.ndarray, categories: np.ndarray, distance: np.ndarray) -> float:
    """Krippendorff coincidence alpha; each valid unit contributes m/(m-1) coincidences."""
    coincidence = np.zeros((categories.size, categories.size), dtype=np.float64)
    for row in units:
        values = row[np.isfinite(row)]
        count = values.size
        if count < 2:
            continue
        category_counts = np.array([(values == category).sum() for category in categories], dtype=np.float64)
        coincidence += (np.outer(category_counts, category_counts) - np.diag(category_counts)) / (count - 1.0)
    marginals = coincidence.sum(axis=1)
    total = float(marginals.sum())
    if total < 2.0 or categories.size == 1:
        return 1.0
    observed = float(np.sum(coincidence * distance))
    expected = float(np.sum(np.outer(marginals, marginals) * distance) / (total - 1.0))
    if expected == 0.0:
        return 1.0
    return float(1.0 - observed / expected)


def ordinal_krippendorff_alpha(matrix: np.ndarray, bootstrap: int, seed: int) -> dict[str, float]:
    """Compute ordinal Krippendorff alpha with pairwise missingness and unit bootstrap CI."""
    count, _ = _validate_bootstrap(bootstrap, 0.95)
    _integer_seed(seed)
    ratings = np.asarray(matrix, dtype=np.float64)
    if ratings.ndim != 2 or ratings.shape[0] == 0 or ratings.shape[1] < 2:
        raise ValueError("matrix must be non-empty with at least two rater columns")
    if np.isinf(ratings).any():
        raise ValueError("matrix may contain finite ordinal values and missing NaNs only")
    valid_rows, categories, distance = _ordinal_structure(ratings)
    alpha = _ordinal_alpha_from_units(valid_rows, categories, distance)
    valid_units = int(valid_rows.shape[0])
    rng = np.random.default_rng(int(seed))
    replicates = np.empty(count, dtype=np.float64)
    for index in range(count):
        sampled = valid_rows[rng.integers(0, valid_rows.shape[0], size=valid_rows.shape[0])]
        replicates[index] = _ordinal_alpha_from_units(sampled, categories, distance)
    low, high = np.quantile(replicates, [0.025, 0.975])
    return {"alpha": float(alpha), "ci_low": float(low), "ci_high": float(high), "valid_units": float(valid_units)}


def _require_synthetic_config(config: Mapping[str, Any]) -> None:
    if config.get("data_origin") != "synthetic_simulation":
        raise ValueError("Evaluation is limited to data_origin=synthetic_simulation")
    if not isinstance(config.get("generator_version"), str) or not config["generator_version"]:
        raise ValueError("Evaluation configuration requires generator_version")


def _config_digest(config: Mapping[str, Any]) -> str:
    """Hash only simulation semantics, excluding the optional CLI catalog location."""
    return config_hash({key: value for key, value in config.items() if key not in {"prompt_catalog_path", "training_manifest_path"}})


def _provenance(config: Mapping[str, Any], seed: int) -> dict[str, Any]:
    _require_synthetic_config(config)
    return {
        "data_origin": "synthetic_simulation",
        "simulation_seed": _integer_seed(seed),
        "generator_version": str(config["generator_version"]),
        "config_hash": _config_digest(config),
        "study_scope": STUDY_SCOPE,
    }


def load_prompt_cases(path: Path, config: Mapping[str, Any]) -> list[PromptCase]:
    """Load validated synthetic prompt records without inventing a split."""
    frame = pd.read_csv(Path(path))
    required = {"prompt_id", "prompt_text", "genre", "difficulty", "split", *PROVENANCE_COLUMNS}
    if frame.empty or required - set(frame.columns):
        raise ValueError("Prompt catalog is empty or lacks required provenance and prompt columns")
    expected_hash = _config_digest(config)
    for name, expected in (("data_origin", "synthetic_simulation"), ("generator_version", config["generator_version"]), ("config_hash", expected_hash)):
        if not frame[name].eq(expected).all():
            raise ValueError(f"Prompt catalog has incompatible {name}")
    if frame["prompt_id"].duplicated().any() or frame[["prompt_id", "split"]].isnull().any().any():
        raise ValueError("Prompt catalog contains duplicate or missing prompt identifiers")
    return [
        PromptCase(str(row.prompt_id), str(row.prompt_text), str(row.genre), str(row.difficulty), str(row.split))
        for row in frame.itertuples(index=False)
    ]


def _policy_state(state: np.ndarray, env: RevisionEnvironment, masked: bool) -> np.ndarray:
    observation = np.asarray(state, dtype=np.float64).copy()
    if masked:
        start = 6 + 2 + len(env.genres) + 1
        observation[start : start + len(env.personalities)] = 0.0
    return observation


def _random_action(_: np.ndarray, env: RevisionEnvironment, rng: np.random.Generator, step: int) -> int:
    if step >= 2 and rng.random() < 0.15:
        return env.STOP_ACTION
    return int(rng.integers(0, env.STOP_ACTION))


def _greedy_action(state: np.ndarray, env: RevisionEnvironment, _: np.random.Generator, __: int) -> int:
    scores = state[:6] * 5.0
    if np.all(scores >= env.thresholds):
        return env.STOP_ACTION
    weights = np.asarray(env.config["reward_parameters"]["dimension_weights"], dtype=np.float64)
    gains = [float(np.dot(env.expected_action_gain(action), weights)) for action in range(env.STOP_ACTION)]
    return int(np.argmax(gains))


def _threshold_action(state: np.ndarray, env: RevisionEnvironment, _: np.random.Generator, __: int) -> int:
    scores = state[:6] * 5.0
    deficits = np.maximum(env.thresholds - scores, 0.0) / np.maximum(env.thresholds, 1e-12)
    if float(deficits.max()) == 0.0:
        return env.STOP_ACTION
    dimension = int(np.argmax(deficits))
    gains = [env.expected_action_gain(action)[dimension] for action in range(env.STOP_ACTION)]
    return int(np.argmax(gains))


def _network_action(network: ActorCritic, state: np.ndarray, _: RevisionEnvironment, rng: np.random.Generator, __: int) -> int:
    return int(network.act(state, rng)[0])


def evaluate_policy(
    policy_name: str,
    policy: ActorCritic | Callable[[np.ndarray, RevisionEnvironment, np.random.Generator, int], int],
    cases: Sequence[PromptCase],
    config: Mapping[str, Any],
    seed: int,
    *,
    training_seed: int | None = None,
    replicate_seed: int | None = None,
    policy_rng_seed: int | None = None,
    personality_observation_masked: bool = False,
) -> pd.DataFrame:
    """Evaluate one policy only on explicit held-out cases, retaining every episode."""
    _require_synthetic_config(config)
    evaluation_seed = _integer_seed(seed)
    if not cases or any(case.split != "test" for case in cases):
        raise ValueError("evaluate_policy accepts non-empty held-out test cases only")
    environment = RevisionEnvironment(config, seed=evaluation_seed, personality_conditioning=True)
    action_seed = _integer_seed(policy_rng_seed if policy_rng_seed is not None else evaluation_seed + 100003)
    rng = np.random.default_rng(action_seed)
    chooser: Callable[[np.ndarray, RevisionEnvironment, np.random.Generator, int], int]
    chooser = (lambda state, env, draw_rng, step: _network_action(policy, state, env, draw_rng, step)) if isinstance(policy, ActorCritic) else policy
    rows: list[dict[str, Any]] = []
    episode = 0
    for personality in config["personalities"]:
        for case in cases:
            state = environment.reset(case, str(personality))
            initial_scores = state[:6] * 5.0
            rewards: list[float] = []
            action_history: list[int] = []
            regressions = 0
            done = False
            info: dict[str, Any] = {}
            while not done:
                observed_state = _policy_state(state, environment, personality_observation_masked)
                action = int(chooser(observed_state, environment, rng, len(rewards)))
                state, reward, done, info = environment.step(action)
                rewards.append(float(reward))
                action_history.append(action)
                if bool(info["regression_penalty_applied"]):
                    regressions += 1
            final_scores = np.asarray(info["post_scores"], dtype=np.float64)
            dimension_fields: dict[str, float] = {}
            for dimension, initial, final in zip(
                config["quality_dimensions"], initial_scores, final_scores, strict=True
            ):
                dimension_fields[f"initial_{dimension}"] = float(initial)
                dimension_fields[f"final_{dimension}"] = float(final)
                dimension_fields[f"gain_{dimension}"] = float(final - initial)
            rows.append(
                {
                    **_provenance(config, ANALYSIS_SEED),
                    "policy": policy_name,
                    "training_seed": int(training_seed) if training_seed is not None else None,
                    "evaluation_seed": evaluation_seed,
                    "replicate_seed": int(replicate_seed if replicate_seed is not None else training_seed if training_seed is not None else evaluation_seed),
                    "policy_rng_seed": action_seed,
                    "episode": episode,
                    "prompt_id": case.prompt_id,
                    "prompt_text": case.text,
                    "prompt_genre": case.genre,
                    "prompt_difficulty": case.difficulty,
                    "prompt_split": case.split,
                    "personality": personality,
                    "policy_personality_observation": "masked" if personality_observation_masked else "conditioned",
                    "ablation_scope": "policy_observation_only" if personality_observation_masked else "none",
                    "simulator_personality_dynamics": "enabled",
                    "episode_return": float(sum(rewards)),
                    "success": float(np.all(final_scores >= environment.thresholds)),
                    "final_mean_score": float(final_scores.mean()),
                    "initial_mean_score": float(initial_scores.mean()),
                    "steps": len(rewards),
                    "regressive_revision_count": regressions,
                    "revision_action_count": int(sum(action != environment.STOP_ACTION for action in action_history)),
                    "regression_rate": float(regressions / sum(action != environment.STOP_ACTION for action in action_history)) if any(action != environment.STOP_ACTION for action in action_history) else 0.0,
                    "termination_reason": info["termination_reason"],
                    **dimension_fields,
                }
            )
            episode += 1
    return pd.DataFrame(rows)


def _checkpoint_mapping(checkpoint_paths: Mapping[int, Path] | Sequence[Path], config: Mapping[str, Any]) -> dict[int, Path]:
    expected = {_integer_seed(seed) for seed in config["seeds"]}
    if isinstance(checkpoint_paths, Mapping):
        mapping = {_integer_seed(seed): Path(path) for seed, path in checkpoint_paths.items()}
    else:
        mapping: dict[int, Path] = {}
        for raw_path in checkpoint_paths:
            path = Path(raw_path)
            _, metadata = ActorCritic.load(path)
            seed = _integer_seed(metadata["seed"])
            if seed in mapping:
                raise ValueError(f"Duplicate checkpoint training seed: {seed}")
            mapping[seed] = path
    if set(mapping) != expected:
        raise ValueError(f"Checkpoint seeds must exactly match declared seeds; expected {sorted(expected)}, got {sorted(mapping)}")
    if len(set(map(str, mapping.values()))) != len(mapping):
        raise ValueError("Duplicate checkpoint path supplied")
    return dict(sorted(mapping.items()))


def _load_valid_checkpoint(path: Path, seed: int, config: Mapping[str, Any], environment: RevisionEnvironment) -> ActorCritic:
    if not Path(path).is_file():
        raise ValueError(f"Missing checkpoint for training seed {seed}: {path}")
    network, metadata = ActorCritic.load(path)
    expected = {
        "data_origin": "synthetic_simulation",
        "seed": seed,
        "config_hash": _config_digest(config),
        "generator_version": config["generator_version"],
        "input_dim": environment.state_dim,
        "action_dim": environment.action_count,
        "hidden_sizes": list(config["ppo"]["hidden_sizes"]),
        "network_seed": seed,
        "study_scope": STUDY_SCOPE,
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"Checkpoint {path} has mismatched {field}")
    if not isinstance(metadata.get("training_episodes"), int) or metadata["training_episodes"] < 1:
        raise ValueError(f"Checkpoint {path} has non-positive training_episodes")
    return network


def _validate_training_manifest(manifest: Mapping[str, Any], mapping: Mapping[int, Path], config: Mapping[str, Any]) -> None:
    expected_seeds = [int(seed) for seed in config["seeds"]]
    expected_top = {"data_origin": "synthetic_simulation", "simulation_seed": ANALYSIS_SEED, "generator_version": config["generator_version"], "config_hash": _config_digest(config), "study_scope": STUDY_SCOPE}
    if set(manifest) != {*expected_top, "seeds", "evaluation_seeds", "training_episodes", "checkpoints"}:
        raise ValueError("Training manifest has missing or extra top-level fields")
    for key, value in expected_top.items():
        if manifest.get(key) != value:
            raise ValueError(f"Training manifest has mismatched {key}")
    episodes = manifest.get("training_episodes")
    if not isinstance(episodes, int) or episodes < 1 or manifest.get("seeds") != expected_seeds or manifest.get("evaluation_seeds") != list(EVALUATION_SEEDS[: len(expected_seeds)]):
        raise ValueError("Training manifest has invalid declared seeds, evaluation seeds, or training_episodes")
    entries = manifest.get("checkpoints")
    if not isinstance(entries, dict) or set(entries) != {str(seed) for seed in expected_seeds}:
        raise ValueError("Training manifest must have exactly one entry per declared seed")
    for seed, path in mapping.items():
        entry = entries[str(seed)]
        expected_entry = {**expected_top, "simulation_seed": seed, "filename": Path(path).name, "training_seed": seed, "network_seed": seed, "training_episodes": episodes}
        if not isinstance(entry, dict) or set(entry) != set(expected_entry) or any(entry.get(key) != value for key, value in expected_entry.items()):
            raise ValueError(f"Training manifest has invalid checkpoint entry for seed {seed}")
        _, metadata = ActorCritic.load(path)
        for key in ("data_origin", "generator_version", "config_hash", "study_scope", "network_seed", "training_episodes"):
            if metadata.get(key) != entry.get(key):
                raise ValueError(f"Training manifest/checkpoint mismatch for seed {seed}: {key}")
        if metadata.get("seed") != seed or entry.get("training_seed") != seed:
            raise ValueError(f"Training manifest/checkpoint mismatch for seed {seed}: training_seed")


def _summarize(raw: pd.DataFrame, config: Mapping[str, Any]) -> pd.DataFrame:
    metrics = (
        "episode_return", "success", "final_mean_score", "steps", "regression_rate",
        *(f"gain_{dimension}" for dimension in config["quality_dimensions"]),
    )
    rows: list[dict[str, Any]] = []
    expected_seeds = [int(seed) for seed in config["seeds"]]
    for policy, policy_group in raw.groupby("policy", sort=True):
        if sorted(policy_group["replicate_seed"].astype(int).unique().tolist()) != sorted(expected_seeds):
            raise ValueError(f"Policy {policy} does not retain every declared replicate seed")
        seed_groups = [(int(seed), group) for seed, group in policy_group.groupby("replicate_seed", sort=True)]
        observed_eval = [int(group["evaluation_seed"].iloc[0]) for _, group in seed_groups]
        if observed_eval != list(EVALUATION_SEEDS[: len(expected_seeds)]):
            raise ValueError("Headline summary requires declared paired evaluation seeds")
        episode_counts = {len(group) for _, group in seed_groups}
        record = {**_provenance(config, ANALYSIS_SEED), "policy": policy, "n_seeds": len(seed_groups), "n_episodes_per_seed": int(next(iter(episode_counts))) if len(episode_counts) == 1 else np.nan, "seed_episode_counts": json.dumps([int(len(group)) for _, group in seed_groups]), "replicate_seeds": json.dumps([seed for seed, _ in seed_groups]), "evaluation_seeds": json.dumps(observed_eval)}
        for index, metric in enumerate(metrics):
            values = np.asarray([group[metric].mean() for _, group in seed_groups], dtype=np.float64)
            mean, low, high = bootstrap_mean_ci(values, seed=ANALYSIS_SEED + index, bootstrap=1000)
            output_metric = metric[5:] + "_gain" if metric.startswith("gain_") else metric
            record[f"{output_metric}_mean"] = mean
            record[f"{output_metric}_sd"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
            record[f"{output_metric}_ci_low"] = low
            record[f"{output_metric}_ci_high"] = high
            record[f"seed_{output_metric}_means"] = json.dumps([float(value) for value in values])
        rows.append(record)
    return pd.DataFrame(rows)


def evaluate_all(checkpoint_paths: Mapping[int, Path] | Sequence[Path], config: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate validated PPO checkpoints and all prescribed baselines for every declared seed."""
    _require_synthetic_config(config)
    mapping = _checkpoint_mapping(checkpoint_paths, config)
    for training_seed, path in mapping.items():
        check_environment = RevisionEnvironment(config, seed=training_seed, personality_conditioning=True)
        _load_valid_checkpoint(path, training_seed, config, check_environment)
    manifest_path = config.get("training_manifest_path")
    if manifest_path:
        _validate_training_manifest(json.loads(Path(manifest_path).read_text(encoding="utf-8")), mapping, config)
    catalog = Path(config.get("prompt_catalog_path", Path(__file__).parents[2] / "data" / "synthetic_preview" / "prompt_catalog.csv"))
    cases = [case for case in load_prompt_cases(catalog, config) if case.split == "test"]
    if not cases:
        raise ValueError("Prompt catalog has no held-out test prompts")
    pieces: list[pd.DataFrame] = []
    ablation: list[pd.DataFrame] = []
    for replicate_index, (training_seed, path) in enumerate(mapping.items()):
        evaluation_seed = EVALUATION_SEEDS[replicate_index]
        environment = RevisionEnvironment(config, seed=training_seed, personality_conditioning=True)
        trained = _load_valid_checkpoint(path, training_seed, config, environment)
        untrained = ActorCritic(environment.state_dim, environment.action_count, tuple(config["ppo"]["hidden_sizes"]), seed=training_seed)
        evaluations: tuple[tuple[str, Any], ...] = (("ppo", trained), ("random", _random_action), ("greedy", _greedy_action), ("threshold_only", _threshold_action), ("untrained_ppo", untrained))
        for policy_index, (name, policy) in enumerate(evaluations):
            policy_training_seed = training_seed if name in {"ppo", "untrained_ppo"} else None
            pieces.append(evaluate_policy(name, policy, cases, config, evaluation_seed, training_seed=policy_training_seed, replicate_seed=training_seed, policy_rng_seed=evaluation_seed * 100 + policy_index))
        ablation.append(evaluate_policy("ppo", trained, cases, config, evaluation_seed, training_seed=training_seed, replicate_seed=training_seed, policy_rng_seed=evaluation_seed * 100, personality_observation_masked=False))
        ablation.append(evaluate_policy("ppo", trained, cases, config, evaluation_seed, training_seed=training_seed, replicate_seed=training_seed, policy_rng_seed=evaluation_seed * 100, personality_observation_masked=True))
    raw = pd.concat(pieces, ignore_index=True)
    raw.attrs["personality_ablation"] = pd.concat(ablation, ignore_index=True)
    return raw, _summarize(raw, config)


def _rating_criteria(config: Mapping[str, Any], design: str) -> tuple[str, ...]:
    key = "three_rater_criteria" if design == "three_rater_complete" else "ten_rater_criteria"
    return tuple(config["rater_parameters"][key])


def _validate_reliability_frame(ratings: pd.DataFrame, config: Mapping[str, Any], design: str, unit_column: str) -> None:
    criteria = _rating_criteria(config, design)
    required = {unit_column, "rater_slot", "rating_stage", "consensus_replaced", *criteria, *PROVENANCE_COLUMNS}
    if ratings.empty or required - set(ratings.columns):
        raise ValueError(f"{design} ratings are empty or lack required columns")
    expected = {"data_origin": "synthetic_simulation", "generator_version": config["generator_version"], "config_hash": _config_digest(config)}
    for column, value in expected.items():
        if not ratings[column].eq(value).all():
            raise ValueError(f"{design} ratings have invalid {column}")
    if ratings["simulation_seed"].nunique() != 1 or not pd.api.types.is_integer_dtype(ratings["simulation_seed"]):
        raise ValueError(f"{design} ratings require one integer simulation_seed")
    for criterion in criteria:
        if not pd.api.types.is_integer_dtype(ratings[criterion]) or not ratings[criterion].isin([1, 2, 3, 4, 5]).all():
            raise ValueError(f"{design} ratings must be integer ordinal ratings in 1..5")
    if not ratings["rating_stage"].eq("pre_consensus_independent").all():
        raise ValueError(f"{design} ratings have invalid rating_stage")
    if not ratings["consensus_replaced"].eq(False).all():
        raise ValueError(f"{design} ratings cannot replace independent ratings with consensus")
    if ratings.duplicated([unit_column, "rater_slot"]).any():
        raise ValueError(f"{design} ratings contain duplicate unit/rater records")
    expected_slots = {f"synthetic_rater_slot_{index:02d}" for index in range(1, 4 if design == "three_rater_complete" else 11)}
    if set(ratings["rater_slot"]) != expected_slots:
        raise ValueError(f"{design} ratings have invalid rater slots")
    coverage = ratings.groupby(unit_column)["rater_slot"].nunique()
    required_count = 3
    if not coverage.eq(required_count).all():
        raise ValueError(f"{design} ratings have invalid incomplete coverage")
    if design == "three_rater_complete":
        units = sorted(ratings[unit_column].unique().tolist())
        expected_grid = {(unit, slot) for unit in units for slot in expected_slots}
        actual_grid = set(map(tuple, ratings[[unit_column, "rater_slot"]].to_numpy()))
        if actual_grid != expected_grid:
            raise ValueError("three_rater_complete ratings do not form the complete grid")


def _validate_ten_rater_assignment(assignment: pd.DataFrame, ratings: pd.DataFrame, config: Mapping[str, Any]) -> None:
    required = {"story_id", "output_id", "system", "rater_slot", "assigned", *PROVENANCE_COLUMNS}
    if assignment.empty or required - set(assignment.columns):
        raise ValueError("ten-rater assignment is empty or lacks required columns")
    for column, value in (("data_origin", "synthetic_simulation"), ("generator_version", config["generator_version"]), ("config_hash", _config_digest(config))):
        if not assignment[column].eq(value).all():
            raise ValueError(f"ten-rater assignment has invalid {column}")
    if assignment["simulation_seed"].nunique() != 1 or not pd.api.types.is_integer_dtype(assignment["simulation_seed"]):
        raise ValueError("ten-rater assignment requires one integer simulation_seed")
    for column in PROVENANCE_COLUMNS:
        if assignment[column].iloc[0] != ratings[column].iloc[0]:
            raise ValueError(f"ten-rater cross-frame provenance mismatch: {column}")
    if assignment.duplicated(["story_id", "system", "rater_slot"]).any() or not assignment["assigned"].isin([True, False]).all():
        raise ValueError("ten-rater assignment has invalid uniqueness or assigned values")
    slots = {f"synthetic_rater_slot_{index:02d}" for index in range(1, 11)}
    systems = set(config["rater_parameters"]["system_conditions"])
    if set(assignment["system"]) != systems or set(assignment["rater_slot"]) != slots or not assignment.groupby(["story_id", "system"])["rater_slot"].nunique().eq(10).all():
        raise ValueError("ten-rater assignment has invalid rater coverage")
    if not assignment.groupby(["story_id", "system"])["assigned"].sum().eq(3).all():
        raise ValueError("ten-rater assignment must assign exactly three raters per output")
    declared = set(map(tuple, assignment.loc[assignment["assigned"], ["story_id", "output_id", "system", "rater_slot"]].to_numpy()))
    observed = set(map(tuple, ratings[["story_id", "output_id", "system", "rater_slot"]].to_numpy()))
    if declared != observed:
        raise ValueError("ten-rater assignment does not match raw-rating incomplete coverage")


def reliability_summary(config: Mapping[str, Any], data_dir: Path, seed: int) -> pd.DataFrame:
    """Analyze raw ordinal three- and ten-rater frames per dimension, preserving missing cells."""
    _require_synthetic_config(config)
    data_dir = Path(data_dir)
    records: list[dict[str, Any]] = []
    for design, filename, unit_column in (("three_rater_complete", "three_rater_ratings.csv", "artifact_id"), ("ten_rater_balanced_incomplete", "ten_rater_ratings.csv", "output_id")):
        ratings = pd.read_csv(data_dir / filename)
        _validate_reliability_frame(ratings, config, design, unit_column)
        if design == "ten_rater_balanced_incomplete":
            _validate_ten_rater_assignment(pd.read_csv(data_dir / "ten_rater_assignment_matrix.csv"), ratings, config)
        raw_seed = int(ratings["simulation_seed"].iloc[0])
        for dimension in _rating_criteria(config, design):
            matrix = ratings.pivot(index=unit_column, columns="rater_slot", values=dimension).to_numpy(dtype=np.float64)
            result = ordinal_krippendorff_alpha(matrix, bootstrap=500, seed=int(seed) + len(records))
            records.append({**_provenance(config, raw_seed), "rating_design": design, "design": design, "unit_column": unit_column, "dimension": dimension, **result})
    return pd.DataFrame(records)


def _save_plot(title: str, output_path: Path, pyplot: Any) -> None:
    global _LAST_PLOT_TITLE
    _LAST_PLOT_TITLE = title
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pyplot.title(title)
    pyplot.tight_layout()
    pyplot.savefig(target, dpi=160)
    pyplot.close()


def last_plot_title() -> str:
    """Return the title most recently rendered by a supplement figure writer."""
    return _LAST_PLOT_TITLE


def last_plot_metadata() -> dict[str, Any]:
    """Return observable aggregation metadata for the most recently rendered figure."""
    return dict(_LAST_PLOT_METADATA)


def write_learning_curve(logs: pd.DataFrame | Sequence[Mapping[str, Any]], output_path: Path) -> None:
    frame = pd.DataFrame(logs)
    if frame.empty or not {"episode", "episode_return"} <= set(frame.columns):
        raise ValueError("Learning curve requires non-empty episode and episode_return records")
    if "training_seed" not in frame:
        raise ValueError("Learning curve requires training_seed to avoid connecting independent runs")
    grouped = frame.groupby("episode")["episode_return"]
    means, deviations = grouped.mean(), grouped.std().fillna(0.0)
    pyplot = _pyplot()
    pyplot.figure(figsize=(7, 4))
    pyplot.plot(means.index, means.values, color="#2a6f97", linewidth=1.5, label="mean across seeds")
    pyplot.fill_between(means.index, means - deviations, means + deviations, color="#2a6f97", alpha=0.18, label="±1 SD across seeds")
    pyplot.xlabel("Training episode")
    pyplot.ylabel("Episode return")
    pyplot.legend()
    _LAST_PLOT_METADATA.clear()
    _LAST_PLOT_METADATA.update({"aggregation_unit": "training_seed", "series": "episode_mean_across_seeds", "uncertainty": "sd_across_training_seeds"})
    _save_plot("Synthetic Simulation: PPO Learning Curve (Across-Seed Mean ± SD)", output_path, pyplot)


def write_policy_comparison(summary: pd.DataFrame, output_path: Path) -> None:
    if not isinstance(summary, pd.DataFrame) or summary.empty or "policy" not in summary:
        raise ValueError("Policy comparison requires a non-empty summary with policy labels")
    metric = "episode_return_mean" if "episode_return_mean" in summary else "mean_episode_return"
    if metric not in summary:
        raise ValueError("Policy comparison requires episode return means")
    means = summary.groupby("policy", sort=True)[metric].mean()
    error_column = "episode_return_sd" if "episode_return_sd" in summary else None
    errors = summary.groupby("policy", sort=True)[error_column].mean() if error_column else np.zeros(len(means))
    pyplot = _pyplot()
    pyplot.figure(figsize=(7, 4))
    pyplot.bar(means.index, means.values, yerr=errors, capsize=4, color="#4c956c")
    pyplot.xlabel("Policy")
    pyplot.ylabel("Mean episode return (seed-level mean ± SD)")
    pyplot.xticks(rotation=20, ha="right")
    _LAST_PLOT_METADATA.clear()
    _LAST_PLOT_METADATA.update({"aggregation_unit": "replicate_seed", "uncertainty_unit": "replicate_seed", "error_bars": "seed_level_sd"})
    _save_plot("Synthetic Simulation: Held-out Policy Comparison (Seed-Level Aggregation)", output_path, pyplot)


def write_overview(path: Path, config: Mapping[str, Any], raw: pd.DataFrame, summary: pd.DataFrame) -> None:
    payload = {**_provenance(config, ANALYSIS_SEED), "record_type": "synthetic_data_overview", "evaluation_episode_count": int(len(raw)), "policy_summary_row_count": int(len(summary)), "policies": sorted(raw["policy"].unique().tolist()), "declared_training_seeds": [int(seed) for seed in config["seeds"]], "declared_evaluation_seeds": list(EVALUATION_SEEDS), "policy_rng_seed_scheme": "evaluation_seed_times_100_plus_policy_index"}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
