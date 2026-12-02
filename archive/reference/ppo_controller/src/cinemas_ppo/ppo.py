"""Clipped PPO training for the deterministic synthetic revision environment."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .config import config_hash
from .environment import PromptCase, RevisionEnvironment
from .network import ActorCritic


Array = np.ndarray


def compute_gae(
    rewards: Array,
    values: Array,
    dones: Array,
    bootstrap_value: float,
    gamma: float,
    lam: float,
) -> tuple[Array, Array]:
    """Compute terminal-mask-aware generalized advantages and value returns."""
    reward_array = np.asarray(rewards, dtype=np.float64)
    value_array = np.asarray(values, dtype=np.float64)
    done_array = np.asarray(dones, dtype=np.float64)
    if reward_array.ndim != 1 or value_array.shape != reward_array.shape or done_array.shape != reward_array.shape:
        raise ValueError("rewards, values, and dones must be one-dimensional arrays with identical shapes")
    if reward_array.size == 0:
        raise ValueError("GAE requires at least one transition")
    if not np.isfinite(reward_array).all() or not np.isfinite(value_array).all() or not np.isfinite(done_array).all():
        raise ValueError("GAE inputs must be finite")
    if not np.all((done_array == 0.0) | (done_array == 1.0)):
        raise ValueError("dones must contain only 0.0 or 1.0")
    if not (0.0 <= gamma <= 1.0 and 0.0 <= lam <= 1.0 and np.isfinite(bootstrap_value)):
        raise ValueError("gamma, lam, and bootstrap_value must be finite with gamma and lam in [0, 1]")
    advantages = np.zeros_like(reward_array)
    next_advantage = 0.0
    next_value = float(bootstrap_value)
    for index in range(reward_array.size - 1, -1, -1):
        nonterminal = 1.0 - done_array[index]
        delta = reward_array[index] + gamma * next_value * nonterminal - value_array[index]
        next_advantage = delta + gamma * lam * nonterminal * next_advantage
        advantages[index] = next_advantage
        next_value = value_array[index]
    return advantages, advantages + value_array


class PPOTrainer:
    """Owns deterministic rollout collection, Adam state, and clipped PPO updates."""

    def __init__(self, config: Mapping[str, Any], seed: int, personality_conditioning: bool = True) -> None:
        if config.get("data_origin") != "synthetic_simulation":
            raise ValueError("PPOTrainer accepts synthetic_simulation configuration only")
        self.config = dict(config)
        self.seed = int(seed)
        self.config_hash = config_hash(config)
        self.rng = np.random.default_rng(self.seed)
        self.environment = RevisionEnvironment(config, seed=self.seed, personality_conditioning=personality_conditioning)
        options = config["ppo"]
        required = {"hidden_sizes", "gamma", "gae_lambda", "clip_ratio", "value_clip", "entropy_coef", "value_coef", "learning_rate", "gradient_clip_norm", "rollout_steps", "update_epochs", "minibatch_size"}
        missing = required - options.keys()
        if missing:
            raise ValueError(f"PPO configuration missing keys: {sorted(missing)}")
        self.options = dict(options)
        self.network = ActorCritic(self.environment.state_dim, self.environment.action_count, tuple(options["hidden_sizes"]), seed=self.seed)
        self._adam_m = {name: np.zeros_like(value) for name, value in self.network.params.items()}
        self._adam_v = {name: np.zeros_like(value) for name, value in self.network.params.items()}
        self._adam_step = 0

    def _validate_batch(self, batch: Mapping[str, Array]) -> dict[str, Array]:
        required = {"states", "actions", "old_logps", "advantages", "returns", "old_values"}
        missing = required - batch.keys()
        if missing:
            raise ValueError(f"Training batch missing keys: {sorted(missing)}")
        states = np.asarray(batch["states"], dtype=np.float64)
        if states.ndim != 2 or states.shape[0] == 0 or states.shape[1] != self.network.input_dim:
            raise ValueError(f"states must have shape (batch, {self.network.input_dim}) with nonzero batch")
        validated = {"states": states}
        for name in required - {"states"}:
            validated[name] = np.asarray(batch[name])
        return validated

    def _apply_adam(self, gradients: Mapping[str, Array]) -> None:
        norm = float(np.sqrt(sum(float(np.sum(gradient**2)) for gradient in gradients.values())))
        if not np.isfinite(norm):
            raise FloatingPointError("Gradient norm is non-finite")
        maximum = float(self.options["gradient_clip_norm"])
        scale = min(1.0, maximum / (norm + 1e-12))
        self._adam_step += 1
        learning_rate = float(self.options["learning_rate"])
        for name, gradient in gradients.items():
            clipped = gradient * scale
            self._adam_m[name] = 0.9 * self._adam_m[name] + 0.1 * clipped
            self._adam_v[name] = 0.999 * self._adam_v[name] + 0.001 * clipped**2
            m_hat = self._adam_m[name] / (1.0 - 0.9**self._adam_step)
            v_hat = self._adam_v[name] / (1.0 - 0.999**self._adam_step)
            self.network.params[name] -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)

    def update(self, batch: Mapping[str, Array]) -> dict[str, float]:
        """Run deterministic shuffled PPO minibatch epochs and return mean loss metrics."""
        data = self._validate_batch(batch)
        size = data["states"].shape[0]
        minibatch_size = min(int(self.options["minibatch_size"]), size)
        if minibatch_size < 1 or int(self.options["update_epochs"]) < 1:
            raise ValueError("minibatch_size and update_epochs must be positive")
        epoch_metrics: list[dict[str, float]] = []
        for _ in range(int(self.options["update_epochs"])):
            for indices in (self.rng.permutation(size)[offset : offset + minibatch_size] for offset in range(0, size, minibatch_size)):
                metrics, gradients = self.network.loss_and_gradients(
                    data["states"][indices],
                    actions=data["actions"][indices],
                    old_logps=data["old_logps"][indices],
                    advantages=data["advantages"][indices],
                    returns=data["returns"][indices],
                    old_values=data["old_values"][indices],
                    clip_ratio=float(self.options["clip_ratio"]),
                    value_clip=float(self.options["value_clip"]),
                    entropy_coef=float(self.options["entropy_coef"]),
                    value_coef=float(self.options["value_coef"]),
                )
                self._apply_adam(gradients)
                epoch_metrics.append(metrics)
        return {key: float(np.mean([item[key] for item in epoch_metrics])) for key in epoch_metrics[0]}

    def collect_rollout(
        self, prompt_cases: Sequence[PromptCase], personalities: Sequence[str], episodes: int
    ) -> tuple[dict[str, Array], list[dict[str, float]]]:
        """Collect complete real environment episodes and normalize GAE once over the rollout."""
        if episodes < 1 or not prompt_cases or not personalities:
            raise ValueError("episodes, prompt_cases, and personalities must be non-empty")
        transitions: dict[str, list[Any]] = {key: [] for key in ("states", "actions", "old_logps", "advantages", "returns", "old_values")}
        logs: list[dict[str, float]] = []
        gamma, lam = float(self.options["gamma"]), float(self.options["gae_lambda"])
        for episode_index in range(episodes):
            case = prompt_cases[episode_index % len(prompt_cases)]
            personality = personalities[episode_index % len(personalities)]
            state = self.environment.reset(case, personality)
            states: list[Array] = []
            actions: list[int] = []
            logps: list[float] = []
            values: list[float] = []
            rewards: list[float] = []
            dones: list[float] = []
            info: dict[str, Any] = {}
            done = False
            while not done:
                action, logp, value = self.network.act(state, self.rng)
                next_state, reward, done, info = self.environment.step(action)
                states.append(state)
                actions.append(action)
                logps.append(logp)
                values.append(value)
                rewards.append(reward)
                dones.append(float(done))
                state = next_state
            advantages, returns = compute_gae(np.asarray(rewards), np.asarray(values), np.asarray(dones), 0.0, gamma, lam)
            transitions["states"].extend(states)
            transitions["actions"].extend(actions)
            transitions["old_logps"].extend(logps)
            transitions["advantages"].extend(advantages)
            transitions["returns"].extend(returns)
            transitions["old_values"].extend(values)
            final_scores = np.asarray(info["post_scores"], dtype=np.float64)
            logs.append(
                {
                    "data_origin": "synthetic_simulation",
                    "simulation_seed": float(self.seed),
                    "generator_version": str(self.config["generator_version"]),
                    "config_hash": self.config_hash,
                    "episode": float(episode_index),
                    "episode_return": float(np.sum(rewards)),
                    "final_mean_score": float(np.mean(final_scores)),
                    "success": float(info["termination_reason"] == "quality_threshold_met"),
                    "steps": float(len(rewards)),
                }
            )
        raw_advantages = np.asarray(transitions["advantages"], dtype=np.float64)
        normalized_advantages = (raw_advantages - raw_advantages.mean()) / (raw_advantages.std() + 1e-8)
        batch = {
            "states": np.asarray(transitions["states"], dtype=np.float64),
            "actions": np.asarray(transitions["actions"], dtype=np.int64),
            "old_logps": np.asarray(transitions["old_logps"], dtype=np.float64),
            "advantages": normalized_advantages,
            "returns": np.asarray(transitions["returns"], dtype=np.float64),
            "old_values": np.asarray(transitions["old_values"], dtype=np.float64),
        }
        return batch, logs

    def train(
        self, prompt_cases: Sequence[PromptCase], personalities: Sequence[str], episodes: int
    ) -> list[dict[str, Any]]:
        """Collect and update on all requested synthetic episodes, preserving every outcome in logs."""
        batch, logs = self.collect_rollout(prompt_cases, personalities, episodes)
        rollout_steps = int(self.options["rollout_steps"])
        if rollout_steps < 1:
            raise ValueError("rollout_steps must be positive")
        metric_sets: list[dict[str, float]] = []
        for offset in range(0, batch["states"].shape[0], rollout_steps):
            indices = slice(offset, offset + rollout_steps)
            metric_sets.append(self.update({name: values[indices] for name, values in batch.items()}))
        metrics = {name: float(np.mean([item[name] for item in metric_sets])) for name in metric_sets[0]}
        for log in logs:
            log.update(metrics)
        return logs
