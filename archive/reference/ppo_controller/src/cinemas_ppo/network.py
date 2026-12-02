"""Small, deterministic NumPy actor-critic network used by the synthetic PPO experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


Array = np.ndarray


class ActorCritic:
    """A shared two-layer tanh policy/value network with analytic PPO gradients."""

    def __init__(self, input_dim: int, action_dim: int, hidden_sizes: tuple[int, int], seed: int) -> None:
        if input_dim < 1 or action_dim < 2:
            raise ValueError("input_dim must be positive and action_dim must be at least two")
        if len(hidden_sizes) != 2 or any(size < 1 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain exactly two positive sizes")
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        h1, h2 = self.hidden_sizes
        self.params: dict[str, Array] = {
            "W1": self._initial_weights(rng, self.input_dim, h1),
            "b1": np.zeros(h1, dtype=np.float64),
            "W2": self._initial_weights(rng, h1, h2),
            "b2": np.zeros(h2, dtype=np.float64),
            "W_policy": self._initial_weights(rng, h2, self.action_dim),
            "b_policy": np.zeros(self.action_dim, dtype=np.float64),
            "W_value": self._initial_weights(rng, h2, 1),
            "b_value": np.zeros(1, dtype=np.float64),
        }

    @staticmethod
    def _initial_weights(rng: np.random.Generator, fan_in: int, fan_out: int) -> Array:
        return rng.normal(0.0, np.sqrt(1.0 / fan_in), size=(fan_in, fan_out)).astype(np.float64)

    @staticmethod
    def _stable_softmax(logits: Array) -> Array:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(np.clip(shifted, -745.0, 0.0))
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def forward(self, states: Array) -> tuple[Array, Array, dict[str, Array]]:
        """Return policy probabilities, scalar values, and caches for analytic backpropagation."""
        inputs = np.asarray(states, dtype=np.float64)
        if inputs.ndim == 1:
            inputs = inputs[None, :]
        if inputs.ndim != 2 or inputs.shape[1] != self.input_dim:
            raise ValueError(f"states must have shape (batch, {self.input_dim}); got {inputs.shape}")
        if not np.isfinite(inputs).all():
            raise ValueError("states must contain only finite values")
        h1 = np.tanh(inputs @ self.params["W1"] + self.params["b1"])
        h2 = np.tanh(h1 @ self.params["W2"] + self.params["b2"])
        logits = h2 @ self.params["W_policy"] + self.params["b_policy"]
        probs = self._stable_softmax(logits)
        values = (h2 @ self.params["W_value"] + self.params["b_value"]).reshape(-1)
        return probs, values, {"states": inputs, "h1": h1, "h2": h2, "logits": logits}

    def act(self, state: Array, rng: np.random.Generator) -> tuple[int, float, float]:
        """Sample one action and return its log probability and critic value."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        probs, values, _ = self.forward(np.asarray(state, dtype=np.float64))
        action = int(rng.choice(self.action_dim, p=probs[0]))
        return action, float(np.log(np.clip(probs[0, action], 1e-300, 1.0))), float(values[0])

    def loss_and_gradients(
        self,
        states: Array,
        *,
        actions: Array,
        old_logps: Array,
        advantages: Array,
        returns: Array,
        old_values: Array,
        clip_ratio: float,
        value_clip: float,
        entropy_coef: float,
        value_coef: float,
    ) -> tuple[dict[str, float], dict[str, Array]]:
        """Calculate clipped PPO losses and exact gradients for all trainable parameters."""
        coefficients = np.asarray([clip_ratio, value_clip, entropy_coef, value_coef], dtype=np.float64)
        if not np.isfinite(coefficients).all() or not (0.0 < clip_ratio < 1.0 and value_clip >= 0.0 and entropy_coef >= 0.0 and value_coef >= 0.0):
            raise ValueError("PPO coefficients must be finite and non-negative, with clip_ratio in (0, 1)")
        probs, values, cache = self.forward(states)
        count = values.size
        vectors = {
            "actions": np.asarray(actions),
            "old_logps": np.asarray(old_logps, dtype=np.float64),
            "advantages": np.asarray(advantages, dtype=np.float64),
            "returns": np.asarray(returns, dtype=np.float64),
            "old_values": np.asarray(old_values, dtype=np.float64),
        }
        for name, vector in vectors.items():
            if vector.shape != (count,):
                raise ValueError(f"{name} must have shape ({count},); got {vector.shape}")
            if name != "actions" and not np.isfinite(vector).all():
                raise ValueError(f"{name} must contain only finite values")
        action_indices = vectors["actions"]
        if not np.issubdtype(action_indices.dtype, np.integer) or np.any((action_indices < 0) | (action_indices >= self.action_dim)):
            raise ValueError(f"actions must be integer indices in [0, {self.action_dim - 1}]")
        action_indices = action_indices.astype(np.int64, copy=False)
        selected_probs = probs[np.arange(count), action_indices]
        new_logps = np.log(np.clip(selected_probs, 1e-300, 1.0))
        minimum_log_ratio = np.log(np.nextafter(0.0, 1.0))
        maximum_log_ratio = np.log(np.finfo(np.float64).max)
        log_ratio = np.clip(new_logps - vectors["old_logps"], minimum_log_ratio, maximum_log_ratio)
        ratios = np.exp(log_ratio)
        clipped_ratios = np.clip(ratios, 1.0 - clip_ratio, 1.0 + clip_ratio)
        surrogate = ratios * vectors["advantages"]
        clipped_surrogate = clipped_ratios * vectors["advantages"]
        chosen_surrogate = np.minimum(surrogate, clipped_surrogate)
        policy_loss = -float(np.mean(chosen_surrogate))
        use_unclipped_policy = surrogate <= clipped_surrogate
        grad_logp = np.where(use_unclipped_policy, -vectors["advantages"] * ratios / count, 0.0)
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(count), action_indices] = 1.0
        grad_logits = grad_logp[:, None] * (one_hot - probs)

        log_probs = np.log(np.clip(probs, 1e-300, 1.0))
        entropy_each = -np.sum(probs * log_probs, axis=1)
        entropy = float(np.mean(entropy_each))
        # d[-entropy_coef * mean(H)]/dz = entropy_coef * p * (log p + H) / batch.
        grad_logits += (entropy_coef / count) * probs * (log_probs + entropy_each[:, None])

        value_delta = values - vectors["old_values"]
        clipped_values = vectors["old_values"] + np.clip(value_delta, -value_clip, value_clip)
        raw_value_error = values - vectors["returns"]
        clipped_value_error = clipped_values - vectors["returns"]
        raw_value_loss = raw_value_error**2
        clipped_value_loss = clipped_value_error**2
        use_raw_value = raw_value_loss >= clipped_value_loss
        value_loss = 0.5 * float(np.mean(np.maximum(raw_value_loss, clipped_value_loss)))
        grad_values = np.where(use_raw_value, raw_value_error, 0.0)
        inside_value_clip = np.abs(value_delta) <= value_clip
        grad_values = np.where(use_raw_value | inside_value_clip, grad_values, 0.0)
        grad_values *= value_coef / count

        h2 = cache["h2"]
        h1 = cache["h1"]
        grads: dict[str, Array] = {
            "W_policy": h2.T @ grad_logits,
            "b_policy": grad_logits.sum(axis=0),
            "W_value": h2.T @ grad_values[:, None],
            "b_value": np.array([grad_values.sum()], dtype=np.float64),
        }
        grad_h2 = grad_logits @ self.params["W_policy"].T + grad_values[:, None] @ self.params["W_value"].T
        grad_pre_h2 = grad_h2 * (1.0 - h2**2)
        grads["W2"] = h1.T @ grad_pre_h2
        grads["b2"] = grad_pre_h2.sum(axis=0)
        grad_h1 = grad_pre_h2 @ self.params["W2"].T
        grad_pre_h1 = grad_h1 * (1.0 - h1**2)
        grads["W1"] = cache["states"].T @ grad_pre_h1
        grads["b1"] = grad_pre_h1.sum(axis=0)
        total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
        metrics = {
            "total_loss": float(total_loss),
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "approx_kl": float(np.mean(vectors["old_logps"] - new_logps)),
            "clip_fraction": float(np.mean(np.abs(ratios - 1.0) > clip_ratio)),
        }
        if not all(np.isfinite(metric) for metric in metrics.values()) or not all(np.isfinite(grad).all() for grad in grads.values()):
            raise FloatingPointError("Non-finite PPO loss or gradient encountered")
        return metrics, grads

    def save(self, path: Path, metadata: Mapping[str, Any]) -> None:
        """Write parameters and provenance-rich architecture metadata to an NPZ checkpoint."""
        required = {"data_origin", "seed", "config_hash", "generator_version", "training_episodes"}
        missing = required - metadata.keys()
        if missing:
            raise ValueError(f"Checkpoint metadata missing required keys: {sorted(missing)}")
        if metadata["data_origin"] != "synthetic_simulation":
            raise ValueError("Checkpoint metadata must declare data_origin=synthetic_simulation")
        checkpoint_metadata = dict(metadata)
        checkpoint_metadata.update(
            {
                "input_dim": self.input_dim,
                "action_dim": self.action_dim,
                "hidden_sizes": list(self.hidden_sizes),
                "network_seed": self.seed,
            }
        )
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            np.savez_compressed(handle, metadata=np.array(json.dumps(checkpoint_metadata, sort_keys=True)), **self.params)

    @classmethod
    def load(cls, path: Path) -> tuple["ActorCritic", dict[str, Any]]:
        """Restore a checkpoint without using pickle and validate its architecture metadata."""
        with np.load(Path(path), allow_pickle=False) as archive:
            if "metadata" not in archive.files:
                raise ValueError("Checkpoint is missing metadata")
            metadata = json.loads(str(archive["metadata"].item()))
            if not isinstance(metadata, dict):
                raise ValueError("Checkpoint metadata must be a JSON object")
            required = {"input_dim", "action_dim", "hidden_sizes", "network_seed", "data_origin", "seed", "config_hash", "generator_version", "training_episodes"}
            missing = required - metadata.keys()
            if missing:
                raise ValueError(f"Checkpoint metadata missing required keys: {sorted(missing)}")
            if metadata["data_origin"] != "synthetic_simulation":
                raise ValueError("Checkpoint metadata must declare data_origin=synthetic_simulation")

            def positive_int(name: str, minimum: int = 1) -> int:
                value = metadata[name]
                if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                    raise ValueError(f"Checkpoint metadata {name} must be an integer >= {minimum}")
                return value

            input_dim = positive_int("input_dim")
            action_dim = positive_int("action_dim", minimum=2)
            network_seed = positive_int("network_seed", minimum=0)
            positive_int("seed", minimum=0)
            positive_int("training_episodes", minimum=0)
            hidden_sizes = metadata["hidden_sizes"]
            if not isinstance(hidden_sizes, list) or len(hidden_sizes) != 2 or any(
                isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in hidden_sizes
            ):
                raise ValueError("Checkpoint metadata hidden_sizes must be two positive integers")
            if not isinstance(metadata["config_hash"], str) or len(metadata["config_hash"]) != 64:
                raise ValueError("Checkpoint metadata config_hash must be a SHA-256 hex string")
            try:
                int(metadata["config_hash"], 16)
            except ValueError as error:
                raise ValueError("Checkpoint metadata config_hash must be a SHA-256 hex string") from error
            if not isinstance(metadata["generator_version"], str) or not metadata["generator_version"]:
                raise ValueError("Checkpoint metadata generator_version must be a non-empty string")
            network = cls(
                input_dim,
                action_dim,
                tuple(hidden_sizes),
                network_seed,
            )
            for name, parameter in network.params.items():
                if name not in archive.files:
                    raise ValueError(f"Checkpoint is missing parameter {name}")
                restored = np.asarray(archive[name], dtype=np.float64)
                if restored.shape != parameter.shape or not np.isfinite(restored).all():
                    raise ValueError(f"Checkpoint parameter {name} has invalid shape or values")
                network.params[name] = restored.copy()
        return network, metadata
