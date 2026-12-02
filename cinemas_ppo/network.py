"""NumPy actor-critic network and analytic clipped-PPO gradients."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


class ActorCritic:
    """Two shared tanh layers, a categorical policy, and a scalar value head."""

    def __init__(self, input_dim: int, action_dim: int,
                 hidden_sizes: tuple[int, int], seed: int) -> None:
        sizes = (input_dim, action_dim, *hidden_sizes)
        if len(hidden_sizes) != 2 or any(
            isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 1
            for size in sizes
        ) or action_dim < 2:
            raise ValueError("Use a positive input dimension, two positive hidden sizes, and at least two actions")
        self.input_dim, self.action_dim = int(input_dim), int(action_dim)
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        h1, h2 = self.hidden_sizes
        self.params = {}
        for name, fan_in, fan_out in (
            ("1", self.input_dim, h1), ("2", h1, h2),
            ("_policy", h2, self.action_dim), ("_value", h2, 1),
        ):
            self.params["W" + name] = rng.normal(0., np.sqrt(1. / fan_in), (fan_in, fan_out))
            self.params["b" + name] = np.zeros(fan_out, dtype=np.float64)

    def _states(self, states: Array) -> Array:
        inputs = np.asarray(states, dtype=np.float64)
        if inputs.ndim == 1:
            inputs = inputs[None, :]
        if inputs.ndim != 2 or inputs.shape[0] == 0 or inputs.shape[1] != self.input_dim:
            raise ValueError(f"states must have nonempty shape (batch, {self.input_dim})")
        if not np.isfinite(inputs).all():
            raise ValueError("states must contain finite numbers")
        return inputs

    def forward(self, states: Array) -> tuple[Array, Array, dict[str, Array]]:
        """Return policy probabilities, values, and backpropagation intermediates."""
        inputs = self._states(states)
        h1 = np.tanh(inputs @ self.params["W1"] + self.params["b1"])
        h2 = np.tanh(h1 @ self.params["W2"] + self.params["b2"])
        logits = h2 @ self.params["W_policy"] + self.params["b_policy"]
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(np.clip(shifted, -745., 0.))
        probs = exponentials / exponentials.sum(axis=1, keepdims=True)
        values = (h2 @ self.params["W_value"] + self.params["b_value"]).reshape(-1)
        if not np.isfinite(probs).all() or not np.isfinite(values).all():
            raise FloatingPointError("Non-finite network output")
        return probs, values, {"states": inputs, "h1": h1, "h2": h2}

    def act(self, state: Array, rng: np.random.Generator) -> tuple[int, float, float]:
        """Sample one categorical action, retaining its behavior-policy log probability."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        probs, values, _ = self.forward(state)
        if probs.shape[0] != 1:
            raise ValueError("act accepts exactly one observation")
        action = int(rng.choice(self.action_dim, p=probs[0]))
        return action, float(np.log(max(probs[0, action], 1e-300))), float(values[0])

    def validate_batch(self, batch: dict[str, Array]) -> dict[str, Array]:
        """Check every input before an optimizer is allowed to change parameters."""
        required = {"states", "actions", "old_logps", "old_values", "advantages", "returns"}
        if set(batch) != required:
            raise ValueError(f"batch must contain exactly {sorted(required)}")
        states = self._states(batch["states"])
        size = states.shape[0]
        checked = {"states": states}
        for name in required - {"states"}:
            vector = np.asarray(batch[name])
            if vector.shape != (size,):
                raise ValueError(f"{name} must have shape ({size},)")
            if name == "actions":
                if not np.issubdtype(vector.dtype, np.integer) or np.any((vector < 0) | (vector >= self.action_dim)):
                    raise ValueError("actions must be integer indices within the policy action space")
                vector = vector.astype(np.int64, copy=False)
            else:
                vector = np.asarray(vector, dtype=np.float64)
                if not np.isfinite(vector).all():
                    raise ValueError(f"{name} must contain finite numbers")
                if name == "old_logps" and np.any(vector > 0.):
                    raise ValueError("categorical log probabilities cannot be positive")
            checked[name] = vector
        return checked

    def loss_and_gradients(self, states: Array, *, actions: Array, old_logps: Array,
                           advantages: Array, returns: Array, old_values: Array,
                           clip_ratio: float, value_clip: float, entropy_coef: float,
                           value_coef: float) -> tuple[dict[str, float], dict[str, Array]]:
        """Clipped policy/value losses, entropy regularization, and exact derivatives."""
        coefficients = np.asarray([clip_ratio, value_clip, entropy_coef, value_coef], dtype=np.float64)
        if not np.isfinite(coefficients).all() or not (
            0. < clip_ratio < 1. and value_clip >= 0. and entropy_coef >= 0. and value_coef >= 0.
        ):
            raise ValueError("Invalid loss coefficients")
        batch = self.validate_batch(dict(states=states, actions=actions, old_logps=old_logps,
                                        advantages=advantages, returns=returns, old_values=old_values))
        probs, values, cache = self.forward(batch["states"])
        count = len(values)
        actions = batch["actions"]
        logps = np.log(np.clip(probs[np.arange(count), actions], 1e-300, 1.))
        ratios = np.exp(np.clip(logps - batch["old_logps"], -700., 700.))
        clipped_ratios = np.clip(ratios, 1. - clip_ratio, 1. + clip_ratio)
        surrogate = ratios * batch["advantages"]
        clipped_surrogate = clipped_ratios * batch["advantages"]
        policy_loss = -float(np.mean(np.minimum(surrogate, clipped_surrogate)))
        grad_logp = np.where(surrogate <= clipped_surrogate, -batch["advantages"] * ratios / count, 0.)
        selected = np.zeros_like(probs)
        selected[np.arange(count), actions] = 1.
        grad_logits = grad_logp[:, None] * (selected - probs)

        all_logps = np.log(np.clip(probs, 1e-300, 1.))
        entropy_each = -np.sum(probs * all_logps, axis=1)
        entropy = float(np.mean(entropy_each))
        grad_logits += entropy_coef / count * probs * (all_logps + entropy_each[:, None])

        value_delta = values - batch["old_values"]
        clipped_values = batch["old_values"] + np.clip(value_delta, -value_clip, value_clip)
        raw_error = values - batch["returns"]
        clipped_error = clipped_values - batch["returns"]
        use_raw = raw_error ** 2 >= clipped_error ** 2
        value_loss = .5 * float(np.mean(np.maximum(raw_error ** 2, clipped_error ** 2)))
        grad_values = np.where(use_raw, raw_error,
                               np.where(np.abs(value_delta) < value_clip, clipped_error, 0.))
        grad_values *= value_coef / count

        h1, h2 = cache["h1"], cache["h2"]
        gradients = {
            "W_policy": h2.T @ grad_logits, "b_policy": grad_logits.sum(axis=0),
            "W_value": h2.T @ grad_values[:, None], "b_value": np.array([grad_values.sum()]),
        }
        dh2 = (grad_logits @ self.params["W_policy"].T
               + grad_values[:, None] @ self.params["W_value"].T) * (1. - h2 ** 2)
        gradients["W2"], gradients["b2"] = h1.T @ dh2, dh2.sum(axis=0)
        dh1 = (dh2 @ self.params["W2"].T) * (1. - h1 ** 2)
        gradients["W1"], gradients["b1"] = cache["states"].T @ dh1, dh1.sum(axis=0)
        metrics = dict(total_loss=policy_loss + value_coef * value_loss - entropy_coef * entropy,
                       policy_loss=policy_loss, value_loss=value_loss, entropy=entropy,
                       approx_kl=float(np.mean(batch["old_logps"] - logps)),
                       clip_fraction=float(np.mean(np.abs(ratios - 1.) > clip_ratio)))
        if not all(np.isfinite(value) for value in metrics.values()) or not all(
            np.isfinite(gradient).all() for gradient in gradients.values()
        ):
            raise FloatingPointError("Non-finite PPO loss or gradient")
        return metrics, gradients
