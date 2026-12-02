"""GAE and PPO updates over caller-supplied on-policy experience."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np

from .network import ActorCritic

Array = np.ndarray


def compute_gae(rewards: Array, values: Array, terminated: Array,
                bootstrap_value: float = 0., gamma: float = .97,
                lam: float = .95) -> tuple[Array, Array]:
    """Compute raw advantages and value targets for a contiguous trajectory segment.

    terminated[t] is 1 only for a genuine terminal state. For a nonterminal
    segment cutoff, supply the final observation's value as bootstrap_value.
    Split trajectories at resets; never propagate advantages across a reset.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    terminated = np.asarray(terminated, dtype=np.float64)
    if rewards.ndim != 1 or rewards.size == 0 or values.shape != rewards.shape or terminated.shape != rewards.shape:
        raise ValueError("rewards, values, and terminated must be nonempty equal-length vectors")
    if not all(np.isfinite(array).all() for array in (rewards, values, terminated)):
        raise ValueError("trajectory arrays must be finite")
    if not np.all((terminated == 0.) | (terminated == 1.)):
        raise ValueError("terminated must contain only 0 or 1")
    if not (np.isfinite(bootstrap_value) and 0. <= gamma <= 1. and 0. <= lam <= 1.):
        raise ValueError("Invalid bootstrap value, gamma, or lambda")
    advantages = np.zeros_like(rewards)
    next_value, next_advantage = float(bootstrap_value), 0.
    for index in range(rewards.size - 1, -1, -1):
        continuation = 1. - terminated[index]
        delta = rewards[index] + gamma * next_value * continuation - values[index]
        next_advantage = delta + gamma * lam * continuation * next_advantage
        advantages[index] = next_advantage
        next_value = values[index]
    return advantages, advantages + values


class PPOTrainer:
    """Own an actor-critic and Adam state; update one fresh rollout at a time.

    Observation construction, action execution, rewards, rollout collection,
    evaluation, and storage belong to the calling application.
    """

    def __init__(self, input_dim: int, action_dim: int, hidden_sizes: tuple[int, int],
                 options: Mapping[str, float | int], seed: int) -> None:
        required = {"gamma", "gae_lambda", "clip_ratio", "value_clip", "entropy_coef",
                    "value_coef", "learning_rate", "gradient_clip_norm", "update_epochs",
                    "minibatch_size", "adam_beta1", "adam_beta2", "adam_epsilon"}
        if set(options) != required:
            raise ValueError(f"options must contain exactly {sorted(required)}")
        self.options = dict(options)
        for name, value in self.options.items():
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        for name in ("minibatch_size", "update_epochs"):
            if not isinstance(self.options[name], (int, np.integer)) or self.options[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("gamma", "gae_lambda"):
            if not 0. <= self.options[name] <= 1.:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not 0. < self.options["clip_ratio"] < 1.:
            raise ValueError("clip_ratio must lie in (0, 1)")
        for name in ("value_clip", "entropy_coef", "value_coef"):
            if self.options[name] < 0.:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("learning_rate", "gradient_clip_norm", "adam_epsilon"):
            if self.options[name] <= 0.:
                raise ValueError(f"{name} must be positive")
        for name in ("adam_beta1", "adam_beta2"):
            if not 0. <= self.options[name] < 1.:
                raise ValueError(f"{name} must lie in [0, 1)")
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.network = ActorCritic(input_dim, action_dim, hidden_sizes, seed=self.seed)
        self._adam_m = {name: np.zeros_like(value) for name, value in self.network.params.items()}
        self._adam_v = {name: np.zeros_like(value) for name, value in self.network.params.items()}
        self._adam_step = 0

    def minibatch_indices(self, size: int) -> Iterator[Array]:
        """Visit every row exactly once in one shuffled epoch, including the remainder."""
        if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("size must be a positive integer")
        permutation = self.rng.permutation(size)
        width = int(self.options["minibatch_size"])
        for offset in range(0, size, width):
            yield permutation[offset:offset + width]

    def _apply_adam(self, gradients: Mapping[str, Array]) -> None:
        norm = float(np.sqrt(sum(float(np.sum(value ** 2)) for value in gradients.values())))
        if not np.isfinite(norm):
            raise FloatingPointError("Non-finite gradient norm")
        scale = min(1., float(self.options["gradient_clip_norm"]) / (norm + 1e-12))
        beta1, beta2 = float(self.options["adam_beta1"]), float(self.options["adam_beta2"])
        self._adam_step += 1
        for name, parameter in self.network.params.items():
            gradient = gradients[name] * scale
            self._adam_m[name] = beta1 * self._adam_m[name] + (1. - beta1) * gradient
            self._adam_v[name] = beta2 * self._adam_v[name] + (1. - beta2) * gradient ** 2
            m_hat = self._adam_m[name] / (1. - beta1 ** self._adam_step)
            v_hat = self._adam_v[name] / (1. - beta2 ** self._adam_step)
            parameter -= self.options["learning_rate"] * m_hat / (np.sqrt(v_hat) + self.options["adam_epsilon"])

    def update(self, batch: Mapping[str, Array]) -> dict[str, float]:
        """Normalize raw advantages once and run clipped PPO epochs on one rollout.

        The caller must supply behavior-policy log probabilities and values saved
        during collection, and collect new experience after this update finishes.
        Input arrays are not modified. Returned metrics are sample-weighted means
        over the optimization minibatches, not evaluation-performance estimates.
        """
        data = self.network.validate_batch(dict(batch))
        raw = data["advantages"]
        data["advantages"] = (raw - raw.mean()) / (raw.std() + 1e-8)
        totals: dict[str, float] = {}
        count = 0
        for _ in range(int(self.options["update_epochs"])):
            for indices in self.minibatch_indices(len(raw)):
                metrics, gradients = self.network.loss_and_gradients(
                    data["states"][indices], actions=data["actions"][indices],
                    old_logps=data["old_logps"][indices], old_values=data["old_values"][indices],
                    advantages=data["advantages"][indices], returns=data["returns"][indices],
                    clip_ratio=float(self.options["clip_ratio"]), value_clip=float(self.options["value_clip"]),
                    entropy_coef=float(self.options["entropy_coef"]), value_coef=float(self.options["value_coef"]))
                self._apply_adam(gradients)
                for name, value in metrics.items():
                    totals[name] = totals.get(name, 0.) + len(indices) * value
                count += len(indices)
        return {name: value / count for name, value in totals.items()}
