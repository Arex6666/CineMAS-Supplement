"""Build PPO updates from freshly collected contiguous trajectory segments."""

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np

from .ppo import PPOTrainer, compute_gae


def create_trainer(seed: int = 11, config_path: Path | None = None) -> PPOTrainer:
    path = config_path or Path(__file__).resolve().parents[1] / "training_parameters.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    return PPOTrainer(
        input_dim=config["model"]["input_dim"], action_dim=config["model"]["action_dim"],
        hidden_sizes=tuple(config["model"]["hidden_sizes"]), options=config["ppo"], seed=seed,
    )


def update_from_segments(trainer: PPOTrainer, segments: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if len(segments) == 0:
        raise ValueError("At least one trajectory segment is required")
    required = {"states", "actions", "rewards", "old_logps", "old_values", "terminated", "bootstrap_value"}
    pieces = []
    for segment in segments:
        if set(segment) != required:
            raise ValueError(f"Segment must contain exactly {sorted(required)}")
        advantages, returns = compute_gae(
            segment["rewards"], segment["old_values"], segment["terminated"],
            bootstrap_value=segment["bootstrap_value"], gamma=trainer.options["gamma"],
            lam=trainer.options["gae_lambda"],
        )
        pieces.append(trainer.network.validate_batch({
            "states": np.asarray(segment["states"]), "actions": np.asarray(segment["actions"]),
            "old_logps": np.asarray(segment["old_logps"]), "old_values": np.asarray(segment["old_values"]),
            "advantages": advantages, "returns": returns,
        }))
    batch = {name: np.concatenate([piece[name] for piece in pieces], axis=0) for name in pieces[0]}
    return trainer.update(batch)
