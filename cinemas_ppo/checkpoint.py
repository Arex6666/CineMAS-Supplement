"""Persist policy, value, optimizer, and random-generator state without pickle."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .interfaces import ACTIONS, QUALITY_DIMENSIONS
from .ppo import PPOTrainer


FORMAT_VERSION = "cinemas-policy-1"
STATE_ENCODING = "quality6-budget2-genre4-difficulty1-personality5-action7-v1"


def checkpoint_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_checkpoint(path: Path, trainer: PPOTrainer, *, run_id: str, update_number: int) -> str:
    metadata = {
        "format": FORMAT_VERSION, "state_encoding": STATE_ENCODING,
        "actions": list(ACTIONS), "quality_dimensions": list(QUALITY_DIMENSIONS),
        "run_id": run_id, "update_number": update_number,
        "input_dim": trainer.network.input_dim, "action_dim": trainer.network.action_dim,
        "hidden_sizes": list(trainer.network.hidden_sizes), "options": trainer.options,
        "seed": trainer.seed, "adam_step": trainer._adam_step,
        "rng_state": trainer.rng.bit_generator.state,
    }
    arrays = {"metadata": np.array(json.dumps(metadata))}
    for prefix, group in (("param", trainer.network.params), ("adam_m", trainer._adam_m), ("adam_v", trainer._adam_v)):
        arrays.update({prefix + "__" + key: value for key, value in group.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)
    return checkpoint_hash(path)


def load_checkpoint(path: Path, *, require_updated: bool = True) -> tuple[PPOTrainer, dict]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        if metadata.get("format") != FORMAT_VERSION or metadata.get("state_encoding") != STATE_ENCODING:
            raise ValueError("Unsupported checkpoint format or state encoding")
        if metadata.get("actions") != list(ACTIONS) or metadata.get("quality_dimensions") != list(QUALITY_DIMENSIONS):
            raise ValueError("Checkpoint state/action definitions do not match this interface")
        if metadata.get("input_dim") != 25 or metadata.get("action_dim") != 7 or metadata.get("hidden_sizes") != [48, 32]:
            raise ValueError("Checkpoint architecture must be 25 -> 48 -> 32 with 7 actions")
        trainer = PPOTrainer(25, 7, (48, 32), metadata["options"], metadata["seed"])
        expected = {"metadata"}
        for prefix, group in (("param", trainer.network.params), ("adam_m", trainer._adam_m), ("adam_v", trainer._adam_v)):
            for name, destination in group.items():
                key = prefix + "__" + name
                expected.add(key)
                source = archive[key]
                if source.shape != destination.shape or not np.isfinite(source).all():
                    raise ValueError("Invalid checkpoint array: " + key)
                if prefix == "adam_v" and np.any(source < 0):
                    raise ValueError("Adam second moments must be nonnegative")
                destination[...] = source
        if set(archive.files) != expected:
            raise ValueError("Unexpected checkpoint fields")
        step = metadata["adam_step"]
        update = metadata["update_number"]
        if type(step) is not int or step < 0 or type(update) is not int or update < 0:
            raise ValueError("Invalid checkpoint update counters")
        if require_updated and (step == 0 or update == 0):
            raise ValueError("PPO inference requires a checkpoint saved after policy updates")
        trainer._adam_step = step
        trainer.rng.bit_generator.state = metadata["rng_state"]
    return trainer, {**metadata, "sha256": checkpoint_hash(path)}
