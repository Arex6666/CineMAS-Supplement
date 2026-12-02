"""Train one retained synthetic PPO checkpoint for each declared seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cinemas_ppo.analysis import ANALYSIS_SEED, EVALUATION_SEEDS, STUDY_SCOPE, load_prompt_cases, write_learning_curve
from cinemas_ppo.config import config_hash, load_config
from cinemas_ppo.ppo import PPOTrainer


def _seeds(values: list[int] | None, config: dict) -> list[int]:
    selected = [int(seed) for seed in (values if values is not None else config["seeds"])]
    declared = [int(seed) for seed in config["seeds"]]
    if selected != declared:
        raise ValueError("Canonical training requires all declared seeds in configured order")
    return selected


def run(config_path: Path, output_dir: Path, checkpoint_dir: Path, prompt_catalog: Path, episodes: int | None, seeds: list[int] | None) -> pd.DataFrame:
    config = load_config(config_path)
    requested_seeds = _seeds(seeds, config)
    total_episodes = int(config["ppo"]["training_episodes"] if episodes is None else episodes)
    if total_episodes < 1:
        raise ValueError("episodes must be positive")
    cases = [case for case in load_prompt_cases(prompt_catalog, config) if case.split == "train"]
    if not cases:
        raise ValueError("Prompt catalog has no training prompts")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logs: list[dict] = []
    manifest_entries: dict[str, dict] = {}
    for seed in requested_seeds:
        trainer = PPOTrainer(config, seed=seed, personality_conditioning=True)
        seed_logs = trainer.train(cases, config["personalities"], episodes=total_episodes)
        for record in seed_logs:
            record.update({"training_seed": seed, "study_scope": STUDY_SCOPE})
        logs.extend(seed_logs)
        checkpoint_path = checkpoint_dir / f"ppo_seed_{seed}.npz"
        trainer.network.save(
            checkpoint_path,
            {
                "data_origin": "synthetic_simulation",
                "seed": seed,
                "config_hash": config_hash(config),
                "generator_version": config["generator_version"],
                "training_episodes": total_episodes,
                "study_scope": STUDY_SCOPE,
            },
        )
        manifest_entries[str(seed)] = {"data_origin": "synthetic_simulation", "simulation_seed": seed, "generator_version": config["generator_version"], "config_hash": config_hash(config), "study_scope": STUDY_SCOPE, "filename": checkpoint_path.name, "training_seed": seed, "network_seed": seed, "training_episodes": total_episodes}
    frame = pd.DataFrame(logs)
    if frame.empty or set(requested_seeds) != set(frame["training_seed"].astype(int)):
        raise RuntimeError("Training output is incomplete")
    frame.to_csv(output_dir / "training_log.csv", index=False)
    (output_dir / "training_run_manifest.json").write_text(
        json.dumps({"data_origin": "synthetic_simulation", "simulation_seed": ANALYSIS_SEED, "study_scope": STUDY_SCOPE, "generator_version": config["generator_version"], "config_hash": config_hash(config), "seeds": requested_seeds, "evaluation_seeds": list(EVALUATION_SEEDS[: len(requested_seeds)]), "training_episodes": total_episodes, "checkpoints": manifest_entries}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_learning_curve(frame, output_dir / "learning_curve.png")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Train synthetic PPO checkpoints; no real participant or video data are used.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--prompt-catalog", type=Path, default=ROOT / "data" / "synthetic_preview" / "prompt_catalog.csv")
    parser.add_argument("--episodes", type=int, default=None, help="Optional reduced synthetic episode count; default keeps config value.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Must exactly match all declared seeds; canonical artifacts cannot omit runs.")
    args = parser.parse_args()
    run(args.config, args.output_dir, args.checkpoint_dir, args.prompt_catalog, args.episodes, args.seeds)


if __name__ == "__main__":
    main()
