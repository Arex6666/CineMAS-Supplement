"""Run API-backed production, human-rated policy training, or video task queries."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

from .api import KlingClient, ModelGateway
from .checkpoint import load_checkpoint, save_checkpoint
from .interfaces import DIFFICULTY, GENRES, PERSONALITIES
from .knowledge import KnowledgeIndex
from .settings import load_settings
from .training import create_trainer, update_from_segments
from .workflow import HumanRating, ProductionWorkflow


RELEASE = "code-2"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def positive_integer(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Value must be a positive integer")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CineMAS director policy and production APIs")
    parser.add_argument("--env-file", type=Path, help="Read .env or an explicitly configured .example.env")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-config", help="Check configuration without making API calls")
    query = commands.add_parser("video-status", help="Query an existing Keling video task")
    query.add_argument("--task-id", required=True)
    for name in ("generate", "train"):
        command = commands.add_parser(name)
        command.add_argument("--knowledge-file", type=Path)
        command.add_argument("--genre", choices=GENRES, default="fairy_tale")
        command.add_argument("--difficulty", choices=tuple(DIFFICULTY), default="moderate")
        command.add_argument("--personality", choices=PERSONALITIES, default="analytical")
        command.add_argument("--checkpoint", type=Path)
        if name == "generate":
            command.add_argument("--brief", required=True, type=Path, help="UTF-8 story brief")
            command.add_argument("--controller", choices=("ppo", "feedback"), default="ppo")
            command.add_argument("--with-video", action="store_true", help="Submit the final shots to Keling")
        else:
            command.add_argument("--briefs-dir", required=True, type=Path, help="Directory containing UTF-8 .txt training briefs")
            command.add_argument("--updates", type=positive_integer, default=1)
            command.add_argument("--episodes-per-update", type=positive_integer, default=8)
            command.add_argument("--seed", type=int, default=11)
            command.add_argument("--rater-id", required=True, help="A pseudonymous identifier for the human rater")
    return parser


def _brief(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig").strip()
    if not text:
        raise ValueError("Story brief is empty")
    return text, hashlib.sha256(raw).hexdigest()


def run(args) -> int:
    settings = load_settings(args.env_file, require_openai=args.command not in {"check-config", "video-status"})
    if args.command == "check-config":
        print(json.dumps({"configuration": settings.public_config(),
                          "openai_key_present": bool(settings.openai_api_key),
                          "video_credentials_present": bool(settings.kling_api_key or (settings.kling_access_key and settings.kling_secret_key)),
                          "output_dir": str(settings.output_dir)}, ensure_ascii=False, indent=2))
        return 0
    if args.command == "video-status":
        video = KlingClient(settings)
        try:
            print(json.dumps(video.query(args.task_id), ensure_ascii=False, indent=2))
        finally:
            video.close()
        return 0
    checkpoint_info, trainer = None, None
    if args.checkpoint:
        trainer, checkpoint_info = load_checkpoint(args.checkpoint)
    if args.command == "generate":
        if args.controller == "ppo" and trainer is None:
            raise ValueError("PPO generation requires --checkpoint; use --controller feedback for score-guided revision")
        if args.controller == "feedback" and args.checkpoint:
            raise ValueError("A checkpoint applies only to --controller ppo")
        if args.with_video:
            settings.require_video_credentials()
        brief, brief_sha = _brief(args.brief)
    else:
        if not args.rater_id.strip():
            raise ValueError("A human rater identifier is required")
        files = sorted(args.briefs_dir.glob("*.txt"))
        if not files:
            raise ValueError("No .txt training briefs found")
        briefs = [(_brief(path), path.name) for path in files]
        trainer = trainer or create_trainer(seed=args.seed)
    run_id = "run_" + uuid4().hex
    run_dir = settings.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "release": RELEASE, "run_id": run_id, "command": args.command, "status": "running",
        "configuration": settings.public_config(), "input_checkpoint": checkpoint_info,
        "context": {key: getattr(args, key) for key in ("genre", "difficulty", "personality")},
        "assessment_scope": "production_plan", "knowledge_sha256": None, "outputs": [],
    }
    if trainer is not None:
        manifest["ppo_options"], manifest["seed"] = trainer.options, trainer.seed
    write_json(run_dir / "manifest.json", manifest)
    gateway = ModelGateway(settings)
    try:
        knowledge = KnowledgeIndex(args.knowledge_file, gateway) if args.knowledge_file else None
        manifest["knowledge_sha256"] = knowledge.source_sha256 if knowledge else None
        workflow = ProductionWorkflow(gateway, knowledge)
        context = manifest["context"]
        if args.command == "generate":
            manifest.update({"controller": args.controller, "brief_sha256": brief_sha})
            episode = workflow.run_episode(brief, **context, controller=args.controller, trainer=trainer)
            write_json(run_dir / "production.json", episode.as_dict())
            write_json(run_dir / "evaluation.json", {
                "run_id": run_id, "brief_sha256": brief_sha,
                "checkpoint_sha256": checkpoint_info["sha256"] if checkpoint_info else None,
                "production_sha256": episode.history[-1]["production_sha256"],
                "assessment": episode.assessment.model_dump(), "stop_reason": episode.stop_reason,
            })
            manifest["outputs"].extend(["production.json", "evaluation.json"])
            if args.with_video:
                video, tasks = KlingClient(settings), []
                try:
                    for index, shot in enumerate(episode.production.cinematography.shots):
                        prompt = shot.prompt + "\nLighting: " + shot.lighting + "\nTransition: " + shot.transition
                        task = video.submit(prompt, shot.negative_prompt, f"{run_id}_{index}")
                        tasks.append({"shot_id": shot.shot_id, "task": task})
                        write_json(run_dir / "video_tasks.json", tasks)
                finally:
                    video.close()
                manifest["outputs"].append("video_tasks.json")
        else:
            manifest.update({"updates_requested": args.updates, "episodes_per_update": args.episodes_per_update,
                             "training_briefs": [{"name": name, "sha256": item[1]} for item, name in briefs],
                             "rater_id": args.rater_id, "checkpoint_selection": "final_update"})
            first_update = checkpoint_info["update_number"] if checkpoint_info else 0
            diagnostics = []
            for local_update in range(args.updates):
                update_number = first_update + local_update + 1
                segments, rows = [], []
                for episode_number in range(args.episodes_per_update):
                    (brief, brief_sha), name = briefs[(local_update * args.episodes_per_update + episode_number) % len(briefs)]
                    episode_id = f"u{update_number:04d}_e{episode_number:04d}"

                    def preference_provider(production, assessment, step):
                        review_path = run_dir / "human_review" / f"{episode_id}_s{step:02d}.json"
                        write_json(review_path, {"production": production.model_dump(), "assessment": assessment.model_dump()})
                        print(f"\nReview the current production: {review_path}")
                        while True:
                            try:
                                score = float(input("Human artistic-preference score [1-5]: "))
                                return HumanRating(score, args.rater_id)
                            except ValueError:
                                print("Enter a finite score between 1 and 5.")

                    episode = workflow.run_episode(
                        brief, **context, controller="ppo", trainer=trainer, training=True,
                        preference_provider=preference_provider,
                    )
                    record = {"episode_id": episode_id, "brief_name": name, "brief_sha256": brief_sha, **episode.as_dict()}
                    rows.append(record)
                    write_json(run_dir / "episodes" / f"{episode_id}.json", record)
                    if episode.transitions:
                        segments.append(episode.segment())
                if not segments:
                    raise ValueError("All briefs met the stopping threshold before a policy action; no update was performed")
                metrics = update_from_segments(trainer, segments)
                checkpoint_path = run_dir / "checkpoints" / f"update_{update_number:04d}.npz"
                digest = save_checkpoint(checkpoint_path, trainer, run_id=run_id, update_number=update_number)
                diagnostics.append({"update": update_number, "episodes": len(rows),
                                    "transitions": sum(len(segment["actions"]) for segment in segments),
                                    "checkpoint_sha256": digest, **metrics})
                write_json(run_dir / "learning_diagnostics.json", diagnostics)
                manifest["selected_checkpoint"] = {"path": str(checkpoint_path), "sha256": digest, "update": update_number}
                write_json(run_dir / "manifest.json", manifest)
                print(f"Update {update_number} completed; checkpoint: {checkpoint_path}")
            manifest["outputs"].extend(["episodes", "learning_diagnostics.json", "checkpoints", "human_review"])
        manifest["status"] = "completed"
    except BaseException as error:
        manifest["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, EOFError)) else "failed"
        manifest["error_type"] = type(error).__name__
        raise
    finally:
        write_json(run_dir / "api_calls.json", gateway.calls)
        write_json(run_dir / "manifest.json", manifest)
        gateway.close()
    print(f"Run saved: {run_dir}")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("Run interrupted; completed artifacts are retained.", file=sys.stderr)
        return 130
