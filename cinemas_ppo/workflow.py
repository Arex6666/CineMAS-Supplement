"""Knowledge-informed production and director-controlled revision episodes."""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from .api import ModelGateway
from .interfaces import ACTIONS, QUALITY_DIMENSIONS, STOP_ACTION, encode_state, overall_reward, script_reward
from .knowledge import KnowledgeIndex
from .ppo import PPOTrainer
from .schemas import (
    CharacterDesigns, Cinematography, DirectorAssessment, Production,
    Script, Storyboard, validate_links,
)


@dataclass(frozen=True)
class HumanRating:
    score: float
    rater_id: str

    def __post_init__(self):
        if not np.isfinite(self.score) or not 1. <= self.score <= 5. or not self.rater_id.strip():
            raise ValueError("Human preference requires a 1-to-5 score and a rater ID")


@dataclass
class Episode:
    production: Production
    assessment: DirectorAssessment
    transitions: list[dict]
    history: list[dict]
    stop_reason: str

    def segment(self) -> dict:
        if not self.transitions or any(row["reward"] is None for row in self.transitions):
            raise ValueError("A training segment requires scored transitions")
        mapping = {"states": "state", "actions": "action", "rewards": "reward",
                   "old_logps": "old_logp", "old_values": "old_value", "terminated": "terminated"}
        return {**{key: [row[source] for row in self.transitions] for key, source in mapping.items()},
                "bootstrap_value": 0.0}

    def as_dict(self) -> dict:
        return {
            "production": self.production.model_dump(), "assessment": self.assessment.model_dump(),
            "transitions": self.transitions, "history": self.history, "stop_reason": self.stop_reason,
        }


def script_score(assessment: DirectorAssessment) -> float:
    return script_reward(assessment.format_score, assessment.style_score, assessment.content_score)


def script_accepted(assessment: DirectorAssessment) -> bool:
    """Apply the manuscript's narrative gates and strict aggregate > 4.0 rule."""
    thresholds = (4.0, 3.8, 3.5, 4.0)
    return script_score(assessment) > 4.0 and all(
        score >= threshold for score, threshold in zip(assessment.quality_scores()[:4], thresholds)
    )


class ProductionWorkflow:
    def __init__(self, gateway: ModelGateway, knowledge: KnowledgeIndex | None = None):
        self.gateway = gateway
        self.settings = gateway.settings
        self.knowledge = knowledge

    def _references(self, query: str) -> list[dict]:
        return self.knowledge.retrieve(query, self.settings.knowledge_top_k) if self.knowledge else []

    def _assemble(self, context: dict, script: Script, characters: CharacterDesigns | None = None) -> Production:
        payload = {**context, "script": script.model_dump()}
        if characters is None:
            characters = self.gateway.generate(
                "character_designer", payload, CharacterDesigns, lambda value: validate_links(value, script),
            )
        payload["characters"] = characters.model_dump()
        storyboard = self.gateway.generate(
            "storyboard_artist", payload, Storyboard, lambda value: validate_links(value, script),
        )
        payload["storyboard"] = storyboard.model_dump()
        cinematography = self.gateway.generate(
            "cinematographer", payload, Cinematography, lambda value: validate_links(value, script, storyboard),
        )
        return Production(script=script, characters=characters, storyboard=storyboard, cinematography=cinematography)

    def _assess(self, context: dict, production: Production) -> DirectorAssessment:
        return self.gateway.generate(
            "director", {**context, "production": production.model_dump()}, DirectorAssessment,
        )

    def run_episode(
        self, brief: str, *, genre: str, difficulty: str, personality: str,
        controller: str = "ppo", trainer: PPOTrainer | None = None,
        training: bool = False,
        preference_provider: Callable[[Production, DirectorAssessment, int], HumanRating] | None = None,
    ) -> Episode:
        if controller not in {"ppo", "feedback"} or (controller == "ppo" and trainer is None):
            raise ValueError("Choose feedback or supply a PPO policy")
        if training and (controller != "ppo" or preference_provider is None):
            raise ValueError("Policy training requires PPO and a human-preference provider")
        if not brief.strip():
            raise ValueError("A nonempty story brief is required")
        budget = self.settings.max_revision_rounds
        encode_state([1.] * 6, 0, budget, genre, difficulty, personality)
        context = {"brief": brief, "genre": genre, "difficulty": difficulty, "personality": personality}
        references = self._references(brief)
        script = self.gateway.generate("screenwriter", {**context, "knowledge": references}, Script)
        production = self._assemble(context, script)
        assessment = self._assess(context, production)
        transitions, history = [], []
        previous_action = None

        def snapshot(round_number: int, refs: list[dict]) -> dict:
            document = production.model_dump()
            digest = hashlib.sha256(json.dumps(document, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            return {"revision_round": round_number, "production": document,
                    "production_sha256": digest, "assessment": assessment.model_dump(),
                    "script_score": script_score(assessment), "knowledge_ids": [item["id"] for item in refs]}

        history.append(snapshot(0, references))
        stop_reason = "script_quality" if script_accepted(assessment) else "revision_budget"
        for step in range(budget):
            if script_accepted(assessment):
                break
            state = encode_state(assessment.quality_scores(), step, budget, genre, difficulty, personality, previous_action)
            if controller == "ppo":
                if training:
                    action, logp, value = trainer.network.act(state, trainer.rng)
                else:
                    probabilities, values, _ = trainer.network.forward(state[None, :])
                    action = int(np.argmax(probabilities[0]))
                    logp, value = float(np.log(probabilities[0, action])), float(values[0])
            else:
                action = int(np.argmin(assessment.quality_scores()))
                logp, value = None, None
            action = int(action)
            references = []
            if action != STOP_ACTION:
                references = self._references(production.script.model_dump_json() + "\n" + ACTIONS[action])
                revision = {**context, "revision_action": ACTIONS[action], "feedback": assessment.feedback,
                            "previous_assessment": assessment.model_dump(), "previous_production": production.model_dump(),
                            "knowledge": references}
                if action < 4:
                    script = self.gateway.generate("screenwriter", revision, Script)
                    production = self._assemble(revision, script)
                else:
                    production = self._assemble(revision, production.script, production.characters)
                assessment = self._assess(context, production)
            if action == STOP_ACTION:
                stop_reason = "policy_stop"
            elif script_accepted(assessment):
                stop_reason = "script_quality"
            else:
                stop_reason = "revision_budget"
            terminated = action == STOP_ACTION or script_accepted(assessment) or step + 1 == budget
            next_state = encode_state(assessment.quality_scores(), step + 1, budget, genre, difficulty, personality, action)
            reward, components = None, None
            if training:
                human = preference_provider(production, assessment, step + 1)
                if not isinstance(human, HumanRating):
                    raise ValueError("preference_provider must return HumanRating")
                technical = (float(np.mean(assessment.quality_scores())) - 1.) / 4.
                preference = (human.score - 1.) / 4.
                reward = overall_reward(technical, preference)
                components = {"technical_quality": technical, "human_preference": preference,
                              "human_score_1_to_5": human.score, "rater_id": human.rater_id,
                              "assessment_scope": assessment.assessment_scope}
            history.append(snapshot(step + 1, references))
            transitions.append({
                "step": step, "state": state.tolist(), "action": action, "action_name": ACTIONS[action],
                "reward": reward, "reward_components": components, "next_state": next_state.tolist(),
                "terminated": bool(terminated), "old_logp": logp, "old_value": value,
                "before_sha256": history[-2]["production_sha256"], "after_sha256": history[-1]["production_sha256"],
            })
            previous_action = action
            if terminated:
                break
        return Episode(production, assessment, transitions, history, stop_reason)
