"""Exercise configuration, API request contracts, revision routing, and persistence."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import httpx
import jwt
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cinemas_ppo.api import KlingClient, ModelGateway
from cinemas_ppo.checkpoint import load_checkpoint, save_checkpoint
from cinemas_ppo.cli import build_parser, run
from cinemas_ppo.knowledge import KnowledgeIndex
from cinemas_ppo.schemas import DirectorAssessment, Script
from cinemas_ppo.settings import PACKAGE_ROOT, Settings, load_settings
from cinemas_ppo.training import create_trainer, update_from_segments
from cinemas_ppo.workflow import HumanRating, ProductionWorkflow, script_accepted


def artifacts(score=3.):
    return {
        "Script": {
            "title": "A Journey", "synopsis": "A character pursues a goal.",
            "characters": [{"character_id": "c1", "name": "Alex", "motivation": "Find home", "arc": "Learn to cooperate"}],
            "scenes": [{"scene_id": f"s{i}", "act": i, "location": "Forest", "action": "Continue the journey",
                        "character_ids": ["c1"], "dialogue": [{"character_id": "c1", "line": "Let us go."}]} for i in (1, 2, 3)],
        },
        "CharacterDesigns": {"designs": [{"character_id": "c1", "appearance": "Short hair", "costume": "Blue coat",
                                          "visual_style": "Watercolor", "emotion": "Hopeful"}]},
        "Storyboard": {"shots": [{"shot_id": f"t{i}", "scene_id": f"s{i}", "character_ids": ["c1"],
                                   "composition": "Medium shot", "camera": "Slow pan", "action": "Walking", "continuity": "Same coat"} for i in (1, 2, 3)]},
        "Cinematography": {"shots": [{"shot_id": f"t{i}", "prompt": "A person walks through a forest.",
                                       "negative_prompt": "Blur", "lighting": "Daylight", "transition": "Cut"} for i in (1, 2, 3)]},
        "DirectorAssessment": {
            "assessment_scope": "production_plan", "story_structure": score, "character_development": score,
            "thematic_expression": score, "dialogue_quality": score, "temporal_consistency": score,
            "text_video_alignment": score, "format_score": score, "style_score": score, "content_score": score,
            "feedback": ["Clarify character motivation."],
        },
    }


class RecordingTransport(httpx.BaseTransport):
    def __init__(self, score=3.):
        self.requests = []
        self.payloads = artifacts(score)
        self.invalid_first_script = False
        self.fail_status = None

    def handle_request(self, request):
        body = json.loads(request.content) if request.content else None
        self.requests.append((request, body))
        if self.fail_status:
            return httpx.Response(self.fail_status, json={"error": {"message": "request rejected"}})
        if request.url.path.endswith("/embeddings"):
            vectors = [[1., 0.] if "structure" in text.lower() else [0., 1.] for text in body["input"]]
            return httpx.Response(200, json={"object": "list", "model": body["model"],
                "data": [{"object": "embedding", "index": i, "embedding": value} for i, value in enumerate(vectors)],
                "usage": {"prompt_tokens": 2, "total_tokens": 2}})
        if "/videos/text2video" in request.url.path:
            task = {"task_id": "task-1", "task_status": "submitted"}
            if request.method == "GET":
                task.update({"task_status": "succeed", "task_result": {"videos": [{"id": "v1", "url": "https://media.example.org/film.mp4"}]}})
            return httpx.Response(200, json={"code": 0, "data": task})
        schema = body["response_format"]["json_schema"]["name"]
        payload = json.loads(json.dumps(self.payloads[schema]))
        if schema == "Script" and self.invalid_first_script:
            self.invalid_first_script = False
            payload["scenes"][0]["dialogue"][0]["character_id"] = "missing"
        response = {"id": "chat-contract", "object": "chat.completion", "created": 0,
                    "model": body["model"], "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(payload)}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}
        return httpx.Response(200, json=response, headers={"x-request-id": "request-contract"})


@pytest.fixture
def gateway():
    transport = RecordingTransport()
    value = ModelGateway(Settings(openai_api_key="unit-test-key", max_retries=0), http_client=httpx.Client(transport=transport))
    yield value, transport
    value.close()


def context():
    return {"genre": "fairy_tale", "difficulty": "moderate", "personality": "analytical"}


def policy_for_action(action):
    trainer = create_trainer()
    for value in trainer.network.params.values():
        value.fill(0.)
    trainer.network.params["b_policy"][action] = 50.
    return trainer


def test_file_credentials_used_in_actual_request_and_process_precedence(tmp_path):
    path = tmp_path / ".example.env"
    path.write_text("OPENAI_API_KEY=file-key\nOPENAI_MODEL=gpt-4o-2024-08-06\n", encoding="utf-8")
    settings = load_settings(path, environ={"OPENAI_API_KEY": "process-key"})
    transport = RecordingTransport()
    gateway = ModelGateway(settings, http_client=httpx.Client(transport=transport))
    try:
        gateway.generate("screenwriter", {"brief": "Journey"}, Script)
    finally:
        gateway.close()
    request, body = transport.requests[0]
    assert request.headers["authorization"] == "Bearer process-key"
    assert body["model"] == "gpt-4o-2024-08-06"
    assert body["temperature"] == .7
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "process-key" not in repr(settings) + json.dumps(settings.public_config())
    assert load_settings(path, environ={}).openai_api_key == "file-key"


def test_credentials_preserve_literal_characters(tmp_path):
    path = tmp_path / ".env"
    path.write_text("OPENAI_API_KEY=literal-${NOT_A_VARIABLE}\n", encoding="utf-8")
    assert load_settings(path, environ={}).openai_api_key == "literal-${NOT_A_VARIABLE}"


@pytest.mark.parametrize("line", ["OPENAI_API_KEY=", "MAX_REVISION_ROUNDS=4", "CREATIVE_TEMPERATURE=nan",
                                     "API_MAX_RETRIES=0.5", "OPENAI_BASE_URL=http://api.example.org",
                                     "OPENAI_BASE_URL=https://user:secret@example.org/v1", "KLING_DURATION_SECONDS=7"])
def test_invalid_configuration_rejected(tmp_path, line):
    path = tmp_path / ".env"
    path.write_text("OPENAI_API_KEY=unit-test-key\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(path, environ={})


def test_outputs_cannot_enter_supplement(tmp_path):
    path = tmp_path / ".env"
    path.write_text(f"OPENAI_API_KEY=unit-test-key\nOUTPUT_DIR={PACKAGE_ROOT / 'results'}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        load_settings(path, environ={})


def test_structured_repair_uses_api_and_bounds_attempts(gateway):
    model, transport = gateway
    transport.invalid_first_script = True
    script = model.generate("screenwriter", {"brief": "Journey"}, Script)
    assert len(script.scenes) == 3
    assert len(transport.requests) == 2
    assert "validation errors" in transport.requests[-1][1]["messages"][-1]["content"]
    assert model.calls[-1]["repair_attempt"] == 1
    transport.payloads["Script"]["scenes"][0]["character_ids"] = ["missing"]
    with pytest.raises(RuntimeError, match="repair budget"):
        model.generate("screenwriter", {"brief": "Journey"}, Script)
    assert len(transport.requests) == 4


def test_api_error_has_no_secret(gateway):
    model, transport = gateway
    transport.fail_status = 401
    with pytest.raises(RuntimeError) as error:
        model.generate("screenwriter", {"brief": "Journey"}, Script)
    assert "unit-test-key" not in str(error.value)
    assert "401" in str(error.value)


def test_retrieval_calls_embedding_model_and_selects_top_entry(tmp_path, gateway):
    model, transport = gateway
    path = tmp_path / "knowledge.json"
    path.write_text(json.dumps([
        {"id": "k1", "dimension": "story_structure", "text": "Story structure principle"},
        {"id": "k2", "dimension": "dialogue_authenticity", "text": "Dialogue principle"},
    ]), encoding="utf-8")
    index = KnowledgeIndex(path, model)
    found = index.retrieve("Improve structure", 1)
    assert [entry["id"] for entry in found] == ["k1"]
    assert found[0]["similarity"] == pytest.approx(1.)
    assert len(transport.requests) == 2


def test_five_roles_temperatures_three_rounds_and_entity_checks(gateway):
    model, transport = gateway
    episode = ProductionWorkflow(model).run_episode("Journey", **context(), controller="feedback")
    assert len(episode.transitions) == 3
    assert len(episode.history) == 4
    assert episode.stop_reason == "revision_budget"
    assert set(call["role"] for call in model.calls) == {"screenwriter", "character_designer", "storyboard_artist", "cinematographer", "director"}
    assert all(call["temperature"] == (.2 if call["role"] == "director" else .7) for call in model.calls)
    assert all(row["reward"] is None for row in episode.transitions)
    assert episode.transitions[-1]["terminated"]
    transport.payloads["Storyboard"]["shots"].reverse()
    with pytest.raises(RuntimeError, match="validation failed"):
        ProductionWorkflow(model).run_episode("Journey", **context(), controller="feedback")


def test_early_acceptance_and_narrative_gates(gateway):
    model, transport = gateway
    transport.payloads["DirectorAssessment"] = artifacts(4.5)["DirectorAssessment"]
    episode = ProductionWorkflow(model).run_episode("Journey", **context(), controller="feedback")
    assert episode.stop_reason == "script_quality" and not episode.transitions
    assert len(transport.requests) == 5
    assessment = episode.assessment.model_copy(update={"character_development": 3.7})
    assert not script_accepted(assessment)
    assert not script_accepted(DirectorAssessment(**artifacts(4.)["DirectorAssessment"]))


@pytest.mark.parametrize("action,expected_role_calls", [(0, 20), (4, 14), (5, 14), (6, 5)])
def test_ppo_actions_execute_roles_and_collect_human_weighted_transitions(gateway, action, expected_role_calls):
    model, transport = gateway
    trainer = policy_for_action(action)
    episode = ProductionWorkflow(model).run_episode(
        "Journey", **context(), trainer=trainer, training=True,
        preference_provider=lambda *_: HumanRating(4., "rater-01"),
    )
    assert len(transport.requests) == expected_role_calls
    assert all(row["action"] == action for row in episode.transitions)
    assert all(row["reward"] == pytest.approx(.6 * .5 + .4 * .75) for row in episode.transitions)
    assert all(len(row["state"]) == len(row["next_state"]) == 25 for row in episode.transitions)
    assert all(row["old_logp"] is not None and row["old_value"] is not None for row in episode.transitions)
    assert episode.segment()["bootstrap_value"] == 0.
    assert episode.stop_reason == ("policy_stop" if action == 6 else "revision_budget")


def test_human_provider_required_before_api_call(gateway):
    model, transport = gateway
    with pytest.raises(ValueError, match="human-preference"):
        ProductionWorkflow(model).run_episode("Journey", **context(), trainer=create_trainer(), training=True)
    assert not transport.requests


def test_checkpoint_reproduces_next_update_and_rejects_untrained(tmp_path, gateway):
    model, _ = gateway
    trainer = policy_for_action(0)
    path = tmp_path / "policy.npz"
    save_checkpoint(path, trainer, run_id="test-run", update_number=0)
    with pytest.raises(ValueError, match="after policy updates"):
        load_checkpoint(path)
    episode = ProductionWorkflow(model).run_episode(
        "Journey", **context(), trainer=trainer, training=True,
        preference_provider=lambda *_: HumanRating(4., "rater-01"),
    )
    update_from_segments(trainer, [episode.segment()])
    digest = save_checkpoint(path, trainer, run_id="test-run", update_number=1)
    restored, metadata = load_checkpoint(path)
    assert metadata["sha256"] == digest
    for name in trainer.network.params:
        np.testing.assert_array_equal(trainer.network.params[name], restored.network.params[name])
    for owner in (trainer, restored):
        update_from_segments(owner, [episode.segment()])
    for name in trainer.network.params:
        np.testing.assert_array_equal(trainer.network.params[name], restored.network.params[name])


@pytest.mark.parametrize("legacy", [False, True])
def test_video_credentials_requests_and_status(legacy):
    transport = RecordingTransport()
    settings = Settings(openai_api_key="", kling_api_key="" if legacy else "video-key",
                        kling_access_key="access", kling_secret_key="secret-value-for-test-token-only")
    client = KlingClient(settings, http_client=httpx.Client(transport=transport))
    try:
        assert client.submit("A character walks.", "Blur", "run-1")["task_id"] == "task-1"
        assert client.query("task-1")["task_status"] == "succeed"
    finally:
        client.close()
    request, body = transport.requests[0]
    assert body["model_name"] == "kling-v1-6" and body["duration"] == "5"
    token = request.headers["authorization"].split(" ", 1)[1]
    if legacy:
        assert jwt.decode(token, settings.kling_secret_key, algorithms=["HS256"])["iss"] == "access"
    else:
        assert token == "video-key"


def test_end_to_end_training_recollects_then_inference_links_checkpoint(tmp_path, monkeypatch):
    from cinemas_ppo import cli
    settings = Settings(openai_api_key="unit-test-key", max_retries=0, output_dir=tmp_path / "runs")
    transports = []

    def make_gateway(value):
        transport = RecordingTransport()
        transports.append(transport)
        return ModelGateway(value, http_client=httpx.Client(transport=transport))

    monkeypatch.setattr(cli, "load_settings", lambda *args, **kwargs: settings)
    monkeypatch.setattr(cli, "ModelGateway", make_gateway)
    monkeypatch.setattr("builtins.input", lambda _: "4")
    brief_dir = tmp_path / "briefs"
    brief_dir.mkdir()
    brief = brief_dir / "story.txt"
    brief.write_text("A character finds a path home.", encoding="utf-8")
    args = build_parser().parse_args(["train", "--briefs-dir", str(brief_dir), "--updates", "2",
                                     "--episodes-per-update", "2", "--rater-id", "rater-01"])
    assert run(args) == 0
    train_dir = next(settings.output_dir.iterdir())
    diagnostics = json.loads((train_dir / "learning_diagnostics.json").read_text())
    assert [row["update"] for row in diagnostics] == [1, 2]
    assert all(row["transitions"] > 0 for row in diagnostics)
    episodes = sorted((train_dir / "episodes").glob("*.json"))
    assert len(episodes) == 4
    first, second = [json.loads(episodes[index].read_text())["transitions"][0] for index in (0, 2)]
    assert first["old_value"] != second["old_value"]
    manifest = json.loads((train_dir / "manifest.json").read_text())
    selected = manifest["selected_checkpoint"]
    args = build_parser().parse_args(["generate", "--brief", str(brief), "--checkpoint", selected["path"]])
    assert run(args) == 0
    generated = next(path for path in settings.output_dir.iterdir() if path != train_dir)
    evaluation = json.loads((generated / "evaluation.json").read_text())
    assert evaluation["checkpoint_sha256"] == selected["sha256"]
    assert evaluation["assessment"]["assessment_scope"] == "production_plan"
    assert "unit-test-key" not in (generated / "manifest.json").read_text()
