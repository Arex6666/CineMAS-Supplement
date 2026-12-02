from __future__ import annotations

import copy
import json
import numpy as np
import pytest

from cinemas_ppo.config import config_hash, load_config
from cinemas_ppo.environment import RevisionEnvironment


def test_config_hash_ignores_key_order(default_config):
    """Catches an order-sensitive configuration serialization bug."""
    reordered = dict(reversed(list(default_config.items())))
    assert config_hash(default_config) == config_hash(reordered)


def test_environment_is_seed_deterministic(default_config, prompt_case):
    """Catches use of non-seeded or shared randomness in the transition model."""
    a = RevisionEnvironment(default_config, seed=17)
    b = RevisionEnvironment(default_config, seed=17)
    np.testing.assert_allclose(a.reset(prompt_case, "analytical"), b.reset(prompt_case, "analytical"))
    for action in [0, 1, 3, 6]:
        sa, ra, da, ia = a.step(action)
        sb, rb, db, ib = b.step(action)
        np.testing.assert_allclose(sa, sb)
        assert (ra, da, ia["termination_reason"]) == (rb, db, ib["termination_reason"])


def test_scores_are_bounded_and_stop_terminates(default_config, prompt_case):
    """Catches unclipped quality scores or an ignored policy-stop action."""
    env = RevisionEnvironment(default_config, seed=5)
    env.reset(prompt_case, "risk_taking")
    state, reward, done, info = env.step(RevisionEnvironment.STOP_ACTION)
    assert done is True
    assert info["termination_reason"] == "policy_stop"
    assert np.all((state[:6] >= 0.0) & (state[:6] <= 1.0))


EXPECTED_DIMENSIONS = [
    "story_structure",
    "character_development",
    "thematic_expression",
    "dialogue_quality",
    "temporal_consistency",
    "text_video_alignment",
]


def test_controller_contract_has_exact_dimensions_actions_and_state_layout(default_config, prompt_case):
    """Catches drift from the approved six revisions, STOP, and 25-state contract."""
    assert default_config["quality_dimensions"] == EXPECTED_DIMENSIONS
    assert [entry["name"] for entry in default_config["action_effects"]] == [
        f"revise_{dimension}" for dimension in EXPECTED_DIMENSIONS
    ]
    environment = RevisionEnvironment(default_config, seed=17)
    state = environment.reset(prompt_case, "imaginative")
    assert RevisionEnvironment.STOP_ACTION == 6
    assert environment.action_count == 7
    assert environment.state_dim == 25
    assert state.shape == (25,)
    np.testing.assert_allclose(state[6:8], [0.0, 1.0])
    assert state[8:12].sum() == pytest.approx(1.0)
    assert state[12] == pytest.approx(default_config["difficulty_parameters"][prompt_case.difficulty]["state_value"])
    assert state[13:18].sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(state[18:25], np.zeros(7))


def test_transition_gain_uses_explicit_genre_modifier(default_config, prompt_case):
    """Catches configured genre effects being limited to initial scores."""
    config = copy.deepcopy(default_config)
    config["genre_parameters"]["fairy_tale"]["gain_multiplier"] = 0.5
    config["genre_parameters"]["science_fiction"]["gain_multiplier"] = 1.5
    easy = type(prompt_case)(prompt_case.prompt_id, prompt_case.text, "fairy_tale", prompt_case.difficulty, prompt_case.split)
    strong = type(prompt_case)(prompt_case.prompt_id, prompt_case.text, "science_fiction", prompt_case.difficulty, prompt_case.split)
    a = RevisionEnvironment(config, seed=9)
    b = RevisionEnvironment(config, seed=9)
    a.reset(easy, "analytical")
    b.reset(strong, "analytical")
    a._scores = np.full(6, 3.0)
    b._scores = np.full(6, 3.0)
    np.testing.assert_allclose(b.expected_action_gain(0), 3.0 * a.expected_action_gain(0))


def test_reward_applies_configured_regression_and_unnecessary_revision_penalties(default_config, prompt_case):
    """Catches declared reward penalties being inert."""
    base = copy.deepcopy(default_config)
    base["simulator"]["transition_noise_std"] = 0.0
    base["action_effects"][0]["dimension_gains"] = [-0.2] * 6
    base["reward_parameters"]["regression_penalty"] = 0.0
    penalized = copy.deepcopy(base)
    penalized["reward_parameters"]["regression_penalty"] = 0.35
    a = RevisionEnvironment(base, seed=5)
    b = RevisionEnvironment(penalized, seed=5)
    a.reset(prompt_case, "analytical")
    b.reset(prompt_case, "analytical")
    _, reward_a, _, info_a = a.step(0)
    _, reward_b, _, info_b = b.step(0)
    assert reward_a - reward_b == pytest.approx(0.35)
    assert info_a["regression_penalty_applied"] is True
    assert info_b["regression_penalty_amount"] == pytest.approx(0.35)

    base = copy.deepcopy(default_config)
    base["simulator"]["transition_noise_std"] = 0.0
    base["score_thresholds"] = [1.0] * 6
    base["reward_parameters"]["unnecessary_revision_penalty"] = 0.0
    penalized = copy.deepcopy(base)
    penalized["reward_parameters"]["unnecessary_revision_penalty"] = 0.25
    a = RevisionEnvironment(base, seed=5)
    b = RevisionEnvironment(penalized, seed=5)
    a.reset(prompt_case, "analytical")
    b.reset(prompt_case, "analytical")
    _, reward_a, _, info_a = a.step(0)
    _, reward_b, _, info_b = b.step(0)
    assert reward_a - reward_b == pytest.approx(0.25)
    assert info_a["unnecessary_revision_penalty_applied"] is True
    assert info_b["unnecessary_revision_penalty_amount"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda config: config.update(generator_version="2.0.0"),
        lambda config: config["quality_dimensions"].reverse(),
        lambda config: config["action_effects"][0].update(name="wrong_action"),
        lambda config: config["action_effects"][0].update(dimension_gains=[0.1] * 5),
        lambda config: config["genre_parameters"].pop("history"),
        lambda config: config["difficulty_parameters"]["easy"].update(state_value=0.2),
        lambda config: config["personality_parameters"].pop("analytical"),
        lambda config: config["participant_parameters"].update(synthetic_participant_count=31),
        lambda config: config["participant_parameters"].update(age_band_probabilities=[0.2] * 4),
        lambda config: config["rater_parameters"]["system_effects"].pop("CineMAS"),
        lambda config: config["video_proxy_parameters"]["protocol"].pop("clip_checkpoint"),
        lambda config: config["ppo"].update(gamma=1.5),
        lambda config: config.update(seeds=[11, 11]),
    ],
)
def test_load_config_rejects_malformed_alignment_contract(default_config, tmp_path, mutation):
    """Catches malformed controller/rater/video provenance passing the central preflight."""
    config = copy.deepcopy(default_config)
    mutation(config)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)config"):
        load_config(path)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda config: config["score_thresholds"].__setitem__(0, True),
        lambda config: config["action_effects"][0]["dimension_gains"].__setitem__(0, True),
        lambda config: config["participant_parameters"]["age_band_probabilities"].__setitem__(0, True),
    ],
)
def test_shared_finite_sequence_validation_rejects_json_booleans(default_config, tmp_path, mutation):
    """Catches JSON booleans being treated as numeric entries in any validated vector."""
    config = copy.deepcopy(default_config)
    mutation(config)
    path = tmp_path / "boolean-vector.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)config"):
        load_config(path)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda config: config["genre_parameters"]["fairy_tale"].update(gain_multiplier=True),
        lambda config: config["difficulty_parameters"]["easy"].update(initial_score_offset=True),
        lambda config: config["personality_parameters"]["analytical"].update(gain_multiplier=True),
        lambda config: config["simulator"].update(transition_noise_std=True),
        lambda config: config["reward_parameters"].update(step_penalty=True),
        lambda config: config["rater_parameters"].update(score_noise_std=True),
        lambda config: config["rater_parameters"]["system_effects"].update(CineMAS=True),
        lambda config: config["video_proxy_parameters"]["system_effects"].update(CineMAS=True),
        lambda config: config["ppo"].update(gamma=True),
    ],
)
def test_shared_finite_scalar_validation_rejects_json_booleans(default_config, tmp_path, mutation):
    """Catches Python's bool-is-int behavior bypassing any scalar numeric config preflight."""
    config = copy.deepcopy(default_config)
    mutation(config)
    path = tmp_path / "boolean-scalar.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)config"):
        load_config(path)
