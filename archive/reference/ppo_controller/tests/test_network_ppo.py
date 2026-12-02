"""Behavioral tests for the synthetic NumPy actor-critic and PPO trainer."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cinemas_ppo.environment import PromptCase
from cinemas_ppo.network import ActorCritic
from cinemas_ppo.ppo import PPOTrainer, compute_gae


def make_trainer(default_config: dict, seed: int = 11) -> PPOTrainer:
    """Create a small real trainer so tests exercise the actual optimizer."""
    config = {**default_config, "ppo": {**default_config["ppo"], "update_epochs": 2, "minibatch_size": 4}}
    return PPOTrainer(config, seed=seed)


@pytest.fixture
def training_batch(default_config: dict) -> dict[str, np.ndarray]:
    """A hand-checked batch with off-policy ratios and nonzero critic targets."""
    trainer = make_trainer(default_config)
    states = np.linspace(-0.2, 0.3, 8 * trainer.network.input_dim, dtype=np.float64).reshape(8, -1)
    probs, values, _ = trainer.network.forward(states)
    actions = np.arange(8, dtype=np.int64) % trainer.network.action_dim
    current_logps = np.log(probs[np.arange(8), actions])
    return {
        "states": states,
        "actions": actions,
        "old_logps": current_logps - np.log(1.1),
        "advantages": np.array([1.0, -0.8, 0.5, 1.2, -0.4, 0.7, -1.1, 0.3]),
        "returns": values + np.array([0.5, -0.4, 0.3, 0.6, -0.2, 0.2, -0.5, 0.1]),
        "old_values": values,
    }


def test_policy_probabilities_and_value_are_finite():
    """Catches an unstable softmax or incorrectly shaped shared-network output."""
    net = ActorCritic(24, 7, (48, 32), seed=11)
    probs, values, _ = net.forward(np.zeros((3, 24)))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-8)
    assert probs.shape == (3, 7)
    assert values.shape == (3,)
    assert np.isfinite(probs).all() and np.isfinite(values).all()


def test_act_samples_a_valid_action_and_reports_matching_log_probability():
    """Catches action sampling that returns an invalid index or a log-probability from another action."""
    net = ActorCritic(5, 3, (4, 3), seed=3)
    state = np.array([0.2, -0.1, 0.4, 0.0, 0.3])
    action, logp, value = net.act(state, np.random.default_rng(17))
    probs, values, _ = net.forward(state[None, :])
    assert 0 <= action < 3
    assert logp == pytest.approx(float(np.log(probs[0, action])))
    assert value == pytest.approx(float(values[0]))


def test_gae_matches_hand_computed_terminal_case():
    """Catches GAE leakage through a terminal transition or an incorrect return construction."""
    adv, returns = compute_gae(
        rewards=np.array([1.0, 2.0]),
        values=np.array([0.5, 0.25]),
        dones=np.array([0.0, 1.0]),
        bootstrap_value=0.0,
        gamma=1.0,
        lam=1.0,
    )
    np.testing.assert_allclose(returns, [3.0, 2.0])
    np.testing.assert_allclose(adv, [2.5, 1.75])


def test_gae_uses_bootstrap_value_for_nonterminal_final_transition():
    """Catches a collector that drops the critic bootstrap when a rollout is truncated before termination."""
    advantages, returns = compute_gae(
        rewards=np.array([1.0]),
        values=np.array([0.5]),
        dones=np.array([0.0]),
        bootstrap_value=0.25,
        gamma=1.0,
        lam=1.0,
    )
    np.testing.assert_allclose(advantages, [0.75])
    np.testing.assert_allclose(returns, [1.25])


def test_extreme_logits_produce_finite_normalized_probabilities():
    """Catches softmax overflow or underflow when the policy logits are very far apart."""
    net = ActorCritic(2, 2, (2, 2), seed=1)
    for name in ("W1", "W2", "W_policy", "W_value"):
        net.params[name].fill(0.0)
    net.params["b_policy"][:] = [1000.0, -1000.0]
    probabilities, values, _ = net.forward(np.zeros((2, 2)))
    np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0])
    assert np.isfinite(probabilities).all() and np.isfinite(values).all()


def test_policy_gradient_masks_positive_high_and_negative_low_clipped_ratios():
    """Catches reversed PPO clipping masks that update positive-high or negative-low clipped samples."""
    net = ActorCritic(2, 2, (2, 2), seed=4)
    states = np.zeros((1, 2))
    probabilities, values, _ = net.forward(states)
    new_logp = float(np.log(probabilities[0, 0]))
    common = {
        "states": states,
        "actions": np.array([0]),
        "returns": values,
        "old_values": values,
        "clip_ratio": 0.2,
        "value_clip": 0.2,
        "entropy_coef": 0.0,
        "value_coef": 0.0,
    }
    _, high_positive = net.loss_and_gradients(
        **common, old_logps=np.array([new_logp - np.log(2.0)]), advantages=np.array([1.0])
    )
    _, low_negative = net.loss_and_gradients(
        **common, old_logps=np.array([new_logp + np.log(2.0)]), advantages=np.array([-1.0])
    )
    np.testing.assert_allclose(high_positive["b_policy"], 0.0, atol=1e-12)
    np.testing.assert_allclose(low_negative["b_policy"], 0.0, atol=1e-12)


def test_saturated_value_clip_branch_has_zero_critic_gradient():
    """Catches a value-clipped branch that incorrectly differentiates through a saturated clip operation."""
    net = ActorCritic(2, 2, (2, 2), seed=8)
    net.params["b_value"][:] = 1.0
    states = np.zeros((1, 2))
    probabilities, values, _ = net.forward(states)
    _, gradients = net.loss_and_gradients(
        states,
        actions=np.array([0]),
        old_logps=np.array([np.log(probabilities[0, 0])]),
        advantages=np.array([0.0]),
        returns=np.array([10.0]),
        old_values=np.array([0.0]),
        clip_ratio=0.2,
        value_clip=0.2,
        entropy_coef=0.0,
        value_coef=1.0,
    )
    np.testing.assert_allclose(gradients["b_value"], 0.0, atol=1e-12)


def test_representable_large_policy_ratio_is_not_materially_clamped():
    """Catches a fixed log-ratio clamp that changes the negative-advantage PPO surrogate."""
    net = ActorCritic(2, 2, (2, 2), seed=9)
    states = np.zeros((1, 2))
    probabilities, values, _ = net.forward(states)
    new_logp = float(np.log(probabilities[0, 0]))
    metrics, _ = net.loss_and_gradients(
        states,
        actions=np.array([0]),
        old_logps=np.array([new_logp - 50.0]),
        advantages=np.array([-1.0]),
        returns=values,
        old_values=values,
        clip_ratio=0.2,
        value_clip=0.2,
        entropy_coef=0.0,
        value_coef=0.0,
    )
    assert metrics["policy_loss"] == pytest.approx(float(np.exp(50.0)), rel=1e-12)


def test_nonfinite_ppo_coefficients_are_rejected():
    """Catches infinite PPO coefficients that bypass comparison-only validation."""
    net = ActorCritic(2, 2, (2, 2), seed=10)
    with pytest.raises(ValueError, match="finite"):
        net.loss_and_gradients(
            np.zeros((1, 2)),
            actions=np.array([0]),
            old_logps=np.array([0.0]),
            advantages=np.array([0.0]),
            returns=np.array([0.0]),
            old_values=np.array([0.0]),
            clip_ratio=0.2,
            value_clip=np.inf,
            entropy_coef=0.0,
            value_coef=0.0,
        )


def test_analytic_gradients_match_finite_differences_for_shared_and_policy_weights():
    """Catches a sign or chain-rule error in gradients that both policy and value heads send into layer one."""
    net = ActorCritic(3, 2, (3, 2), seed=5)
    states = np.array([[0.1, -0.2, 0.3], [-0.4, 0.2, 0.1]], dtype=np.float64)
    actions = np.array([0, 1], dtype=np.int64)
    probs, values, _ = net.forward(states)
    kwargs = {
        "actions": actions,
        "old_logps": np.log(probs[np.arange(2), actions]) - np.log(1.05),
        "advantages": np.array([0.6, -0.35]),
        "returns": values + np.array([0.2, -0.15]),
        "old_values": values,
        "clip_ratio": 0.2,
        "value_clip": 0.2,
        "entropy_coef": 0.03,
        "value_coef": 0.5,
    }
    _, analytic = net.loss_and_gradients(states, **kwargs)
    epsilon = 1e-6
    for name, index in [("W1", (0, 1)), ("W_policy", (1, 0)), ("W_value", (0, 0))]:
        original = net.params[name][index]
        net.params[name][index] = original + epsilon
        plus = net.loss_and_gradients(states, **kwargs)[0]["total_loss"]
        net.params[name][index] = original - epsilon
        minus = net.loss_and_gradients(states, **kwargs)[0]["total_loss"]
        net.params[name][index] = original
        numerical = (plus - minus) / (2.0 * epsilon)
        assert analytic[name][index] == pytest.approx(numerical, abs=2e-4)


def test_ppo_update_changes_parameters_with_finite_losses(default_config: dict, training_batch: dict[str, np.ndarray]):
    """Catches a no-op optimizer update or non-finite PPO loss calculation."""
    trainer = make_trainer(default_config, seed=11)
    before = {key: value.copy() for key, value in trainer.network.params.items()}
    metrics = trainer.update(training_batch)
    assert {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"} <= metrics.keys()
    assert all(np.isfinite(value) for value in metrics.values())
    assert any(not np.array_equal(before[key], trainer.network.params[key]) for key in before)


def test_checkpoint_round_trip_preserves_outputs_and_required_provenance(tmp_path, default_config: dict):
    """Catches checkpoints that lose learned parameters or required synthetic-simulation provenance."""
    trainer = make_trainer(default_config, seed=29)
    path = tmp_path / "actor_critic.npz"
    metadata = {
        "data_origin": "synthetic_simulation",
        "seed": 29,
        "config_hash": trainer.config_hash,
        "generator_version": default_config["generator_version"],
        "training_episodes": 4,
    }
    state = np.full((1, trainer.network.input_dim), 0.1)
    before = trainer.network.forward(state)[:2]
    trainer.network.save(path, metadata)
    restored, loaded_metadata = ActorCritic.load(path)
    after = restored.forward(state)[:2]
    np.testing.assert_allclose(before[0], after[0])
    np.testing.assert_allclose(before[1], after[1])
    assert loaded_metadata["data_origin"] == "synthetic_simulation"
    assert loaded_metadata["training_episodes"] == 4


@pytest.mark.parametrize(
    ("metadata_key", "bad_value"),
    [("data_origin", "not_synthetic"), ("input_dim", "24"), ("training_episodes", -1)],
)
def test_checkpoint_load_rejects_corrupted_provenance_or_architecture(tmp_path, default_config: dict, metadata_key: str, bad_value):
    """Catches checkpoint loading that accepts non-synthetic or malformed metadata before construction."""
    trainer = make_trainer(default_config, seed=29)
    path = tmp_path / "corrupt.npz"
    metadata = {
        "data_origin": "synthetic_simulation",
        "seed": 29,
        "config_hash": trainer.config_hash,
        "generator_version": default_config["generator_version"],
        "training_episodes": 4,
    }
    trainer.network.save(path, metadata)
    with np.load(path, allow_pickle=False) as saved:
        contents = {name: saved[name] for name in saved.files if name != "metadata"}
        corrupted_metadata = json.loads(str(saved["metadata"].item()))
    corrupted_metadata[metadata_key] = bad_value
    with path.open("wb") as handle:
        np.savez_compressed(handle, metadata=np.array(json.dumps(corrupted_metadata)), **contents)
    with pytest.raises(ValueError):
        ActorCritic.load(path)


def test_collect_rollout_normalizes_raw_advantages_once_across_all_episodes(default_config: dict):
    """Catches per-episode advantage normalization that changes weighting across a collected rollout."""
    trainer = make_trainer(default_config, seed=31)
    for name in ("W1", "W2", "W_policy", "W_value"):
        trainer.network.params[name].fill(0.0)
    trainer.network.params["b_policy"][:] = [100.0] + [-100.0] * (trainer.network.action_dim - 1)
    first = PromptCase("synthetic-rollout-a", "Synthetic prompt A.", "science_fiction", "moderate", "train")
    second = PromptCase("synthetic-rollout-b", "Synthetic prompt B.", "science_fiction", "moderate", "train")
    batch, _ = trainer.collect_rollout([first, second], ["analytical"], episodes=2)
    raw_advantages: list[float] = []
    position = 0
    for case in (first, second):
        state = trainer.environment.reset(case, "analytical")
        rewards: list[float] = []
        values: list[float] = []
        dones: list[float] = []
        done = False
        while not done:
            action = int(batch["actions"][position])
            _, reward, done, _ = trainer.environment.step(action)
            rewards.append(reward)
            values.append(float(trainer.network.forward(state)[1][0]))
            dones.append(float(done))
            position += 1
        advantages, _ = compute_gae(np.asarray(rewards), np.asarray(values), np.asarray(dones), 0.0, 0.97, 0.95)
        raw_advantages.extend(advantages)
    raw = np.asarray(raw_advantages)
    expected = (raw - raw.mean()) / (raw.std() + 1e-8)
    np.testing.assert_allclose(batch["advantages"], expected, atol=1e-12)


def test_same_seed_trainer_has_identical_rollout_update_and_parameters(default_config: dict, prompt_case):
    """Catches shared or uncontrolled randomness in rollout collection, minibatch shuffling, or Adam updates."""
    first = make_trainer(default_config, seed=71)
    second = make_trainer(default_config, seed=71)
    first_batch, _ = first.collect_rollout([prompt_case], ["analytical"], episodes=3)
    second_batch, _ = second.collect_rollout([prompt_case], ["analytical"], episodes=3)
    for name in first_batch:
        np.testing.assert_allclose(first_batch[name], second_batch[name])
    assert first.update(first_batch) == pytest.approx(second.update(second_batch))
    for name in first.network.params:
        np.testing.assert_allclose(first.network.params[name], second.network.params[name])


def test_train_logs_real_synthetic_episodes(default_config: dict, prompt_case):
    """Catches rollout collection that omits episode outcomes or PPO training metrics from logs."""
    trainer = make_trainer(default_config, seed=47)
    logs = trainer.train([prompt_case], ["analytical"], episodes=3)
    assert len(logs) == 3
    required = {"episode_return", "final_mean_score", "success", "steps", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"}
    assert required <= logs[0].keys()
    assert all(log["data_origin"] == "synthetic_simulation" for log in logs)
