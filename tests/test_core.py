"""Numerical checks for the environment-independent PPO core."""

import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pytest


PACKAGE = Path(os.environ.get("PPO_CORE_TEST_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(PACKAGE))


@pytest.fixture
def api():
    # Defer loading until the test body so a missing implementation is an assertion failure.
    class CoreAPI:
        def __getattr__(self, name):
            assert (PACKAGE / "cinemas_ppo" / "__init__.py").is_file(), "Independent PPO core has not been implemented"
            return getattr(importlib.import_module("cinemas_ppo"), name)
    return CoreAPI()


def options(**changes):
    result = dict(gamma=0.97, gae_lambda=0.95, clip_ratio=0.2, value_clip=0.2,
                  entropy_coef=0.01, value_coef=0.5, learning_rate=0.0007,
                  gradient_clip_norm=0.5, update_epochs=3, minibatch_size=4,
                  adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8)
    result.update(changes)
    return result


def make_batch(network, size=9):
    # Small algebraic inputs exercise the optimizer; they are not study records.
    states = np.linspace(-0.4, 0.6, size * network.input_dim).reshape(size, network.input_dim)
    probs, values, _ = network.forward(states)
    actions = np.arange(size, dtype=np.int64) % network.action_dim
    return dict(states=states, actions=actions,
                old_logps=np.log(probs[np.arange(size), actions]), old_values=values.copy(),
                advantages=np.linspace(-1.0, 2.0, size), returns=values + np.linspace(-0.3, 0.4, size))


def test_gae_stops_at_terminal_and_uses_final_bootstrap(api):
    # A missing terminal mask would leak the final segment into the first one.
    advantage, returns = api.compute_gae([1, 2, 3], [0.5, 0.25, 1.0], [0, 1, 0],
                                        bootstrap_value=2.0, gamma=0.9, lam=0.8)
    np.testing.assert_allclose(advantage, [1.985, 1.75, 3.8])
    np.testing.assert_allclose(returns, [2.485, 2.0, 4.8])


@pytest.mark.parametrize("rewards,values,ends,bootstrap,gamma,lam", [
    ([], [], [], 0, .9, .8), ([1], [0, 1], [1], 0, .9, .8),
    ([1], [0], [2], 0, .9, .8), ([np.nan], [0], [1], 0, .9, .8),
    ([1], [0], [0], np.inf, .9, .8), ([1], [0], [0], 0, 1.1, .8),
    ([1], [0], [0], 0, .9, -.1),
])
def test_gae_rejects_invalid_input(api, rewards, values, ends, bootstrap, gamma, lam):
    with pytest.raises(ValueError):
        api.compute_gae(rewards, values, ends, bootstrap, gamma, lam)


def test_network_probabilities_values_and_seeded_actions(api):
    # Bad softmax axes, wrong head dimensions, or uncontrolled RNG break this.
    network = api.ActorCritic(3, 2, (4, 3), seed=11)
    other = api.ActorCritic(3, 2, (4, 3), seed=11)
    states = np.array([[.1, .2, .3], [-.4, .1, .2]])
    probs, values, _ = network.forward(states)
    assert probs.shape == (2, 2) and values.shape == (2,)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert np.all(probs > 0)
    for name in network.params:
        np.testing.assert_array_equal(network.params[name], other.params[name])
    rng1, rng2 = np.random.default_rng(29), np.random.default_rng(29)
    a = [network.act(states[0], rng1) for _ in range(8)]
    b = [other.act(states[0], rng2) for _ in range(8)]
    assert a == b
    for action, logp, value in a:
        assert logp == pytest.approx(np.log(probs[0, action]))
        assert value == pytest.approx(values[0])


@pytest.mark.parametrize("states", [[], [[1, 2]], [[1, 2, np.inf]], [[1, 2, np.nan]]])
def test_network_rejects_invalid_observations(api, states):
    network = api.ActorCritic(3, 2, (4, 3), seed=11)
    with pytest.raises(ValueError):
        network.forward(states)


def test_policy_loss_clips_both_advantage_directions(api):
    # Replacing minimum by maximum, or omitting clipping, changes the literal loss.
    network = api.ActorCritic(1, 2, (2, 2), seed=11)
    for parameter in network.params.values():
        parameter.fill(0.0)
    metrics, gradients = network.loss_and_gradients(
        np.zeros((2, 1)), actions=np.array([0, 1]), old_logps=np.log([.25, 1.0]),
        advantages=np.array([1., -1.]), returns=np.zeros(2), old_values=np.zeros(2),
        clip_ratio=.2, value_clip=.2, entropy_coef=0., value_coef=0.)
    assert metrics["policy_loss"] == pytest.approx(-.2)
    assert metrics["clip_fraction"] == pytest.approx(1.0)
    for gradient in gradients.values():
        np.testing.assert_allclose(gradient, 0.0, atol=1e-12)


def test_all_analytic_gradients_match_finite_differences(api):
    # Wrong policy, entropy, critic, or shared-layer derivatives break numerical agreement.
    network = api.ActorCritic(3, 2, (3, 2), seed=47)
    batch = make_batch(network, 5)
    arguments = {k: v for k, v in batch.items() if k != "states"}
    arguments.update(clip_ratio=.2, value_clip=.2, entropy_coef=.03, value_coef=.5)
    _, gradients = network.loss_and_gradients(batch["states"], **arguments)
    epsilon = 1e-6
    for name, parameter in network.params.items():
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            plus = network.loss_and_gradients(batch["states"], **arguments)[0]["total_loss"]
            parameter[index] = original - epsilon
            minus = network.loss_and_gradients(batch["states"], **arguments)[0]["total_loss"]
            parameter[index] = original
            assert gradients[name][index] == pytest.approx((plus - minus) / (2 * epsilon), abs=2e-7, rel=2e-5)


def test_value_clipping_flat_branch_has_zero_value_gradient(api):
    network = api.ActorCritic(1, 2, (2, 2), seed=11)
    for parameter in network.params.values():
        parameter.fill(0.0)
    network.params["b_value"][0] = 1.0
    metrics, gradients = network.loss_and_gradients(
        np.zeros((1, 1)), actions=np.array([0]), old_logps=np.array([np.log(.5)]),
        advantages=np.zeros(1), returns=np.array([1.1]), old_values=np.zeros(1),
        clip_ratio=.2, value_clip=.2, entropy_coef=0., value_coef=.5)
    assert metrics["value_loss"] == pytest.approx(.405)
    assert gradients["b_value"][0] == pytest.approx(0.)


def test_optimizer_changes_parameters_deterministically_and_preserves_input(api):
    first = api.PPOTrainer(3, 2, (4, 3), options(), seed=71)
    second = api.PPOTrainer(3, 2, (4, 3), options(), seed=71)
    batch = make_batch(first.network)
    before_batch = {name: value.copy() for name, value in batch.items()}
    before = {name: value.copy() for name, value in first.network.params.items()}
    result1, result2 = first.update(batch), second.update(batch)
    assert all(np.isfinite(value) for value in result1.values())
    assert result1 == result2
    assert any(not np.array_equal(before[name], value) for name, value in first.network.params.items())
    for name in before:
        np.testing.assert_array_equal(first.network.params[name], second.network.params[name])
    for name in batch:
        np.testing.assert_array_equal(batch[name], before_batch[name])


def test_minibatches_cover_every_row_exactly_once_per_epoch(api):
    # A fresh permutation per minibatch would duplicate or omit rows within an epoch.
    trainer = api.PPOTrainer(3, 2, (4, 3), options(), seed=11)
    for _ in range(4):
        batches = list(trainer.minibatch_indices(9))
        assert [len(batch) for batch in batches] == [4, 4, 1]
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(9))


@pytest.mark.parametrize("field,bad_value", [
    ("states", np.empty((0, 3))), ("states", np.ones((9, 2))),
    ("actions", np.full(9, 3)), ("actions", np.ones(9, dtype=float)),
    ("old_logps", np.ones(9)), ("old_logps", np.full(9, np.nan)),
    ("returns", np.zeros(8)), ("returns", np.full(9, np.inf)),
    ("advantages", np.full(9, np.nan)),
])
def test_invalid_batches_fail_before_any_parameter_update(api, field, bad_value):
    trainer = api.PPOTrainer(3, 2, (4, 3), options(), seed=11)
    batch = make_batch(trainer.network)
    before = {name: value.copy() for name, value in trainer.network.params.items()}
    batch[field] = bad_value
    with pytest.raises(ValueError):
        trainer.update(batch)
    for name in before:
        np.testing.assert_array_equal(before[name], trainer.network.params[name])


@pytest.mark.parametrize("field,value", [
    ("gamma", 1.1), ("gae_lambda", -.1), ("clip_ratio", 1.),
    ("value_clip", -.1), ("learning_rate", 0.), ("update_epochs", 0),
    ("minibatch_size", 2.5), ("minibatch_size", True), ("entropy_coef", -.1),
    ("value_coef", -.1), ("gradient_clip_norm", 0.), ("adam_beta1", 1.),
    ("adam_beta2", -.1), ("adam_epsilon", 0.),
])
def test_invalid_hyperparameters_are_rejected(api, field, value):
    with pytest.raises(ValueError):
        api.PPOTrainer(3, 2, (4, 3), options(**{field: value}), seed=11)


def test_adam_applies_global_norm_clip_before_moments(api):
    trainer = api.PPOTrainer(1, 2, (2, 2), options(gradient_clip_norm=.5), seed=11)
    gradients = {name: np.zeros_like(value) for name, value in trainer.network.params.items()}
    gradients["b_policy"][:] = [3., 4.]
    trainer._apply_adam(gradients)
    np.testing.assert_allclose(trainer._adam_m["b_policy"], [.03, .04], rtol=1e-10)
    np.testing.assert_allclose(trainer._adam_v["b_policy"], [.00009, .00016], rtol=1e-10)


def test_successive_fresh_batches_support_multiple_updates(api):
    # Removing the update step or breaking repeated calls must prevent policy improvement.
    trainer = api.PPOTrainer(1, 2, (2, 2), options(update_epochs=1, minibatch_size=4,
        learning_rate=.01, entropy_coef=0., value_coef=0.), seed=11)
    state = np.ones((4, 1))
    before = trainer.network.forward(state)[0][0, 0]
    for _ in range(4):
        probs, values, _ = trainer.network.forward(state)
        trainer.update(dict(states=state, actions=np.array([0, 1, 0, 1]),
            old_logps=np.log(probs[np.arange(4), [0, 1, 0, 1]]), old_values=values,
            advantages=np.array([1., -1., 1., -1.]), returns=values.copy()))
    assert trainer.network.forward(state)[0][0, 0] > before


def test_distribution_concentration_remains_numerically_stable(api):
    network = api.ActorCritic(1, 2, (2, 2), seed=11)
    network.params["b_policy"][:] = [1000., -1000.]
    probs, values, _ = network.forward([1.])
    assert np.isfinite(probs).all() and np.isfinite(values).all()
    np.testing.assert_allclose(probs.sum(), 1.)
