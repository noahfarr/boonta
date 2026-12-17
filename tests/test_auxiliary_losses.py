import jax
import jax.numpy as jnp
import lox
import numpy as np
import optax
import pytest
import zoo
from dummies import corridor, reach, recall, recall_continuous

from boonta.auxiliary_losses import DR3, Anchor, Innovation, k3
from boonta.networks import distributions

NUM_ENVS, NUM_STEPS, MINIBATCHES = 8, 4, 4

SOWN = {
    zoo.ppo: (NUM_ENVS * NUM_STEPS // MINIBATCHES, zoo.WIDTH),
    zoo.recurrent_ppo: (NUM_ENVS // MINIBATCHES, NUM_STEPS, zoo.WIDTH),
}


def named(build):
    return build.__name__


def learner(build, *auxiliary_losses):
    return build(
        corridor(),
        num_envs=NUM_ENVS,
        num_steps=NUM_STEPS,
        optimizer=optax.sgd(0.1),
        auxiliary_losses=auxiliary_losses,
    )


def train(podracer, num_updates=1):
    state = podracer.init(jax.random.key(0))
    return podracer.train(state, jax.random.key(1), num_updates * podracer.batch_size)


def energy(weight):
    def loss(variables, **kwargs):
        features = variables["intermediates"]["features"].astype(jnp.float32)
        mean_square = jnp.mean(features**2)
        lox.log({"features/energy": mean_square})
        return weight * mean_square

    return loss


@pytest.mark.parametrize("build", SOWN, ids=named)
def test_auxiliary_losses_receive_the_sown_features_and_the_update_state(build):
    shapes, keywords = [], []

    def record(variables, **kwargs):
        shapes.append(variables["intermediates"]["features"].shape)
        keywords.append(set(kwargs))
        return 0.0

    train(learner(build, record))

    assert set(shapes) == {SOWN[build]}
    expected = {"params", "apply", "observations", "actions", "aux", "dist", "value"}
    assert all(expected <= received for received in keywords)


@pytest.mark.parametrize("build", SOWN, ids=named)
def test_nothing_sown_reaches_the_params(build):
    podracer = learner(build, energy(1.0))
    state = podracer.init(jax.random.key(0))
    assert set(state.algorithm_state.params) == {"params"}

    state, _ = podracer.train(state, jax.random.key(1), 1 * podracer.batch_size)
    assert set(state.algorithm_state.params) == {"params"}


@pytest.mark.parametrize("build", SOWN, ids=named)
def test_a_loss_on_the_sown_features_trains_the_network(build):
    _, plain = train(learner(build, energy(0.0)), 2)
    _, shrunk = train(learner(build, energy(10.0)), 2)

    plain, shrunk = (
        np.asarray(plain["features/energy"]),
        np.asarray(shrunk["features/energy"]),
    )
    np.testing.assert_allclose(shrunk[0], plain[0], rtol=1e-5)
    assert shrunk.mean() < plain.mean()


SHARED = {"params", "apply", "observations", "actions", "aux", "dist", "variables"}

EVERY = [
    pytest.param(zoo.ppo, corridor, {"value"}, id="ppo"),
    pytest.param(zoo.magnet, corridor, {"value"}, id="magnet"),
    pytest.param(zoo.grpo, corridor, {"mask"}, id="grpo"),
    pytest.param(zoo.pqn, corridor, {"q_values"}, id="pqn"),
    pytest.param(zoo.dqn, corridor, {"q_values"}, id="dqn"),
    pytest.param(zoo.sac, reach, set(), id="sac"),
    pytest.param(zoo.reppo, reach, set(), id="reppo"),
    pytest.param(
        zoo.recurrent_ppo, recall, {"value", "dones", "carry"}, id="recurrent_ppo"
    ),
    pytest.param(
        zoo.recurrent_grpo, recall, {"dones", "carry", "mask"}, id="recurrent_grpo"
    ),
    pytest.param(
        zoo.recurrent_pqn, recall, {"q_values", "dones", "carry"}, id="recurrent_pqn"
    ),
    pytest.param(
        zoo.recurrent_dqn, recall, {"q_values", "dones", "carry"}, id="recurrent_dqn"
    ),
    pytest.param(
        zoo.recurrent_sac, recall_continuous, {"dones", "carry"}, id="recurrent_sac"
    ),
    pytest.param(zoo.bc, corridor, set(), id="bc"),
    pytest.param(zoo.iql, reach, set(), id="iql"),
    pytest.param(zoo.recurrent_bc, recall, {"dones", "carry"}, id="recurrent_bc"),
]


@pytest.mark.slow
@pytest.mark.parametrize("build, environment, extra", EVERY)
def test_every_algorithm_hands_its_auxiliary_losses_the_same_inputs(
    build, environment, extra
):
    received, replayed = [], []

    def record(params, apply, observations, actions, aux, dist, variables, **kwargs):
        received.append(
            {
                "params",
                "apply",
                "observations",
                "actions",
                "aux",
                "dist",
                "variables",
                *kwargs,
            }
        )
        replayed.append(apply(params).log_prob(actions).shape)
        assert set(variables["intermediates"]) == {"features"}
        return 0.0

    podracer = build(environment(), auxiliary_losses=(record,))
    state = podracer.init(jax.random.key(0))
    podracer.train(state, jax.random.key(1), 1 * podracer.batch_size)

    assert received
    assert all(keywords == SHARED | extra for keywords in received)
    assert all(shape == replayed[0] for shape in replayed)


def sown(features):
    return {"intermediates": {"features": jnp.asarray(features, jnp.float32)}}


FEATURES = [
    [[1.0, 0.0], [2.0, 1.0], [0.0, 3.0]],
    [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
]


@pytest.mark.parametrize("coefficient", [1.0, 0.5])
def test_dr3_is_the_coefficient_times_the_mean_dot_product_of_consecutive_features(
    coefficient,
):
    loss = DR3(coefficient=coefficient)(
        variables=sown(FEATURES),
        dones=jnp.asarray([[False] * 3] * 2),
    )

    np.testing.assert_allclose(float(loss), coefficient * (2.0 + 3.0 + 2.0 + 2.0) / 4)


def test_dr3_skips_pairs_that_cross_an_episode_end():
    first, *_ = FEATURES
    loss = DR3(coefficient=1.0)(
        variables=sown([first]),
        dones=jnp.asarray([[False, False, True]]),
    )

    np.testing.assert_allclose(float(loss), 2.0)


def test_dr3_is_zero_when_every_pair_crosses_an_episode_end():
    first, *_ = FEATURES
    loss = DR3(coefficient=1.0)(
        variables=sown([first]),
        dones=jnp.asarray([[True, True, True]]),
    )

    assert float(loss) == 0.0


def test_dr3_gradient_pushes_consecutive_features_apart():
    features = jnp.asarray([[[1.0, 2.0], [3.0, 4.0]]])
    dones = jnp.asarray([[False, False]])

    def loss(features):
        return DR3(coefficient=2.0)(variables=sown(features), dones=dones)

    gradient = jax.grad(loss)(features)
    stepped = features - 0.1 * gradient

    np.testing.assert_allclose(gradient, 2.0 * features[:, ::-1])
    assert float(loss(stepped)) < float(loss(features))


def test_dr3_rejects_shuffled_single_transitions():
    with pytest.raises(AssertionError, match="trajectories"):
        DR3(coefficient=1.0)(
            variables=sown([[1.0, 0.0], [0.0, 1.0]]),
            dones=jnp.asarray([False, False]),
        )


def test_dr3_logs_its_term_inside_recurrent_ppo():
    _, logs = train(learner(zoo.recurrent_ppo, DR3(coefficient=1.0)))

    assert np.isfinite(np.asarray(logs["auxiliary_loss/dr3"])).all()


def test_dr3_is_rejected_by_ppo_whose_minibatches_are_shuffled_transitions():
    with pytest.raises(AssertionError, match="trajectories"):
        train(learner(zoo.ppo, DR3(coefficient=1.0)))


@pytest.mark.parametrize("coefficient", [1.0, 0.5])
def test_anchor_is_the_coefficient_times_the_mean_kl_to_the_anchored_policy(
    coefficient,
):
    anchor = {"params": jnp.asarray([[0.5, -0.5, 1.0], [-1.0, 0.2, 0.8]])}
    current = {"params": jnp.asarray([[1.2, 0.1, -0.4], [0.3, -0.7, 0.2]])}

    def apply(params):
        return distributions.categorical(params["params"])

    same = Anchor(anchor, coefficient)(dist=apply(anchor), apply=apply, params=anchor)
    shifted = Anchor(anchor, coefficient)(
        dist=apply(current), apply=apply, params=current
    )

    np.testing.assert_allclose(float(same), 0.0, atol=1e-6)
    expected = coefficient * float(apply(current).kl_divergence(apply(anchor)).mean())
    np.testing.assert_allclose(float(shifted), expected, rtol=1e-6)


def test_anchor_averages_only_over_unmasked_steps():
    anchor = {"params": jnp.asarray([[0.5, -0.5, 1.0], [-1.0, 0.2, 0.8]])}
    current = {"params": jnp.asarray([[1.2, 0.1, -0.4], [0.3, -0.7, 0.2]])}

    def apply(params):
        return distributions.categorical(params["params"])

    masked = Anchor(anchor, 1.0)(
        dist=apply(current), apply=apply, params=current, mask=jnp.asarray([1.0, 0.0])
    )
    first, _ = apply(current).kl_divergence(apply(anchor))
    np.testing.assert_allclose(float(masked), float(first), rtol=1e-6)


def test_anchor_with_k3_estimates_the_kl_on_the_taken_actions():
    anchor = {"params": jnp.asarray([[0.5, -0.5, 1.0], [-1.0, 0.2, 0.8]])}
    current = {"params": jnp.asarray([[1.2, 0.1, -0.4], [0.3, -0.7, 0.2]])}
    actions = jnp.asarray([2, 0])

    def apply(params):
        return distributions.categorical(params["params"])

    estimate = Anchor(anchor, 1.0, divergence=k3)(
        dist=apply(current), apply=apply, params=current, actions=actions
    )
    log_ratio = apply(anchor).log_prob(actions) - apply(current).log_prob(actions)
    expected = (jnp.exp(log_ratio) - log_ratio - 1.0).mean()
    np.testing.assert_allclose(float(estimate), float(expected), rtol=1e-6)

    probs = jax.nn.softmax(current["params"])
    every = jnp.arange(3)[:, None]
    log_ratios = apply(anchor).log_prob(every) - apply(current).log_prob(every)
    average = (probs.T * (jnp.exp(log_ratios) - log_ratios - 1.0)).sum(0)
    exact = apply(current).kl_divergence(apply(anchor))
    np.testing.assert_allclose(average, exact, rtol=1e-5)


def test_anchor_takes_unanchored_collections_from_the_current_variables():
    frozen = jnp.asarray([2.0, 0.0, -1.0])
    anchor = {"params": jnp.zeros(3)}
    current = {"params": jnp.asarray([0.3, -0.2, 0.1]), "frozen": frozen}

    def apply(variables):
        return distributions.categorical(variables["params"] + variables["frozen"])

    divergence = Anchor(anchor, 1.0)(dist=apply(current), apply=apply, params=current)
    expected = apply(current).kl_divergence(distributions.categorical(frozen))
    np.testing.assert_allclose(float(divergence), float(expected), rtol=1e-6)


def test_anchor_gradient_pulls_the_policy_toward_the_anchor():
    anchor = {"params": jnp.asarray([[0.5, -0.5, 1.0], [-1.0, 0.2, 0.8]])}
    current = jnp.asarray([[1.2, 0.1, -0.4], [0.3, -0.7, 0.2]])

    def apply(params):
        return distributions.categorical(params["params"])

    def loss(logits):
        params = {"params": logits}
        return Anchor(anchor, 2.0)(dist=apply(params), apply=apply, params=params)

    stepped = current - 0.1 * jax.grad(loss)(current)
    assert float(loss(stepped)) < float(loss(current))


def test_anchor_logs_its_divergence_inside_ppo():
    initial = learner(zoo.ppo).init(jax.random.key(0))
    podracer = learner(zoo.ppo, Anchor(initial.algorithm_state.params, 1.0))
    _, logs = podracer.train(initial, jax.random.key(1), 1 * podracer.batch_size)

    divergence = np.asarray(logs["auxiliary_loss/anchor_divergence"])
    assert np.isfinite(divergence).all() and (divergence >= -1e-6).all()


def test_innovation_masks_episode_starts_and_handles_missing_layers():
    empty = {"intermediates": {"features": jnp.zeros((2, 3, 4))}}
    assert float(Innovation(1.0)(variables=empty)) == 0.0

    nll = jnp.asarray([[10.0, 2.0, 4.0], [20.0, 6.0, 8.0]])
    dones = jnp.asarray([[True, False, False], [True, False, True]])
    variables = {"intermediates": {"torso": {"cell": {"innovation": nll}}}}
    loss = Innovation(0.5)(variables=variables, dones=dones)
    expected = 0.5 * ((2.0 + 4.0 + 6.0) / 3.0)
    np.testing.assert_allclose(float(loss), expected, rtol=1e-6)


def test_innovation_logs_inside_recurrent_ppo_with_akf():
    podracer = zoo.recurrent_ppo(
        recall(), torso=zoo.akf(), auxiliary_losses=(Innovation(0.1),)
    )
    state = podracer.init(jax.random.key(0))
    _, logs = podracer.train(state, jax.random.key(1), 1 * podracer.batch_size)
    innovation = np.asarray(logs["auxiliary_loss/innovation"])
    assert np.isfinite(innovation).all()
