from types import SimpleNamespace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import zoo

from boonta.networks import (
    RNN,
    ActorCritic,
    AssociativeKalmanFilterCell,
    Categorical,
    Chunk,
    Chunked,
    ChunkedCategorical,
    Embed,
    EpsilonGreedy,
    FeatureExtractor,
    Gaussian,
    Highway,
    LinearAttention,
    Network,
    Qwen3,
    RTUCell,
    RunningNorm,
    SquashedGaussian,
    Tower,
    Unembed,
    distributions,
    get_attention_implementation,
    get_delta_rule_implementation,
    get_precision_implementation,
    llama,
    repeat,
)
from boonta.networks.blocks.ssm import binary_operator
from boonta.networks.kernels import get_scan_implementation

BATCH, LENGTH, CHUNK = 3, 8, 4
KEY = jax.random.key(0)


def sequence(dtype=jnp.float32):
    return jax.random.normal(jax.random.key(1), (BATCH, LENGTH, zoo.WIDTH)).astype(
        dtype
    )


def starts(*steps):
    done = jnp.zeros((BATCH, LENGTH), bool).at[:, 0].set(True)
    for step in steps:
        done = done.at[:, step].set(True)
    return done


def run(torso, params, x, done, size):
    _, length, *_ = x.shape
    carry = torso.initialize_carry(KEY, (BATCH, zoo.WIDTH))
    step = jax.jit(lambda carry, x, done: torso.apply(params, carry, x, done))
    outputs = []
    for start in range(0, length, size):
        carry, output = step(
            carry, x[:, start : start + size], done[:, start : start + size]
        )
        outputs.append(output)
    return carry, jnp.concatenate(outputs, axis=1)


def build(name, dtype=None):
    torso = zoo.TORSOS[name](dtype=dtype)
    x, done = sequence(dtype or jnp.float32), starts()
    carry = torso.initialize_carry(KEY, (BATCH, zoo.WIDTH))
    return torso, torso.init(jax.random.key(2), carry, x[:, :CHUNK], done[:, :CHUNK])


@pytest.mark.parametrize("name", zoo.TORSOS)
def test_chunks_and_single_steps_give_the_same_outputs(name):
    torso, params = build(name)
    x, done = sequence(), starts()
    _, chunked = run(torso, params, x, done, CHUNK)
    _, stepped = run(torso, params, x, done, 1)
    np.testing.assert_allclose(chunked, stepped, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", zoo.TORSOS)
def test_an_episode_start_forgets_everything_before_it(name):
    torso, params = build(name)
    x = sequence()
    _, outputs = run(torso, params, x, starts(5), 1)
    _, fresh = run(torso, params, x[:, 5:], starts()[:, : LENGTH - 5], 1)
    np.testing.assert_allclose(outputs[:, 5:], fresh, rtol=1e-4, atol=1e-5)


def dense_dtypes(torso, params, *inputs):
    seen = []

    def record(call, args, kwargs, context):
        if isinstance(context.module, (nn.Dense, nn.DenseGeneral)):
            seen.append(context.module.dtype)
        return call(*args, **kwargs)

    with nn.intercept_methods(record):
        torso.apply(params, *inputs)
    return seen


@pytest.mark.parametrize("name", zoo.TORSOS)
def test_half_precision_runs_every_dense_in_half_and_keeps_the_carry_dtype(name):
    torso, params = build(name, jnp.bfloat16)
    x, done = sequence(jnp.bfloat16), starts()
    initial = torso.initialize_carry(KEY, (BATCH, zoo.WIDTH))

    dtypes = dense_dtypes(torso, params, initial, x[:, :CHUNK], done[:, :CHUNK])
    assert dtypes and all(dtype == jnp.bfloat16 for dtype in dtypes)
    carry, _ = run(torso, params, x, done, CHUNK)
    assert jax.tree.map(lambda leaf: leaf.dtype, carry) == jax.tree.map(
        lambda leaf: leaf.dtype, initial
    )


def count(stack):
    x, done = sequence()[:, :CHUNK], starts()[:, :CHUNK]
    carry = stack.initialize_carry(KEY, (BATCH, zoo.WIDTH))
    params = stack.init(jax.random.key(1), carry, x, done)
    return sum(leaf.size for leaf in jax.tree.leaves(params))


@pytest.mark.parametrize(
    "stack",
    [
        lambda num_layers: repeat(zoo.gru(), num_layers),
        lambda num_layers: llama(zoo.gru(), num_layers, zoo.WIDTH),
        lambda num_layers: Tower(Highway(zoo.gru()), num_layers),
    ],
    ids=["repeat", "llama", "tower"],
)
def test_every_layer_of_a_stack_owns_its_weights(stack):
    one, two, three = (count(stack(num_layers)) for num_layers in (1, 2, 3))
    assert two - one == three - two > 0


def reference(a, b, init):
    cumulative_a, cumulative_b = jax.lax.associative_scan(
        binary_operator, (a, b), axis=1
    )
    return cumulative_b + cumulative_a * init[:, None]


def scans():
    names = ["associative", "sequential"]
    if jax.default_backend() == "gpu":
        names.append("pallas")
    return names


@pytest.mark.parametrize("name", scans())
def test_every_scan_matches_the_reference(name):
    keys = jax.random.split(jax.random.key(3), 3)
    a = jax.random.uniform(keys[0], (4, 16, 128)) * 0.9 + 0.05
    b = jax.random.uniform(keys[1], (4, 16, 128))
    init = jax.random.normal(keys[2], (4, 128))
    scan = get_scan_implementation(name)

    np.testing.assert_allclose(scan(a, b, init), reference(a, b, init), atol=1e-5)
    weight = jax.random.normal(jax.random.key(4), a.shape)
    mine = jax.grad(lambda *x: (scan(*x) * weight).sum(), argnums=(0, 1, 2))(a, b, init)
    want = jax.grad(lambda *x: (reference(*x) * weight).sum(), argnums=(0, 1, 2))(
        a, b, init
    )
    for got, expected in zip(mine, want):
        np.testing.assert_allclose(got, expected, atol=1e-4)


def test_the_pallas_scan_hands_widths_its_blocks_cannot_tile_to_the_associative_scan():
    keys = jax.random.split(jax.random.key(6), 3)
    a = jax.random.uniform(keys[0], (2, 8, 100), jnp.bfloat16)
    b = jax.random.uniform(keys[1], (2, 8, 100), jnp.bfloat16)
    init = jax.random.normal(keys[2], (2, 100), jnp.bfloat16)
    out = get_scan_implementation("pallas")(a, b, init)
    assert out.dtype == jnp.bfloat16
    exact = reference(*(x.astype(jnp.float32) for x in (a, b, init)))
    np.testing.assert_allclose(out.astype(jnp.float32), exact, rtol=1e-2, atol=1e-2)


def half_problem():
    keys = jax.random.split(jax.random.key(5), 3)
    a = jax.random.uniform(keys[0], (8, 64, 256)) * 0.9 + 0.05
    b = jax.random.uniform(keys[1], (8, 64, 256))
    init = jax.random.normal(keys[2], (8, 256))
    half = tuple(x.astype(jnp.bfloat16) for x in (a, b, init))
    return half, reference(*(x.astype(jnp.float32) for x in half))


def accumulated_in_half(a, b, init):
    def step(carry, inputs):
        decay, value = inputs
        carry = decay * carry + value
        return carry, carry

    _, outputs = jax.lax.scan(
        step, init, (jnp.moveaxis(a, 1, 0), jnp.moveaxis(b, 1, 0))
    )
    return jnp.moveaxis(outputs, 0, 1)


@pytest.mark.skipif(
    jax.default_backend() != "gpu", reason="the pallas scan needs a gpu"
)
def test_the_pallas_scan_stores_half_but_accumulates_in_single_precision():
    half, exact = half_problem()
    pallas = get_scan_implementation("pallas")(*half).astype(jnp.float32)
    drifted = accumulated_in_half(*half).astype(jnp.float32)
    assert np.max(np.abs(pallas - exact) / np.abs(exact)) <= float(
        jnp.finfo(jnp.bfloat16).eps
    )
    assert np.abs(pallas - exact).max() < np.abs(drifted - exact).max()


def test_an_rtu_remembers_an_impulse_for_many_steps():
    rnn = RNN(cell=RTUCell(features=8, r_min=0.9, r_max=0.999))
    impulse = jnp.zeros((1, 64, 3)).at[:, 0].set(1.0)
    done = jnp.zeros((1, 64), bool)
    params = rnn.init(jax.random.key(1), None, impulse, done)
    _, outputs = rnn.apply(params, None, impulse, done)
    assert float(jnp.abs(outputs[:, -1]).max()) > 1e-3


@pytest.mark.parametrize("name", [name for name in scans() if name != "associative"])
def test_a_scan_that_stores_half_returns_half(name):
    half = jnp.full((4, 16, 128), 0.5, jnp.bfloat16)
    init = jnp.zeros((4, 128), jnp.bfloat16)
    assert get_scan_implementation(name)(half, half, init).dtype == jnp.bfloat16


def logits():
    return jax.random.normal(jax.random.key(1), (256, 5)) * 2.0


def test_categorical_divides_by_temperature_and_is_greedy_at_zero():
    raw = logits()
    np.testing.assert_allclose(
        distributions.categorical(raw, 0.25).logits,
        jax.nn.log_softmax(raw / 0.25),
        rtol=1e-6,
        atol=1e-6,
    )
    greedy = distributions.categorical(raw, 0.0)
    action, log_prob = greedy.sample_and_log_prob(seed=KEY)
    np.testing.assert_array_equal(action, jnp.argmax(raw, axis=-1))
    np.testing.assert_array_equal(log_prob, 0.0)
    np.testing.assert_array_equal(greedy.entropy(), 0.0)


def test_categorical_keeps_the_raw_output_as_preferences():
    raw = logits()
    distribution = distributions.categorical(raw, 0.5)
    np.testing.assert_array_equal(distribution.preferences, raw)
    np.testing.assert_array_equal(
        distributions.categorical(raw).logits, jax.nn.log_softmax(raw)
    )


def test_categorical_accepts_a_traced_temperature():
    raw = logits()
    sample = jax.jit(
        lambda temperature: distributions.categorical(raw, temperature).sample(seed=KEY)
    )
    np.testing.assert_array_equal(sample(0.0), jnp.argmax(raw, axis=-1))


def test_distributions_compute_in_single_precision():
    half = logits().astype(jnp.bfloat16)
    assert distributions.categorical(half).logits.dtype == jnp.float32
    assert distributions.gaussian(half[:, :4]).mean().dtype == jnp.float32


def test_independent_categoricals_sum_over_the_reinterpreted_axis():
    raw = logits().reshape(64, 4, 5)
    distribution = distributions.categorical(raw, reinterpreted_batch_ndims=1)
    action = distribution.sample(seed=KEY)
    assert action.shape == (64, 4)
    expected = jnp.take_along_axis(jax.nn.log_softmax(raw), action[..., None], -1)
    np.testing.assert_allclose(
        distribution.log_prob(action), expected[..., 0].sum(-1), rtol=1e-6
    )


def test_epsilon_greedy_temperature_is_epsilon():
    q_values = logits()
    greedy = distributions.epsilon_greedy(q_values, 0.0)
    np.testing.assert_array_equal(greedy.preferences, q_values)
    np.testing.assert_array_equal(greedy.sample(seed=KEY), jnp.argmax(q_values, -1))
    np.testing.assert_allclose(distributions.epsilon_greedy(q_values, 1.0).probs, 0.2)


def test_gaussian_temperature_scales_the_deviation():
    outputs = jax.random.normal(jax.random.key(2), (32, 6))
    mean, scale = jnp.split(outputs, 2, axis=-1)
    distribution = distributions.gaussian(outputs)
    np.testing.assert_allclose(distribution.scale_diag, jax.nn.softplus(scale) + 1e-3)
    np.testing.assert_allclose(
        distributions.gaussian(outputs, 0.5).scale_diag, 0.5 * distribution.scale_diag
    )
    np.testing.assert_array_equal(
        distributions.gaussian(outputs, 0.0).sample(seed=KEY), mean
    )


def test_squashed_gaussian_is_bounded_and_greedy_at_zero():
    outputs = jax.random.normal(jax.random.key(3), (32, 6))
    mean, _ = jnp.split(outputs, 2, axis=-1)
    assert jnp.all(
        jnp.abs(distributions.squashed_gaussian(outputs).sample(seed=KEY)) < 1.0
    )
    np.testing.assert_array_equal(
        distributions.squashed_gaussian(outputs, 0.0).sample(seed=KEY), jnp.tanh(mean)
    )


@pytest.mark.parametrize(
    "head, width",
    [(Categorical, 5), (EpsilonGreedy, 5), (Gaussian, 6), (SquashedGaussian, 6)],
    ids=["categorical", "epsilon_greedy", "gaussian", "squashed_gaussian"],
)
def test_a_head_keeps_its_layer_parameters(head, width):
    x = jax.random.normal(jax.random.key(5), (3, 8))
    plain = Network(head=nn.Dense(width)).init(jax.random.key(4), x)
    wrapped = Network(head=head(nn.Dense(width))).init(
        jax.random.key(4), x, temperature=1.0
    )
    jax.tree.map(np.testing.assert_array_equal, plain, wrapped)


def test_the_chunked_categorical_matches_the_categorical_over_its_unembedding():
    tokens = jax.random.randint(jax.random.key(7), (5, 11), 0, 97)
    actions = jax.random.randint(jax.random.key(8), (5, 11), 0, 97)

    class Model(nn.Module):
        chunked: bool

        @nn.compact
        def __call__(self, tokens, temperature):
            embed = Embed(97, 16)
            head = (
                ChunkedCategorical(embed, chunk_size=7)
                if self.chunked
                else Categorical(Unembed(embed=embed))
            )
            return head(nn.Dense(16)(embed(tokens)), temperature)

    params = Model(False).init(jax.random.key(9), tokens, 1.0)

    def loss(params, chunked):
        dist = Model(chunked).apply(params, tokens, 0.7)
        return (dist.log_prob(actions) + dist.entropy()).sum()

    np.testing.assert_allclose(loss(params, True), loss(params, False), rtol=1e-6)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-6),
        jax.grad(loss)(params, True),
        jax.grad(loss)(params, False),
    )
    greedy = [Model(c).apply(params, tokens, 0.0) for c in (True, False)]
    np.testing.assert_array_equal(*(d.sample(seed=KEY) for d in greedy))


def test_actor_critic_tempers_only_the_actor():
    x = jax.random.normal(jax.random.key(6), (3, 8))
    network = Network(
        head=ActorCritic(actor=Categorical(nn.Dense(5)), critic=nn.Dense(1))
    )
    params = network.init(jax.random.key(4), x, temperature=1.0)
    distribution, value = network.apply(params, x, temperature=1.0)
    greedy, greedy_value = network.apply(params, x, temperature=0.0)
    np.testing.assert_array_equal(
        greedy.sample(seed=KEY), jnp.argmax(distribution.logits, axis=-1)
    )
    np.testing.assert_array_equal(value, greedy_value)


def test_a_half_precision_critic_reports_its_value_in_single_precision():
    x = jax.random.normal(jax.random.key(6), (3, 8))
    critic = nn.Dense(1, dtype=jnp.bfloat16)
    network = Network(head=ActorCritic(actor=Categorical(nn.Dense(5)), critic=critic))
    params = network.init(jax.random.key(4), x, temperature=1.0)
    _, value = network.apply(params, x, temperature=1.0)
    assert value.dtype == jnp.float32


@pytest.mark.parametrize("name", zoo.TORSOS)
def test_the_network_forwards_temperature_past_every_torso(name):
    network = Network(
        feature_extractor=FeatureExtractor(nn.Dense(zoo.WIDTH)),
        torso=zoo.TORSOS[name](),
        head=Categorical(nn.Dense(5)),
    )
    x = sequence()[:, :CHUNK]
    done = starts()[:, :CHUNK]
    carry = network.initialize_carry(KEY, (BATCH, zoo.WIDTH))
    params = network.init(jax.random.key(9), x, done=done, carry=carry, temperature=1.0)
    _, distribution = network.apply(params, x, done=done, carry=carry, temperature=1.0)
    _, greedy = network.apply(params, x, done=done, carry=carry, temperature=0.0)
    np.testing.assert_array_equal(
        greedy.sample(seed=KEY), jnp.argmax(distribution.logits, axis=-1)
    )


def plain():
    return Network(feature_extractor=FeatureExtractor(nn.Dense(8)), head=nn.Dense(2))


def test_init_keeps_only_parameters():
    assert list(plain().init(jax.random.key(0), jnp.ones((3, 4)))) == ["params"]


def test_the_forward_pass_sows_the_features_the_head_sees():
    obs = jnp.ones((3, 4))
    network = plain()
    variables = network.init(jax.random.key(0), obs)
    output, intermediates = network.apply(variables, obs, mutable="intermediates")
    features = intermediates["intermediates"]["features"]
    head = variables["params"]["head"]
    np.testing.assert_allclose(
        output, features @ head["kernel"] + head["bias"], rtol=1e-6
    )
    np.testing.assert_array_equal(network.apply(variables, obs), output)


def test_running_norm_tracks_exact_running_statistics_and_freezes_when_immutable():
    layer = RunningNorm()
    first = jax.random.normal(jax.random.key(0), (64, 4)) * 3.0 + 7.0
    second = jax.random.normal(jax.random.key(1), (32, 4)) * 5.0 - 2.0
    variables = layer.init(jax.random.key(2), first)

    np.testing.assert_allclose(layer.apply(variables, first), first, rtol=1e-6)

    _, updated = layer.apply(variables, first, mutable=["batch_stats"])
    _, updated = layer.apply(updated, second, mutable=["batch_stats"])
    combined = np.concatenate([np.asarray(first), np.asarray(second)], axis=0)

    stats = updated["batch_stats"]
    assert float(stats["count"]) == 96.0
    np.testing.assert_allclose(stats["mean"], combined.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(
        stats["m2"] / stats["count"], combined.var(axis=0), rtol=1e-5
    )

    normalized = np.asarray(layer.apply(updated, jnp.asarray(combined)))
    np.testing.assert_allclose(normalized.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(normalized.std(axis=0), 1.0, atol=1e-5)

    sequence = jnp.broadcast_to(first[:, None, :], (64, 3, 4))
    assert layer.apply(updated, sequence).shape == (64, 3, 4)


def test_running_norm_stats_survive_evaluation_and_checkpoint_roundtrip(tmp_path):
    from dummies import corridor

    from boonta.artifacts import Checkpoint
    from boonta.loggers import OrbaxLogger
    from boonta.utils import load_checkpoint

    podracer = zoo.ppo(
        corridor(),
        num_envs=8,
        num_steps=4,
        feature_extractor=FeatureExtractor(observation_extractor=RunningNorm()),
    )
    initial = podracer.init(jax.random.key(0))
    trained, _ = podracer.train(initial, jax.random.key(1), 2 * podracer.batch_size)
    stats = trained.algorithm_state.params["batch_stats"]
    assert float(stats["feature_extractor"]["observation_extractor"]["count"]) > 0.0

    evaluated, _ = podracer.evaluate(
        trained,
        jax.random.key(2),
        4 * podracer.environment.num_envs * podracer.environment.num_agents,
    )
    jax.tree.map(
        np.testing.assert_array_equal,
        stats,
        evaluated.algorithm_state.params["batch_stats"],
    )

    logger = OrbaxLogger(str(tmp_path / "checkpoints"))
    logger.log_artifact(Checkpoint()(None, None, trained, {}), step=64)
    logger.finish()
    restored = load_checkpoint(tmp_path, podracer.init(jax.random.key(3)))
    jax.tree.map(
        np.testing.assert_array_equal,
        stats,
        restored.algorithm_state.params["batch_stats"],
    )


@pytest.fixture
def gpu(monkeypatch):
    def install(capability):
        device = SimpleNamespace(
            platform="gpu", device_kind="NVIDIA GeForce", compute_capability=capability
        )
        monkeypatch.setattr(jax, "local_devices", lambda: [device])

    return install


def test_attention_runs_on_xla_off_nvidia():
    implementation, _ = get_attention_implementation(64, 16)
    assert implementation == "xla"


@pytest.mark.parametrize(
    "capability, head_dim, lengths, expected",
    [
        ("8.6", 64, (16, 16), "cudnn"),
        ("8.6", 64, (15, 15), "xla"),
        ("8.6", 12, (16, 16), "xla"),
        ("8.6", 192, (16, 16), "xla"),
        ("9.0", 192, (16, 16), "cudnn"),
        ("7.5", 64, (16, 16), "xla"),
    ],
)
def test_attention_picks_cudnn_only_where_it_runs(
    gpu, capability, head_dim, lengths, expected
):
    gpu(capability)
    implementation, _ = get_attention_implementation(head_dim, *lengths)
    assert implementation == expected


def language_model():
    return Qwen3(
        features=16,
        num_layers=1,
        num_heads=2,
        num_groups=1,
        head_dim=8,
        hidden_dim=32,
        max_wavelength=10_000.0,
        context_length=32,
    )


class ChunkedLanguageModel(nn.Module):
    budget: int | None = None

    def setup(self):
        self.embed = nn.Embed(50, 16)
        self.language_model = language_model()
        self.torso = Chunked(self.language_model, budget=self.budget)

    def __call__(self, carry, tokens, valid, done):
        return self.torso(carry, Chunk(self.embed(tokens), valid), done)

    def stream(self, carry, tokens):
        _, y = self.language_model(
            carry, self.embed(tokens), jnp.zeros(tokens.shape, bool)
        )
        return y


TOKENS = jax.random.randint(jax.random.key(0), (2, 5, 8), 10, 50)
VALID = jnp.asarray(
    [
        [[1] * 8, [1] + [0] * 7, [1] + [0] * 7, [0] + [1] * 7, [1] + [0] * 7],
        [
            [0] + [1] * 7,
            [1] + [0] * 7,
            [1, 1, 1, 0, 0, 0, 0, 0],
            [1] + [0] * 7,
            [1] + [0] * 7,
        ],
    ],
    bool,
)
DONE = jnp.asarray([[1, 0, 0, 1, 0], [1, 0, 0, 0, 0]], bool)


def stream_outputs(model, params):
    tokens, valid, done = map(np.asarray, (TOKENS, VALID, DONE))
    num_rows, num_steps, _ = tokens.shape
    episodes, positions = [], []
    for row in range(num_rows):
        for step in range(num_steps):
            if done[row, step]:
                episodes.append([])
            episodes[-1].extend(
                int(t) for t, v in zip(tokens[row, step], valid[row, step]) if v
            )
            positions.append((row, step, len(episodes) - 1, len(episodes[-1]) - 1))
    width = max(map(len, episodes))
    padded = jnp.asarray(
        [episode + [0] * (width - len(episode)) for episode in episodes]
    )
    carry = language_model().initialize_carry(None, (len(episodes), width))
    streamed = np.asarray(
        jax.jit(lambda c, t: model.apply(params, c, t, method=model.stream))(
            carry, padded
        )
    )
    outputs = np.zeros((num_rows, num_steps, 16), np.float32)
    for row, step, episode, index in positions:
        outputs[row, step] = streamed[episode, index]
    return outputs


@pytest.fixture(scope="module")
def chunked_reference():
    model = ChunkedLanguageModel(budget=None)
    carry = language_model().initialize_carry(None, (2, 1))
    params = model.init(jax.random.key(1), carry, TOKENS, VALID, DONE)
    return params, stream_outputs(model, params)


@pytest.mark.parametrize("budget", [None, 24])
def test_chunked_masked_tokens_match_the_token_stream(budget, chunked_reference):
    params, expected = chunked_reference
    model = ChunkedLanguageModel(budget=budget)
    carry = language_model().initialize_carry(None, (2, 1))
    apply = jax.jit(
        lambda carry, tokens, valid, done: model.apply(
            params, carry, tokens, valid, done
        )
    )

    _, whole = apply(carry, TOKENS, VALID, DONE)
    np.testing.assert_allclose(whole, expected, atol=1e-4)

    _, num_steps, _ = TOKENS.shape
    steps = []
    for step in range(num_steps):
        carry, y = apply(
            carry,
            TOKENS[:, step : step + 1],
            VALID[:, step : step + 1],
            DONE[:, step : step + 1],
        )
        steps.append(y)
    np.testing.assert_allclose(jnp.concatenate(steps, axis=1), expected, atol=1e-4)


def test_chunked_refuses_more_tokens_than_its_budget():
    model = ChunkedLanguageModel(budget=8)
    carry = language_model().initialize_carry(None, (2, 1))
    params = model.init(
        jax.random.key(1), carry, TOKENS[:, :1], VALID[:, :1], DONE[:, :1]
    )
    with pytest.raises(Exception, match="budget"):
        jax.block_until_ready(model.apply(params, carry, TOKENS, VALID, DONE))


class Tokens(nn.Module):
    embed: nn.Embed

    @nn.compact
    def __call__(self, obs, action=None):
        return self.embed(obs)


@pytest.mark.parametrize("model", [1, 2], ids=["fsdp", "fsdp-and-tensor"])
def test_a_quantized_lora_qwen3_carries_its_labels_and_shards_its_forward_exactly(
    model,
):
    from jax.sharding import PartitionSpec as P
    from jax.sharding import auto_axes

    from boonta import Timestep
    from boonta.networks import LoRA, Network, Qwen3, Unembed, quantize
    from boonta.networks.pretrained import init_fn
    from boonta.podracers.anakin import AnakinState
    from boonta.utils import get_partition_spec, mesh

    qwen3 = Qwen3(
        features=32,
        num_layers=2,
        num_heads=4,
        num_groups=2,
        head_dim=8,
        hidden_dim=48,
        max_wavelength=10000.0,
        context_length=16,
    )
    x, done = jnp.zeros((2, 3, 32)), jnp.zeros((2, 3), bool)
    base = nn.unbox(
        qwen3.init(jax.random.key(0), qwen3.initialize_carry(None, x.shape), x, done)
    )["params"]
    table = np.asarray(jax.random.normal(jax.random.key(1), (64, 32)))
    embed = nn.Embed(
        64, 32, embedding_init=nn.with_partitioning(init_fn(table), ("model", "data"))
    )
    network = Network(
        feature_extractor=Tokens(embed=embed),
        torso=LoRA(
            block=qwen3, params=jax.tree.map(np.asarray, quantize(base)), rank=2
        ),
        head=Categorical(Unembed(embed=embed)),
    )
    obs = jax.random.randint(jax.random.key(2), (8, 3), 1, 64)
    done = jnp.zeros((8, 3), bool)

    def build(key):
        carry = network.initialize_carry(key, (8, 3, 1))
        params = network.init(key, obs, done=done, carry=carry, temperature=1.0)
        return AnakinState(
            timestep=Timestep(obs=obs),
            environment_state=None,
            carry=carry,
            algorithm_state=params,
            step=jnp.array(0),
        )

    def logits(state):
        _, dist = network.apply(
            state.algorithm_state, obs, done=done, carry=state.carry, temperature=1.0
        )
        return dist.logits

    replicated = jax.jit(lambda key: logits(nn.unbox(build(key))))(jax.random.key(3))
    with jax.set_mesh(mesh(4, model=model)):
        shapes = jax.eval_shape(auto_axes(build, out_sharding=P()), jax.random.key(3))
        partition_spec = get_partition_spec(shapes)
        state = jax.jit(
            auto_axes(lambda key: nn.unbox(build(key)), out_sharding=partition_spec)
        )(jax.random.key(3))
        sharded = jax.jit(auto_axes(logits, out_sharding=P()))(state)
    data = 4 // model

    query = state.algorithm_state["frozen_params"]["torso"]["base"]["layers_0"][
        "attention"
    ]["query"]["kernel"]
    assert query.values.addressable_shards[0].data.shape == (32 // data, 4 // model, 8)
    assert query.scale.addressable_shards[0].data.shape == (1, 1, 8)
    down = state.algorithm_state["frozen_params"]["torso"]["base"]["layers_0"][
        "swi_glu"
    ]["down"]["kernel"]
    assert down.values.addressable_shards[0].data.shape == (48 // model, 32 // data)
    embedding = state.algorithm_state["params"]["feature_extractor"]["embed"][
        "embedding"
    ]
    assert embedding.addressable_shards[0].data.shape == (64 // model, 32 // data)
    assert state.carry[0].key.addressable_shards[0].data.shape == (
        8 // data,
        16,
        2 // model,
        8,
    )
    np.testing.assert_allclose(sharded, replicated, rtol=1e-5, atol=1e-5)


def delta_rule_implementations():
    names = ["chunkwise"]
    if jax.default_backend() == "gpu":
        names.append("pallas")
    return names


@pytest.mark.parametrize("name", delta_rule_implementations())
@pytest.mark.parametrize("steps", [1, 7, 16, 20])
def test_every_delta_rule_matches_the_recurrent_reference(name, steps):
    batch, heads, key_dim, value_dim = 2, 2, 16, 16
    keys = jax.random.split(jax.random.key(11 + steps), 7)
    q = jax.random.normal(keys[0], (batch, steps, heads, key_dim))
    k = jax.random.normal(keys[1], (batch, steps, heads, key_dim))
    k = k / jnp.linalg.norm(k, axis=-1, keepdims=True)
    v = jax.random.normal(keys[2], (batch, steps, heads, value_dim))
    beta = jax.nn.sigmoid(jax.random.normal(keys[3], (batch, steps, heads))) * 1.5
    log_alpha = -jax.nn.softplus(jax.random.normal(keys[4], (batch, steps, heads))) * 0.2
    done = jnp.zeros((batch, steps), bool)
    if steps > 3:
        done = done.at[0, 3].set(True)
    if steps > 9:
        done = done.at[1, 9].set(True)
    init = jax.random.normal(keys[5], (batch, heads, key_dim, value_dim)) * 0.1

    impl = get_delta_rule_implementation(name)
    ref = get_delta_rule_implementation("recurrent")

    got_state, got_out = impl(q, k, v, beta, log_alpha, done, init, chunk_size=16)
    want_state, want_out = ref(q, k, v, beta, log_alpha, done, init, chunk_size=16)
    np.testing.assert_allclose(got_out, want_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got_state, want_state, rtol=1e-4, atol=1e-4)

    w_out = jax.random.normal(keys[6], want_out.shape)
    w_state = jax.random.normal(jax.random.key(99), want_state.shape)

    def objective(fn, q, k, v, beta, log_alpha, init):
        state, out = fn(q, k, v, beta, log_alpha, done, init, chunk_size=16)
        return (out * w_out).sum() + (state * w_state).sum()

    mine = jax.grad(
        lambda *args: objective(impl, *args), argnums=(0, 1, 2, 3, 4, 5)
    )(q, k, v, beta, log_alpha, init)
    want = jax.grad(
        lambda *args: objective(ref, *args), argnums=(0, 1, 2, 3, 4, 5)
    )(q, k, v, beta, log_alpha, init)
    for g_got, g_want in zip(mine, want):
        np.testing.assert_allclose(g_got, g_want, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("steps", [1, 7, 16, 20])
def test_chunkwise_precision_matches_the_recurrent_reference(steps):
    batch, heads, key_dim = 2, 2, 16
    keys = jax.random.split(jax.random.key(21 + steps), 7)
    q = jax.random.normal(keys[0], (batch, steps, heads, key_dim))
    k = jax.random.normal(keys[1], (batch, steps, heads, key_dim))
    k = k / jnp.linalg.norm(k, axis=-1, keepdims=True)
    inv_r = jax.nn.softplus(jax.random.normal(keys[2], (batch, steps, heads))) + 0.1
    log_lambda = (
        -jax.nn.softplus(jax.random.normal(keys[3], (batch, steps, heads))) * 0.2
    )
    done = jnp.zeros((batch, steps), bool)
    if steps > 3:
        done = done.at[0, 3].set(True)
    if steps > 11:
        done = done.at[1, 11].set(True)
    raw = jax.random.normal(keys[4], (batch, heads, key_dim, key_dim)) * 0.1
    init = jnp.einsum("bhik,bhjk->bhij", raw, raw)

    impl = get_precision_implementation("chunkwise")
    ref = get_precision_implementation("recurrent")

    got_prec, got_rk, got_rq = impl(q, k, inv_r, log_lambda, done, init, chunk_size=8)
    want_prec, want_rk, want_rq = ref(q, k, inv_r, log_lambda, done, init, chunk_size=8)
    np.testing.assert_allclose(got_prec, want_prec, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got_rk, want_rk, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got_rq, want_rq, rtol=1e-4, atol=1e-4)

    w_rk = jax.random.normal(keys[5], want_rk.shape)
    w_rq = jax.random.normal(keys[6], want_rq.shape)

    def objective(fn, q, k, inv_r, log_lambda, init):
        prec, rk, rq = fn(q, k, inv_r, log_lambda, done, init, chunk_size=8)
        return (rk * w_rk).sum() + (rq * w_rq).sum() + prec.sum()

    mine = jax.grad(lambda *args: objective(impl, *args), argnums=(0, 1, 2, 3, 4))(
        q, k, inv_r, log_lambda, init
    )
    want = jax.grad(lambda *args: objective(ref, *args), argnums=(0, 1, 2, 3, 4))(
        q, k, inv_r, log_lambda, init
    )
    for g_got, g_want in zip(mine, want):
        np.testing.assert_allclose(g_got, g_want, rtol=1e-3, atol=1e-3)


def test_akf_with_active_rotations_matches_across_chunks_and_resets():
    torso = LinearAttention(
        cell=AssociativeKalmanFilterCell(features=zoo.WIDTH, num_heads=4), chunk_size=4
    )
    x, done = sequence(), starts(5)
    carry = torso.initialize_carry(KEY, (BATCH, zoo.WIDTH))
    params = torso.init(jax.random.key(7), carry, x[:, :CHUNK], done[:, :CHUNK])

    cell_params = dict(params["params"]["cell"])
    for name, seed in (("key_rotation", 13), ("value_rotation", 14)):
        kernel = cell_params[name]["kernel"]
        cell_params[name] = {
            **cell_params[name],
            "kernel": jax.random.normal(jax.random.key(seed), kernel.shape) * 0.25,
        }
    params = {"params": {"cell": cell_params}}

    carry_chunked, out_chunked = run(torso, params, x, done, CHUNK)
    carry_stepped, out_stepped = run(torso, params, x, done, 1)
    np.testing.assert_allclose(out_chunked, out_stepped, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        carry_chunked.state, carry_stepped.state, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        carry_chunked.precision, carry_stepped.precision, rtol=1e-4, atol=1e-4
    )

    _, fresh = run(torso, params, x[:, 5:], starts()[:, : LENGTH - 5], 1)
    np.testing.assert_allclose(out_chunked[:, 5:], fresh, rtol=1e-4, atol=1e-4)


def test_akf_stacks_own_separate_weights():
    for stack in (
        lambda n: repeat(zoo.akf(), n),
        lambda n: llama(zoo.akf(), n, zoo.WIDTH),
        lambda n: Tower(Highway(zoo.akf()), n),
        lambda n: repeat(zoo.gated_delta_net(), n),
    ):
        one, two, three = (count(stack(num_layers)) for num_layers in (1, 2, 3))
        assert two - one == three - two > 0


def test_akf_uncertainty_tracks_observation_frequency_and_staleness():
    precision_fn = get_precision_implementation("chunkwise")
    key_dim = 8
    e0 = jnp.zeros((key_dim,)).at[0].set(1.0)
    e1 = jnp.zeros((key_dim,)).at[1].set(1.0)
    k = jnp.stack([e0, e0, e0, e1, e1, e1, e0])[None, :, None, :]
    q = k
    inv_r = jnp.full((1, 7, 1), 10.0)
    log_lambda = jnp.full((1, 7, 1), -0.5)
    done = jnp.zeros((1, 7), bool).at[:, 0].set(True)
    init = jnp.zeros((1, 1, key_dim, key_dim))

    _, rho_k, _ = precision_fn(q, k, inv_r, log_lambda, done, init, chunk_size=4)
    beta = 1.0 / (1.0 + (1.0 / inv_r) * (1.0 + rho_k))
    betas = np.asarray(beta[0, :, 0])
    assert betas[0] > betas[1] > betas[2]
    assert np.isclose(betas[3], betas[0], atol=1e-5)
    assert betas[6] > betas[2]


def test_akf_control_split_is_blind_to_obs_and_innovation_does_not_collapse_obs_encoder():
    control_dim = 8
    torso = LinearAttention(
        cell=AssociativeKalmanFilterCell(features=zoo.WIDTH, num_heads=4, control_dim=control_dim),
        chunk_size=4,
    )
    x = sequence()
    done = starts()
    carry = torso.initialize_carry(KEY, (BATCH, zoo.WIDTH))
    params = torso.init(jax.random.key(7), carry, x, done)

    cell = torso.cell
    cell_params = {"params": params["params"]["cell"]}
    x_alt = x.at[..., :-control_dim].set(x[..., :-control_dim] * 3.0 + 1.0)
    proj1 = cell.apply(cell_params, x)
    proj2 = cell.apply(cell_params, x_alt)
    for idx in (3, 4, 5, 6, 7, 8, 9):
        np.testing.assert_array_equal(proj1[idx], proj2[idx])

    def innov_loss(p):
        _, variables = torso.apply(p, carry, x, done, mutable=["intermediates"])
        nll = variables["intermediates"]["cell"]["innovation"]
        valid = 1.0 - done.astype(jnp.float32)
        return jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)

    grads = jax.grad(innov_loss)(params)["params"]["cell"]
    assert float(jnp.linalg.norm(grads["obs_noise"]["kernel"])) > 0.0
    assert float(jnp.linalg.norm(grads["key_rotation"]["kernel"])) > 0.0
    assert float(jnp.linalg.norm(grads["value_rotation"]["kernel"])) > 0.0

    def last_step_innov_from_last_x(last_obs):
        x_mod = x.at[:, -1, :-control_dim].set(last_obs)
        _, variables = torso.apply(params, carry, x_mod, done, mutable=["intermediates"])
        return variables["intermediates"]["cell"]["innovation"][:, -1].sum()

    g_last_obs = jax.grad(last_step_innov_from_last_x)(x[:, -1, :-control_dim])
    assert jnp.isfinite(g_last_obs).all()


@pytest.mark.parametrize("name", delta_rule_implementations())
def test_delta_rule_additive_predict_and_prior_pred_match_recurrent(name):
    batch, steps, heads, dim = 2, 36, 2, 16
    keys = jax.random.split(jax.random.key(29), 8)
    q = jax.random.normal(keys[0], (batch, steps, heads, dim))
    k = jax.random.normal(keys[1], (batch, steps, heads, dim))
    k = k / jnp.linalg.norm(k, axis=-1, keepdims=True)
    v = jax.random.normal(keys[2], (batch, steps, heads, dim))
    beta = 0.7 * jax.nn.sigmoid(jax.random.normal(keys[3], (batch, steps, heads)))
    log_alpha = -0.15 * jax.nn.softplus(
        jax.random.normal(keys[4], (batch, steps, heads))
    )
    add_k = jax.random.normal(keys[5], (batch, steps, heads, dim))
    add_k = add_k / jnp.linalg.norm(add_k, axis=-1, keepdims=True)
    add_v = 0.25 * jax.random.normal(keys[6], (batch, steps, heads, dim))
    done = jnp.zeros((batch, steps), bool).at[:, 0].set(True).at[0, 13].set(True)
    done = done.at[1, 21].set(True)
    add_v = jnp.where(done[:, :, None, None], 0.0, add_v)
    init = jax.random.normal(keys[7], (batch, heads, dim, dim)) * 0.2

    ref_fn = get_delta_rule_implementation("recurrent")
    impl_fn = get_delta_rule_implementation(name)

    def run(fn, q, k, v, beta, log_alpha, init, add_k, add_v):
        return fn(
            q,
            k,
            v,
            beta,
            log_alpha,
            done,
            init,
            chunk_size=16,
            add_k=add_k,
            add_v=add_v,
            return_pred=True,
        )

    args = (q, k, v, beta, log_alpha, init, add_k, add_v)
    ref_state, (ref_out, ref_pred) = run(ref_fn, *args)
    got_state, (got_out, got_pred) = run(impl_fn, *args)
    np.testing.assert_allclose(got_state, ref_state, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(got_out, ref_out, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(got_pred, ref_pred, atol=1e-4, rtol=1e-4)

    def scalar_loss(fn, *xs):
        state, (out, pred) = run(fn, *xs)
        return jnp.sum(state**2) + jnp.sum(out**2) + jnp.sum(pred**2)

    diff_args = (0, 1, 2, 3, 4, 5, 6, 7)
    ref_grads = jax.grad(lambda *xs: scalar_loss(ref_fn, *xs), argnums=diff_args)(*args)
    got_grads = jax.grad(lambda *xs: scalar_loss(impl_fn, *xs), argnums=diff_args)(
        *args
    )
    for ref_g, got_g in zip(ref_grads, got_grads):
        np.testing.assert_allclose(got_g, ref_g, atol=2e-3, rtol=2e-3)
