import math
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from dummies import Episodes, demonstrations, flatten
from jax.sharding import NamedSharding

from boonta.algorithms.bc import BC
from boonta.algorithms.dqn import DQN
from boonta.algorithms.fast_td3 import FastTD3
from boonta.algorithms.flow_grpo import FlowGRPO
from boonta.algorithms.grpo import GRPO
from boonta.algorithms.iql import IQL
from boonta.algorithms.mpi import MPI, WorldModel
from boonta.algorithms.ppo import PPO
from boonta.algorithms.pqn import PQN
from boonta.algorithms.recurrent_bc import RecurrentBC
from boonta.algorithms.recurrent_dqn import RecurrentDQN
from boonta.algorithms.recurrent_grpo import RecurrentGRPO
from boonta.algorithms.recurrent_ppo import RecurrentPPO
from boonta.algorithms.recurrent_pqn import RecurrentPQN
from boonta.algorithms.recurrent_sac import RecurrentSAC
from boonta.algorithms.reppo import REPPO
from boonta.algorithms.sac import SAC
from boonta.algorithms.wrappers import TCO, Magnet
from boonta.buffers import make_blockwise_buffer
from boonta.environments.wrappers import (
    Group,
    RecordEpisodeStatistics,
    SameStepAutoReset,
)
from boonta.networks import (
    RNN,
    SSM,
    ActorCritic,
    Categorical,
    EpsilonGreedy,
    FeatureExtractor,
    FixedGaussian,
    Gaussian,
    Highway,
    MinGRUCell,
    Network,
    RTUCell,
    SelfAttention,
    SquashedDeterministic,
    SquashedGaussian,
    Tower,
    causal_attention_mask,
    llama,
    repeat,
)
from boonta.networks.layers import Identity, Parameter
from boonta.podracers import anakin, quadinaros, sebulba
from boonta.utils import mesh

WIDTH = 32


def discrete(environment) -> bool:
    return jnp.issubdtype(environment.action_space().dtype, jnp.integer)


def num_actions(environment) -> int:
    return environment.action_space().num_actions


def action_dim(environment) -> int:
    dim, *_ = environment.action_space().shape
    return dim


def encoder():
    return FeatureExtractor(
        observation_extractor=nn.Sequential(
            [nn.Dense(WIDTH), nn.relu, nn.Dense(WIDTH), nn.relu]
        )
    )


def megatron():
    return FeatureExtractor(
        observation_extractor=nn.Sequential(
            [
                nn.Dense(
                    WIDTH,
                    kernel_init=nn.with_partitioning(
                        nn.initializers.lecun_normal(), ("data", "model")
                    ),
                    bias_init=nn.with_partitioning(
                        nn.initializers.zeros_init(), ("model",)
                    ),
                ),
                nn.relu,
                nn.Dense(
                    WIDTH,
                    kernel_init=nn.with_partitioning(
                        nn.initializers.lecun_normal(), ("model", "data")
                    ),
                ),
                nn.relu,
            ]
        )
    )


def gru(dtype=None):
    return RNN(cell=nn.GRUCell(features=WIDTH, dtype=dtype))


def min_gru(dtype=None):
    return SSM(cell=MinGRUCell(features=WIDTH, dtype=dtype))


def rtu(dtype=None):
    return RNN(cell=RTUCell(features=WIDTH, dtype=dtype))


def attention(context_length=4, dtype=None):
    return SelfAttention(
        features=WIDTH,
        num_heads=2,
        context_length=context_length,
        attention_mask=causal_attention_mask,
        dtype=dtype,
    )


def highway(dtype=None):
    return Tower(block=Highway(blocks=min_gru(dtype), dtype=dtype), num_layers=2)


def llama_stack(dtype=None):
    return llama(attention(dtype=dtype), num_layers=2, features=WIDTH, dtype=dtype)


def repeated(dtype=None):
    return repeat(min_gru(dtype), num_layers=2)


TORSOS = {
    "gru": gru,
    "min_gru": min_gru,
    "rtu": rtu,
    "attention-one-rollout": partial(attention, 4),
    "attention-longer-than-a-rollout": partial(attention, 6),
    "highway": highway,
    "llama": llama_stack,
    "repeat": repeated,
}


def policy(environment):
    if discrete(environment):
        shape = environment.action_space().shape
        if environment.num_agents > 1:
            shape = shape[1:]
        return Categorical(
            nn.DenseGeneral((*shape, num_actions(environment))),
            reinterpreted_batch_ndims=len(shape),
        )
    return Gaussian(nn.Dense(2 * action_dim(environment)))


def critics(torso=None):
    return Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Identity(), action_extractor=Identity()
        ),
        torso=torso,
        head=nn.vmap(
            nn.Sequential,
            in_axes=None,
            out_axes=0,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            axis_size=2,
        )([nn.Dense(WIDTH), nn.relu, nn.Dense(WIDTH), nn.relu, nn.Dense(1)]),
    )


def adam(learning_rate=3e-3):
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate))


def explore(num_steps):
    return optax.linear_schedule(1.0, 0.05, num_steps)


def transitions(num_envs, capacity=4096, batch_size=64):
    return make_blockwise_buffer(
        max_size=capacity,
        min_length_time_axis=max(2, batch_size // num_envs),
        sample_batch_size=batch_size,
        add_batch_size=num_envs,
        sample_sequence_length=2,
        period=1,
    )


def trajectories(num_envs, length=8, capacity=4096, batch_size=32):
    return make_blockwise_buffer(
        max_size=capacity,
        min_length_time_axis=length,
        sample_batch_size=batch_size,
        add_batch_size=num_envs,
        sample_sequence_length=length,
        period=1,
    )


def wrap(environment, num_envs, gamma=0.99):
    environment = SameStepAutoReset(environment, num_envs=num_envs)
    return RecordEpisodeStatistics(environment, gamma=gamma)


def group(environment, num_envs, num_steps, group_size, gamma=0.99):
    environment = SameStepAutoReset(environment, num_envs=num_envs)
    environment = Group(environment, num_steps=num_steps, group_size=group_size)
    return RecordEpisodeStatistics(environment, gamma=gamma)


def shards_as(leaf, spec):
    return leaf.sharding.is_equivalent_to(
        NamedSharding(leaf.sharding.mesh, spec), leaf.ndim
    )


def online(algorithm, environment, num_envs, num_steps, devices=1):
    jax.set_mesh(mesh(devices))
    return anakin.Anakin(algorithm, environment, rollout_length=num_steps)


def asynchronous(algorithm, environment, num_envs, num_steps, actors=2):
    jax.set_mesh(mesh(actors))
    return sebulba.Sebulba(algorithm, environment, rollout_length=num_steps)


def offline(algorithm, environment, dataset, batch_shape, num_envs=16):
    jax.set_mesh(mesh(1))
    return quadinaros.Quadinaros(
        algorithm, wrap(environment, num_envs), dataset, batch_shape=batch_shape
    )


def ppo(
    environment,
    num_envs=32,
    num_steps=16,
    podracer=online,
    optimizer=None,
    auxiliary_losses=(),
    wrapper=wrap,
    feature_extractor=None,
):
    algorithm = PPO(
        num_minibatches=4,
        update_epochs=4,
        clip_coefficient=0.2,
        clip_value_loss=True,
        entropy_coefficient=0.01,
        value_coefficient=0.5,
        gamma=0.99,
        gae_lambda=0.95,
        network=Network(
            feature_extractor=feature_extractor or encoder(),
            head=ActorCritic(actor=policy(environment), critic=nn.Dense(1)),
        ),
        optimizer=optimizer or adam(),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrapper(environment, num_envs), num_envs, num_steps)


def magnet(
    environment,
    num_envs=32,
    num_steps=16,
    podracer=online,
    optimizer=None,
    auxiliary_losses=(),
):
    algorithm = Magnet(
        PPO(
            num_minibatches=4,
            update_epochs=4,
            clip_coefficient=0.2,
            clip_value_loss=True,
            entropy_coefficient=0.0,
            value_coefficient=0.5,
            gamma=0.99,
            gae_lambda=0.95,
            network=Network(
                feature_extractor=encoder(),
                head=ActorCritic(actor=policy(environment), critic=nn.Dense(1)),
            ),
            optimizer=optimizer or adam(1e-3),
            auxiliary_losses=auxiliary_losses,
        ),
        coefficient=0.01,
        decay=0.99,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, num_steps)


def grpo(
    environment,
    num_envs=32,
    num_steps=12,
    podracer=online,
    optimizer=None,
    auxiliary_losses=(),
    group_size=4,
):
    algorithm = GRPO(
        group_size=group_size,
        num_minibatches=4,
        update_epochs=2,
        clip_coefficient=0.2,
        kl_coefficient=0.0,
        gamma=0.99,
        network=Network(feature_extractor=encoder(), head=policy(environment)),
        optimizer=optimizer or adam(),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(
        algorithm,
        group(environment, num_envs, num_steps, group_size),
        num_envs,
        num_steps,
    )


class VelocityFeatures(nn.Module):
    @nn.compact
    def __call__(self, obs, action, time):
        batch_size, *_ = action.shape
        return jnp.concatenate(
            [
                obs.reshape(batch_size, -1),
                action.reshape(batch_size, -1),
                jnp.expand_dims(time, -1),
            ],
            axis=-1,
        )


class VelocityHead(nn.Module):
    shape: tuple[int, ...]

    @nn.compact
    def __call__(self, x, **kwargs):
        h = nn.relu(nn.Dense(WIDTH)(x))
        h = nn.relu(nn.Dense(WIDTH)(h))
        return nn.Dense(math.prod(self.shape))(h).reshape(-1, *self.shape)


def flow_grpo(
    environment,
    num_envs=64,
    num_steps=1,
    podracer=online,
    optimizer=None,
    auxiliary_losses=(),
    group_size=8,
    kl_coefficient=0.0,
):
    action_shape = environment.action_space().shape
    algorithm = FlowGRPO(
        group_size=group_size,
        num_minibatches=4,
        update_epochs=2,
        clip_coefficient=0.2,
        kl_coefficient=kl_coefficient,
        gamma=0.99,
        action_shape=action_shape,
        num_denoising_steps=4,
        network=Network(
            feature_extractor=VelocityFeatures(),
            head=VelocityHead(action_shape),
        ),
        optimizer=optimizer or adam(),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(
        algorithm,
        group(environment, num_envs, num_steps, group_size),
        num_envs,
        num_steps,
    )


def pqn(
    environment,
    num_envs=32,
    num_steps=16,
    podracer=online,
    optimizer=None,
    auxiliary_losses=(),
):
    algorithm = PQN(
        num_minibatches=4,
        update_epochs=2,
        gamma=0.99,
        q_lambda=0.65,
        network=Network(
            feature_extractor=encoder(),
            head=EpsilonGreedy(nn.Dense(num_actions(environment))),
        ),
        exploration_schedule=explore(num_envs * num_steps * 100),
        optimizer=optimizer or adam(),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, num_steps)


def dqn(environment, num_envs=32, podracer=online, auxiliary_losses=()):
    algorithm = DQN(
        updates_per_step=4,
        gamma=0.99,
        tau=0.05,
        network=Network(
            feature_extractor=encoder(),
            head=EpsilonGreedy(nn.Dense(num_actions(environment))),
        ),
        exploration_schedule=explore(num_envs * 300),
        buffer=transitions(num_envs),
        optimizer=adam(1e-3),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, 1)


def sac(environment, num_envs=32, podracer=online, auxiliary_losses=()):
    algorithm = SAC(
        updates_per_step=4,
        gamma=0.99,
        tau=0.05,
        target_entropy=-float(action_dim(environment)),
        actor=Network(
            feature_extractor=encoder(),
            head=SquashedGaussian(nn.Dense(2 * action_dim(environment))),
        ),
        critic=critics(),
        alpha=Parameter(),
        buffer=transitions(num_envs),
        actor_optimizer=optax.adam(1e-3),
        critic_optimizer=optax.adam(1e-3),
        alpha_optimizer=optax.adam(1e-3),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, 1)


def fast_td3(environment, num_envs=32, podracer=online, auxiliary_losses=()):
    def distributional_critics():
        return Network(
            feature_extractor=FeatureExtractor(
                observation_extractor=Identity(), action_extractor=Identity()
            ),
            head=nn.vmap(
                nn.Sequential,
                in_axes=None,
                out_axes=0,
                variable_axes={"params": 0},
                split_rngs={"params": True},
                axis_size=2,
            )(
                [
                    nn.Dense(WIDTH),
                    nn.LayerNorm(),
                    nn.relu,
                    nn.Dense(WIDTH),
                    nn.LayerNorm(),
                    nn.relu,
                    nn.Dense(51),
                ]
            ),
        )

    algorithm = FastTD3(
        updates_per_step=4,
        gamma=0.99,
        tau=0.05,
        policy_frequency=2,
        policy_noise=0.1,
        noise_clip=0.3,
        std_min=0.05,
        std_max=0.4,
        vmin=-1.0,
        vmax=2.0,
        num_atoms=51,
        actor=Network(
            feature_extractor=encoder(),
            head=SquashedDeterministic(nn.Dense(action_dim(environment))),
        ),
        critic=distributional_critics(),
        buffer=transitions(num_envs),
        actor_optimizer=optax.adam(1e-3),
        critic_optimizer=optax.adam(1e-3),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, 1)


def charged(
    podracer=online,
    cost=lambda trajectory: jnp.zeros_like(trajectory.rewards),
    budget=0.1,
    target_temperature=0.0,
    continuing=True,
    num_envs=32,
):
    """Wraps an algorithm in TCO under the given cost and budget."""

    def make(algorithm, environment, *args, **kwargs):
        algorithm = TCO(
            algorithm,
            cost=cost,
            budget=budget,
            price_optimizer=optax.sign_sgd(0.5),
            target_temperature=target_temperature,
            critic_network=critics(),
            optimizer=adam(),
            continuing=continuing,
            updates_per_step=4,
            buffer=transitions(num_envs),
        )
        return podracer(algorithm, environment, *args, **kwargs)

    return make


def mpi(
    environment,
    num_envs=8,
    podracer=online,
    horizon=4,
    length=1,
    ensemble_size=2,
    termination=False,
    cost=None,
    budget=0.0,
):
    agents = getattr(environment, "num_agents", 1)
    # several agents' spaces are seated: the features are on the last axis
    *_, width = environment.observation_space().shape
    *_, actions = environment.action_space().shape

    def mlp(outputs):
        return nn.Sequential(
            [nn.Dense(WIDTH), nn.relu, nn.Dense(WIDTH), nn.relu, nn.Dense(outputs)]
        )

    algorithm = MPI(
        horizon=horizon,
        gamma=0.99,
        td_lambda=0.95,
        world_model_updates=4,
        policy_updates=4,
        ensemble_size=ensemble_size,
        target_disagreement=0.01,
        multi_agent=agents > 1,
        budget=budget,
        actor=Network(
            feature_extractor=encoder(),
            head=FixedGaussian(nn.Sequential([nn.Dense(actions), nn.tanh]), scale=0.3),
        ),
        critic=Network(feature_extractor=encoder(), head=nn.Dense(1)),
        world_model=WorldModel(
            dynamics=mlp(agents * width),
            reward=mlp(agents),
            termination=mlp(agents) if termination else None,
            cost=mlp(agents) if cost is not None else None,
        ),
        # windows of length transitions hold one more timestep
        buffer=transitions(num_envs, batch_size=64)
        if length == 1
        else trajectories(num_envs, length=length + 1),
        actor_optimizer=adam(1e-3),
        critic_optimizer=adam(1e-3),
        world_model_optimizer=adam(1e-3),
        penalty=Parameter(),
        penalty_optimizer=optax.adam(3e-4),
        cost=cost,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, 1)


def reppo(
    environment,
    num_envs=32,
    num_steps=16,
    podracer=online,
    optimizer=None,
    auxiliary_losses=(),
):
    algorithm = REPPO(
        num_minibatches=4,
        update_epochs=4,
        gamma=0.99,
        td_lambda=0.95,
        target_kl=0.1,
        target_entropy_scale=0.5,
        num_kl_samples=4,
        vmin=-1.0,
        vmax=2.0,
        num_bins=31,
        action_dim=action_dim(environment),
        actor=Network(
            feature_extractor=encoder(),
            head=SquashedGaussian(nn.Dense(2 * action_dim(environment))),
        ),
        critic=Network(
            feature_extractor=FeatureExtractor(
                observation_extractor=Identity(), action_extractor=Identity()
            ),
            head=nn.Sequential(
                [nn.Dense(WIDTH), nn.relu, nn.Dense(WIDTH), nn.relu, nn.Dense(31)]
            ),
        ),
        alpha=Parameter(),
        lagrangian=Parameter(),
        actor_optimizer=optimizer or optax.adam(1e-3),
        critic_optimizer=optimizer or optax.adam(1e-3),
        alpha_optimizer=optimizer or optax.adam(1e-3),
        lagrangian_optimizer=optimizer or optax.adam(1e-3),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, num_steps)


def recurrent_ppo(
    environment,
    num_envs=32,
    num_steps=16,
    podracer=online,
    optimizer=None,
    auxiliary_losses=(),
    torso=None,
):
    algorithm = RecurrentPPO(
        num_minibatches=4,
        update_epochs=4,
        clip_coefficient=0.2,
        clip_value_loss=True,
        entropy_coefficient=0.01,
        value_coefficient=0.5,
        gamma=0.99,
        gae_lambda=0.95,
        network=Network(
            feature_extractor=encoder(),
            torso=torso or gru(),
            head=ActorCritic(actor=policy(environment), critic=nn.Dense(1)),
        ),
        optimizer=optimizer or adam(),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, num_steps)


def recurrent_grpo(
    environment,
    num_envs=32,
    num_steps=12,
    podracer=online,
    optimizer=None,
    auxiliary_losses=(),
    torso=None,
    group_size=4,
):
    algorithm = RecurrentGRPO(
        group_size=group_size,
        num_minibatches=4,
        update_epochs=2,
        clip_coefficient=0.2,
        kl_coefficient=0.0,
        gamma=0.99,
        network=Network(
            feature_extractor=encoder(),
            torso=torso or gru(),
            head=policy(environment),
        ),
        optimizer=optimizer or adam(),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(
        algorithm,
        group(environment, num_envs, num_steps, group_size),
        num_envs,
        num_steps,
    )


def recurrent_pqn(
    environment,
    num_envs=32,
    num_steps=16,
    podracer=online,
    optimizer=None,
    auxiliary_losses=(),
    torso=None,
):
    algorithm = RecurrentPQN(
        num_minibatches=4,
        update_epochs=2,
        gamma=0.99,
        q_lambda=0.65,
        network=Network(
            feature_extractor=encoder(),
            torso=torso or gru(),
            head=EpsilonGreedy(nn.Dense(num_actions(environment))),
        ),
        exploration_schedule=explore(num_envs * num_steps * 100),
        optimizer=optimizer or adam(),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, num_steps)


def recurrent_dqn(environment, num_envs=32, podracer=online, auxiliary_losses=()):
    algorithm = RecurrentDQN(
        updates_per_step=4,
        gamma=0.99,
        tau=0.05,
        network=Network(
            feature_extractor=encoder(),
            torso=gru(),
            head=EpsilonGreedy(nn.Dense(num_actions(environment))),
        ),
        exploration_schedule=explore(num_envs * 300),
        buffer=trajectories(num_envs),
        optimizer=adam(1e-3),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, 1)


def recurrent_sac(environment, num_envs=32, podracer=online, auxiliary_losses=()):
    algorithm = RecurrentSAC(
        updates_per_step=4,
        gamma=0.99,
        tau=0.05,
        target_entropy=-float(action_dim(environment)),
        actor=Network(
            feature_extractor=encoder(),
            torso=gru(),
            head=SquashedGaussian(nn.Dense(2 * action_dim(environment))),
        ),
        critic=critics(torso=gru()),
        alpha=Parameter(),
        buffer=trajectories(num_envs),
        actor_optimizer=optax.adam(1e-3),
        critic_optimizer=optax.adam(1e-3),
        alpha_optimizer=optax.adam(1e-3),
        auxiliary_losses=auxiliary_losses,
    )
    return podracer(algorithm, wrap(environment, num_envs), num_envs, 1)


def bc(environment, batch_size=64, auxiliary_losses=(), feature_extractor=None):
    algorithm = BC(
        batch_size=batch_size,
        network=Network(
            feature_extractor=feature_extractor or encoder(), head=policy(environment)
        ),
        optimizer=adam(),
        auxiliary_losses=auxiliary_losses,
    )
    dataset = Episodes(flatten(demonstrations(environment, jax.random.key(7), 256)))
    return offline(algorithm, environment, dataset, (batch_size,))


def iql(environment, batch_size=64, auxiliary_losses=()):
    algorithm = IQL(
        gamma=0.99,
        tau=0.05,
        batch_size=batch_size,
        actor=Network(feature_extractor=encoder(), head=policy(environment)),
        critic=critics(),
        value=Network(feature_extractor=encoder(), head=nn.Dense(1)),
        actor_optimizer=optax.adam(1e-3),
        critic_optimizer=optax.adam(1e-3),
        value_optimizer=optax.adam(1e-3),
        auxiliary_losses=auxiliary_losses,
    )
    dataset = Episodes(flatten(demonstrations(environment, jax.random.key(7), 256)))
    return offline(algorithm, environment, dataset, (batch_size,))


def recurrent_bc(environment, batch_size=32, auxiliary_losses=()):
    algorithm = RecurrentBC(
        batch_size=batch_size,
        network=Network(
            feature_extractor=encoder(), torso=gru(), head=policy(environment)
        ),
        optimizer=adam(),
        auxiliary_losses=auxiliary_losses,
    )
    dataset = Episodes(demonstrations(environment, jax.random.key(7), 256))
    return offline(algorithm, environment, dataset, (batch_size, environment.shortest))
