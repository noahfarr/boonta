import flax.linen as nn
import jax.numpy as jnp
import optax
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.reppo import REPPO
from boonta.algorithms.wrappers import TCO
from boonta.environments.wrappers import PBRS, RecordMultiAgentEpisodeStatistics
from boonta.networks import FeatureExtractor, Network, SquashedGaussian
from boonta.networks.layers import Identity, Parameter

from .ppo_air_hockey import BLOCK, COMMAND, OBSERVATION, Position, Privileged, Relative, Repeat, potential


def tower(width):
    return [layer for _ in range(3) for layer in (nn.Dense(width), nn.RMSNorm(), nn.swish)]


def critic(width, num_bins):
    return Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=Identity(), action_extractor=Identity()
        ),
        head=nn.Sequential([*tower(width), nn.Dense(num_bins)]),
    )


def make(cfg):
    env = environments.make(**cfg.environment)
    *_, action_dim = env.action_space().shape
    action_dim //= 2

    actor = Network(
        feature_extractor=FeatureExtractor(
            observation_extractor=nn.Sequential(
                [lambda obs: obs[..., : OBSERVATION + COMMAND], *tower(cfg.width)]
            )
        ),
        head=SquashedGaussian(
            nn.Dense(
                2 * action_dim,
                kernel_init=nn.initializers.zeros,
                bias_init=lambda key, shape, dtype: jnp.zeros(shape, dtype)
                .at[action_dim:]
                .set(jnp.log(jnp.expm1(cfg.noise))),
            )
        ),
    )

    gamma = cfg.algorithm.gamma**cfg.repeat
    budget = cfg.tco.points * cfg.repeat / BLOCK
    algorithm = REPPO(
        cfg=instantiate(cfg.algorithm, action_dim=action_dim, gamma=gamma),
        actor=actor,
        critic=critic(cfg.width, cfg.algorithm.num_bins),
        alpha=Parameter(),
        lagrangian=Parameter(),
        actor_optimizer=optax.adam(cfg.optimizer.actor_lr),
        critic_optimizer=optax.adam(cfg.optimizer.critic_lr),
        alpha_optimizer=optax.adam(cfg.optimizer.alpha_lr),
        lagrangian_optimizer=optax.adam(cfg.optimizer.lagrangian_lr),
    )
    if cfg.tco.constrained:
        algorithm = TCO(
            algorithm,
            budget=budget,
            initial_price=cfg.tco.initial_price,
            max_price=(cfg.algorithm.vmax - cfg.algorithm.vmin) * (1.0 - gamma) / budget,
            price_optimizer=optax.sign_sgd(cfg.tco.rate),
            target_temperature=cfg.tco.target_temperature,
            value_network=nn.Sequential([*tower(cfg.width), nn.Dense(1)]),
            advantage_network=critic(cfg.width, 1),
            optimizer=optax.adam(cfg.optimizer.critic_lr),
            gamma=gamma,
            update_epochs=cfg.tco.update_epochs,
            num_minibatches=cfg.algorithm.num_minibatches,
        )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordMultiAgentEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    env = PBRS(env, potential(cfg.shaping.goal, cfg.shaping.reach), gamma=cfg.algorithm.gamma)
    position, velocity = jnp.split(jnp.asarray(env.action_space().high)[0], 2)
    env = (Relative if cfg.relative else Position)(env, cfg.action_scale, cfg.action_rate)
    env = Repeat(env, cfg.repeat, cfg.algorithm.gamma)
    offset = jnp.zeros(OBSERVATION).at[0].set(1.5).at[20].set(2.5)
    scale = jnp.concatenate(
        [jnp.array([1.0, 0.5, jnp.pi, 2.0, 2.0, 10.0]), position, velocity, jnp.array([1.0, 0.5, 0.2])]
    )
    privileged_offset = jnp.zeros(23).at[14].set(1.0)
    privileged_scale = jnp.concatenate([position, velocity, jnp.array([0.5, 0.5, 0.2]), jnp.ones(6)])
    env = Privileged(
        env,
        lambda obs: (obs - offset) / scale,
        lambda privileged: (privileged - privileged_offset) / privileged_scale,
    )
    return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}
