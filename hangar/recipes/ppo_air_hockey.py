import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct
from hydra.utils import instantiate

from boonta import environments
from boonta.algorithms.ppo import PPO
from boonta.environments.spaces import Space
from boonta.algorithms.wrappers import Lagrangian
from boonta.environments.wrappers import PBRS, RecordMultiAgentEpisodeStatistics
from boonta.environments.wrappers.wrapper import Wrapper, WrapperState
from boonta.networks import FeatureExtractor, Gaussian, Network
from boonta.networks.layers import Identity

JOINTS = slice(6, 13)
POLICY_DT = 0.02
GOAL = jnp.array([2.484, 0.0])
OBSERVATION = 23
COMMAND = 7
BLOCK = 500



class Repeat(Wrapper):
    def __init__(self, env, repeat: int, gamma: float):
        super().__init__(env)
        self.repeat = repeat
        self.gamma = gamma

    def step(self, key, state, action):
        def pick(old, new, mask):
            if old.shape[: mask.ndim] != mask.shape:
                return new
            return jnp.where(mask.reshape(mask.shape + (1,) * (old.ndim - mask.ndim)), old, new)

        first = None
        for index, key in enumerate(jax.random.split(key, self.repeat)):
            state, timestep = self._env.step(key, state, action)
            if first is None:
                first, reward, cost, ended = timestep, timestep.reward, timestep.info["cost"], timestep.done
                continue
            live = ~ended
            reward = reward + jnp.where(live, self.gamma**index * timestep.reward, 0.0)
            cost = cost + jnp.where(live, self.gamma**index * timestep.info["cost"], 0.0)
            first = jax.tree.map(lambda old, new: pick(old, new, ended), first, timestep)
            ended = ended | timestep.done
        info = {**first.info, "cost": cost}
        return state, first.replace(obs=timestep.obs, reward=reward, info=info)


@struct.dataclass
class PositionState(WrapperState):
    home: jnp.ndarray
    target: jnp.ndarray


class Position(Wrapper):
    def __init__(self, env, scale: float = 1.0, rate: float = 1.0):
        super().__init__(env)
        self.scale = scale
        self.rate = rate

    def init(self, key):
        env_state, timestep = self._env.init(key)
        home = timestep.obs[..., JOINTS]
        action = jnp.zeros_like(home)
        info = {**timestep.info, "command": action}
        return PositionState(env_state, home, home), timestep.replace(action=action, info=info)

    def goal(self, state, action):
        return state.home + self.scale * action

    def step(self, key, state, action):
        goal = self.goal(state, action)
        target = state.target + self.rate * (goal - state.target)
        velocity = (target - state.target) / POLICY_DT
        env_state, timestep = self._env.step(key, state.env_state, jnp.concatenate([target, velocity], axis=-1))
        target = jnp.where(timestep.done[..., None], state.home, target)
        info = {**timestep.info, "command": (target - state.home) / self.scale}
        return PositionState(env_state, state.home, target), timestep.replace(action=action, info=info)

    def action_space(self):
        space = self._env.action_space()
        shape = (*space.shape[:-1], space.shape[-1] // 2)
        return Space(shape=shape, dtype=space.dtype, low=-jnp.ones(shape, space.dtype), high=jnp.ones(shape, space.dtype))


class Relative(Position):
    def goal(self, state, action):
        return state.target + self.scale * action


class Privileged(Wrapper):
    def __init__(self, env, observation, privileged):
        super().__init__(env)
        self.observation = observation
        self.privileged = privileged

    def _observe(self, timestep):
        return jnp.concatenate(
            [
                self.observation(timestep.obs),
                timestep.info["command"],
                self.privileged(timestep.info["privileged"]),
            ],
            axis=-1,
        )

    def init(self, key):
        state, timestep = self._env.init(key)
        return state, timestep.replace(obs=self._observe(timestep))

    def step(self, key, state, action):
        state, timestep = self._env.step(key, state, action)
        return state, timestep.replace(obs=self._observe(timestep))


class Asymmetric(nn.Module):
    actor: nn.Module
    critic: nn.Module
    size: int

    @nn.compact
    def __call__(self, x, temperature):
        distribution = self.actor(x[..., : self.size], temperature=temperature)
        return distribution, self.critic(x).astype(jnp.float32)


def potential(goal, reach):
    def fn(timestep):
        puck, mallet = timestep.info["puck"], timestep.info["mallet"]
        return -goal * jnp.linalg.norm(puck - GOAL, axis=-1) - reach * jnp.linalg.norm(puck - mallet, axis=-1)

    return fn


def tower():
    return nn.Sequential([nn.Dense(512), nn.elu, nn.Dense(256), nn.elu, nn.Dense(128), nn.elu])


def make(cfg):
    env = environments.make(**cfg.environment)
    *_, action_dim = env.action_space().shape
    action_dim //= 2

    network = Network(
        feature_extractor=FeatureExtractor(observation_extractor=Identity()),
        head=Asymmetric(
            actor=Gaussian(
                nn.Sequential(
                    [
                        tower(),
                        nn.Dense(
                            2 * action_dim,
                            kernel_init=nn.initializers.variance_scaling(0.01, "fan_in", "normal"),
                            bias_init=lambda key, shape, dtype: jnp.zeros(shape, dtype)
                            .at[action_dim:]
                            .set(jnp.log(jnp.expm1(cfg.noise))),
                        ),
                    ]
                )
            ),
            critic=nn.Sequential([tower(), nn.Dense(1)]),
            size=OBSERVATION + COMMAND,
        ),
    )

    algorithm = PPO(
        cfg=instantiate(cfg.algorithm),
        network=network,
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adam(cfg.optimizer.lr),
        ),
    )
    algorithm = Lagrangian(
        algorithm,
        cost=lambda transitions: transitions.second.info["cost"],
        budget=cfg.budget.points / BLOCK,
        initial_price=cfg.budget.initial_price,
        price_optimizer=optax.sign_sgd(cfg.budget.rate),
        critic_network=nn.Sequential([tower(), nn.Dense(1)]),
        optimizer=optax.chain(
            optax.clip_by_global_norm(cfg.optimizer.max_grad_norm),
            optax.adam(cfg.optimizer.lr),
        ),
        cost_gamma=cfg.algorithm.gamma,
        cost_lambda=cfg.algorithm.gae_lambda,
        update_epochs=cfg.algorithm.update_epochs,
    )

    algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
    env = RecordMultiAgentEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
    env = PBRS(env, potential(cfg.shaping.goal, cfg.shaping.reach), gamma=cfg.algorithm.gamma)
    position, velocity = jnp.split(jnp.asarray(env.action_space().high)[0], 2)
    env = Position(env, cfg.action_scale, cfg.action_rate)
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
