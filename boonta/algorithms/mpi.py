from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct
from jax.sharding import PartitionSpec as P

from boonta import Timestep, Trajectory
from boonta.networks.layers.running_norm import RunningNorm, deviation
from boonta.target_estimators import td_lambda
from boonta.utils import conditional_update, remove_batch_axis
from boonta.utils.typing import Array, Buffer, BufferState, Key, PyTree


def _joint(x: Array) -> Array:
    return x.reshape(*x.shape[:-2], -1)


class WorldModel(nn.Module):
    """Predicts the next observation and every agent's reward from all agents' observations and actions.

    Observations and actions carry an agent axis before their features. The model reads
    observations normalized by their running statistics and predicts the change to the next one
    in units of their running deviation. The termination head gives the logit that an agent's
    episode ends with the transition, the cost head the amount of each cost channel per agent;
    both are optional.
    """

    dynamics: nn.Module
    reward: nn.Module
    termination: nn.Module | None = None
    cost: nn.Module | None = None
    epsilon: float = 1e-8

    @nn.compact
    def __call__(self, obs: Array, action: Array) -> dict[str, Array]:
        norm = RunningNorm(epsilon=self.epsilon, ndim=2, name="norm")
        normalized = norm(obs)
        scale = jnp.broadcast_to(
            deviation(norm.variables["batch_stats"], self.epsilon), obs.shape
        )
        inputs = jnp.concatenate([_joint(normalized), _joint(action)], axis=-1)
        prediction = {
            "following": obs + self.dynamics(inputs).reshape(obs.shape) * scale,
            "deviation": scale,
            "reward": self.reward(inputs),
        }
        if self.termination is not None:
            prediction["termination"] = self.termination(inputs)
        if self.cost is not None:
            # costs are amounts, never negative; a flag is the amount 0 or 1
            prediction["cost"] = nn.softplus(
                self.cost(inputs).reshape(*obs.shape[:-1], -1)
            )
        return prediction


@struct.dataclass(frozen=True)
class MPIState:
    params: PyTree
    critic_params: PyTree
    world_model_params: PyTree
    penalty_params: PyTree
    log_price: Array
    actor_optimizer_state: optax.OptState
    critic_optimizer_state: optax.OptState
    world_model_optimizer_state: optax.OptState
    penalty_optimizer_state: optax.OptState
    buffer_state: BufferState = struct.field(metadata={"partition_spec": P("data")})


@dataclass
class MPI:
    actor: nn.Module
    critic: nn.Module
    world_model: WorldModel
    buffer: Buffer
    actor_optimizer: optax.GradientTransformation
    critic_optimizer: optax.GradientTransformation
    world_model_optimizer: optax.GradientTransformation
    penalty: nn.Module
    penalty_optimizer: optax.GradientTransformation
    horizon: int
    gamma: float
    td_lambda: float
    world_model_updates: int
    policy_updates: int
    ensemble_size: int
    target_disagreement: float
    multi_agent: bool = False
    # the cost of each transition of a trajectory, shaped like its rewards plus a channel axis;
    # the world model needs a cost head exactly when this is given
    cost: Callable[[Trajectory], Array] | None = None
    cost_weights: tuple[float, ...] = ()
    budget: float = 0.0
    price_rate: float = 0.005
    initial_price: float = 1.0
    min_price: float = 1e-4
    max_price: float = 100.0
    value_estimator: Callable = td_lambda

    def __post_init__(self):
        if (self.cost is None) != (self.world_model.cost is None):
            raise ValueError(
                "give MPI a cost exactly when its world model has a cost head"
            )
        # the members share their architecture and their training batches, and differ in their initialization
        self.ensemble = nn.vmap(
            WorldModel,
            in_axes=0,
            out_axes=0,
            variable_axes={"params": 0, "batch_stats": 0},
            split_rngs={"params": True},
            axis_size=self.ensemble_size,
        )(
            dynamics=self.world_model.dynamics,
            reward=self.world_model.reward,
            termination=self.world_model.termination,
            cost=self.world_model.cost,
            epsilon=self.world_model.epsilon,
        )

    @property
    def network(self) -> nn.Module:
        return self.actor

    def members(self, x: Array) -> Array:
        return jnp.broadcast_to(x, (self.ensemble_size, *jnp.shape(x)))

    def _features(self, leaf: Array) -> Array:
        # a single agent's arrays get the agent axis that several agents' arrays already have
        return leaf if self.multi_agent else leaf[..., None, :]

    def _scalars(self, leaf: Array) -> Array:
        return leaf if self.multi_agent else leaf[..., None]

    def _stored(self, trajectory: Trajectory) -> Trajectory:
        # the buffer keeps what the updates read: no info, and the cost of each transition
        # next to the action that paid it
        aux = {} if self.cost is None else {"cost": self.cost(trajectory)}
        return Trajectory(
            timesteps=trajectory.timesteps.replace(info=None),
            actions=trajectory.actions,
            aux=aux,
        )

    def _agentwise(self, batch: Trajectory) -> Trajectory:
        timesteps = batch.timesteps
        return batch.replace(
            timesteps=timesteps.replace(
                obs=self._features(timesteps.obs),
                reward=self._scalars(timesteps.reward),
                terminated=self._scalars(timesteps.terminated),
                truncated=self._scalars(timesteps.truncated),
            ),
            actions=self._features(batch.actions),
            aux={name: self._features(value) for name, value in batch.aux.items()},
        )

    def _cost_weights(self, channels: int) -> Array:
        return jnp.asarray(self.cost_weights or (1.0,) * channels, jnp.float32)

    def _observe(self, state: MPIState, obs: Array, action: Array) -> MPIState:
        """Moves every running statistic with observations collected from the environment."""

        def observed(params: PyTree, apply: Callable) -> PyTree:
            if "batch_stats" not in params:
                return params
            _, variables = apply(params, mutable=["batch_stats"])
            return {**params, **variables}

        agentwise_obs = self.members(self._features(obs))
        return state.replace(
            params=observed(
                state.params,
                lambda params, **kwargs: self.actor.apply(
                    params, obs, temperature=0.0, **kwargs
                ),
            ),
            critic_params=observed(
                state.critic_params,
                lambda params, **kwargs: self.critic.apply(params, obs, **kwargs),
            ),
            world_model_params=observed(
                state.world_model_params,
                lambda params, **kwargs: self.ensemble.apply(
                    params,
                    agentwise_obs,
                    self.members(self._features(action)),
                    **kwargs,
                ),
            ),
        )

    def init(self, key: Key, timestep: Timestep) -> tuple[MPIState, PyTree]:
        actor_key, critic_key, world_model_key, penalty_key, action_key = (
            jax.random.split(key, 5)
        )
        params = self.actor.init(actor_key, timestep.obs, temperature=1.0)
        action = self.actor.apply(params, timestep.obs, temperature=1.0).sample(
            seed=action_key
        )
        critic_params = self.critic.init(critic_key, timestep.obs)
        world_model_params = self.ensemble.init(
            world_model_key,
            self.members(self._features(timestep.obs)),
            self.members(self._features(action)),
        )
        penalty_params = self.penalty.init(penalty_key)
        example = self._stored(
            Trajectory(
                timesteps=jax.tree.map(lambda leaf: jnp.stack([leaf, leaf]), timestep),
                actions=action[None],
                aux={},
            )
        )
        return (
            MPIState(
                params=params,
                critic_params=critic_params,
                world_model_params=world_model_params,
                penalty_params=penalty_params,
                log_price=jnp.log(jnp.float32(self.initial_price)),
                actor_optimizer_state=self.actor_optimizer.init(params["params"]),
                critic_optimizer_state=self.critic_optimizer.init(
                    critic_params["params"]
                ),
                world_model_optimizer_state=self.world_model_optimizer.init(
                    world_model_params["params"]
                ),
                penalty_optimizer_state=self.penalty_optimizer.init(
                    penalty_params["params"]
                ),
                buffer_state=self.buffer.init(
                    jax.tree.map(
                        remove_batch_axis,
                        (
                            jax.tree.map(lambda leaf: leaf[0], example.timesteps),
                            action,
                            jax.tree.map(lambda leaf: leaf[0], example.aux),
                        ),
                    )
                ),
            ),
            None,
        )

    def step(
        self,
        state: MPIState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[MPIState, PyTree, Array, PyTree]:
        dist = self.actor.apply(state.params, timestep.obs, temperature=temperature)
        return state, carry, dist.sample(seed=key), {}

    def update(self, state: MPIState, key: Key, trajectory: Trajectory) -> MPIState:
        def sample_fn(state: MPIState, key: Key) -> Trajectory:
            # windows of buffer.sample_sequence_length consecutive timesteps, with an agent axis
            return self._agentwise(self.buffer.sample(state.buffer_state, key))

        def values_fn(critic_params: PyTree, obs: Array) -> Array:
            return jnp.squeeze(self.critic.apply(critic_params, obs), axis=-1)

        def world_model_loss_fn(
            world_model_params: PyTree, batch: Trajectory
        ) -> tuple[Array, dict]:
            observations = batch.timesteps.obs
            ended = (batch.terminations | batch.truncations).astype(jnp.float32)
            # targets count until the window's first episode end; an episode's last transition
            # shows the next episode's first observation, so it teaches no dynamics
            alive = (jnp.cumsum(ended, axis=0) - ended == 0).astype(jnp.float32)
            moving = alive * (1.0 - ended)

            def roll_fn(obs: Array, action: Array) -> tuple[Array, dict[str, Array]]:
                prediction = self.ensemble.apply(
                    world_model_params, obs, self.members(action)
                )
                return prediction["following"], prediction

            # rolled out on the logged actions from the window's first observation
            _, predictions = jax.lax.scan(
                roll_fn, self.members(observations[0]), batch.actions
            )
            # members first, then time
            predictions = jax.tree.map(
                lambda leaf: jnp.moveaxis(leaf, 0, 1), predictions
            )

            def masked(error: Array, mask: Array) -> Array:
                return jnp.sum(error * mask) / jnp.maximum(
                    jnp.sum(mask) * self.ensemble_size, 1.0
                )

            surprise = (predictions["following"] - observations[1:]) / predictions[
                "deviation"
            ]
            terms = {
                "dynamics": masked(jnp.mean(surprise**2, axis=-1), moving),
                "reward": masked((predictions["reward"] - batch.rewards) ** 2, alive),
            }
            if self.world_model.termination is not None:
                terms["termination"] = masked(
                    optax.sigmoid_binary_cross_entropy(
                        predictions["termination"],
                        batch.terminations.astype(jnp.float32),
                    ),
                    alive,
                )
            if self.cost is not None:
                terms["cost"] = masked(
                    jnp.mean(
                        jnp.square(predictions["cost"] - batch.aux["cost"]), axis=-1
                    ),
                    alive,
                )
            return sum(terms.values()), terms

        def imagine_fn(
            params: PyTree, state: MPIState, obs: Array, learner: Array
        ) -> tuple[Array, Array, Array, Array, Array]:
            penalty = jax.lax.stop_gradient(
                jnp.exp(self.penalty.apply(state.penalty_params))
            )
            price = jax.lax.stop_gradient(jnp.exp(state.log_price))
            reward_weight, cost_weight = (
                (1.0, 0.0)
                if self.cost is None
                else (1.0 / (1.0 + price), price / (1.0 + price))
            )

            def act_fn(obs: Array, _) -> tuple[Array, tuple[Array, ...]]:
                action = self.actor.apply(params, obs, temperature=0.0).mean()
                # each rollout improves one agent; the others act as the same policy without being steered
                action = jnp.where(
                    learner[..., None], action, jax.lax.stop_gradient(action)
                )
                prediction = self.ensemble.apply(
                    state.world_model_params, self.members(obs), self.members(action)
                )
                following = prediction["following"]
                # the members' spread of the next observation, in units of its running deviation;
                # sqrt of the variance keeps the gradient finite when they agree
                spread = (
                    jnp.sqrt(jnp.var(following, axis=0) + 1e-8)
                    / prediction["deviation"][0]
                )
                disagreement = jnp.mean(spread, axis=(-2, -1))
                reward = jnp.mean(prediction["reward"], axis=0)
                ending = (
                    jnp.mean(jax.nn.sigmoid(prediction["termination"]), axis=0)
                    if self.world_model.termination is not None
                    else jnp.zeros_like(reward)
                )
                spent = (
                    jnp.mean(
                        jnp.sum(
                            prediction["cost"]
                            * self._cost_weights(prediction["cost"].shape[-1]),
                            axis=-1,
                        ),
                        axis=0,
                    )
                    if self.cost is not None
                    else jnp.zeros_like(reward)
                )
                objective = (
                    reward_weight * reward
                    - cost_weight * spent
                    - penalty * disagreement[..., None]
                )
                return jnp.mean(following, axis=0), (
                    obs,
                    objective,
                    ending,
                    spent,
                    disagreement,
                )

            last, (observations, rewards, endings, spent, disagreements) = jax.lax.scan(
                act_fn, obs, length=self.horizon
            )
            return (
                jnp.concatenate([observations, last[None]], axis=0),
                rewards,
                endings,
                spent,
                disagreements,
            )

        def actor_loss_fn(
            params: PyTree, state: MPIState, start: Array, learner: Array
        ) -> tuple[Array, tuple[Array, ...]]:
            observations, rewards, endings, spent, disagreements = imagine_fn(
                params, state, start, learner
            )
            # the chance that the episode still runs before each imagined step
            running = jnp.concatenate(
                [jnp.ones_like(endings[:1]), jnp.cumprod(1.0 - endings, axis=0)],
                axis=0,
            )
            discounts = (self.gamma ** jnp.arange(self.horizon + 1, dtype=jnp.float32))[
                :, None, None
            ]
            value = values_fn(state.critic_params, observations[-1])
            imagined_return = (
                jnp.sum(discounts[:-1] * running[:-1] * rewards, axis=0)
                + discounts[-1] * running[-1] * value
            )
            loss = -jnp.mean(jnp.sum(learner * imagined_return, axis=-1))
            return loss, (observations, rewards, endings, spent, disagreements)

        def penalty_loss_fn(penalty_params: PyTree, disagreement: Array) -> Array:
            # the coefficient grows while the imagined rollouts disagree more than the target, and shrinks otherwise
            return -self.penalty.apply(penalty_params) * (
                disagreement - self.target_disagreement
            )

        def critic_loss_fn(
            critic_params: PyTree, observations: Array, targets: Array
        ) -> Array:
            return jnp.mean(
                (values_fn(critic_params, observations[:-1]) - targets) ** 2
            )

        def world_model_update_fn(state: MPIState, key: Key) -> tuple[MPIState, None]:
            (loss, terms), grads = jax.value_and_grad(
                world_model_loss_fn, has_aux=True
            )(state.world_model_params, sample_fn(state, key))
            updates, optimizer_state = self.world_model_optimizer.update(
                grads["params"],
                state.world_model_optimizer_state,
                state.world_model_params["params"],
            )
            lox.log(
                {
                    "world_model/loss": loss,
                    **{f"world_model/{name}": term for name, term in terms.items()},
                }
            )
            return state.replace(
                world_model_params={
                    **state.world_model_params,
                    "params": optax.apply_updates(
                        state.world_model_params["params"], updates
                    ),
                },
                world_model_optimizer_state=optimizer_state,
            ), None

        def policy_update_fn(state: MPIState, key: Key) -> tuple[MPIState, None]:
            sample_key, learner_key = jax.random.split(key)
            # one imagined rollout from the start of every sampled window
            start = sample_fn(state, sample_key).timesteps.obs[0]
            agents = start.shape[-2]
            learner = (
                jax.nn.one_hot(
                    jax.random.randint(learner_key, start.shape[:1], 0, agents), agents
                )
                > 0
            )
            (loss, (observations, rewards, endings, spent, disagreements)), grads = (
                jax.value_and_grad(actor_loss_fn, has_aux=True)(
                    state.params, state, start, learner
                )
            )
            updates, actor_optimizer_state = self.actor_optimizer.update(
                grads["params"], state.actor_optimizer_state, state.params["params"]
            )

            observations, rewards, endings, spent, disagreements = (
                jax.lax.stop_gradient(
                    (observations, rewards, endings, spent, disagreements)
                )
            )
            penalty_grads = jax.grad(penalty_loss_fn)(
                state.penalty_params, jnp.mean(disagreements)
            )
            penalty_updates, penalty_optimizer_state = self.penalty_optimizer.update(
                penalty_grads["params"],
                state.penalty_optimizer_state,
                state.penalty_params["params"],
            )
            imagined = Trajectory(
                timesteps=Timestep(
                    obs=observations,
                    reward=jnp.concatenate([jnp.zeros_like(rewards[:1]), rewards]),
                    terminated=jnp.concatenate([jnp.zeros_like(endings[:1]), endings]),
                    truncated=jnp.zeros((self.horizon + 1, *rewards.shape[1:]), bool),
                ),
                actions=None,
                aux={"value": values_fn(state.critic_params, observations[1:])},
            )
            targets = self.value_estimator(imagined, self.gamma, self.td_lambda)
            critic_loss, critic_grads = jax.value_and_grad(critic_loss_fn)(
                state.critic_params, observations, targets
            )
            critic_updates, critic_optimizer_state = self.critic_optimizer.update(
                critic_grads["params"],
                state.critic_optimizer_state,
                state.critic_params["params"],
            )
            lox.log(
                {
                    "actor/imagined_return": -loss,
                    "actor/imagined_reward": jnp.mean(rewards),
                    "critic/loss": critic_loss,
                    "critic/value": jnp.mean(targets),
                    "imagination/disagreement": jnp.mean(disagreements),
                    "imagination/penalty": jnp.exp(
                        self.penalty.apply(state.penalty_params)
                    ),
                    "imagination/termination": jnp.mean(endings),
                    "imagination/cost": jnp.mean(spent),
                }
            )
            return state.replace(
                params={
                    **state.params,
                    "params": optax.apply_updates(state.params["params"], updates),
                },
                critic_params={
                    **state.critic_params,
                    "params": optax.apply_updates(
                        state.critic_params["params"], critic_updates
                    ),
                },
                penalty_params={
                    **state.penalty_params,
                    "params": optax.apply_updates(
                        state.penalty_params["params"], penalty_updates
                    ),
                },
                actor_optimizer_state=actor_optimizer_state,
                critic_optimizer_state=critic_optimizer_state,
                penalty_optimizer_state=penalty_optimizer_state,
            ), None

        stored = self._stored(trajectory)
        if self.cost is not None:
            costs = stored.aux["cost"]
            # the cost the behaviour paid per step and agent, against which the price moves
            behaviour_cost = jnp.mean(
                jnp.sum(costs * self._cost_weights(costs.shape[-1]), axis=-1)
            )
            log_price = jnp.clip(
                state.log_price
                + self.price_rate
                * (behaviour_cost - self.budget)
                / max(self.budget, 1e-4),
                jnp.log(self.min_price),
                jnp.log(self.max_price),
            )
            # how often each channel is paid at all, per step and agent: zero means no costless experience
            paid = jnp.mean(
                (costs > 0.0).astype(jnp.float32), axis=tuple(range(costs.ndim - 1))
            )
            lox.log(
                {
                    "cost/behaviour": behaviour_cost,
                    "cost/price": jnp.exp(log_price),
                    "cost/free": jnp.mean(
                        jnp.all(costs <= 0.0, axis=-1).astype(jnp.float32)
                    ),
                    **{
                        f"cost/paid_{channel}": paid[channel]
                        for channel in range(costs.shape[-1])
                    },
                }
            )
            state = state.replace(log_price=log_price)
        state = self._observe(state, trajectory.observations, trajectory.actions)
        state = state.replace(buffer_state=self.buffer.add(state.buffer_state, stored))
        world_model_key, policy_key = jax.random.split(key)
        updated, _ = jax.lax.scan(
            world_model_update_fn,
            state,
            jax.random.split(world_model_key, self.world_model_updates),
        )
        updated, _ = jax.lax.scan(
            policy_update_fn, updated, jax.random.split(policy_key, self.policy_updates)
        )
        return conditional_update(
            updated, state, self.buffer.can_sample(state.buffer_state)
        )
