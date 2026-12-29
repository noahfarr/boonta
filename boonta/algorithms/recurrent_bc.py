from collections.abc import Callable
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import lox
import optax
from flax import struct

from boonta import Timestep, Trajectory
from boonta.utils import remove_time_axis
from boonta.utils.typing import Array, Key, PyTree


@struct.dataclass(frozen=True)
class RecurrentBCState:
    params: PyTree
    optimizer_state: optax.OptState


@dataclass
class RecurrentBC:
    network: nn.Module
    optimizer: optax.GradientTransformation
    batch_size: int
    entropy_coefficient: float = 0.0
    auxiliary_losses: tuple[Callable, ...] = ()

    def init(self, key: Key, timestep: Timestep) -> tuple[RecurrentBCState, PyTree]:
        network_key, carry_key = jax.random.split(key)
        carry = self.network.initialize_carry(carry_key, (*timestep.reward.shape, 1))
        sequence = timestep.to_sequence()
        params = self.network.init(
            network_key,
            sequence.obs,
            done=sequence.done,
            carry=carry,
            temperature=1.0,
        )
        state = RecurrentBCState(
            params=params,
            optimizer_state=self.optimizer.init(params["params"]),
        )

        return state, carry

    def step(
        self,
        state: RecurrentBCState,
        carry: PyTree,
        key: Key,
        timestep: Timestep,
        temperature: float = 1.0,
    ) -> tuple[RecurrentBCState, PyTree, Array, PyTree]:
        sequence = timestep.to_sequence()
        carry, dist = self.network.apply(
            state.params,
            sequence.obs,
            done=sequence.done,
            carry=carry,
            temperature=temperature,
        )
        action = remove_time_axis(dist.sample(seed=key))
        return state, carry, action, {}

    def update(
        self, state: RecurrentBCState, key: Key, trajectory: Trajectory
    ) -> tuple[RecurrentBCState, PyTree]:
        observations, dones, actions, aux = jax.tree.map(
            lambda leaf: jnp.swapaxes(leaf, 0, 1),
            (
                trajectory.observations,
                trajectory.dones,
                trajectory.actions,
                trajectory.aux,
            ),
        )
        leaf, *_ = jax.tree.leaves(observations)
        batch_size, *_ = leaf.shape
        carry = self.network.initialize_carry(key, (batch_size, 1))

        def loss_fn(params: PyTree) -> tuple[Array, tuple[PyTree, Array, Array]]:
            (_, dist), variables = self.network.apply(
                params,
                observations,
                done=dones,
                carry=carry,
                temperature=1.0,
                mutable=True,
            )
            log_prob = dist.log_prob(actions)
            weight = (aux or {}).get("weight", jnp.ones_like(log_prob))
            weight = weight.astype(log_prob.dtype)
            total = jnp.maximum(jnp.sum(weight), 1.0)
            nll = -jnp.sum(log_prob * weight) / total
            entropy = jnp.sum(dist.entropy() * weight) / total
            loss = nll - self.entropy_coefficient * entropy

            def apply(params: PyTree) -> PyTree:
                _, dist = self.network.apply(
                    params,
                    observations,
                    done=dones,
                    carry=carry,
                    temperature=1.0,
                )
                return dist

            for auxiliary_loss in self.auxiliary_losses:
                loss = loss + auxiliary_loss(
                    params=params,
                    apply=apply,
                    observations=observations,
                    actions=actions,
                    aux=aux,
                    dones=dones,
                    dist=dist,
                    carry=carry,
                    variables=variables,
                )
            return loss, (variables, nll, entropy)

        (loss, (variables, nll, entropy)), grads = jax.value_and_grad(
            loss_fn, has_aux=True, allow_int=True
        )(state.params)
        lox.log(
            {
                "network/loss": loss,
                "network/nll": nll,
                "network/entropy": entropy,
            }
        )

        updates, optimizer_state = self.optimizer.update(
            grads["params"], state.optimizer_state, state.params["params"]
        )
        variables = {
            name: variables.get(name, value) for name, value in state.params.items()
        }
        return (
            state.replace(
                params={
                    **variables,
                    "params": optax.apply_updates(state.params["params"], updates),
                },
                optimizer_state=optimizer_state,
            ),
            {},
        )
