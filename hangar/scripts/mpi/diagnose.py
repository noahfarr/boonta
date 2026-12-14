"""For every checkpoint of a Pendulum MPI run, compare imagination with reality from on-policy states.

python diagnose.py RUN_DIR [hydra overrides the run was trained with ...]

Writes RUN_DIR/diagnosis.csv with one row per checkpoint:
  step, eval_return            the deterministic policy's real return over 8 episodes
  objective_real/imagined      the actor's objective, sum of gamma^t r_t over `horizon` steps plus
                               gamma^horizon V(s_horizon), from the same starts, real against imagined
  observation_error_h          mean squared error of the imagined observation after h steps (h = 1, 5, horizon)
  value_start, value_true      the critic's value at the starts, and the real discounted return to the end
                               of the episode from them, so value_start - value_true is its overestimation
"""
import csv
import sys
from pathlib import Path

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from boonta.utils import load_checkpoint
from hangar import recipes

run, overrides = Path(sys.argv[1]), sys.argv[2:]
config_dir = str(Path(recipes.__file__).parents[1] / "config")
with initialize_config_dir(config_dir=config_dir, version_base=None):
    cfg = compose("train", overrides=["algorithm=mpi", "environment=gymnax/classic_control/pendulum", "seed=0", *overrides])
jax.set_mesh(None)
podracer = recipes.make(cfg)
jax.set_mesh(instantiate(cfg.mesh))
mpi = podracer.algorithm
target = podracer.init(jax.random.key(0))
horizon, gamma = cfg.algorithm.horizon, cfg.algorithm.gamma

env, env_params = gymnax.make("Pendulum-v1")
high = env.action_space(env_params).high
EPISODE = env_params.max_steps_in_episode
NUM_EPISODES, NUM_STARTS = 8, 256


def evaluate(learned, key):
    def act(obs):
        return mpi.actor.apply(learned.params, obs[None], temperature=0.0).mean()[0]

    def episode(key):
        reset_key, key = jax.random.split(key)
        obs, env_state = env.reset(reset_key, env_params)

        def step(carry, key):
            obs, env_state = carry
            following, next_state, reward, _, _ = env.step_env(key, env_state, act(obs) * high, env_params)
            return (following, next_state), (obs, env_state, reward)

        _, (observations, states, rewards) = jax.lax.scan(step, (obs, env_state), jax.random.split(key, EPISODE))
        return observations, states, rewards

    observations, states, rewards = jax.vmap(episode)(jax.random.split(key, NUM_EPISODES))
    # the real discounted return from every timestep to the end of its episode
    def to_go(rewards):
        return jax.lax.scan(lambda total, r: (r + gamma * total, r + gamma * total), 0.0, rewards, reverse=True)[1]

    returns_to_go = jax.vmap(to_go)(rewards)
    return observations, states, rewards, returns_to_go, act


@jax.jit
def diagnose(learned, key):
    eval_key, start_key, step_key = jax.random.split(key, 3)
    observations, states, rewards, returns_to_go, act = evaluate(learned, eval_key)
    # starts from the first EPISODE - horizon steps, so every real rollout stays inside its episode
    episode_index = jax.random.randint(start_key, (NUM_STARTS,), 0, NUM_EPISODES)
    time_index = jax.random.randint(jax.random.fold_in(start_key, 1), (NUM_STARTS,), 0, EPISODE - horizon)
    start_obs = observations[episode_index, time_index]
    start_states = jax.tree.map(lambda leaf: leaf[episode_index, time_index], states)

    def value(obs):
        return jnp.squeeze(mpi.critic.apply(learned.critic_params, obs[None]), axis=-1)[0]

    def real_rollout(obs, env_state, key):
        def step(carry, key):
            obs, env_state = carry
            following, next_state, reward, _, _ = env.step_env(key, env_state, act(obs) * high, env_params)
            return (following, next_state), (following, reward)

        (last, _), (trajectory, rewards) = jax.lax.scan(step, (obs, env_state), jax.random.split(key, horizon))
        return trajectory, rewards, last

    def imagined_rollout(obs):
        def step(obs, _):
            following, reward = mpi.ensemble.apply(
                learned.world_model_params, mpi.members(obs[None]), mpi.members(act(obs)[None])
            )
            # the mean prediction and the mean reward, without the penalty, as the real reward has none
            return following.mean(axis=0)[0], (following.mean(axis=0)[0], reward.mean(axis=0)[0])

        last, (trajectory, rewards) = jax.lax.scan(step, obs, length=horizon)
        return trajectory, rewards, last

    discounts = gamma ** jnp.arange(horizon)
    real_trajectory, real_rewards, real_last = jax.vmap(real_rollout)(
        start_obs, start_states, jax.random.split(step_key, NUM_STARTS)
    )
    dream_trajectory, dream_rewards, dream_last = jax.vmap(imagined_rollout)(start_obs)
    objective_real = jnp.sum(discounts * real_rewards, -1) + gamma**horizon * jax.vmap(value)(real_last)
    objective_imagined = jnp.sum(discounts * dream_rewards, -1) + gamma**horizon * jax.vmap(value)(dream_last)
    error = jnp.mean((dream_trajectory - real_trajectory) ** 2, axis=-1).mean(axis=0)
    return {
        "eval_return": jnp.mean(jnp.sum(rewards, axis=-1)),
        "objective_real": jnp.mean(objective_real),
        "objective_imagined": jnp.mean(objective_imagined),
        "observation_error_1": error[0],
        "observation_error_5": error[min(4, horizon - 1)],
        f"observation_error_{horizon}": error[-1],
        "value_start": jnp.mean(jax.vmap(value)(start_obs)),
        "value_true": jnp.mean(returns_to_go[episode_index, time_index]),
    }


steps = sorted((item for item in (run / "checkpoints" / "latest").iterdir() if item.name.isdigit()), key=lambda item: int(item.name))
rows = []
for item in steps:
    learned = load_checkpoint(str(item), target).algorithm_state
    row = {"step": int(item.name), **{k: float(v) for k, v in diagnose(learned, jax.random.key(int(item.name))).items()}}
    rows.append(row)
    print(" ".join(f"{k}={v:.3g}" for k, v in row.items()), flush=True)
with open(run / "diagnosis.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
