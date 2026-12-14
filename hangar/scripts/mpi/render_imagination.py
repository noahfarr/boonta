"""Train MPI on Pendulum, then roll the same policy out from the same start in the real environment and in the
world model, and render both side by side.

python render_imagination.py NUM_STEPS OUTPUT_DIR
"""
import sys
from pathlib import Path

import gymnax
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from matplotlib.animation import FuncAnimation, PillowWriter

from hangar import recipes

num_steps, output = int(sys.argv[1]), Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=True)
HORIZON_SHOWN = 200  # one full Pendulum episode
config_dir = str(Path(recipes.__file__).parents[1] / "config")

with initialize_config_dir(config_dir=config_dir, version_base=None):
    cfg = compose(
        "train",
        overrides=["algorithm=mpi", "environment=gymnax/classic_control/pendulum", "seed=0", f"num_steps={num_steps}"],
    )
jax.set_mesh(None)
podracer = recipes.make(cfg)
jax.set_mesh(instantiate(cfg.mesh))
mpi = podracer.algorithm

state = podracer.init(jax.random.key(0))
state, _ = podracer.train(state, jax.random.key(1), num_steps // podracer.batch_size)
learned = jax.device_get(state.algorithm_state)
print(f"trained for {num_steps} real steps", flush=True)

env, env_params = gymnax.make("Pendulum-v1")
high = float(env.action_space(env_params).high)


@jax.jit
def act(obs):
    return mpi.actor.apply(learned.params, obs[None], temperature=0.0).mean()[0]


@jax.jit
def imagine(obs, action):
    following, reward = mpi.world_model.apply(learned.world_model_params, obs[None], action[None])
    return following[0], reward[0]


def rollouts(key):
    obs, env_state = env.reset(key, env_params)
    real, imagined = [obs], [obs]
    real_rewards, imagined_rewards = [], []
    dream = obs
    for t in range(HORIZON_SHOWN):
        key, step_key = jax.random.split(key)
        action = act(obs)
        obs, env_state, reward, _, _ = env.step(step_key, env_state, action * high, env_params)
        real.append(obs)
        real_rewards.append(float(reward))
        dream, dream_reward = imagine(dream, act(dream))
        imagined.append(dream)
        imagined_rewards.append(float(dream_reward))
    return np.array(real), np.array(imagined), np.array(real_rewards), np.array(imagined_rewards)


def angle(obs):
    return np.arctan2(obs[:, 1], obs[:, 0])


# a still image with four starts: angle and angular velocity, real against imagined
keys = jax.random.split(jax.random.key(7), 4)
figure, axes = plt.subplots(2, 4, figsize=(16, 6), sharex=True)
for column, key in enumerate(keys):
    real, imagined, real_rewards, imagined_rewards = rollouts(key)
    for row, (name, select) in enumerate([("angle θ", angle), ("angular velocity", lambda o: o[:, 2])]):
        axis = axes[row, column]
        axis.plot(select(real), label=f"real (return {real_rewards.sum():.0f})", color="black")
        axis.plot(select(imagined), label=f"imagined (return {imagined_rewards.sum():.0f})", color="tab:orange", ls="--")
        axis.axvline(cfg.algorithm.horizon, color="gray", lw=0.8, ls=":")
        axis.set_ylabel(name)
        if row == 0:
            axis.legend(fontsize=8, loc="lower right")
    axes[1, column].set_xlabel("step (dotted line: training horizon)")
figure.suptitle(f"MPI on Pendulum after {num_steps} real steps: the same policy in the real environment and in its world model")
figure.tight_layout()
figure.savefig(output / "imagination.png", dpi=110)
print("wrote", output / "imagination.png", flush=True)

# an animation of the first start
real, imagined, real_rewards, imagined_rewards = rollouts(keys[0])
figure, (left, right) = plt.subplots(1, 2, figsize=(8, 4))
lines = []
for axis, title in [(left, "real environment"), (right, "world model (imagined)")]:
    axis.set_xlim(-1.3, 1.3), axis.set_ylim(-1.3, 1.3), axis.set_aspect("equal"), axis.axis("off")
    axis.set_title(title)
    (line,) = axis.plot([], [], lw=6, color="tab:blue" if axis is left else "tab:orange", solid_capstyle="round")
    lines.append(line)
caption = figure.text(0.5, 0.04, "", ha="center")


def draw(t):
    for line, trajectory in zip(lines, (real, imagined)):
        # gymnax measures θ from upright, so the tip of the pole sits at (sin θ, cos θ)
        cos, sin = trajectory[t, 0], trajectory[t, 1]
        norm = max(np.hypot(cos, sin), 1e-6)  # the model's cos and sin need not lie on the unit circle
        line.set_data([0, sin / norm], [0, cos / norm])
    caption.set_text(f"step {t}" + ("   (past the training horizon)" if t > cfg.algorithm.horizon else ""))
    return (*lines, caption)


FuncAnimation(figure, draw, frames=len(real), interval=50).save(output / "imagination.gif", writer=PillowWriter(fps=20))
print("wrote", output / "imagination.gif", flush=True)
