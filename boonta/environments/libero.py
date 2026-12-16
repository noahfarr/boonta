import os

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax.experimental import io_callback

from boonta import Timestep
from boonta.utils import Array, Key

from .environment import Environment
from .spaces import Space
from .wrappers import Batched

CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
PROPRIOCEPTION_DIM = 3 + 3 + 2
ACTION_DIM = 7
NO_OP = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
MAX_EPISODE_STEPS = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def axis_angle(quaternion):
    w = np.clip(quaternion[3], -1.0, 1.0)
    sine = np.sqrt(max(1.0 - w * w, 0.0))
    if sine < 1e-10:
        return np.zeros(3, np.float32)
    return quaternion[:3] * 2.0 * np.arccos(w) / sine


@struct.dataclass
class LiberoState:
    time: Array


class Libero(Environment):
    def __init__(
        self,
        task_suite_name: str,
        task_id: int,
        num_envs: int = 1,
        group_size: int = 1,
        image_size: int = 224,
        num_settle_steps: int = 10,
        max_episode_steps: int | None = None,
        chunk_size: int = 1,
    ):
        from libero.libero import benchmark, get_libero_path

        assert num_envs % group_size == 0, (
            "Expected num_envs to be a multiple of group_size."
        )
        task_suite = benchmark.get_benchmark_dict()[task_suite_name]()
        task = task_suite.get_task(task_id)
        self.language_instruction = task.language
        self.bddl_file = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        self.init_states = task_suite.get_task_init_states(task_id)
        self.num_envs = num_envs
        self.group_size = group_size
        self.image_size = image_size
        self.num_settle_steps = num_settle_steps
        self.max_episode_steps = max_episode_steps or MAX_EPISODE_STEPS[task_suite_name]
        self.chunk_size = chunk_size
        self.simulators = []

        self.image_shape = jax.ShapeDtypeStruct(
            (num_envs, len(CAMERAS), image_size, image_size, 3), jnp.uint8
        )
        self.proprioception_shape = jax.ShapeDtypeStruct(
            (num_envs, PROPRIOCEPTION_DIM), jnp.float32
        )
        self.flags_shape = jax.ShapeDtypeStruct((num_envs,), jnp.bool_)

    def time_limit(self) -> int:
        return -(-self.max_episode_steps // self.chunk_size)

    def extract_obs(self, obs):
        image = np.stack([obs[camera][::-1, ::-1] for camera in CAMERAS])
        proprioception = np.concatenate(
            [
                obs["robot0_eef_pos"],
                axis_angle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            ]
        ).astype(np.float32)
        return image, proprioception

    def simulator(self, index):
        from libero.libero.envs import OffScreenRenderEnv

        while len(self.simulators) <= index:
            self.simulators.append(
                OffScreenRenderEnv(
                    bddl_file_name=self.bddl_file,
                    camera_heights=self.image_size,
                    camera_widths=self.image_size,
                )
            )
        return self.simulators[index]

    def reset(self, index, seed):
        simulator = self.simulator(index)
        simulator.seed(int(seed))
        simulator.reset()
        obs = simulator.set_init_state(
            self.init_states[int(seed) % len(self.init_states)]
        )
        for _ in range(self.num_settle_steps):
            obs, *_ = simulator.step(NO_OP)
        return self.extract_obs(obs)

    def gather(self, observations):
        images, proprioceptions = zip(*observations)
        return np.stack(images), np.stack(proprioceptions)

    def open(self, seeds):
        return self.gather(self.reset(index, seed) for index, seed in enumerate(seeds))

    def advance(self, actions, seeds, time):
        observations, rewards, terminations, truncations = [], [], [], []
        for index, (chunk, seed) in enumerate(zip(actions, seeds)):
            simulator = self.simulator(index)
            reward, terminated, truncated = 0.0, False, False
            for offset, action in enumerate(chunk):
                obs, step_reward, done, _ = simulator.step(
                    np.asarray(action, np.float32)
                )
                reward += step_reward
                terminated = bool(done) or bool(simulator.check_success())
                truncated = (
                    not terminated
                    and time[index] + offset + 1 >= self.max_episode_steps
                )
                if terminated or truncated:
                    break
            observation = self.extract_obs(obs)
            if terminated or truncated:
                observation = self.reset(index, seed)
            observations.append(observation)
            rewards.append(reward)
            terminations.append(terminated)
            truncations.append(truncated)
        image, proprioception = self.gather(observations)
        return (
            image,
            proprioception,
            np.asarray(rewards, np.float32),
            np.asarray(terminations, np.bool_),
            np.asarray(truncations, np.bool_),
        )

    def seeds(self, key: Key) -> Array:
        seeds = jax.random.randint(
            key, (self.num_envs // self.group_size,), 0, jnp.iinfo(jnp.int32).max
        )
        return jnp.repeat(seeds, self.group_size)

    def init(self, key: Key) -> tuple[LiberoState, Timestep]:
        image, proprioception = io_callback(
            self.open,
            (self.image_shape, self.proprioception_shape),
            self.seeds(key),
            ordered=True,
        )
        flags = jnp.zeros((self.num_envs,), bool)
        return LiberoState(jnp.zeros((self.num_envs,), jnp.int32)), Timestep(
            obs={"image": image, "proprioception": proprioception},
            reward=jnp.zeros((self.num_envs,), jnp.float32),
            terminated=~flags,
            truncated=flags,
            info={},
        )

    def step(
        self, key: Key, state: LiberoState, action: Array
    ) -> tuple[LiberoState, Timestep]:
        image, proprioception, reward, terminated, truncated = io_callback(
            self.advance,
            (
                self.image_shape,
                self.proprioception_shape,
                jax.ShapeDtypeStruct((self.num_envs,), jnp.float32),
                self.flags_shape,
                self.flags_shape,
            ),
            action,
            self.seeds(key),
            state.time,
            ordered=True,
        )
        time = jnp.where(terminated | truncated, 0, state.time + self.chunk_size)
        return LiberoState(time), Timestep(
            obs={"image": image, "proprioception": proprioception},
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={},
        )

    def action_space(self) -> Space:
        return Space(
            shape=(self.chunk_size, ACTION_DIM), dtype=jnp.float32, low=-1.0, high=1.0
        )

    def observation_space(self) -> dict[str, Space]:
        return {
            "image": Space(
                shape=(len(CAMERAS), self.image_size, self.image_size, 3),
                dtype=jnp.uint8,
                low=0,
                high=255,
            ),
            "proprioception": Space(
                shape=(PROPRIOCEPTION_DIM,),
                dtype=jnp.float32,
                low=-jnp.inf,
                high=jnp.inf,
            ),
        }


def make(
    env_id,
    task_suite_name: str,
    num_envs: int = 1,
    group_size: int = 1,
    image_size: int = 224,
    num_settle_steps: int = 10,
    max_episode_steps: int | None = None,
    chunk_size: int = 1,
    **kwargs,
) -> Batched:
    env = Libero(
        task_suite_name=task_suite_name,
        task_id=int(env_id),
        num_envs=num_envs,
        group_size=group_size,
        image_size=image_size,
        num_settle_steps=num_settle_steps,
        max_episode_steps=max_episode_steps,
        chunk_size=chunk_size,
    )
    return Batched(env, num_envs=num_envs)
