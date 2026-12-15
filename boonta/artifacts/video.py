from dataclasses import dataclass, field
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from jax.sharding import SingleDeviceSharding, auto_axes

from boonta.podracers.sebulba import SebulbaState

from .artifact import Artifact


@dataclass(frozen=True)
class Video(Artifact):
    name: str = "video"
    data: Any = None
    fps: int = 16
    kwargs: dict[str, Any] = field(default_factory=dict)

    def rollout(self, podracer, state, key):
        reset_key, lap_key, call_key, key = jax.random.split(key, 4)
        environment_state, timestep = podracer.environment.init(reset_key)
        _, carry = podracer.algorithm.init(reset_key, timestep)
        state = state.replace(
            timestep=timestep, environment_state=environment_state, carry=carry
        )
        state = podracer.pit(call_key, podracer.lap(lap_key, state))
        num_steps = podracer.environment.time_limit() + 1

        def step(state, key):
            state, _ = podracer.rollout(state, key, temperature=0.0)
            return state, (
                jax.tree.map(
                    lambda leaf: jnp.take(leaf, 0, axis=0), state.environment_state
                ),
                jnp.all(jnp.take(state.timestep.done, 0, axis=0)),
            )

        state, (trajectory, done) = jax.lax.scan(
            step, state, jax.random.split(key, num_steps)
        )
        podracer.environment.close(state.environment_state)
        return trajectory, done

    def __call__(self, key, podracer, state, logs) -> "Video":
        if isinstance(state, SebulbaState):
            device, *_ = podracer.actor_mesh.devices.flat
            actor, *_ = state.actors
            with jax.set_mesh(None):
                state, key = jax.device_put(
                    (
                        actor.replace(
                            algorithm_state=state.algorithm_state,
                            pit_state=state.pit_state,
                            step=state.step,
                        ),
                        key,
                    ),
                    SingleDeviceSharding(device),
                )
                trajectory, done = jax.device_get(
                    jax.jit(partial(self.rollout, podracer))(state, key)
                )
        else:
            trajectory, done = jax.device_get(
                jax.jit(auto_axes(partial(self.rollout, podracer), out_sharding=P()))(
                    state, key
                )
            )
        num_frames = int(np.argmax(done)) + 1 if done.any() else len(done)
        kwargs = self.kwargs or {}
        frames = [
            np.asarray(
                podracer.environment.render(
                    jax.tree.map(lambda leaf, step=step: leaf[step], trajectory),
                    **kwargs,
                ),
                dtype=np.uint8,
            )
            for step in range(num_frames)
        ]
        return Video(self.name, np.stack(frames), fps=self.fps)

    def encode(self, path) -> str:
        import av

        frames = np.asarray(self.data, dtype=np.uint8)
        if frames.ndim == 3:
            frames = np.repeat(frames[..., None], 3, axis=-1)
        _, height, width, _ = frames.shape
        frames = np.pad(
            frames[..., :3],
            ((0, 0), (0, height % 2), (0, width % 2), (0, 0)),
            mode="edge",
        )
        _, height, width, _ = frames.shape
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=max(self.fps, 1))
            stream.cctx.height, stream.cctx.width = height, width
            stream.cctx.pix_fmt = "yuv420p"
            for frame in frames:
                container.mux(
                    stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24"))
                )
            container.mux(stream.encode())
        return str(path)
