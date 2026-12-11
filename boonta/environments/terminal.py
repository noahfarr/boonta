import atexit
import io
import json
import math
import select
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax.experimental import io_callback

from boonta.utils import Array, Key, Timestep

from .environment import Environment
from .spaces import Space


def workspace_path(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or path == PurePosixPath("."):
        raise ValueError("Task files must use relative workspace paths")
    return str(path)


@dataclass(frozen=True)
class TerminalTask:
    name: str
    instruction: str
    files: Mapping[str, str | bytes]
    verify: Callable[["TerminalWorkspace"], bool]

    def __post_init__(self):
        for name, content in self.files.items():
            workspace_path(name)
            if not isinstance(content, (str, bytes)):
                raise TypeError("Task file contents must be text or bytes")


@dataclass(frozen=True)
class TerminalWorkspace:
    container: str
    runtime: str = "docker"
    timeout: float = 10.0

    def read_file(self, name: str, max_bytes: int = 1_048_576) -> bytes:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        path = "/workspace/" + workspace_path(name)
        result = subprocess.run(
            [self.runtime, "exec", self.container, "/usr/bin/head", "-c",
             str(max_bytes + 1), "--", path],
            capture_output=True, timeout=self.timeout,
        )
        if result.returncode:
            raise OSError(result.stderr.decode("utf-8", errors="replace"))
        if len(result.stdout) > max_bytes:
            raise ValueError(f"Task output exceeds {max_bytes} bytes")
        return result.stdout


@struct.dataclass
class TerminalState:
    handle: Array = struct.field(metadata={"axis": None})


@dataclass
class TerminalSession:
    container: str
    observation: np.ndarray
    watchdog: subprocess.Popen
    started: float = field(default_factory=time.monotonic)
    steps: int = 0
    done: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class Terminal(Environment):
    requires_sequential_steps = True

    def __init__(
        self,
        task: TerminalTask,
        image: str = "boonta-terminal:latest",
        runtime: str = "docker",
        observation_bytes: int = 16384,
        action_bytes: int = 8192,
        max_steps: int = 32,
        episode_seconds: float = 300,
        max_wait_seconds: float = 10,
        max_commands: int = 16,
        auto_reset: bool = False,
        observation_log: str | None = None,
    ):
        if min(observation_bytes, action_bytes, max_steps, max_commands) < 1:
            raise ValueError("Buffer sizes and step limits must be positive")
        if not all(math.isfinite(x) and x > 0 for x in
                   (episode_seconds, max_wait_seconds)):
            raise ValueError("Time limits must be positive and finite")
        self.task, self.image, self.runtime = task, image, runtime
        self.runtime = shutil.which(runtime) or runtime
        self.observation_bytes, self.action_bytes = observation_bytes, action_bytes
        self.max_steps, self.episode_seconds = max_steps, episode_seconds
        self.max_wait_seconds, self.max_commands = max_wait_seconds, max_commands
        self.auto_reset = auto_reset
        self.observation_log = Path(observation_log) if observation_log else None
        self.sessions = {}
        self.lock = threading.Lock()
        self.next_handle = 0
        atexit.register(self.shutdown)

    def _record_observation(self, **record):
        if self.observation_log is not None:
            self.observation_log.parent.mkdir(parents=True, exist_ok=True)
            with self.observation_log.open("a") as handle:
                handle.write(json.dumps(record) + "\n")

    def observation_space(self) -> Space:
        return Space(shape=(self.observation_bytes,), dtype=jnp.int32, low=0, high=256)

    def action_space(self) -> Space:
        return Space(shape=(self.action_bytes,), dtype=jnp.int32, low=0, high=256)

    def action_mask(self, state):
        return None

    def time_limit(self):
        return self.max_steps

    def encode_action(self, action: str | Mapping) -> np.ndarray:
        text = action if isinstance(action, str) else json.dumps(action)
        raw = text.encode("utf-8")
        if len(raw) > self.action_bytes:
            raise ValueError("Action exceeds the terminal action buffer")
        result = np.zeros(self.action_bytes, np.int32)
        result[:len(raw)] = np.frombuffer(raw, np.uint8).astype(np.int32) + 1
        return result

    @staticmethod
    def decode_text(value) -> str:
        value = np.asarray(value)
        if value.ndim != 1 or not np.issubdtype(value.dtype, np.integer):
            raise ValueError("Expected a one-dimensional integer byte buffer")
        end = int(np.flatnonzero(value == 0)[0]) if np.any(value == 0) else len(value)
        if np.any(value[:end] < 1) or np.any(value[:end] > 256) or np.any(value[end:] != 0):
            raise ValueError("Invalid padded byte buffer")
        return bytes((value[:end] - 1).astype(np.uint8)).decode("utf-8")

    def _observation(self, text, prefix=""):
        prefix = prefix.encode("utf-8")[:self.observation_bytes].decode("utf-8", errors="ignore").encode("utf-8")
        available = self.observation_bytes - len(prefix)
        raw = text.encode("utf-8")
        clipped = len(raw) > available
        if clipped:
            raw = raw[-available:] if available else b""
            raw = raw.decode("utf-8", errors="ignore").encode("utf-8")
        raw = prefix + raw
        result = np.zeros(self.observation_bytes, np.int32)
        result[:len(raw)] = np.frombuffer(raw, np.uint8).astype(np.int32) + 1
        return result, clipped

    def _docker(self, *args, input=None):
        result = subprocess.run(
            [self.runtime, *args], input=input, capture_output=True, timeout=30,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
        return result.stdout

    def _open(self, seed):
        lease = uuid.uuid4().hex
        container = "boonta-terminal-" + lease
        started = time.monotonic()
        watchdog = None
        try:
            self._docker(
                "create", "--pull=never", "--name", container, "--network=none",
                "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--pids-limit=128", "--memory=512m", "--cpus=1", "--user=1000:1000",
                "--log-driver=none", "--restart=no",
                f"--label=boonta.terminal.lease={lease}",
                "--label=boonta.terminal.managed=true",
                f"--label=boonta.terminal.expires-at={time.time() + self.episode_seconds}",
                "--tmpfs=/tmp:rw,nosuid,nodev,size=64m,mode=1777",
                "--tmpfs=/workspace:rw,nosuid,nodev,size=128m,uid=1000,gid=1000,mode=0700",
                "--workdir=/workspace", "--env=HOME=/workspace",
                "--env=TERM=xterm-256color", f"--env=TASK_SEED={int(seed)}",
                f"--env=BOONTA_EPISODE_SECONDS={self.episode_seconds}",
                "--env=PS1=$ ", self.image,
                "/usr/local/bin/python", "-I", "/usr/local/lib/boonta-terminal-supervisor.py",
            )
            watchdog = self._watchdog(container, lease, started + self.episode_seconds)
            self._docker("start", container)
            for attempt in range(50):
                try:
                    self._docker("exec", container, "tmux", "has-session", "-t", "agent")
                    break
                except RuntimeError:
                    if attempt == 49:
                        raise
                    time.sleep(0.1)
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w") as archive:
                for name, content in self.task.files.items():
                    content = content.encode("utf-8") if isinstance(content, str) else content
                    item = tarfile.TarInfo(workspace_path(name))
                    item.size, item.mode = len(content), 0o600
                    archive.addfile(item, io.BytesIO(content))
            self._docker("exec", "-i", container, "tar", "-xf", "-", "-C", "/workspace",
                         input=stream.getvalue())
            screen = self._docker("exec", container, "tmux", "capture-pane", "-p", "-t", "agent")
            text = self.task.instruction + "\n\nCurrent terminal output:\n" + screen.decode("utf-8", errors="replace")
            if len(text.encode("utf-8")) > self.observation_bytes:
                raise ValueError("Task instruction exceeds the observation buffer")
            observation, _ = self._observation(text)
            with self.lock:
                handle = self.next_handle
                self.next_handle += 1
                self.sessions[handle] = TerminalSession(container, observation, watchdog, started=started)
            self._record_observation(event="initial", handle=handle, container=container, observation=self.decode_text(observation))
            return np.int32(handle), observation
        except BaseException:
            subprocess.run([self.runtime, "rm", "-f", container], capture_output=True, timeout=30)
            if watchdog is not None:
                self._finish_watchdog(watchdog)
            raise

    def _watchdog(self, container, lease, deadline):
        directory = Path(tempfile.gettempdir()) / "boonta-terminal-watchdogs"
        directory.mkdir(mode=0o700, exist_ok=True)
        with (directory / f"{container}.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-I", str(Path(__file__).parent / "terminal_assets/watchdog.py")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, start_new_session=True,
            )
        try:
            config = {"runtime": self.runtime, "container": container, "lease": lease, "deadline": deadline}
            process.stdin.write((json.dumps(config) + "\n").encode())
            process.stdin.flush()
            ready, _, _ = select.select([process.stdout], [], [], 10)
            if not ready or process.stdout.readline(32) != b"ready\n" or process.poll() is not None:
                raise RuntimeError(f"Watchdog failed to arm; inspect {directory / (container + '.log')}")
            process.stdout.close()
            return process
        except BaseException:
            process.stdin.close()
            process.wait(timeout=15)
            raise

    @staticmethod
    def _finish_watchdog(process):
        process.stdin.close()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            warnings.warn(f"Terminal watchdog {process.pid} is still attempting cleanup", RuntimeWarning)

    def _parse_action(self, action):
        if np.asarray(action).shape != (self.action_bytes,):
            raise ValueError("Incorrect action buffer shape")
        payload = json.loads(self.decode_text(action))
        if not isinstance(payload, dict):
            raise ValueError("Action must be a JSON object")
        commands = payload.get("commands", [])
        complete = payload.get("task_complete", False)
        if not isinstance(commands, list) or len(commands) > self.max_commands:
            raise ValueError("Invalid commands list")
        if not isinstance(complete, bool):
            raise ValueError("task_complete must be a Boolean")
        parsed, total_wait = [], 0.0
        for command in commands:
            if not isinstance(command, dict) or not isinstance(command.get("keystrokes"), str):
                raise ValueError("Each command needs a keystrokes string")
            duration = command.get("duration", 1.0)
            if isinstance(duration, bool) or not isinstance(duration, (float, int)):
                raise ValueError("Command duration must be numeric")
            try:
                duration = float(duration)
            except OverflowError as error:
                raise ValueError("Command duration must be finite") from error
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("Command duration must be finite and nonnegative")
            if "\0" in command["keystrokes"]:
                raise ValueError("Keystrokes cannot contain NUL")
            total_wait += duration
            parsed.append((command["keystrokes"], duration))
        if total_wait > self.max_wait_seconds:
            raise ValueError("Command durations exceed the per-step wait budget")
        return parsed, complete

    def _advance(self, handle, action, seed, force_truncate=False):
        handle = int(handle)
        session = self.sessions[handle]
        with session.lock:
            if session.done:
                raise RuntimeError("Episode has ended; call close and init before stepping again")
            if not force_truncate:
                session.steps += 1
            invalid, complete, message = False, False, ""
            expired = time.monotonic() - session.started >= self.episode_seconds
            if not expired and session.watchdog.poll() is not None:
                self._remove_container(session.container)
                raise RuntimeError("Terminal watchdog exited unexpectedly; episode container removed")
            if not expired and not force_truncate:
                try:
                    commands, complete = self._parse_action(action)
                except (ValueError, TypeError, UnicodeError) as error:
                    invalid, commands = True, []
                    message = f"Invalid action: {error}\n"
                for text, duration in commands:
                    if time.monotonic() - session.started >= self.episode_seconds:
                        complete = False
                        break
                    if text:
                        literal = [] if text in {"C-c", "C-d", "C-z", "Enter", "Escape", "Tab"} else ["-l"]
                        try:
                            self._docker("exec", session.container, "tmux", "send-keys", "-t", "agent", *literal, "--", text)
                        except RuntimeError:
                            if time.monotonic() - session.started < self.episode_seconds:
                                raise
                            break
                    remaining = max(0, self.episode_seconds - (time.monotonic() - session.started))
                    time.sleep(min(duration, remaining))
            expired = time.monotonic() - session.started >= self.episode_seconds
            screen = None
            if not expired:
                try:
                    screen = self._docker("exec", session.container, "tmux", "capture-pane", "-p", "-t", "agent", "-S", "-200")
                except RuntimeError:
                    if time.monotonic() - session.started < self.episode_seconds:
                        raise
                    expired = True
            if expired:
                message = "Episode deadline reached.\n"
            observation, clipped = self._observation(
                "Current terminal output:\n" + screen.decode("utf-8", errors="replace")
                if screen is not None else self.decode_text(session.observation),
                prefix=message,
            )
            elapsed = time.monotonic() - session.started
            if elapsed >= self.episode_seconds:
                complete = False
            truncated = not complete and (force_truncate or session.steps >= self.max_steps or elapsed >= self.episode_seconds)
            session.done = complete or truncated
            success = False
            if session.done and not expired:
                try:
                    success = bool(self.task.verify(TerminalWorkspace(session.container, self.runtime)))
                except Exception:
                    if time.monotonic() - session.started < self.episode_seconds:
                        raise
                if time.monotonic() - session.started >= self.episode_seconds:
                    success, complete, truncated, expired = False, False, True, True
            session.observation = observation
            info = {
                "success": np.bool_(success), "invalid_action": np.bool_(invalid),
                "steps": np.int32(session.steps), "elapsed_seconds": np.float32(elapsed),
                "output_truncated": np.bool_(clipped), "final_observation": observation,
                "deadline_expired": np.bool_(expired),
            }
            self._record_observation(
                event="truncate" if force_truncate else "step", handle=handle, container=session.container,
                observation=self.decode_text(observation), action=None if force_truncate else self.decode_text(action),
                success=bool(success), terminated=bool(complete), truncated=bool(truncated),
                invalid_action=bool(invalid),
            )
            if session.done and self.auto_reset:
                self._release(handle)
                handle, observation = self._open(seed)
            return (np.int32(handle), observation, np.float32(success),
                    np.bool_(complete), np.bool_(truncated), info)

    def _result_shape(self):
        scalar = lambda dtype: jax.ShapeDtypeStruct((), dtype)
        observation = jax.ShapeDtypeStruct((self.observation_bytes,), jnp.int32)
        info = {
            "success": scalar(jnp.bool_), "invalid_action": scalar(jnp.bool_),
            "steps": scalar(jnp.int32), "elapsed_seconds": scalar(jnp.float32),
            "output_truncated": scalar(jnp.bool_), "final_observation": observation,
            "deadline_expired": scalar(jnp.bool_),
        }
        return scalar(jnp.int32), observation, scalar(jnp.float32), scalar(jnp.bool_), scalar(jnp.bool_), info

    def init(self, key: Key) -> tuple[TerminalState, Timestep]:
        seed = jax.random.randint(key, (), 0, jnp.iinfo(jnp.int32).max)
        handle, obs = io_callback(self._open, self._result_shape()[:2], seed)
        info = jax.tree.map(lambda shape: jnp.zeros(shape.shape, shape.dtype), self._result_shape()[-1])
        return TerminalState(handle), Timestep(
            obs=obs, action=jnp.zeros((self.action_bytes,), jnp.int32),
            reward=jnp.float32(0), terminated=jnp.bool_(True), truncated=jnp.bool_(False), info=info,
        )

    def step(self, key: Key, state: TerminalState, action: Array) -> tuple[TerminalState, Timestep]:
        seed = jax.random.randint(key, (), 0, jnp.iinfo(jnp.int32).max)
        handle, obs, reward, terminated, truncated, info = io_callback(
            self._advance, self._result_shape(), state.handle, action, seed,
        )
        return TerminalState(handle), Timestep(obs, action, reward, terminated, truncated, info)

    def truncate(self, key, state):
        def finish(handle, seed):
            return self._advance(handle, np.zeros(self.action_bytes, np.int32), seed, force_truncate=True)
        seed = jax.random.randint(key, (), 0, jnp.iinfo(jnp.int32).max)
        handle, obs, reward, terminated, truncated, info = io_callback(
            finish, self._result_shape(), state.handle, seed,
        )
        return TerminalState(handle), Timestep(obs, jnp.zeros(self.action_bytes, jnp.int32), reward, terminated, truncated, info)

    def observe(self, state):
        def observation(handle):
            return self.sessions[int(handle)].observation
        return io_callback(observation, self._result_shape()[1], state.handle)

    def _remove_container(self, container):
        result = subprocess.run(
            [self.runtime, "rm", "--force", container], capture_output=True, timeout=30,
        )
        if result.returncode and b"no such" not in result.stderr.lower():
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))

    def _release(self, handle):
        handle = int(handle)
        with self.lock:
            session = self.sessions.get(handle)
            if session is not None:
                self._remove_container(session.container)
                self._finish_watchdog(session.watchdog)
                del self.sessions[handle]
        return np.int32(0)

    def close(self, state):
        io_callback(self._release, jax.ShapeDtypeStruct((), jnp.int32), state.handle)

    def shutdown(self):
        for handle in list(self.sessions):
            try:
                self._release(handle)
            except Exception as error:
                warnings.warn(f"Terminal cleanup failed for session {handle}: {error}", RuntimeWarning)


def make(env_id, *, task, **kwargs):
    if env_id != task.name:
        raise ValueError("env_id must match the terminal task name")
    return Terminal(task, **kwargs)
