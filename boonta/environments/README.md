# environments

An environment is a game the agent plays. Every environment, whether it is written in JAX, runs in Gymnasium or calls C++ code, has the same interface, defined in [`environment.py`](environment.py).

| Method | Does |
| --- | --- |
| `init(key)` | starts an episode and returns `(state, timestep)` |
| `step(key, state, action)` | advances one step and returns `(state, timestep)` |
| `update(state, key, **kwargs)` | changes settings inside a running state |
| `observe(state)` | the observation of a state (raises unless the game supports it) |
| `close(state)` | frees anything the state holds outside JAX |
| `observation_space()`, `action_space()` | describe the shapes, as a [`Space`](spaces.py) |
| `action_mask(state)` | the legal actions (all of them by default) |
| `time_limit()` | the longest episode, for code that needs it |

`num_agents` is 1 unless the game seats several agents. Each agent sits in a seat, and in a game with several, every part of the timestep and both spaces put the seat axis first: an observation leaf is `(num_agents, ...)` per environment, `action`, `reward`, `terminated` and `truncated` are `(num_agents,)`, and the action mask is `(num_agents, num_actions)`. A game whose agents share one observation repeats it for every seat. [`Versus`](../algorithms/wrappers/versus.py) seats a learner against an opponent, and `TrueSkill` seats every agent it rates.

## Timesteps

A step returns a [`Timestep`](../timestep.py) with `obs`, `reward`, `terminated`, `truncated` and `info`, where `done` is `terminated | truncated`.

- `terminated` means the episode really ended. Nothing follows, so the value of what comes next is zero.
- `truncated` means the episode was cut short, usually by a time limit. The targets stop there too, but the state is not treated as an end of the game.
- The timestep from `init` sets `terminated=True`. It marks an episode start, so recurrent networks reset their memory there. Gymnax, ALE, Jumanji and the test dummies all do this.

## Auto-reset

Podracers never call `init` in the middle of training, so a finished episode must restart by itself. boonta's convention is the same-step reset of [`SameStepAutoReset`](wrappers/same_step_auto_reset.py). On the last step of an episode, `reward`, `terminated` and `truncated` describe the end, while `obs` is already the first observation of the next episode. [`OptimisticAutoReset`](wrappers/optimistic_auto_reset.py) keeps the convention but builds only one fresh start per `ratio` environments each step, which is cheaper when starting an episode is expensive.

## Free parameters

A game with free parameters, such as Kinetix's levels, takes `update(state, key, theta=...)`. It means "play this theta from its start": it starts a new episode, while every other `update` keyword changes settings without ending one. [`UED`](wrappers/ued.py) marks the boundary. A curriculum hands it a pool of thetas with one row of weights per environment, and optionally a `restart_mask` of environments to cut. Every episode that starts draws its theta from its environment's row, whether the last one ended, was cut, or was the first since the pool arrived. PLR passes one-hot rows, so a finished episode replays its level, and SGS passes one row for every environment. `UED` takes the first observation from `observe`, truncates the step it cuts, and tags every timestep's `info["theta"]` with the pool index played, or -1 before the pool arrives.

`update` always takes a key, right after the state. A game that needs randomness to start a theta, such as a pole whose first angle is drawn, uses it, and every other game ignores it. [`Vectorize`](wrappers/vectorize.py) passes the state, the key and the settings straight to the game, unvmapped, and [`UED`](wrappers/ued.py) vmaps over the environments itself with one key and one theta each. A caller passes a key it already holds, such as the key a podracer hands its `pit`.

## Wrappers

A wrapper is an environment around another one. [`wrappers/`](wrappers) holds them all, for example `TimeLimit`, `RecordEpisodeStatistics` (logs `episode_statistics/episode_return`), `NormalizeReward` and `StickyAction`. A wrapper that keeps state of its own stores it in a subclass of `WrapperState`, as [`TimeLimit`](wrappers/time_limit.py) does.

[`History`](wrappers/history.py) gives a policy what just happened. It turns each observation into `{"obs": obs, "action": action, "reward": reward}`, holding the action taken and the reward received on the step before, and zeros at the start of an episode. A recurrent network then sees the agent's own actions and rewards, as in-context RL and partially observed tasks need, and no algorithm has to pass them. The recipe pairs it with a feature extractor that embeds the three parts.

`update` must reach the game through every wrapper. The default `Wrapper.update` and `Wrapper.action_mask` assume the wrapper owns a `WrapperState`. So a wrapper with no state of its own must pass the state straight through, as [`TransformReward`](wrappers/transform_reward.py) does:

```python
class TransformReward(Wrapper):
    def __init__(self, env, fn: Callable):
        super().__init__(env)
        self.fn = fn

    def step(self, key, state, action):
        state, timestep = self._env.step(key, state, action)
        return state, timestep.replace(reward=self.fn(timestep.reward))

    def update(self, state, key, **kwargs):
        return self._env.update(state, key, **kwargs)

    def action_mask(self, state):
        return self._env.action_mask(state)
```

A stateless wrapper that forgets this raises as soon as anything reconfigures the stack.

### Many copies at once

[`Vectorize(env, num_envs)`](wrappers/vectorize.py) runs `num_envs` copies of a single environment with `jax.vmap`. A podracer always gets a batched environment. [`Batched`](wrappers/batched.py) is for an environment that already steps a whole batch itself, such as the Gymnasium adapter. It has the interface of `Vectorize` without the `vmap`.

Both auto-resets are a `Vectorize`, so one wrapper both restarts episodes and batches them. Each JAX environment config picks one from the `environment/auto_reset` config group (`same_step`, `optimistic`), and an environment that resets itself, such as a Gymnasium vector environment, has none.

A typical stack, from [`hangar/recipes/ppo_minatar.py`](../../hangar/recipes/ppo_minatar.py). The curriculum sits at one fixed point: after the auto-reset, before the statistics.

```python
env = environments.make(**environment)
env = instantiate(environment.auto_reset, env)
agent, env, pit = instantiate(curriculum)(agent, env)
env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
```

## Add an environment

There are three ways in.

### Pure JAX

Subclass `Environment` and keep the state in a `flax.struct.dataclass`. This is the fastest kind, since it compiles into the training step. The `Corridor` dummy in [`tests/dummies.py`](../../tests/dummies.py) is a complete example:

```python
class Corridor(Environment):
    def __init__(self, length: int = 4, horizon: int = 12, solved: float = 0.9):
        self.length = length
        self.horizon = horizon
        self.solved = solved
        self.shortest = length - 1

    def observation_space(self) -> Space:
        return Space((self.length,), jnp.float32, 0.0, 1.0)

    def action_space(self) -> Space:
        return Space((), jnp.int32, 0, 1)

    def init(self, key):
        state = CorridorState(position=jnp.int32(0), clock=jnp.int32(0))
        return state, Timestep(
            obs=self.observe(state),
            reward=jnp.float32(0.0),
            terminated=jnp.bool_(True),
            truncated=jnp.bool_(False),
        )
```

Its `step` moves the agent, sets `terminated` when it arrives and `truncated` when the clock passes `horizon`. A discrete action space is an integer `Space` whose `low` and `high` bound the actions. An adapter for a JAX library looks the same: [`gymnax.py`](gymnax.py) wraps a Gymnax environment in about 90 lines.

### Gymnasium

[`gymnasium.py`](gymnasium.py) runs any Gymnasium vector environment, so a simulator written in Python needs no port. Every step crosses to the host through `io_callback`, which costs about 200 µs, so it suits simulators that take milliseconds per step. The vector environment must reset in `AutoresetMode.SAME_STEP`. `make` sets that up and returns a `Batched` environment:

```bash
uv run boonta algorithm=ppo environment=gymnasium/classic_control/cartpole
```

### C or C++ through FFI

A native environment steps a whole batch in C++ and is called with `jax.ffi.ffi_call`. [`ale/`](ale), [`peanut_gb/`](peanut_gb) and [`pufferlib/`](pufferlib) work this way. Each has an `ffi/` folder with the sources and a `build.sh`. On construction, `build` in [`__init__.py`](__init__.py) rebuilds the `.so` when any source listed is newer than it, then `register_targets` registers the FFI targets for CPU and CUDA. From [`ale/__init__.py`](ale/__init__.py):

```python
build(DIRECTORY, "libale_vec.so", ["vectorize.cpp", "ffi.cc"])
lib = load(DIRECTORY, "libale_vec.so")
register_targets(
    lib,
    {
        "ale_init": "ale_ffi_init",
        "ale_step": "ale_ffi_step",
        "ale_close": "ale_ffi_close",
    },
)
```

`build` hides the compiler output, so a failed build shows only the exit status. Run `build.sh` by hand to see the error. ALE and PufferLib do not ship their sources; run `ale/ffi/vendor.sh` or `pufferlib/ffi/vendor.sh` once first.

On a GPU, XLA can run one `ffi_call` twice. When a `scan` stacks an output of the call, its dynamic slice fusion copies the call and keeps the original, even with `has_side_effect=True`. A native environment must survive that. The PufferLib state carries a clock, so a call repeated with the same state and action returns the same result without playing on, and stepping an older state raises.

### PufferLib

[`pufferlib/`](pufferlib) plays the [Ocean](https://github.com/PufferAI/PufferLib/tree/5.0/ocean) games of PufferLib 5.0, which are written in C and step on CPU threads. `vendor.sh` downloads a pinned commit, and each game compiles the first time it is made. It needs x86-64 Linux.

```python
env = environments.make("pufferlib", "craftax", kwargs=dict(num_envs=4096))
```

- The name is the game's folder in `ocean/`. It must seat one agent per environment, take one discrete action and come as a C header, so games such as `snake` and `squared_continuous` raise.
- `num_threads` defaults to every core. Any other keyword overrides the `[env]` section of the game's file in PufferLib's `config/`.
- The games restart themselves in the same step and do not tell a time limit from a real end, so every end is `terminated`.
- `info` holds the statistics the game logs, as PufferLib names them, on the step an episode ends, and NaN on every other step. `action_mask` is the game's own mask, or all ones.

`craftax` is PufferLib's own version of Craftax, not the original. Dying costs 1, better armour pays, health does not, and sleep passes in a single step, so its returns do not compare with the `craftax` namespace. Its worlds come from a pool of `reset_pool_size` worlds, 8192 by default, that is the same for every key: the key only picks which world each episode plays. `reset_pool_size=0` builds a new world for every episode, which is about ten times slower.

## Register and configure

1. Add a `make(env_id, **kwargs)` function to your module and put it in `registry` in [`__init__.py`](__init__.py). `environments.make(namespace, env_id, kwargs=...)` looks up the namespace and passes `kwargs` on.
2. Add a config file under [`hangar/config/environment/`](../../hangar/config/environment). Its path is what you pass on the command line. [`gymnax/minatar/breakout.yaml`](../../hangar/config/environment/gymnax/minatar/breakout.yaml) is

   ```yaml
   namespace: gymnax
   suite: minatar
   env_id: Breakout-MinAtar
   ```

   `suite` is optional and defaults to the namespace. Recipes are chosen by `(algorithm, namespace, suite)`. `num_envs` usually comes from the algorithm config, and anything under `kwargs` goes to `make`.
3. Write or reuse a recipe for it. See [recipes](../../hangar/recipes/README.md).

## Tests

[`tests/test_environments.py`](../../tests/test_environments.py) builds a stack for every wrapper in `STACKS`, around the `Dial` dummy. `test_the_stacks_cover_every_wrapper` fails until a new wrapper is in that list. The stacks then check that `update` reaches the game and that the action mask shows through. A new environment gets a smoke case in `CASES` in [`tests/test_hangar.py`](../../tests/test_hangar.py). Mark it with `installed(...)` if it needs an optional package, so it skips where the package is missing.
