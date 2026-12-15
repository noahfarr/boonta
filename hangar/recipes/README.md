# recipes

A recipe turns a config into the parts of a run. It is the only place where the packages meet. Algorithms never import environments, environments never import networks, and podracers only call the methods of what they are given. A recipe builds an environment, a network, an optimizer and an algorithm, and hands them to a podracer.

There is one file per algorithm and suite, named `<algorithm>_<suite>.py`, such as [`ppo_minatar.py`](ppo_minatar.py). Each file is plain and readable on its own: it builds its parts itself, and only its `recipe(...)` call goes through the helper in `__init__.py`.

## How a recipe is picked

Each recipe module ends with a call to `recipe`, from [`__init__.py`](__init__.py), that says which algorithm and environments it serves:

```python
recipe(
    make,
    "ppo",
    "gymnax/minatar",
    groups={"intrinsic_reward": "none"},
    search_space={
        "recipe.learning_rate": {
            "distribution": "log_normal",
            "min": 2.5e-5,
            "max": 2.5e-3,
            "center": 2.5e-4,
        },
    },
    hyperparameters={
        "gymnax/minatar": {"num_steps": 20_000_000},
    },
)
```

`recipe` stores a config for every environment config under `gymnax/minatar` and every curriculum the recipe offers, at `recipe/<algorithm>/<environment>/<curriculum>`, such as `recipe/ppo/gymnax/minatar/breakout/default`. `train.yaml` selects it with

```yaml
  - recipe: ${algorithm}/${environment}/${curriculum}
```

so `algorithm=ppo environment=gymnax/minatar/asterix` picks the PPO MinAtar recipe, and a pair no recipe serves fails while Hydra composes. `hangar.recipes` imports every module in this folder, so a new file needs no import anywhere. `environment` can be a list of paths, as in [`bc_mujoco.py`](bc_mujoco.py).

The stored config sets `recipe._target_` to the module's `make`, plus every setting `hyperparameters` gives that environment. `recipes.make(cfg)` calls the recipe and passes what it returns to the podracer:

```python
def make(cfg):
    return instantiate(cfg.podracer)(**instantiate(cfg.recipe))
```

## Inputs and knobs

`make` takes only keyword arguments. One without a default is an input: the run's config key of the same name, such as `environment`, `algorithm`, `curriculum` or `num_steps`. One with a default is a knob:

```python
def make(
    *,
    environment,
    algorithm,
    curriculum,
    intrinsic_reward,
    dtype,
    learning_rate: float = 0.00025,
    max_grad_norm: float = 0.5,
):
```

The `recipe` node wires each input to its key, as `environment: ${environment}`, and passes it unbuilt, so the recipe decides what to instantiate. Because `algorithm` is the input holding the algorithm's settings, a recipe names the algorithm it builds `agent`. An input must be a key the run's config has; a recipe that reads `dataset` lists that group in `groups`.

hydra-zen turns the knobs into typed fields of the `recipe` node, so `recipe.sticky_action_probability=0.25` sets a knob, and `recipe.sticky_action=0.25` or `recipe.sticky_action_probability=often` fail while Hydra composes. A knob is always applied, so its default is the value that changes nothing, such as a sticky-action probability of 0. A setting that only one recipe reads belongs here, not under `environment`. Settings every network reads, such as `dtype` and `param_dtype`, are top-level keys declared in `config/train.yaml` and `config/evaluate.yaml`.

## Optimizers

The optimizer is part of the recipe, like the network: each recipe writes its optax chain in Python, with its schedule and clipping. Only the numbers worth tuning are knobs, such as `learning_rate` and `max_grad_norm`, and the recipe says what each means. Recurrent PPO on Sokoban decays `learning_rate` with a cosine over the run, so there it is the starting rate:

```python
def make(
    *,
    environment,
    algorithm,
    curriculum,
    podracer,
    num_steps,
    dtype,
    learning_rate: float = 0.005,
    max_grad_norm: float = 1.5,
):
    ...
    gradient_steps = (
        num_steps
        // (environment.num_envs * podracer.rollout_length)
        * algorithm.update_epochs
        * algorithm.num_minibatches
    )
    schedule = optax.cosine_decay_schedule(learning_rate, gradient_steps)
```

A recipe with one optimizer per network takes one rate per network, such as SAC's `actor_learning_rate`, `critic_learning_rate` and `alpha_learning_rate`. Sweeps and PBT tune these knobs, for example `recipe.learning_rate`, and per-environment values go under `"recipe"` in the hyperparameters. Trying another optimizer or schedule means editing the recipe.

## What make returns

A dict that is splatted into the podracer's `make`. `algorithm`, `environment`, `pit` and `lap` are always there; `pit` and `lap` come from the curriculum. Any other key becomes a podracer argument, such as `dataset` for `quadinaros`. See [podracers](../../boonta/podracers/README.md).

## A recipe, step by step

[`ppo_minatar.py`](ppo_minatar.py) is a whole recipe.

1. Build the environment from its config, then wrap it in the auto-reset its config chooses, which also vectorizes it. Each JAX environment config picks its `environment/auto_reset`, `same_step` for most.

   ```python
   env = environments.make(**environment)
   num_actions = env.action_space().num_actions
   env = instantiate(environment.auto_reset, env)
   ```

2. Build the network. The head is the policy, here a `Categorical` over the actions next to a value head.

   ```python
   network = Network(
       feature_extractor=FeatureExtractor(
           observation_extractor=nn.Sequential(
               [
                   lambda obs: obs.astype(jnp.float32),
                   nn.Conv(16, (3, 3), padding="VALID"),
                   nn.relu,
                   Flatten(start_dim=-3),
                   nn.Dense(128),
                   nn.relu,
               ]
           ),
       ),
       head=ActorCritic(
           actor=Categorical(nn.Dense(num_actions)),
           critic=nn.Dense(1),
       ),
   )
   ```

3. Build the algorithm. `instantiate(algorithm)` makes a partial of the algorithm named in `hangar/config/algorithm/ppo.yaml`, with its hyperparameters filled in, and the recipe adds the network and the optimizer. The optimizer is built here from the recipe's knobs (see [Optimizers](#optimizers)).

   ```python
   agent = instantiate(algorithm)(
       network=network,
       optimizer=optax.chain(
           optax.clip_by_global_norm(max_grad_norm),
           optax.adam(learning_rate),
       ),
   )
   ```

4. Apply the curriculum, then the wrappers that record or reshape what the agent experiences. The curriculum always gets a vectorized, auto-resetting environment and only wraps the outside, so the statistics see the levels it chose.

   ```python
   agent, env, pit, lap = instantiate(curriculum)(agent, env)
   env = RecordEpisodeStatistics(env, gamma=algorithm.gamma)
   return {"algorithm": agent, "environment": env, "pit": pit, "lap": lap}
   ```


## Add a recipe

1. Copy the closest recipe to `<algorithm>_<suite>.py` and change what differs, including its `recipe(...)` call.
2. Add a smoke case to `CASES` in [`tests/test_hangar.py`](../../tests/test_hangar.py):

   ```python
   (("ppo", "gymnax/minatar/breakout", None, False),)
   ```

   The third field is a skip reason, such as `installed("brax")`, and the fourth builds a dataset for offline recipes. `test_every_recipe_builds_and_runs_one_update` builds the recipe with 32 environments and runs one update. `test_every_recipe_has_a_smoke_case` fails if a recipe has no case.

## Hyperparameters

`hyperparameters` maps an environment path to the settings that environment needs. Each entry is `_global_`, so it can set any key: `num_steps`, `algorithm`, `environment`, `podracer`, and the recipe's own knobs under `recipe`, such as its learning rate. Every entry that covers the environment applies, from the broadest path down. With `environment=isaaclab/classic/ant`, [`ppo_isaac_lab.py`](ppo_isaac_lab.py) applies `"isaaclab"` and then `"isaaclab/classic/ant"` on top. `""` covers every environment the recipe serves, and holds what the recipe needs everywhere, such as the batch it collects, `environment.num_envs` and `podracer.rollout_length`. The algorithm config only holds the algorithm. `podracer=` in the `recipe(...)` call picks the podracer, `anakin` unless a recipe says otherwise, such as `"quadinaros"` for offline recipes; `podracer=sebulba` on the command line still picks another.

`curricula` does the same for a curriculum other than `default`, on top of `hyperparameters`, and the curriculum is offered only on the environments it covers. [`ppo_kinetix.py`](ppo_kinetix.py) gives PLR its level sampler on Kinetix:

```python
curricula = (
    {
        "plr": {
            "kinetix": {
                "curriculum": {
                    "generate_level": {
                        "_target_": "boonta.environments.kinetix.level_sampler"
                    }
                },
            },
        },
    },
)
```

so `curriculum=plr` works on Kinetix and fails to compose on MinAtar. A recipe never passes curriculum arguments: it calls `instantiate(curriculum)(agent, env)`, and Hydra builds the factories when the curriculum is instantiated.

`groups` picks config groups for this recipe's runs only, such as `{"cell": "gru", "stack": "default"}` for a recipe that builds a recurrent stack. `{"intrinsic_reward": "none"}` lets `intrinsic_reward=rnd` select RND. `rnd.yaml` is a partial of `RND` with its settings, and the recipe builds RND's networks and optimizer and passes them in, so a recipe supports each intrinsic reward it builds networks for and rejects the others, and `{"dataset": "fineweb"}` picks a dataset. A group the recipe does not list cannot be chosen.

Run the recipe with

```bash
uv run boonta train algorithm=ppo environment=gymnax/minatar/breakout
```

## Search space

`search_space` is the space the sweepers search, written in the recipe next to the knobs and hyperparameters it tunes. It maps each config key to its `distribution`, `min` and `max`, and optionally its `center`, `scale` and `rounding_factor`, and lands in the run's top-level `search_space` key. Keys can be anything the run's config has, such as `recipe.learning_rate`, `algorithm.entropy_coefficient` or `environment.num_envs`. See [Sweeps](../README.md#sweeps).
