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
    groups={"intrinsic_reward": None},
    search_space="ppo/gymnax/minatar",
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
    return instantiate(cfg.podracer)(**components(cfg))
```

## Knobs

`make` takes the composed config first. Keyword arguments after it are the recipe's knobs:

```python
def make(cfg, *, encoder: str = "conv", sticky_action_prob: float = 0.0):
```

hydra-zen turns the signature into the `recipe` node, so `recipe.encoder=linear` sets a knob, and `recipe.encodr=linear` or `recipe.sticky_action_prob=often` fail while Hydra composes. A setting that only one recipe reads belongs here, not under `network` or `environment`.

## What make(cfg) returns

A dict that is splatted into the podracer's `make`. `algorithm`, `environment`, `pit` and `lap` are always there; `pit` and `lap` come from the curriculum. Any other key becomes a podracer argument, such as `dataset` for `quadinaros`. See [podracers](../../boonta/podracers/README.md).

## A recipe, step by step

[`ppo_minatar.py`](ppo_minatar.py) is a whole recipe.

1. Build the environment from its config, then wrap it in the auto-reset its config chooses, which also vectorizes it. `environment/auto_reset` defaults to `same_step`.

   ```python
   env = environments.make(**cfg.environment)
   num_actions = env.action_space().num_actions
   env = instantiate(cfg.environment.auto_reset, env)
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

3. Build the algorithm. `instantiate(cfg.algorithm)` makes the config dataclass named in `hangar/config/algorithm/ppo.yaml`, and `instantiate(cfg.optimizer)` makes the optimizer the run chose (see [Optimizers](#optimizers)).

   ```python
   algorithm = PPO(
       cfg=instantiate(cfg.algorithm),
       network=network,
       optimizer=instantiate(cfg.optimizer),
   )
   ```

4. Apply the curriculum, then the wrappers that record or reshape what the agent experiences. The curriculum always gets a vectorized, auto-resetting environment and only wraps the outside, so the statistics see the levels it chose.

   ```python
   algorithm, env, pit, lap = instantiate(cfg.curriculum)(algorithm, env)
   env = RecordEpisodeStatistics(env, gamma=cfg.algorithm.gamma)
   return {"algorithm": algorithm, "environment": env, "pit": pit, "lap": lap}
   ```

A recipe never builds an optax optimizer itself; a test checks this.

## Add a recipe

1. Copy the closest recipe to `<algorithm>_<suite>.py` and change what differs, including its `recipe(...)` call.
2. Add a smoke case to `CASES` in [`tests/test_recipes.py`](../../tests/test_recipes.py):

   ```python
   ("ppo", "gymnax/minatar/breakout", None, False),
   ```

   The third field is a skip reason, such as `installed("brax")`, and the fourth builds a dataset for offline recipes. `test_every_recipe_builds_and_runs_one_update` builds the recipe with 32 environments and runs one update. `test_every_recipe_has_a_smoke_case` fails if a recipe has no case.

## Hyperparameters

`hyperparameters` maps an environment path to the settings that environment needs. Each entry is `_global_`, so it can set any key: `num_steps`, `algorithm`, `environment`, `podracer`, `optimizer`, and the recipe's own knobs under `recipe`. Every entry that covers the environment applies, from the broadest path down. With `environment=isaaclab/classic/ant`, [`ppo_isaac_lab.py`](ppo_isaac_lab.py) applies `"isaaclab"` and then `"isaaclab/classic/ant"` on top. `""` covers every environment the recipe serves.

`curricula` does the same for a curriculum other than `default`, on top of `hyperparameters`, and the curriculum is offered only on the environments it covers. [`ppo_kinetix.py`](ppo_kinetix.py) gives PLR its level sampler on Kinetix:

```python
curricula={
    "plr": {
        "kinetix": {
            "curriculum": {"generate_level": {"_target_": "boonta.environments.kinetix.level_sampler"}},
        },
    },
},
```

so `curriculum=plr` works on Kinetix and fails to compose on MinAtar. A recipe never passes curriculum arguments: it calls `instantiate(cfg.curriculum)(algorithm, env)`, and Hydra builds the factories when the curriculum is instantiated.

## Optimizers

`config/optimizer/` holds the optimizers (`adam`, `adamw`, `muon`), `optimizer/schedule/` the learning rates (`constant`, `cosine`, `linear`, `warmup_cosine`), and `optimizer/transforms/` the gradient transformations chained before the optimizer, in the order listed: `clip_by_global_norm` (to `max_grad_norm`), `clip` (each element to `optimizer.transforms.clip.max_delta`), `zero_nans` and `add_noise`. `optimizer.apply_if_finite=<n>` wraps the whole chain in `optax.apply_if_finite`, which skips non-finite updates and raises after `n` in a row. Each targets optax directly, and `instantiate(cfg.optimizer)` gives `optax.chain(*transforms, optimizer)`:

```bash
boonta train optimizer=adamw optimizer/schedule=cosine optimizer/transforms=[clip_by_global_norm] lr=1e-3 max_grad_norm=1.0
boonta train optimizer/transforms=[]          # no clipping
```

`lr`, `max_grad_norm` and `gradient_steps` are top-level settings that the algorithm config and the recipe's hyperparameters set, and that the optimizer configs read, so switching optimizer keeps them. `gradient_steps` is how many gradient steps the run takes, which a decaying schedule spans; the on-policy algorithms compute it from `num_steps`, the batch and their epochs and minibatches. The `recipe(...)` call picks a recipe's defaults with `optimizer=`, `schedule=` and `transforms=`, such as `optimizer="muon", schedule="cosine"` for recurrent PPO on Sokoban. Settings of one optimizer go under `optimizer`, such as `optimizer.weight_decay` or `optimizer.schedule.warmup_steps`.

An algorithm with one optimizer per network mounts the groups at the names its constructor takes, as [`sac.yaml`](../config/algorithm/sac.yaml) does with `actor_optimizer`, `critic_optimizer` and `alpha_optimizer`. Its recipes pass `optimizer=None` to `recipe(...)` and build each with `instantiate(cfg.actor_optimizer)`. Choose one from the command line with its mount, `optimizer@actor_optimizer=adamw`; `optimizer=adamw` is rejected because there is no single optimizer.

## Groups

`groups` picks config groups for this recipe's runs only. `{"intrinsic_reward": None}` lets `intrinsic_reward=rnd` select RND. `rnd.yaml` is a partial of `RND` with its settings and optimizer, and the recipe builds RND's networks and passes them in, so a recipe supports each intrinsic reward it builds networks for and rejects the others, and `{"dataset": "fineweb"}` picks a dataset. A group the recipe does not list cannot be chosen. `search_space` names the sweepers' search space in `config/search_space/`.

Run the recipe with

```bash
uv run boonta train algorithm=ppo environment=gymnax/minatar/breakout
```
