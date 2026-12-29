# algorithms

An algorithm decides what to do and learns from what happened. It never touches the environment or the devices. A [podracer](../podracers/README.md) runs the loop and calls three methods, defined in [`algorithm.py`](algorithm.py).

| Method | Called | Returns |
| --- | --- | --- |
| `init(key, timestep)` | once, with the first timestep | the algorithm state |
| `step(state, key, timestep, temperature)` | every environment step | `(state, action, aux)` |
| `update(state, key, trajectory)` | once per batch | `(state, aux)` |

Everything is pure JAX, so all three run inside `jax.jit`.

## What an algorithm receives

The network and the optimizer are passed in, not built inside. A recipe builds them and hands them over, so the same `PPO` runs a CNN on MinAtar or an MLP on CartPole. Algorithms never import environments.

The network is the policy. Its head returns a distrax distribution, so `step` samples from what the network returns. There is no separate policy object. See [networks](../networks/README.md) for the heads.

`temperature` reaches the head. `step` passes it on, and `update` always uses `temperature=1.0`. Podracers train at 1.0 and evaluate at 0.0, which makes the policy greedy. A head called without a temperature raises.

## The state

The state is a frozen `flax.struct.dataclass`. From [`ppo.py`](ppo.py):

```python
@struct.dataclass(frozen=True)
class PPOState:
    params: PyTree
    optimizer_state: optax.OptState
```

A field that holds one row per environment is tagged `struct.field(metadata={"partition_spec": P("data")})`. It is then sharded with the environments across devices. Everything else is replicated. The replay buffers in [`recurrent_dqn.py`](recurrent_dqn.py) are marked this way. `step` must not read such a field: `sebulba`'s actors receive the state without it. The recurrent carry is not part of the state. It belongs to the rollout, and the podracer holds it.

## What update receives

`trajectory` is a `Trajectory(timesteps, actions, aux, initial_carry, carry)`. `timesteps` holds `T + 1` timesteps and `actions` holds the `T` actions taken between them. Named properties (`observations`, `next_observations`, `rewards`, `terminations`, `truncations`, `dones`, `next_dones`, `timestep`) do the shifting. `aux` is the dict `step` returned, such as `log_prob` and `value`. Every leaf has time on axis 0 and batch/env on axis 1: `(num_steps + 1, num_envs, ...)` for `timesteps` and `(num_steps, num_envs, ...)` for `actions` and `aux`.

On-policy advantages come from [`target_estimators.generalized_advantage_estimator`](../target_estimators.py). It accumulates in fp32 whatever the critic's dtype.

## Minibatches across devices

On several devices, an update should learn from the data each device already holds. If a minibatch mixes entries from every device, XLA copies the batch to every device and each device computes the whole update.

Each algorithm therefore cuts its batch into blocks of `num_minibatches` consecutive entries and gives each minibatch one entry of every block, drawn by a random permutation per block. PPO, PQN, GRPO and REPPO lay the batch out environment by environment, so a block is `num_minibatches` consecutive steps of one environment. Recurrent PPO, PQN and GRPO cut the environments into blocks and keep whole trajectories together with their initial carries. When every device holds whole blocks, each device holds its share of every minibatch, and XLA only exchanges gradients. A run then gives the same result on any number of devices, up to floating-point rounding, which `test_every_device_learns_from_its_share_of_the_batch` checks.

Replay buffers from [`boonta.buffers.make_blockwise_buffer`](../buffers/blockwise_buffer.py) sample in the same spirit. It is flashbax's trajectory buffer with a different `sample`. The environment rows are cut into `gcd(sample_batch_size, num_envs)` contiguous blocks, and each block samples its share of the batch with flashbax's own sampler. The episode buffers still sample over the whole buffer, so they compute their update on every device. Every boonta buffer keeps flashbax's interface: the replay algorithms add batch-first experience and read `.experience` from what `sample` returns, so any flashbax trajectory buffer, such as `fbx.make_trajectory_buffer`, works in their place. Its `add_batch_size` must be every row the algorithm adds at once; under Sebulba that is `num_envs` times the number of actor devices, which `hangar/config/podracer/sebulba.yaml` sets.

Each device holds whole blocks when

- `num_envs * num_steps / devices` is a multiple of `num_minibatches` for PPO, PQN, GRPO and REPPO,
- `num_envs / devices` is a multiple of `num_minibatches` for the recurrent algorithms,
- `gcd(sample_batch_size, num_envs)` is a multiple of the number of devices for replay buffers.

Otherwise training is still correct, but XLA moves data between devices.

## Auxiliary losses

Every algorithm takes `auxiliary_losses: tuple[Callable, ...]` and adds each one to its loss. Each loss is called with keyword arguments.

- Every algorithm passes `params`, `apply`, `observations`, `actions`, `aux`, `dist` and `variables`.
- Those with a critic pass `value`. Those with Q-values pass `q_values`.
- Recurrent algorithms also pass `dones` and `carry`, the carry that was live when the loss ran.
- The GRPO variants pass `mask`, which is 0 on the padding after an episode ends.
- SAC, REPPO and IQL pass their actor's values.

A loss takes `**kwargs` and reads only what it needs. `variables` holds every collection the forward pass returned, so `variables["intermediates"]["features"]` is what the head saw. [`auxiliary_losses.py`](../auxiliary_losses.py) has two real ones, `DR3` and `Anchor`. `Anchor(params, coefficient)` is the KL from the policy to the policy under fixed parameters, averaged over unmasked steps; it is how a GRPO recipe keeps a language model near its pretrained start. It holds only the collections it anchors, usually `{"params": ...}`, and takes the rest, such as frozen pretrained weights, from the current variables. Its `divergence` defaults to the exact `kl`; `k3` is GRPO's estimate on the taken `actions`, `exp(r) - r - 1` with `r` the reference's log-probability minus the policy's, which costs two `log_prob` calls instead of the whole distribution. A minimal loss, from [`tests/test_auxiliary_losses.py`](../../tests/test_auxiliary_losses.py):

```python
def energy(weight):
    def loss(variables, **kwargs):
        features = variables["intermediates"]["features"].astype(jnp.float32)
        return weight * jnp.mean(features**2)

    return loss
```

## Recurrent algorithms

The recurrent carry is rollout state, like the environment state, so the podracer owns it and not the algorithm. `init(key, timestep)` returns `(state, carry)`, where the carry is what a fresh rollout starts from, and `None` for an algorithm without one. `step(state, carry, key, timestep, temperature)` returns `(state, carry, action, aux)`. The podracer records the carry a rollout starts from in `Trajectory.initial_carry` and the carry it ends with in `Trajectory.carry`, so a rollout holds two carries however long it is. A recurrent `update` replays the rollout from `trajectory.initial_carry`, and `trajectory.timestep` with `trajectory.carry` is enough to bootstrap the final value. Because the carry is not in `algorithm_state`, a checkpoint holds only what was learned, and an evaluation starts every episode from a fresh carry. See `RecurrentPPO` in [`recurrent_ppo.py`](recurrent_ppo.py).

## Add an algorithm

The steps below follow `BC`, the smallest algorithm, in [`bc.py`](bc.py).

1. Write `boonta/algorithms/<name>.py` with a state dataclass and the algorithm class. The class takes its network, optimizer and hyperparameters as fields:

   ```python
   @dataclass
   class BC:
       network: nn.Module
       optimizer: optax.GradientTransformation
       batch_size: int
       entropy_coefficient: float = 0.0
       auxiliary_losses: tuple[Callable, ...] = ()

       def init(self, key: Key, timestep: Timestep) -> BCState:
           params = self.network.init(key, timestep.obs, temperature=1.0)
           return BCState(
               params=params,
               optimizer_state=self.optimizer.init(params["params"]),
           )

       def step(
           self, state: BCState, key: Key, timestep: Timestep, temperature: float = 1.0
       ) -> tuple[BCState, Array, PyTree]:
           dist = self.network.apply(state.params, timestep.obs, temperature=temperature)
           return state, dist.sample(seed=key), {}
   ```

   In `update`, apply the network with `mutable=True` and pass the variables it returns to every auxiliary loss as `variables`. After the optimizer step, store back only the collections the network had at init, so a layer that keeps state, such as BatchNorm's `batch_stats`, carries it forward and nothing sown is kept:

   ```python
   variables = {name: variables.get(name, value) for name, value in state.params.items()}
   params = {**variables, "params": optax.apply_updates(state.params["params"], updates)}
   ```

   Acting and target computations apply the network without `mutable`. A target network averages or copies `"params"` as before and copies every other collection from the online network. Log with `lox.log({...})`.

2. Export the class in [`__init__.py`](__init__.py).

3. Add `hangar/config/algorithm/<name>.yaml`. It holds the algorithm's hyperparameters under `algorithm`, as a partial of the class that the recipe completes with the network and the optimizer, and the config groups every recipe of the algorithm uses, such as a replay `buffer` or a `dataset`, as [`bc.yaml`](../../hangar/config/algorithm/bc.yaml) does:

   ```yaml
   # @package _global_

   defaults:
     - /dataset: minari/mujoco/expert

   algorithm:
     _target_: boonta.algorithms.bc.BC
     _partial_: true
     batch_size: 256
     entropy_coefficient: 0.0
   ```

   The batch the podracer collects (`environment.num_envs`, `podracer.rollout_length`), the podracer itself, the optimizer and its learning rate belong to the recipe, not to this file.

4. Write a recipe that builds the network and the environment and registers the pair. See [recipes](../../hangar/recipes/README.md).

5. Add the tests.
   - Add a builder to [`tests/zoo.py`](../../tests/zoo.py), next to `zoo.bc`. It builds the algorithm small, on a dummy environment from [`tests/dummies.py`](../../tests/dummies.py).
   - Add a line to `LEARNERS` in [`tests/test_algorithms.py`](../../tests/test_algorithms.py), for example `pytest.param(zoo.bc, corridor, 200, id="bc-corridor")`. `test_learns` trains for that many updates and checks the return reaches the task's `solved`. Each dummy task fails untrained, so a broken algorithm cannot pass.
   - Add it to `EVERY` in [`tests/test_auxiliary_losses.py`](../../tests/test_auxiliary_losses.py), with the extra keywords it passes (`{"value"}`, `{"q_values", "carry"}` and so on).
   - Add it to the other lists that apply in `test_algorithms.py`: `RECURRENT` for a carry, `REPLAYS` for a replay buffer, `BOUNDED` for targets that must stop at episode ends, `REPLAYERS` for on-policy algorithms whose update must recompute the log-probs or Q-values the rollout acted on.
   - Add a smoke case for the recipe to `CASES` in [`tests/test_hangar.py`](../../tests/test_hangar.py).

Run one case with

```bash
.venv/bin/python -m pytest "tests/test_algorithms.py::test_learns[bc-corridor]" -q
```

## Wrappers

[`wrappers/`](wrappers) wrap an algorithm in the same interface. `Population` runs N copies vmapped over interleaved slices of the batch, and its `reset` restarts chosen copies from given states and empties their buffers. The [`league`](../curricula/league.py) curriculum trains a `Population`, and its `League` pit keeps the pool, the win rates and the opponent choice. `sebulba` rejects `Population`. `RND` adds a random network distillation bonus, scored by its own critic and added to the advantage through the `advantage_estimator` of `PPO` or `RecurrentPPO`. It wraps the algorithm directly, inside any other wrapper.

## EGGROLL

[EGGROLL](https://arxiv.org/abs/2511.16652) trains a policy by scoring
perturbed weights on rollouts. Each update is one generation. It follows the
official implementation ([HyperscaleES](https://github.com/ESHyperscale/HyperscaleES),
`noiser/eggroll.py`), and its tests check members and updates against the
official formulas number for number:

- every Dense kernel gets a mirrored low-rank direction σ A Bᵀ / √rank, every
  parameter with at most one axis (biases, norm scales) a mirrored full-rank
  Gaussian one, and every other parameter (embeddings, convolutions) none;
- fitness is centred over the population and divided by √(var + 1e-5);
- the optimizer receives −√N times the mean over members of score times
  direction.

The state keeps a fixed `noise_key` and counts generations; the directions of
generation g come from epoch g // `algorithm.noise_reuse`, so the default of 1
draws new directions every generation and 0, the official default, reuses the
first ones forever. Fitness is the first episode of each rollout, so EGGROLL needs every
rollout to start fresh episodes: wrap the environment in
`Group(num_steps=<rollout length>)` after its auto-reset, as the recipe does.

The network is the policy, as for every algorithm, and can be any Flax module:
EGGROLL perturbs it from outside. At `init` it traces the network once and
finds every `nn.Dense` and `nn.DenseGeneral` it calls, by where their
parameters live. Each population member then runs the network under
`nn.intercept_methods`, which adds its pair's low-rank direction to every such
call, with its full-rank directions added to the parameters. Members run under
`vmap`, so each sees an ordinary batch and the network may reshape or double
it, as classifier-free guidance does. To fine-tune, pass pretrained weights as
`EGGROLL(params=...)`. Kernels stacked by `nn.scan` or `nn.vmap` over params
are refused for now. The perturbations themselves live in
`boonta.networks.perturbations`.

EGGROLL samples the head at `algorithm.temperature`, so the default of 0 plays
the deterministic policy and 1 a stochastic one. The podracer's temperature
scales both the policy temperature and the perturbation, so evaluation at
temperature 0 plays the greedy, unperturbed policy.

```sh
uv run boonta train algorithm=eggroll environment=brax/mujoco/halfcheetah
```

The recipe covers Brax MuJoCo continuous control with `SquashedGaussian`, whose
actions it rescales from [-1, 1] to the environment's bounds.
`algorithm.population_size` must be even and divide `environment.num_envs`.
Each candidate gets `num_envs / population_size` rollouts, and fitness
averages their first episode returns up to `podracer.rollout_length`, set to
1000 to score full-length episodes under the default environment limit.

## Flow-GRPO

[Flow-GRPO](https://arxiv.org/abs/2505.05470) trains a flow-matching policy with GRPO. The network is a velocity field, called as `network(obs, x, time)` with one time per sample, not a head returning a distribution: time runs from 1, which is noise, to 0, the action, and the velocity points from the action towards the noise. `step` starts from Gaussian noise and takes `num_denoising_steps` steps of the SDE the paper derives from the flow's ODE, whose noise grows with `noise_level`, `a` in the paper. Each step is Gaussian, so it has a log-probability, which is the mean of its log-density over the action's dimensions, as in the official code. `step` returns the last latent as the action and stores the whole chain and every step's log-probability in `aux`.

`update` replays each step of each chain: the ratio of a step's log-probability now to when it was sampled is clipped as in GRPO, and every step of a transition shares its group-relative advantage, clipped to `advantage_clip`. It passes each step's Gaussian transition as `dist`, so `Anchor` measures the KL from it to the same step under the anchored parameters. A minibatch holds transitions, as in GRPO, and the loss covers all their denoising steps. Temperature scales the noise level, so evaluation at temperature 0 integrates the ODE with Euler steps.

As in GRPO, a group shares its start: wrap the environment in `Group(num_steps=<rollout length>, group_size=algorithm.group_size)` after its auto-reset. A policy that acts in chunks, such as π0, wraps the environment in `ChunkAction` and takes the chunk as its action.
