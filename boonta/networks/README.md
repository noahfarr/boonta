# networks

Networks are [Flax](https://flax.readthedocs.io) modules. A recipe builds one and hands it to an [algorithm](../algorithms/README.md), which only calls `init` and `apply`.

## Network

[`Network`](network.py) has three parts.

| Field | Does |
| --- | --- |
| `feature_extractor` | turns the observation (and optionally the action) into features |
| `torso` | an optional recurrent part, which takes and returns a carry |
| `head` | turns features into the output, usually a distribution |

Without a torso, `network.apply(params, obs, temperature=t)` returns the head's output. With a torso it returns `(carry, output)`, and its inputs are sequences shaped `(batch, time, ...)`.

## The network is the policy

There is no separate policy object. An actor ends in a head from [`heads.py`](heads.py) that wraps the output layer and returns a distrax distribution.

| Head | Distribution | Temperature means |
| --- | --- | --- |
| `Categorical` | categorical over discrete actions | divides the logits; 0 is greedy |
| `ChunkedCategorical` | categorical over a tied unembedding, computed in chunks of positions | as `Categorical` |
| `EpsilonGreedy` | ε-greedy over Q-values | ε |
| `Gaussian` | diagonal Gaussian | scales the standard deviation |
| `SquashedGaussian` | Gaussian through `tanh`, bounded | scales the standard deviation |

A head wraps one layer, for example `Categorical(nn.Dense(num_actions))`, and shares that layer's scope. So wrapping a layer keeps its parameter names, and old checkpoints still load.

`ChunkedCategorical(embed)` is for a language model's vocabulary. It never builds the logits of every position at once: `log_prob` and `entropy` compute them `chunk_size` positions at a time and recompute each chunk in the backward pass, so their memory is one chunk's logits. Sampling and `logits` build them whole, which suits acting one step at a time. It holds no parameters of its own, so a recipe can swap it for `Categorical(Unembed(embed=embed))` and old checkpoints still load.

[`ActorCritic`](actor_critic.py) pairs an actor head with a critic and returns `(distribution, value)`. The value is cast to fp32. From [`hangar/recipes/ppo_minatar.py`](../../hangar/recipes/ppo_minatar.py):

```python
head = (
    ActorCritic(
        actor=Categorical(nn.Dense(num_actions)),
        critic=nn.Dense(1),
    ),
)
```

Load-bearing details:

- **Temperature goes to the head only.** `Network` passes `temperature` to its head, and `ActorCritic` passes it to the actor only. A module placed between them must forward it too. One that drops it fails silently: evaluation then runs at temperature 1 and reports the training policy as its greedy score.
- **Heads take no default temperature.** A call that leaves it out raises.
- **`dist.logits` is normalised.** It is the `log_softmax` of the head output. The raw output is `dist.preferences`. DQN and PQN read their Q-values from `preferences`.
- **Distribution parameters are fp32.** The constructors in [`distributions.py`](distributions.py) cast the head output before building the distribution, whatever the network's dtype.

## Torsos, cells and stacks

A recurrent model is built from two config groups in [`hangar/config/`](../../hangar/config), which a recipe that builds a stack offers:

| Group | Is | Choices |
| --- | --- | --- |
| `cell` | one recurrent step | `gru`, `lstm`, `min_gru`, `rtu`, `delta_net`, `gated_delta_net`, `identity`, `self_attention`, `gpt2` |
| `stack` | layers of torsos | `default` (one layer), `highway`, `llama`, `repeat`, `rtrl` |

Each cell file also sets the `torso` that runs it over a sequence, which the stack files build on: `gru`, `lstm`, and `rtu` run in an [`RNN`](blocks/rnn.py), a sequential scan that XLA unrolls `unroll` steps at a time (8 by default, `torso.unroll`), `min_gru` runs in an [`SSM`](blocks/ssm.py), a parallel scan, `delta_net` and `gated_delta_net` run in [`LinearAttention`](blocks/linear_attention.py), a chunkwise parallel delta-rule scan, and `self_attention` and `gpt2` are their own torso. The stacks that repeat a block take `stack.num_layers`. For example:

```bash
uv run boonta train algorithm=recurrent_ppo environment=dune_sea/t_maze cell=min_gru stack=highway stack.num_layers=2
```

Every torso and stack is a [`Block`](blocks/block.py): `__call__(carry, x, done)` returns `(carry, x)`, and `initialize_carry(key, input_shape)` returns a blank carry. Where `done` is set the block starts again from the blank carry, so episodes never leak into each other. When a feature extractor (such as `FeatureExtractor(..., concatenate=False)`) returns `{"obs": h, "action": c}`, [`llama`](stacks/llama.py) composes dict-aware `Stateless`, `Residual`, `GLU` and [`Delay`](blocks/delay.py) to keep the action lane isolated across layers before returning a plain `Array` after the final norm.

### Real-time recurrent learning

[`RTRL(block)`](blocks/rtrl.py) carries credit past the start of a rollout. Without it, the gradient stops at the carry a rollout starts from. With it, the carry also holds the influence, the derivative of the state with respect to the block's parameters. The gradient within a rollout is unchanged, and the influence adds the part from before it. With fixed parameters, the gradients of consecutive rollouts add up to the one through the whole episode. During training the influence mixes parameters from different updates, so it is an approximation.

```bash
uv run boonta train algorithm=recurrent_ppo environment=dune_sea/t_maze cell=rtu stack=rtrl cell.features=64
```

- **Only for elementwise blocks.** A unit's next state may depend only on its own state, and the last axis of every parameter must index the units. `RNN(RTUCell)` and `SSM(MinGRUCell)` qualify. `nn.GRUCell` mixes units through its recurrent kernels, and its gradients would be wrong with no error. Add a new block to `test_rtrl_chunks_add_up_to_the_gradient_through_the_whole_sequence` before using it.
- **Inputs must be as wide as the state.** The carry is built before the input is seen, so a recipe's features must match `cell.features`. Another width raises.
- **Wrap each recurrent block, not the stack.** Put `RTRL` inside `Highway` or `Tower`. Layers below still get their gradient within the rollout, but none from before it.
- **The carry grows.** Every environment holds one copy of the block's parameters per state array: one for the minGRU and two for the RTU.

## Parameter identity

A Flax module instance is a parameter identity. Pass the same block object to two places and they share weights, with no error and no change of shape. Stacks avoid this in one of two ways.

- [`repeat`](stacks/repeat.py) and [`llama`](stacks/llama.py) `copy.deepcopy` the block once per layer.
- [`Tower`](blocks/tower.py) runs one block `num_layers` times with `nn.scan` and `variable_axes={"params": 0}`, which gives every layer its own weights. The layer loop is fully unrolled, and the carry keeps environments first, `(batch, layers, ...)`.

Count the parameters when you build a stack. Every run prints them before training, and a tied layer shows up only there.

## Mixed precision

`dtype` sets the compute dtype and `param_dtype` stays fp32. Use bf16 for anything that enters a matrix multiply and fp32 for anything accumulated or reduced.

Every block that owns an `nn.Dense` must take `dtype` and `param_dtype` and pass them to it, as [`Highway`](blocks/highway.py) and [`MinGRUCell`](blocks/min_gru.py) do. Flax defaults to `dtype=None`, which runs in the fp32 parameter dtype. A block that forgets runs fp32 among bf16 blocks, with no error and no wrong numbers, only lost speed. Stack configs pass on the run's top-level `dtype` as `dtype: ${dtype}`.

Embeddings use boonta's [`Embed`](embed.py), never `nn.Embed`. With `dtype=bf16`, `nn.Embed` casts its table before the lookup, so the gradient adds up every occurrence of a row in bf16: on XLand-MiniGrid's 13 tile types that gradient was 99% wrong and took a second per step. `Embed` looks up in the parameter dtype and casts the result, so its gradient accumulates in fp32. `attend` still multiplies in `dtype`.

Attention is the exception. `get_attention_implementation` in [`boonta/utils`](../utils/__init__.py) picks cuDNN attention in bf16 on an NVIDIA GPU of compute capability 8 or more when the head size fits, and XLA attention in fp32 everywhere else, whatever the module's dtype.

## Sown features

`Network` sows the features its head sees as `features`:

```python
self.sow("intermediates", "features", x, reduce_fn=lambda _, value: value)
```

An algorithm's update applies the network with `mutable=True` and hands everything it returns to its auxiliary losses as `variables`, so a loss reads `variables["intermediates"]["features"]`. Acting calls the network without `mutable`, so sowing costs nothing there, and nothing sown reaches the parameters or a checkpoint. Any module can sow more values the same way.

### Looking inside a cell

Cells sow their internals into Flax's `intermediates` collection. They are only computed when something reads them, so training costs the same.

```python
_, variables = network.apply(
    params, obs, done=done, carry=carry, temperature=1.0, mutable=["intermediates"]
)
variables["intermediates"]["torso"]
```

Every value is a tuple with one entry per call, `(batch, time, ...)` each. A `Tower` adds a leading layer axis. The names mean the same in every cell that has them:

| Name | Is | Sown by |
| --- | --- | --- |
| `state` | the memory after each step | `gru`, `lstm`, `rtu`, `min_gru` |
| `readout` | what was read from a matrix memory or from attention | `delta_net`, `gated_delta_net`, `self_attention` |
| `retention` | the factor the old memory is scaled by before anything is written | `rtu`, `min_gru`, `gated_delta_net` |
| `gain` | how strongly the new measurement is written | `delta_net`, `gated_delta_net` |
| `write` | the gated candidate the minGRU adds | `min_gru` |
| `output_gate` | the factor on the readout | `gated_delta_net` |

The GRU and the LSTM are Flax's own, so only their state is sown. Pass `capture_intermediates=True` to `apply` to also get the output of every layer, their gates before the sigmoid included. `Microbatched` drops everything sown inside it.

## Stateful layers

After each step the update stores back the collections the network had at init, such as BatchNorm's `batch_stats`, with the values the forward pass wrote. Collections that appear only during the pass, such as sown values, are dropped. Only `params` reaches the optimizer. Acting and evaluation apply the network without `mutable`, so a layer that checks `self.is_mutable_collection(...)` sees training only in the update.

### Large batches

[`Microbatched(block, microbatch_size)`](blocks/microbatched.py) runs a torso over the batch `microbatch_size` rows at a time, sharing its parameters, and recomputes each microbatch in the backward pass. Its memory is then one microbatch's activations whatever the batch, at the cost of running the microbatches in sequence. Batches of `microbatch_size` rows or fewer go straight through, so acting and minibatch updates are unchanged. It is for a large model whose algorithm passes the whole rollout through the network at once, as PPO and PQN do to recompute values and Q-values. Like `Chunked` and `Tower`, it nests its block's parameters under `block`.

## Add a network part

- **A feature extractor or head** is a plain Flax module. Build it in the recipe. A head should wrap its output layer in one of the heads above.
- **A cell** for `RNN` subclasses `RNNCellBase`: `__call__(carry, x)` returns `(carry, y)`, plus `initialize_carry`. Flax's own `nn.GRUCell` fits as is. A cell for `SSM` subclasses `SSMCellBase`: `__call__(x)` returns the scan's `(a, b)` and `output(carries, x)` reads the result. A cell for `LinearAttention` subclasses `LinearAttentionCellBase`: `__call__(x)` projects inputs, `attend(carry, inputs, done, chunk_size, implementation)` runs the recurrence, and `output(attended, inputs, x)` projects the readout. Add a config file to `hangar/config/cell/` that sets the `torso` it runs in.
- **A torso or stack** subclasses `Block`. Export it in [`__init__.py`](__init__.py).

Then test it.

1. Add a builder to `TORSOS` in [`tests/zoo.py`](../../tests/zoo.py). It takes `dtype=None`.
2. [`tests/test_networks.py`](../../tests/test_networks.py) then checks every torso. Chunked and step-by-step runs must agree, an episode start must forget what came before, bf16 must reach every dense layer while the carry keeps its dtype, and `Network` must forward the temperature past it.
3. [`tests/test_algorithms.py`](../../tests/test_algorithms.py) checks that every recurrent algorithm, run with each torso in `TORSOS`, replays exactly the log-probs and Q-values it acted on.

A new stack also belongs in `test_every_layer_of_a_stack_owns_its_weights`, which checks that each extra layer adds the same number of parameters.
