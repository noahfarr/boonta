<div align="center">

# 🏜️ boonta

**Distributed reinforcement learning in JAX, built on the [Podracer architectures](https://arxiv.org/abs/2104.06272).**

*boonta* [ˈbuːn.tə]: the Boonta Eve Classic, the podrace Anakin Skywalker wins on Tatooine in *The Phantom Menace*.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/structure-dark.webp">
  <img src="docs/structure-light.webp" width="100%" alt="The hangar, holding the config and the recipe, stands on boonta. The recipe builds a podracer, one of Anakin, Sebulba or Quadinaros, which holds a curriculum wrapping the algorithm (network, optimizer and more), the environment (vectorize around auto-reset around the game) and, for offline training, the dataset. Beside the track a grandstand watches the race: artisans along its wall craft checkpoints, metrics and videos, and loggers broadcast them from the tower on its roof.">
</picture>

</div>

## Why boonta

boonta is built to scale reinforcement learning up, in compute and in models. Training plays thousands of environments at once, keeps every device busy and grows from one GPU to a cluster without touching the algorithm. Models scale the same way, from a small network learning CartPole from scratch to LLMs and VLAs fine-tuned as agents, all trained by the same algorithms. And because the algorithm, the environment and the training loop stay out of each other's way, offline data, multi-agent self-play and curricula slot in without rewriting anything.

## A first run

A run is a handful of plain library calls. This one trains PPO on MinAtar Breakout for about 20M steps.

```python
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from boonta import environments
from boonta.algorithms.ppo import PPO, PPOConfig
from boonta.environments.wrappers import RecordEpisodeStatistics, SameStepAutoReset
from boonta.networks import ActorCritic, Categorical, FeatureExtractor, Network
from boonta.networks.layers import Flatten
from boonta.podracers.anakin import Anakin, AnakinConfig
from boonta.utils import mesh

env = environments.make(namespace="gymnax", env_id="Breakout-MinAtar")
num_actions = env.action_space().num_actions
env = RecordEpisodeStatistics(SameStepAutoReset(env, num_envs=8192), gamma=0.989)

network = Network(
    feature_extractor=FeatureExtractor(
        observation_extractor=nn.Sequential(
            [lambda obs: obs.astype(jnp.float32), Flatten(start_dim=-3), nn.Dense(128), nn.relu]
        ),
    ),
    head=ActorCritic(actor=Categorical(nn.Dense(num_actions)), critic=nn.Dense(1)),
)
algorithm = PPO(
    cfg=PPOConfig(
        num_minibatches=16,
        update_epochs=4,
        clip_coefficient=0.14,
        clip_value_loss=True,
        entropy_coefficient=0.003,
        value_coefficient=0.5,
        gamma=0.989,
        gae_lambda=0.77,
        normalize_advantage=True,
    ),
    network=network,
    optimizer=optax.chain(optax.clip_by_global_norm(1.5), optax.adam(2.4e-3)),
)

jax.set_mesh(mesh(jax.device_count()))
podracer = Anakin(AnakinConfig(rollout_length=16), algorithm, env)
state = podracer.init(jax.random.key(0))
state, logs = podracer.train(state, jax.random.key(1), 150)
```

The same run from the command line is `uv run boonta train algorithm=ppo environment=gymnax/minatar/breakout`, and the [QuickStart](quickstart.ipynb) builds it one part at a time.

## Podracers

🏎️ **Anakin** is for JAX environments. Acting, stepping and learning compile into one program that runs on every device.

🔧 **Sebulba** is for slow or non-JAX environments. Actors collect rollouts on a quarter of the devices while the learner trains on the rest, the split the Podracer paper suggests.

📼 **Quadinaros** is for offline RL and BC. It trains on a fixed dataset and only steps the environment to evaluate.

## In the hangar

**Algorithms**
- On-policy: [PPO](https://arxiv.org/abs/1707.06347), [REPPO](https://arxiv.org/abs/2507.11019), [PQN](https://arxiv.org/abs/2407.04811), [GRPO](https://arxiv.org/abs/2402.03300), [Flow-GRPO](https://arxiv.org/abs/2505.05470)
- Off-policy: [DQN](https://arxiv.org/abs/1312.5602), [SAC](https://arxiv.org/abs/1801.01290)
- Offline: BC, [IQL](https://arxiv.org/abs/2110.06169)
- Recurrent: PPO, PQN, GRPO, DQN, SAC, BC
- Evolution strategies: [EGGROLL](https://arxiv.org/abs/2511.16652)
- Multi-agent: [IPPO](https://arxiv.org/abs/2011.09533), [MAPPO](https://arxiv.org/abs/2103.01955), [magnet regularisation](https://arxiv.org/abs/2206.15378)

**Environments**
- Control: [Gymnax](https://github.com/RobertTLange/gymnax), [Brax](https://github.com/google/brax), [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- Grid worlds and open-ended: [Jumanji](https://github.com/instadeepai/jumanji), [XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid), [Craftax](https://github.com/MichaelTMatthews/Craftax)
- Levels: [Kinetix](https://github.com/FLAIROx/Kinetix), [JaxUED](https://github.com/DramaCow/jaxued)
- Multi-agent: [JaxMARL](https://github.com/FLAIROx/JaxMARL), [Mapox](https://github.com/gabe00122/mapox), [BluffJAX](https://github.com/AryamanReddi99/bluffjax), [ConnectX](https://www.kaggle.com/competitions/connectx)
- Games: [Atari](https://github.com/Farama-Foundation/Arcade-Learning-Environment), [JAXtari](https://github.com/k4ntz/JAXtari), Pokémon Red on [Peanut-GB](https://github.com/deltabeard/Peanut-GB), Super Mario Bros., Wordle
- Anything else: [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) vector environments

**Datasets**
- [Minari](https://github.com/Farama-Foundation/Minari) for offline RL and BC, [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) for language pretraining, and Kinetix levels

**Curricula**
- [PLR](https://arxiv.org/abs/2110.02439) replays the levels the agent learns most from
- League trains main players, main exploiters and league exploiters as in [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) against a pool of earlier policies, picked by prioritised fictitious self-play

## Compared with other libraries

| | boonta | [Stoix](https://github.com/EdanToledo/Stoix) | [PureJaxRL](https://github.com/luchris429/purejaxrl) | [Cleanba](https://github.com/vwxyzjn/cleanba) | [Mava](https://github.com/instadeepai/Mava) | [PufferLib](https://github.com/PufferAI/PufferLib) | [TorchRL](https://github.com/pytorch/rl) |
|---|---|---|---|---|---|---|---|
| Framework | JAX | JAX | JAX | JAX | JAX | C/CUDA | PyTorch |
| Anakin | ✓ | ✓ | One device | ✗ | ✓ | GPU environments | GPU environments |
| Sebulba | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ |
| Offline RL and BC | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Off-policy | ✓ | ✓ | DQN | ✗ | ✓ | ✗ | ✓ |
| Multi-agent | ✓ | ✗ | ✗ | ✗ | ✓ | Shared policy | ✓ |
| Curricula | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Memory | GRU, SSM, attention, … | GRU | GRU, S5 | ✗ | GRU, retention | MinGRU | LSTM, GRU, transformer |
| LLM and VLA policies | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Code | Importable components | Single file | Single file | Single file | Single file | One C/CUDA core | Importable components |

Among these, boonta is the only library that trains online, offline and through curricula with one algorithm interface, and the only one in JAX that trains LLMs and VLAs as agents. The others shine at what they focus on: PureJaxRL as one file to read and fork, Stoix for its breadth of single-agent algorithms, Mava for cooperative multi-agent benchmarks, PufferLib for its fast native environments, TorchRL for PyTorch, and Cleanba, whose reproducible actor-learner design boonta's Sebulba follows.

## Install

boonta needs Python 3.12 and is not on PyPI. Install it from a checkout with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/noahfarr/boonta && cd boonta
uv sync --no-dev                    # the core
uv sync --no-dev --extra hangar     # the core, plus Hydra to run the configs in hangar
```

| Extra | Adds | Needed for |
|---|---|---|
| `hangar` | Hydra, OmegaConf, Rich, PyAV, psutil, nvidia-ml-py | the `boonta` command, the dashboard logger, videos |
| `gymnax` | Gymnax | the `gymnax` environments, such as MinAtar |
| `minari` | Minari | the `minari` datasets of BC and IQL |
| `huggingface` | huggingface-hub, tokenizers, safetensors, Jinja2 | loading Qwen3, Gemma, SigLIP and π0 weights |
| `trueskill` | TrueSkill | the `TrueSkill` artisan |
| `wandb` | wandb, pandas, joblib, tqdm | `WandbLogger` and `boonta.utils.wandb` |
| `chat` | Textual, plus `huggingface` | the chat scripts in `hangar/scripts` |

Environment suites that need their own packages come as extras too, such as `craftax`. `uv sync` installs exactly the extras it is given, so pass every one you use in one command, for example `uv sync --extra hangar --extra gymnax --extra craftax`. Plain `uv sync` also installs the `dev` group: pytest and the packages the tests import.

## Guides

- [QuickStart](quickstart.ipynb): train PPO on Breakout in plain Python, one part at a time, and watch it play
- [hangar](hangar/README.md): run training from the command line, config groups, several machines, sweeps
- [Podracers](boonta/podracers/README.md): the training loops, and which one to pick
- [Algorithms](boonta/algorithms/README.md): the algorithm interface, and how to add an algorithm
- [Networks](boonta/networks/README.md): heads, recurrent torsos and stacks, mixed precision
- [Environments](boonta/environments/README.md): the environment interface, wrappers, and how to add an environment
- [Datasets](boonta/datasets/README.md): offline data for `quadinaros`, and how to add a dataset
- [Recipes](hangar/recipes/README.md): how a run is put together from its parts
