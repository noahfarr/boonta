# Terminal environment

`boonta.environments.terminal.Terminal` implements Boonta's `Environment` interface through JAX host callbacks. Each episode owns a fresh Docker container and a persistent tmux Bash session. Python file objects and container identifiers stay on the host. The JAX state holds a session handle.

The model is separate from the environment. The terminal evaluation recipe assembles a restored AgentTrove policy, an `MCPStream` wrapper, episode statistics, and the existing Anakin evaluator. No separate rollout framework is needed. The manual development driver remains available for inspecting individual terminal actions. There are no learned-policy benchmark results yet.

## Native evaluation recipe

After preparing an isolated execution host and building the image, evaluate a training run through the existing entry point.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m hangar.evaluate \
  algorithm=recurrent_bc environment=terminal \
  checkpoint=/absolute/path/to/training-run \
  terminal.task=hangar/tasks/terminal/find_value.json \
  num_episodes=1 seed=42 logger=file 'artisan=[]'
```

The checkpoint argument must point to a training run containing `.hydra/config.yaml` and an Orbax checkpoint. Architecture, vocabulary, tokenizer, and optimizer configuration come from that run. The recipe builds ordinary `RecurrentBC` and normalizes the checkpoint path to the existing `algorithm_state` item. The unchanged generic evaluator then restores it with Boonta's ordinary `load_checkpoint` call. Terminal state stays freshly initialized because the selected item contains only algorithm state. The initial episode boundary resets restored recurrent memory before the first evaluation action. Evaluation calls action selection without training updates. No separate checkpoint policy class or evaluator bypass is used.

The recipe currently uses one environment at a time. Multiple episodes are evaluated through the existing `num_episodes` setting. Decoding uses the existing evaluator's greedy policy. The default budget is one token below the checkpoint's context length, counting observation and generated tokens. `terminal.max_tokens` can reduce it. `terminal.max_response_tokens` limits a generated turn. A response overflow or total token budget exhaustion truncates the attempt without executing an incomplete command. It invokes terminal verification on the current workspace so already-completed work still receives credit. A finished attempt stays inactive for the remainder of the fixed evaluation scan, so later scan steps cannot execute more commands or count the same outcome repeatedly. The native evaluator continues policy computation for the fixed scan length, so early completion does not necessarily shorten CPU runtime.

`MCPStream` specializes the existing MCP interface for whole assistant turns and variable-length observations. It buffers generated tokens until `<|im_end|>`, decodes the JSON action, and dispatches one terminal step. It then streams the actual observation to the unchanged trained token network. Sampled actions during observation ingestion are ignored. Generated tokens are fed back as observations during assistant generation. This preserves the checkpoint's token embedding and recurrent network architecture.

Conversation formatting uses the AgentTrove `<|im_start|>` and `<|im_end|>` boundaries. `terminal.system_prompt` is configurable and defaults to no system message. Use `terminal.user_prefix_file` for generic initial user instructions from the training harness, excluding the source task. `terminal.tokenizer_path` overrides saved paths when relocating checkpoints. Closed think blocks are stripped during parsing, and complete JSON command objects can be recovered from surrounding text as permitted by the training harness. Set `terminal.response_log` to a JSONL path to record complete and truncated turns outside the agent container. Malformed JSON, unsupported token IDs, and oversized actions become invalid terminal actions rather than host exceptions.

The generic `MCP` and `Prompt` wrappers now conditionally execute their underlying environment. Environments marked `requires_sequential_steps` also use sequential batching around these conditions, so a batched conditional cannot execute the inactive branch's external effects. The terminal class sets this marker. The terminal recipe uses its own streaming prompt ingestion and does not add the fixed Wordle `Prompt` wrapper or a generic auto-reset wrapper.

Validation on 2026-11-08 used trusted fixed tokens through the native Anakin evaluator. The development task produced one verified successful episode and all containers were cleaned up. Separate callback probes verified that MCP and Prompt never executed their inactive branches, including mixed batched conditions. Those validation probes executed no learned-policy commands. Separate development attempts now run inside the disposable KVM VM documented in `outputs/terminal_pilot_20261108`. Evidence and the probe scripts are in `outputs/terminal_validation`.

## Development task

Build the image explicitly. Episode creation never pulls images.

```bash
docker build -t boonta-terminal:latest boonta/environments/terminal_assets
JAX_PLATFORMS=cpu .venv/bin/python -m hangar.scripts.terminal \
  --task hangar/tasks/terminal/find_value.json
```

Enter an action using the AgentTrove command format. Newlines in keystrokes submit shell input.

```json
{"commands":[{"keystrokes":"cat settings.txt\n","duration":0.2}],"task_complete":false}
```

After inspecting the output, submit a solution and finish.

```json
{"commands":[{"keystrokes":"printf '47\\n' > answer.txt\n","duration":0.2}],"task_complete":true}
```

This task is a development example. It is not a held-out benchmark. The driver keeps expected output contents on the host and only copies the task's input files into the container.

## Python interface

```python
import jax

from boonta.environments.terminal import Terminal
from hangar.scripts.terminal import load_task

env = Terminal(load_task("hangar/tasks/terminal/find_value.json"))
state, initial = env.init(jax.random.key(0))
try:
    instruction = env.decode_text(initial.obs)
    action = env.encode_action({
        "commands": [{"keystrokes": "cat settings.txt\n", "duration": 0.2}],
        "task_complete": False,
    })
    state, timestep = env.step(jax.random.key(1), state, action)
    output = env.decode_text(timestep.obs)
finally:
    env.close(state)
    jax.effects_barrier()
```

The environment is registered as the `terminal` namespace. Pass a `TerminalTask` as the `task` keyword and its name as `env_id` when using `boonta.environments.make`.

## Actions and observations

Actions are JSON objects with a `commands` list and a Boolean `task_complete`. Commands contain `keystrokes` and optional numeric `duration`, defaulting to one second as in the training harness. A duration is time to wait for terminal output, not a process runtime guarantee. Commands can continue across steps. An entire keystrokes string equal to `C-c`, `C-d`, `C-z`, `Enter`, `Escape`, or `Tab` sends that terminal key. Other strings are sent literally, including embedded newlines. Analysis and plan fields are permitted and ignored.

The transport uses fixed-length `int32` arrays. Zero pads the buffer and UTF-8 byte values are stored with one added. These values are transport bytes, not language-model vocabulary IDs. The default observation buffer contains 16384 bytes and the action buffer contains 8192 bytes. `encode_action` rejects oversized actions. Observations retain the tail of terminal output when necessary, and `info.output_truncated` records clipping. The initial instruction must fit in full.

Invalid JSON, invalid byte encodings, and invalid command fields consume one step and return an error observation without executing commands. Default limits are 32 steps, 300 seconds per episode, 16 commands per action, and 10 seconds of requested waiting per step. A separate host watchdog removes the container at the episode deadline even when no further steps are called. The deadline starts before container creation and includes setup and verification. Expiry returns zero reward and a truncated episode with `info.deadline_expired=True`. The final observation may be the last cached screen because the expired container has already been removed.

## Verification and episode boundaries

A `TerminalTask` supplies a name, instruction, input file mapping, and trusted host-side `verify` callable. The verifier receives a `TerminalWorkspace` with bounded file reads from the container. It must return a Boolean. Missing or incorrect task outputs should return false. Unexpected verifier errors propagate as infrastructure failures.

Verification runs after the model declares completion or an episode limit is reached. Reward is one for verified success and zero otherwise. Declaring completion ends the episode even when verification fails. A budget limit truncates the episode. `info.success` reports verified success independently of these flags. The environment does not inspect hidden answers between ordinary actions or expose verification feedback while an episode continues.

By default, normal episode ends preserve the final container for inspection until the hard deadline. Call `close` before starting another episode. Stepping an ended state raises an error. Initialization sets `terminated=True` to mark the recurrent reset boundary, following Boonta's convention. It is not a completed attempt.

With `auto_reset=True`, the last action closes the completed container and creates the next episode. The returned reward and flags describe the episode that ended, while the observation belongs to the next episode. `info.final_observation` retains the previous terminal observation. Use this built-in reset instead of wrapping the environment in a generic auto-reset wrapper. Container creation has side effects and must not run speculatively on every step.

Set `terminal.execution.observation_log=/path/to/observations.jsonl` to record initial and post-action observations on the driver. Entries include the session handle, container ID, submitted action, and completion or truncation status. The log path is never mounted into an agent container. Native evaluation initializes once for checkpoint restoration and again for evaluation, so the log can contain more than one initial entry; use session handles to distinguish them. Logging is disabled by default.

## Execution boundary

Containers run as an unprivileged user with no network, no host mounts, a read-only root filesystem, dropped capabilities, and bounded memory, CPU, process count, and writable filesystems. Docker log collection is disabled to prevent unlimited output from filling host logs. The image must contain Bash, tmux, tar, head, and Python at `/usr/local/bin/python`, together with the supplied immutable supervisor at `/usr/local/lib/boonta-terminal-supervisor.py`. The supplied Dockerfile installs these. Rebuild older versions of the development image before use. No host shell executes model actions. Custom images and verifier implementations remain trusted configuration.

The initial verifier API supports checking output artifacts from the host. A benchmark requiring hidden program tests should add a separate trusted grading workflow. Do not put hidden tests into the agent's writable workspace or execute model-produced Python directly on the host.

All sessions must be closed by their rollout owner. An exit handler also attempts cleanup during normal interpreter shutdown. Before starting the container, the environment arms a separate watchdog process in its own process session. An open pipe acts as a lease from the driver. Driver exit or SIGKILL closes this pipe and triggers forced container removal. The watchdog checks the episode's unique label before arming and resolves the container to its immutable Docker ID. It never scans for or removes unrelated containers. Watchdog logs are written under the system temporary directory in `boonta-terminal-watchdogs`.

The container also runs a deadline supervisor as PID 1. If the host watchdog dies, this supervisor exits at its own deadline and stops the container's remaining processes. This fallback stops execution but does not remove the stopped container. Docker daemon failures, host failures, or simultaneous termination of cleanup processes can still leave container records behind. Containers have the `boonta.terminal.managed=true` label and names beginning with `boonta-terminal-` for inspection. The environment retries failed watchdog cleanup and reports explicit cleanup failures.

## Validation and limitations

Run the trusted validation probes explicitly. They create temporary episode containers, exercise known commands, and terminate their own driver and watchdog processes to check cleanup behavior. They do not use model-generated actions.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m hangar.scripts.validate_terminal
```

The report at `outputs/terminal_validation/report.json` records the image ID, Docker security options, and successful checks. On 2026-11-08 the probes verified Docker configuration, actual user identity and capabilities, read-only system files, absence of host and Docker-socket mounts, blocked external network access, enforced memory and process limits, persistent shell state, invalid action rejection, independent verification, explicit cleanup, idle deadlines, fallback deadlines after watchdog death, same-step reset, and cleanup after driver SIGKILL.

These checks validate the configured boundary and lifecycle behavior. They are not a container escape audit or a guarantee against kernel and runtime vulnerabilities. The local daemon used for validation was not rootless. For unattended execution of untrusted model output, use a disposable VM without credentials or valuable data, or a stronger dedicated sandbox. This implementation does not configure a VM, switch Docker daemons, or install rootless Docker.
