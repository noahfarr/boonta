import argparse
import ast
import contextlib
import hashlib
import json
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Tensor(np.ndarray):
    def __new__(cls, value):
        return np.asarray(value, dtype=float).view(cls)

    @property
    def device(self):
        return "cpu"

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def float(self):
        return self

    def detach(self):
        return self

    def exp(self):
        return np.exp(self)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], type):
            return super().view(shape[0])
        return self.reshape(*shape)

    def to(self, dtype):
        return self.astype(dtype)

    def unsqueeze(self, dim):
        return np.expand_dims(self, dim)

    def new_zeros(self, *shape):
        return Tensor(np.zeros(shape))


torch = SimpleNamespace(
    Tensor=Tensor,
    float32=np.float32,
    no_grad=contextlib.nullcontext,
    zeros=lambda *shape, **kwargs: Tensor(np.zeros(shape)),
    zeros_like=lambda value, **kwargs: Tensor(np.zeros_like(np.asarray(value))),
    stack=lambda values, dim=0: Tensor(np.stack(values, axis=dim)),
    tensor=lambda value, **kwargs: Tensor(value),
    clamp=lambda value, min=None, max=None: Tensor(np.clip(value, min, max)),
    cat=lambda values, dim=0: Tensor(np.concatenate(values, axis=dim)),
    flip=lambda value, dims: Tensor(np.flip(value, axis=tuple(dims))),
    arange=lambda *args, **kwargs: Tensor(np.arange(*args)),
)


def extract(source, name, namespace):
    tree = ast.parse(textwrap.dedent(source))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    for item in ast.walk(node):
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            item.decorator_list = []
            item.returns = None
        if isinstance(item, ast.arg):
            item.annotation = None
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "<audited-upstream>", "exec"), namespace)
    return namespace[name]


def run(sources):
    namespace = {
        "torch": torch,
        "verl_F": SimpleNamespace(masked_whiten=lambda advantages, mask: advantages),
        "mpu": SimpleNamespace(
            is_pipeline_last_stage=lambda: True,
            get_context_parallel_rank=lambda: 0,
            get_context_parallel_world_size=lambda: 1,
        ),
        "F": SimpleNamespace(pad=lambda value, pad: Tensor(np.pad(value, ((0, 0), pad)))),
    }
    open_gae = extract(sources["openrlhf_gae"], "get_advantages_and_returns", namespace)
    verl_gae = extract(sources["verl_gae"], "compute_gae_advantage_return", namespace)
    slime_gae = extract(sources["slime_gae"], "vanilla_gae", namespace)
    extract(sources["slime_kl"], "compute_approx_kl", namespace)
    extract(sources["slime_discounted"], "chunked_discounted_returns", namespace)
    slime_chunked = extract(sources["slime_chunked"], "chunked_gae", namespace)
    sys.modules["megatron"] = SimpleNamespace(core=SimpleNamespace(mpu=namespace["mpu"]))
    sys.modules["megatron.core"] = SimpleNamespace(mpu=namespace["mpu"])
    extract(sources["slime_batch"], "get_advantages_and_returns_batch", namespace)
    slime_caller = extract(sources["slime_caller"], "compute_advantages_and_returns", namespace)
    clock_results = []
    for gamma, lambd in [(1.0, 1.0), (1.0, 0.95), (0.99, 1.0)]:
        for observation_tokens in [0, 1, 8, 32]:
            length = observation_tokens + 2
            rewards = Tensor([[0] * (length - 1) + [1]])
            values = Tensor([[0] * length])
            mask = Tensor([[1] + [0] * observation_tokens + [1]])
            open_adv, _ = open_gae(None, values, rewards, mask, gamma, lambd)
            verl_adv, _ = verl_gae(rewards, values, mask, gamma, lambd)
            slime_adv, _ = slime_gae(rewards, values, gamma, lambd)
            chunked_adv, _ = slime_chunked(rewards, values, gamma, lambd)
            assert np.allclose(slime_adv, chunked_adv)
            clock_results.append({
                "gamma": gamma,
                "lambda": lambd,
                "observation_tokens": observation_tokens,
                "openrlhf_first_action_advantage": float(open_adv[0, 0]),
                "verl_first_action_advantage_before_whitening": float(verl_adv[0, 0]),
                "slime_vanilla_first_action_advantage": float(slime_adv[0, 0]),
            })

    args = SimpleNamespace(
        use_rollout_logprobs=False,
        kl_coef=0.1,
        kl_loss_type="k1",
        custom_advantage_function_path=None,
        advantage_estimator="ppo",
        gamma=1.0,
        lambd=1.0,
        use_opd=False,
        normalize_advantages=False,
    )

    def call_slime(log_probs, ref_log_probs):
        data = {
            "log_probs": [Tensor(log_probs)],
            "ref_log_probs": [Tensor(ref_log_probs)],
            "rewards": [1.0],
            "values": [Tensor([0, 0, 0])],
            "response_lengths": [3],
            "total_lengths": [4],
            "loss_masks": [Tensor([1, 0, 1])],
        }
        slime_caller(args, data)
        return float(data["advantages"][0][0])

    baseline = call_slime([-1, -2, -1], [-1, -2, -1])
    changed_observation = call_slime([-1, -1, -1], [-1, -2, -1])
    masked_observation_control = call_slime([-1, -2, -1], [-1, -2, -1])
    args.kl_loss_type = "low_var_kl"
    low_var_observation = call_slime([-1, -1, -1], [-1, -2, -1])
    assert np.isclose(low_var_observation, 1.0 - 0.1 * np.exp(-1))
    args.kl_loss_type = "k1"
    args.kl_coef = 2.0
    sign_flip = call_slime([-1, -1, -1], [-1, -2, -1])
    assert np.isclose(sign_flip, -1.0)

    suffix_mask = Tensor([[1, 1, 0, 1, 1, 0]])
    suffix_values = Tensor([[0, 0, 0, 0, 0, 0]])
    suffix_returns = []
    for position in [5, 4]:
        suffix_rewards = Tensor([[0, 0, 0, 0, 0, 0]])
        suffix_rewards[0, position] = 1.0
        _, returns = verl_gae(suffix_rewards, suffix_values, suffix_mask, 1.0, 1.0)
        suffix_returns.append(returns[0].tolist())
    assert suffix_returns[0] == [0.0] * 6
    assert suffix_returns[1][0] == 1.0
    critic_values = []
    for observation_value in [0, 10]:
        rewards = Tensor([[0, 0, 1]])
        values = Tensor([[0, observation_value, 0]])
        advantages, _ = slime_gae(rewards, values, 1.0, 0.95)
        critic_values.append({
            "observation_value": observation_value,
            "first_action_advantage": float(advantages[0, 0]),
        })

    append_namespace = {
        "_to_int_list": lambda value: [] if value is None else list(value),
        "_to_float_list": lambda value: None if value is None else list(value),
    }
    append = extract(sources["slime_append"], "append_response_tokens", append_namespace)
    helper = extract(sources["slime_helper"], "_append_to_sample", append_namespace)
    sample = SimpleNamespace(
        response_length=1,
        tokens=[10, 20],
        loss_mask=[1],
        rollout_log_probs=[-1.0],
        response="",
        rollout_topk_token_ids=None,
        rollout_topk_log_probs=None,
        rollout_top_p_token_ids=None,
        rollout_top_p_token_offsets=None,
        rollout_top_p_log_probs=None,
        _apply_meta_info=lambda *args, **kwargs: None,
        _validate_response_metadata_lengths=lambda: None,
    )
    sample.append_response_tokens = lambda *args, **kwargs: append(sample, *args, **kwargs)
    error = None
    try:
        helper(sample, [20], [30], [0.0], loss_mask_val=0)
    except ValueError as exc:
        error = str(exc)
    assert error == "non-trainable response tokens should not pass rollout log probabilities."

    assert np.isclose(baseline, 1.0)
    assert np.isclose(changed_observation, 0.9)
    assert np.isclose(critic_values[1]["first_action_advantage"], 1.4025)
    for row in clock_results:
        assert np.isclose(
            row["openrlhf_first_action_advantage"],
            (row["gamma"] * row["lambda"]) ** (row["observation_tokens"] + 1),
        )
        assert np.isclose(
            row["verl_first_action_advantage_before_whitening"],
            row["gamma"] * row["lambda"],
        )

    return {
        "method": {
            "execution": "AST-extracted upstream methods with a small NumPy tensor shim",
            "distributed_training": False,
            "full_rollout_execution": False,
            "verl_whitening": "identity stub to inspect the recurrence before whitening",
            "slime_batch_gae": "actual batch helper and default chunked scan executed with NumPy shim, CP=1",
            "slime_chunked_matches_vanilla": True,
            "scope": "controlled structural inputs, not real tokenized alternative tool replies",
            "source_excerpt_sha256": {
                key: hashlib.sha256(value.encode()).hexdigest() for key, value in sources.items()
            },
        },
        "observation_clock": clock_results,
        "slime_ppo_observation_kl": {
            "gamma": 1,
            "lambda": 1,
            "kl_coef": 0.1,
            "action_mask": [1, 0, 1],
            "unchanged_action_likelihood_ratios": True,
            "baseline_first_action_advantage": baseline,
            "changed_only_observation_logprob_first_action_advantage": changed_observation,
            "observation_kl_masked_control_first_action_advantage": masked_observation_control,
            "low_var_kl_changed_only_observation_first_action_advantage": low_var_observation,
            "terminal_reward": 1.0,
            "k1_beta_2_first_action_advantage": sign_flip,
        },
        "verl_masked_suffix_reward": {
            "action_mask": suffix_mask[0].tolist(),
            "returns_reward_on_masked_tail": suffix_returns[0],
            "returns_reward_on_last_action": suffix_returns[1],
            "known_upstream_issue": "https://github.com/verl-project/verl/issues/8367",
        },
        "slime_unsupervised_observation_critic_value": critic_values,
        "slime_geo3k_observation_append": {
            "observation_tokens": 1,
            "trainable": False,
            "passed_log_probs": [0.0],
            "actual_upstream_exception": error,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fetch-source-index", type=Path)
    args = parser.parse_args()
    if args.fetch_source_index:
        import urllib.request

        index = json.loads(args.fetch_source_index.read_text())
        cache = {}
        sources = {}
        for key, spec in index.items():
            url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['ref']}/{spec['path']}"
            if url not in cache:
                with urllib.request.urlopen(url, timeout=30) as response:
                    cache[url] = response.read().decode("utf-8").split("\n")
            sources[key] = "\n".join(cache[url][spec["start_line"] - 1:spec["end_line"]])
    else:
        sources = json.load(sys.stdin)
    result = run(sources)
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()

