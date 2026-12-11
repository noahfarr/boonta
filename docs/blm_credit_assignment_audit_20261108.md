# Multi-turn credit assignment: second audit pass

Date: 2026-11-08. Pins unchanged from the [initial audit](blm_codebase_audit_20261108.md).

## Main result

The strongest additional finding is in Slime's inspected PPO reward-shaping path: a masked observation token's actor/reference likelihood difference enters the reward stream and changes advantages for earlier policy actions. The final actor loss mask cannot undo this earlier influence. This happens even with gamma=lambda=1 if reward-side KL is enabled.

This is a controlled source-method reproduction, not an end-to-end multi-turn training result. The normal example configurations inspected use GRPO and/or zero reward-side KL. Do not claim those default jobs are affected, or that this is newly discovered.

A second reproducible distinction concerns the clock used by GAE: OpenRLHF's helper and Slime's helper advance through observation tokens; VERL's helper skips them. With gamma or lambda below one, the same structural decision/reward sequence receives different advantages as observation token count changes.

An existing VERL issue demonstrates the complementary problem: skipping observation steps can discard an actual reward when the producer places it on a masked suffix. This is already reported upstream.

## Probe method

Executed AST-extracted, pinned upstream functions using a small NumPy tensor shim. No PyTorch, distributed training, model generation, real tokenizer, or real tool server was run. VERL whitening was replaced with identity to inspect the recurrence before whitening. Slime's actual batch helper and default chunked scan were executed at context-parallel size one; the chunked and vanilla recurrences agreed in the tested cases.

The inputs hold action rewards and critic values fixed while varying structural observation spans. They do not assert that arbitrary real tool paraphrases preserve a model's hidden states, action logits, or values.

Artifacts:

- Runner: `hangar/scripts/probe_blm_credit_assignment.py`
- Pinned excerpt index: `outputs/codebase_audit_20261108/credit_assignment_source_index.json`
- Results and excerpt hashes: `outputs/codebase_audit_20261108/credit_assignment_probes.json`

The runner accepts source excerpts as JSON on stdin. To reproduce independently without saving upstream source files:

```bash
.venv/bin/python hangar/scripts/probe_blm_credit_assignment.py \
  --fetch-source-index outputs/codebase_audit_20261108/credit_assignment_source_index.json \
  --output /tmp/blm_credit_assignment_probes.json
```

The audit execution used source excerpts read through the GitHub connector; the optional reproduction command downloads pinned raw text into memory. No upstream source bundle is saved.

## A. Observation likelihood penalties leak into PPO credit assignment

Source path:

1. [ReTool rollout](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/examples/retool/generate_with_retool.py#L323) appends model tokens as trainable and [tool tokens as non-trainable](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/examples/retool/generate_with_retool.py#L351).
2. [Batch conversion](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/data/batch_builder.py#L280) retains response lengths and observation holes in the loss masks.
3. [Actor/reference forwards](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/backends/megatron_utils/actor.py#L460) compute probabilities before advantages.
4. [Probability extraction](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/backends/megatron_utils/loss.py#L574) computes probabilities for the full response span; the optional keep mask is for top-p replay, not the action/observation mask.
5. [PPO reward shaping](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/backends/megatron_utils/loss.py#L790) multiplies the full per-token divergence estimate by the reward-side coefficient, then calls GAE without applying loss_masks.
6. [The actor/critic loss reducer](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/backends/megatron_utils/loss.py#L1529) uses loss_masks downstream.

Fixture: response mask [1,0,1], zero values, terminal task reward 1, gamma=lambda=1, action log-probability differences zero. Vary only the observation log-probability difference from zero to one.

| Estimator and coefficient | Earlier action advantage |
| --- | ---: |
| k1, beta=0.1, observation difference 0 | 1.000000 |
| k1, beta=0.1, observation difference 1 | 0.900000 |
| low_var_kl, beta=0.1, observation difference 1 | 0.963212 |
| k1, beta=2, observation difference 1 | -1.000000 |

A control with the observation penalty zeroed preserves advantage 1. At an unchanged action likelihood ratio and with no other terms, the PPO surrogate gradient depends on this advantage, although no autograd optimizer update was run here.

Conditions: PPO estimator, a response containing masked external tokens, and nonzero reward-side KL. Default reward-side KL is zero; inspected ReTool and Geo3K launcher configurations do not establish an affected default training job. The ReTool token path itself does not assert a GRPO-only estimator. End-to-end configuration reachability has been traced in source but not executed.

The issue is more specific than whether observation prediction is useful. For a policy over actions in a fixed environment, trajectory likelihood ratios cancel the shared environment kernel; an actor's probability assigned to externally supplied text is not an action likelihood ratio. Deliberate world-model regularization would need an explicit objective rather than being silently included in a policy KL estimate.

## B. Observation token count changes the GAE clock

- [OpenRLHF multi-turn executor](https://github.com/OpenRLHF/OpenRLHF/blob/26494490bc237f6c3af62dab6117e6bbb0a78dba/openrlhf/utils/agent.py#L108) records action ranges while concatenating feedback.
- [Experience construction](https://github.com/OpenRLHF/OpenRLHF/blob/26494490bc237f6c3af62dab6117e6bbb0a78dba/openrlhf/trainer/ppo_utils/samples_generator.py#L243) turns those ranges into action masks, retaining observation gaps.
- [GAE](https://github.com/OpenRLHF/OpenRLHF/blob/26494490bc237f6c3af62dab6117e6bbb0a78dba/openrlhf/trainer/ppo_utils/experience_maker.py#L375) zeros masked values/rewards, but still advances the recurrence at every position.
- [Slime batch helper](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/utils/ppo_utils.py#L648) similarly receives full response lengths without action masks.
- [VERL GAE](https://github.com/verl-project/verl/blob/b17218ba58a6fbcdfb0de32772e3c2a79f88529d/verl/trainer/ppo/core_algos.py#L250) skips observation values and TD-error updates.

For two one-token actions, intervening observation tokens, zero values and a final reward of 1:

| Observation tokens | OpenRLHF / Slime, gamma=1 lambda=0.95 | VERL before whitening |
| ---: | ---: | ---: |
| 0 | 0.950000 | 0.950000 |
| 1 | 0.902500 | 0.950000 |
| 8 | 0.630249 | 0.950000 |
| 32 | 0.184026 | 0.950000 |

Both OpenRLHF and Slime default to gamma=lambda=1 in the inspected CLI, where this zero-value fixture is invariant. With gamma=0.99, lambda=1, 32 observation tokens give 0.717731 versus VERL's 0.99.

Classification: confirmed source-method behavior; its status as a bug depends on the intended clock. A deliberate token-time objective can depend on observation token length. Under a policy-decision-time objective, these paths implement different recurrences. No claim of a newly invented GAE correction is justified.

An additional Slime probe changes only an observation critic value from 0 to 10, at gamma=1, lambda=0.95. The first action advantage changes from 0.9025 to 1.4025. The [critic loss](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/backends/megatron_utils/loss.py#L1388) is reduced with the response loss mask, so those observation positions are not directly supervised in that path. This is another reason to align critic states, supervision, and the chosen clock. With lambda=1, the intermediate-value contribution telescopes in this fixture.

## C. Reward placement and observation skipping can conflict in VERL

Known issue: [VERL #8367](https://github.com/verl-project/verl/issues/8367), reported 2026-10-25. This audit did not discover it first.

The pinned [unbatched agent-loop conversion](https://github.com/verl-project/verl/blob/b17218ba58a6fbcdfb0de32772e3c2a79f88529d/verl/experimental/agent_loop/agent_loop.py#L144) writes the score to the last response position. The [batched path](https://github.com/verl-project/verl/blob/b17218ba58a6fbcdfb0de32772e3c2a79f88529d/verl/experimental/agent_loop/agent_loop.py#L1181) uses the last attended response position. Neither of these placements searches for the last generated-token mask position.

Reproduction with the actual GAE method: mask [1,1,0,1,1,0], zero values, gamma=lambda=1. A unit reward at the last, masked position produces zero returns everywhere. Moving that reward to the last action position produces unit returns at action positions.

The issue report traces a SWE recipe that ends in a masked chat-template newline; that recipe/tokenizer integration was not independently executed here. Its default GRPO estimator is reported unaffected. This probe establishes the helper/producer contract mismatch under a masked-tail fixture, not every agent-loop integration.

This also limits a naive proposed fix for B: skipping non-actions is insufficient if rewards arriving on those positions are discarded. Reward events must be mapped to the chosen decision transitions.

## D. Geo3K multi-turn example currently violates the append API

The [example](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/examples/geo3k_vlm_multi_turn/rollout.py#L362) supplies a list of zero log probabilities when appending non-trainable environment tokens. Its [helper](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/examples/geo3k_vlm_multi_turn/rollout.py#L236) forwards them to Sample.append_response_tokens. The [Sample method](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/utils/types.py#L302) explicitly rejects any supplied log-probability list for a nonempty non-trainable span.

The actual helper/method probe raises:

```text
ValueError: non-trainable response tokens should not pass rollout log probabilities.
```

This is an integration regression at the action/observation boundary, independently of the PPO credit findings. It requires a nonterminal environment response that tokenizes to at least one token. ReTool and Search-R1 use the correct API in the inspected snapshot. No full Geo3K rollout was run.

## What this enables for BLM

The useful claim is stronger than “mask observation targets”: policy ownership must remain consistent throughout rollout construction, reference-policy penalties, critic supervision, temporal credit assignment, and reward placement.

A suitable controlled experiment would vary external observation length, external-token likelihood differences, and reward arrival position independently, with policy decisions and reward values fixed. Test action advantages and gradients against a reference decision-transition calculation. Then validate one affected configuration end-to-end before claiming learning or task-success gains.

These probes motivate that experiment and expose concrete implementation contracts. They do not establish novelty, performance gains, or that all language-model RL implementations are incorrect. Standard POMDP/policy-gradient cancellation and decision-time accounting are existing RL theory.

