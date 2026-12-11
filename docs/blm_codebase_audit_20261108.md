# BLM source audit — 2026-11-08

## Verdict

This audit does not establish that common LLM training frameworks broadly confuse policy actions with observations. Several current implementations explicitly handle action masks, generated-token normalization, and rollout token continuity.

It does establish three concrete, conditional behaviors in inspected source paths. Two preprocessing probes executed extracted upstream methods with controlled inputs; the third reproduced the source equations, without running upstream PyTorch training. No end-to-end training effect or novelty claim is established.

## Scope and limits

Pinned heads of 18 representative repositories; 65 selected source files read. This is a source-path snapshot audit, not exhaustive coverage of every configuration, release, integration, or training path. Manifest: `outputs/codebase_audit_20261108/manifest.json`. CPU probe output: `outputs/codebase_audit_20261108/probe_results.json`.

Repositories: Megatron-LM, GPT-NeoX, OLMo-core, torchtitan, LitGPT, Transformers, TRL, Axolotl, ms-swift, VERL, OpenRLHF, Slime, nanoGPT, LlamaFactory, NeMo-RL, AReaL, DeepSpeedExamples, and torchtune. nanoGPT is an educational reference and DeepSpeed-Chat a legacy reference.

Source reads succeeded except for some obsolete paths that required locating current equivalents. A proposed bulk local copy of upstream sources was rejected and was not retried. No upstream code was modified and no training runs were launched for this audit.

## 1. Genuine termination targets removed when EOS aliases padding

Transformers' generic DataCollatorForLanguageModeling, with mlm=False, replaces labels matching pad_token_id with -100. If pad_token_id equals eos_token_id, this removes genuine EOS targets as well as padding. The pinned causal-LM tutorial recommends this alias.

- [PyTorch collator](https://github.com/huggingface/transformers/blob/de35c2b1bff085ac422e45f2dc63618c7789fe52/src/transformers/data/data_collator.py#L792)
- [NumPy collator](https://github.com/huggingface/transformers/blob/de35c2b1bff085ac422e45f2dc63618c7789fe52/src/transformers/data/data_collator.py#L886)
- [Tutorial configuration](https://github.com/huggingface/transformers/blob/de35c2b1bff085ac422e45f2dc63618c7789fe52/docs/source/en/tasks/language_modeling.md#L189)

Probe: actual upstream NumPy method, with a controlled padding helper. For input [11,12,2,2,2], attention mask [1,1,1,0,0], EOS=PAD=2, labels become [11,12,-100,-100,-100]. With distinct PAD=0, genuine EOS=2 remains supervised.

Classification: confirmed conditional preprocessing/configuration pitfall; not a universal Transformers or Hugging Face training issue. Current TRL SFT pads labels by position and does not inherit this behavior in the inspected collator.

BLM interpretation: termination is a policy action; actual padding is not. Token identity alone cannot distinguish them. Impact on stopping behavior needs training and evaluation.

## 2. Truncated responses receive a supervised EOS in LlamaFactory

With an efficient_eos template, supervised preprocessing reserves an EOS slot, truncates target tokens, and then appends a supervised EOS without distinguishing truncation from a naturally complete response.

- [Encoding and truncation](https://github.com/hiyouga/LlamaFactory/blob/f6355ab6a426eedb800742ecf61896f7bff95ebb/src/llamafactory/data/processor/supervised.py#L68)
- [EOS append](https://github.com/hiyouga/LlamaFactory/blob/f6355ab6a426eedb800742ecf61896f7bff95ebb/src/llamafactory/data/processor/supervised.py#L102)
- [Example efficient_eos template: bailing](https://github.com/hiyouga/LlamaFactory/blob/f6355ab6a426eedb800742ecf61896f7bff95ebb/src/llamafactory/data/template.py#L937)

Probe: actual extracted upstream encoding method, with mocked already-tokenized source/target pairs. A two-token prompt and eight-token answer at cutoff 6 produce three answer tokens followed by supervised EOS. The same pair with a larger cutoff retains all answer tokens before EOS.

Classification: confirmed conditional truncation/termination semantic pitfall. Requires efficient_eos=True and an actually truncated target. Do not generalize to all templates; inspected llama2 and alpaca templates do not set that flag.

BLM interpretation: a storage/context cutoff is censoring, not an observed decision to terminate. End-to-end premature stopping has not been measured.

## 3. SFT loss weighting changes with microbatch partition in LitGPT

The inspected full fine-tuning loop computes a valid-token mean independently in each microbatch, divides by gradient accumulation count, and accumulates gradients. Unequal valid-target counts therefore give a different objective from a single token mean over the same effective batch.

- [Training loop](https://github.com/Lightning-AI/litgpt/blob/4738993a5e0190b851162a52173729827d3884e7/litgpt/finetune/full.py#L279)
- [Cross-entropy denominator](https://github.com/Lightning-AI/litgpt/blob/4738993a5e0190b851162a52173729827d3884e7/litgpt/utils.py#L302)
- [Prompt masking](https://github.com/Lightning-AI/litgpt/blob/4738993a5e0190b851162a52173729827d3884e7/litgpt/data/base.py#L94)

Source-equation probe: scalar binary logit initialized to zero; one example contributes one positive target and another contributes nine negative targets. The ten-token mean has gradient +0.4; averaging the two microbatch means has gradient 0.0. This is the same effective data with different partitioning.

Classification: source-confirmed partition-dependent weighting and numerical equation reproduction. Upstream PyTorch training was not executed. This is a known class of normalization issue; novelty is not established. An explicit example-mean objective could be intentional, but a microbatch mean is not generally invariant to how examples are grouped.

BLM interpretation: specifying which decisions count is insufficient unless their weighting is also explicit. Hardware batching should preserve the stated objective.

## Correct handling and intentional choices

The inspected TRL GRPO path masks tool tokens in both its loss and generated-token count; its named normalization modes implement explicitly different objectives. VERL provides global normalization paths and GAE that skips observation-token values and TD errors. OpenRLHF's active SFT loss supports global valid-token counts. NeMo-RL and AReaL expose masked/global normalization utilities. Inspected torchtitan and torchtune paths account for valid-target counts across accumulation/distribution.

These are path-level observations, not endorsements of every configuration. Standard assistant-only SFT, full-token pretraining, and documented token- versus sequence-mean choices are not themselves bugs.

## Unresolved RL lead: observation-token credit assignment

Follow-up: the [second audit pass](blm_credit_assignment_audit_20261108.md) reproduces the clock difference, a conditional Slime PPO observation-penalty leak, a known VERL masked-tail reward issue, and a Geo3K append-API mismatch. The original lead below records the initial source-only status; the follow-up gives updated evidence and limits.

VERL's GAE recurrence explicitly skips observation tokens:
[implementation](https://github.com/verl-project/verl/blob/b17218ba58a6fbcdfb0de32772e3c2a79f88529d/verl/trainer/ppo/core_algos.py#L250).

OpenRLHF's inspected GAE helper zeros masked values/rewards but iterates through every position:
[implementation](https://github.com/OpenRLHF/OpenRLHF/blob/26494490bc237f6c3af62dab6117e6bbb0a78dba/openrlhf/trainer/ppo_utils/experience_maker.py#L375).

Slime's inspected PPO branch passes response lengths, values, rewards, gamma and lambda to GAE without passing loss_masks:
[caller](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/backends/megatron_utils/loss.py#L790),
[helper](https://github.com/THUDM/slime/blob/79aa41a884ab0bf65222c94418f6357d3c31192b/slime/utils/ppo_utils.py#L648).

This contrast is a lead, not a confirmed multi-turn integration bug. Reachability, tensor construction, critic supervision, configured gamma/lambda, and intended time semantics need tracing. Defaults gamma=lambda=1 can remove important differences. A token-time objective can also intentionally depend on token count.

Controlled test: hold policy decisions, task reward, and semantic observations fixed; vary only the token representation/length of an external tool reply. Under an explicitly decision-time objective, test whether earlier action advantages and policy gradients remain invariant. Compare per-token and decision-step recurrences with gamma/lambda controlled. State the clock explicitly; do not demand invariance when actual environment duration or informative content changes.

## Implication for the BLM paper

The audit supports operational checks derived from the framing: identify policy decisions, distinguish termination from censoring, specify the decision clock, and preserve the chosen weighting under batching. It does not establish a new RL algorithm, a universal advantage for action-only loss, or a new widespread software bug.

The most relevant next experiment for the lifecycle framing is the controlled observation-length/credit-assignment test, after tracing a reachable multi-turn path. The termination and accumulation findings are useful supporting examples; by themselves they are not sufficient evidence for a major new conceptual contribution.

