# BLM experimental design, reconsidered from the claims

Date: 2026-11-08. This is a proposed design, not a job submission or an assertion that these budgets fit current allocations. Existing runs remain exploratory. Implementation of selective output-head execution is not required; savings remain theoretical under an explicit FLOP ledger.

## Scientific claim

An interaction trace contains policy actions and environment observations. Deployment determines the policy's action set, hence the direct behavioral-cloning targets. Predicting observations is an auxiliary modeling objective whose utility is empirical and may change with data, budget, and environment structure. The paper should establish this distinction and its consequences rather than promise that assistant-only masking always wins.

Separate three kinds of evidence: (1) a controlled mechanism experiment, (2) from-scratch learning efficiency on natural interaction traces, (3) behavior after adapting a capable pretrained model. Improvements in one are not evidence for another.

## Architecture selection

Use one ordinary dense decoder-only Transformer family for the primary scratch study. Pre-norm RMSNorm, full causal attention, RoPE, SwiGLU, GQA with four query heads per KV head, head dimension 64, no linear biases, BF16 compute. The KV cache implements recurrent inference; no architectural novelty or recurrent-network comparison is needed.

Train one 32,768-token byte-fallback BPE tokenizer on the combined training partitions of the selected natural corpora, with fixed sampling weights. Freeze it before objective experiments. Never train it on held-out records. Use the same vocabulary for all scratch sizes. Untied input/output embeddings are the primary convention; include a tied-embedding control at the medium size. The exact instantiated parameter count must be recorded.

| Nominal size | Layers | Width | FFN width | Query/KV heads | Analytic parameter estimate |
|---|---:|---:|---:|---:|---:|
| 150M | 16 | 768 | 2048 | 12/3 | 149,447,424 |
| 340M | 24 | 1024 | 2816 | 16/4 | 337,691,648 |
| 1.2B | 24 | 2048 | 5504 | 32/8 | 1,197,574,144 |

Estimates assume two RMSNorms per block, final RMSNorm, untied embeddings, no biases, and the stated vocabulary. These are proposed architectures, not existing published checkpoints. Their purpose is a reasonably deep family without an unusually large vocabulary overwhelming the small models.

Use 8,192-token context as the common primary setting. Preserve long trajectories using turn-aware windows with an unsupervised conditioning prefix for both objectives; supervise newly introduced tokens once, and separately count repeated prefix reads in compute. Pack independent episodes with attention/reset boundaries. Do not discard every trajectory longer than the context window or allow cross-episode attention.

For behavior, use Qwen3-4B-Base as the primary adaptable backbone and SmolLM2-1.7B base as an independent-family replication. Keep each model's native architecture/tokenizer; compare objectives within a backbone, not raw NLL across different tokenizers. Use full-parameter adaptation for primary comparisons. LoRA, if needed for resources, is a separately labeled design because freezing parameters changes how auxiliary supervision can help.

## Dataset choices and limitations

### Primary natural corpus: Nemotron-Agentic-v1

Use valid interleaved trajectories from the interactive_agent and tool-calling partitions after an audit. It offers user/agent/tool structure and a domain different from terminal coding. The authors describe synthetic interactions, not necessarily executable real-world tools; its role is offline likelihood and next-action evaluation. It cannot by itself establish closed-loop task success.

https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1

Before freezing this choice, count actual multi-turn trajectories, non-padding tokens, action fraction, scenario/tool-family identifiers, teacher mix, and lengths from the raw files. The website viewer currently reports a conversion error; that is not evidence that the raw data cannot be used. If most usable records lack observation/action interleaving or defensible split identifiers, the candidate fails the audit. Do not silently replace the corpus after looking at objective results.

### Natural-domain replication: Nemotron-Terminal-Corpus

Use the skill-based synthetic stream as the preferred replication, subject to available source-task identifiers. It is a distinct terminal-domain corpus with documented task generation and explicit environment outputs. The published card describes approximately 366k trajectories overall, with dataset-adapter and skill-generated streams. Audit their overlap and do not count this corpus and AgentTrove as independent without deduplicating source tasks and trajectories.

https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus
https://arxiv.org/abs/2602.21193

### Executable behavior: ALFWorld and WebShop

Use text-only ALFWorld for memory, state tracking and action sequencing. Use WebShop for language-rich, noisy observations and grounded selection. Train on only the relevant AgentTraj-L subsets, or their original demonstrations; group/filter them against the original benchmark splits. Prefer official environment evaluations, and separately reserve development cases. AgentGym is infrastructure and demonstration provenance shared by these domains, not two independent dataset collections.

https://alfworld.github.io/
https://github.com/princeton-nlp/WebShop
https://huggingface.co/datasets/AgentGym/AgentTraj-L
https://github.com/WooooDyy/AgentGym

Do not substitute next-action replay for closed-loop success. Verify demonstrations against the pinned environment and test teacher replay before model training. Pretraining overlap in public base models cannot be ruled out; it is shared within each paired objective comparison and must be acknowledged.

### Other candidates

- AgentTrove: viable scale replication if its source identities, successful trajectories, and long-context treatment pass the audit. Existing local availability is not a selection criterion. A broad terminal collection is not automatically the best mechanism or behavior benchmark. https://huggingface.co/datasets/open-thoughts/AgentTrove
- SWE-smith: good additional code-domain evidence because environments and trajectory outcome fields are available, but not the first behavioral benchmark for small models. Do not confuse generated task counts with expert trajectory counts or duplicate serialization variants as independent data. https://swesmith.com/getting_started/assets/
- xLAM-60k: useful optional function-calling sanity check; its query/tool-schema/answer examples do not replace multi-turn POMDP experiments. https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k
- ToolBench-style live-API evaluation is less attractive for this design when API availability and tool-result reproducibility cannot be pinned.

## Exact experiment blocks

### E1. Does auxiliary observation prediction help or distract? Controlled mechanism

Construct a small partially observed stateful workspace, with two balanced task families: delayed key/value recall and inventory/device workflows. Observations reveal partial state; actions query or change state. Expert actions are computed by an oracle using only the agent-visible history. Validate that the expert does not exploit privileged hidden state.

Every observation has a sufficient task-relevant component and a redundant side channel of fixed length. Compare three side-channel regimes: independent random nuisance, predictable task-independent structure, and redundant state-correlated structure. Hold action traces, observation length, horizon distribution, and core evidence matched across the corresponding offline variants. Confirm conditional relevance and entropy analytically or with generator checks. This separates predictability from utility more carefully than comparing easy and hard tasks with unrelated distributions.

Use a roughly 24M decoder (8 layers, width 512, FFN 1536, 8 query/2 KV heads) and a 256-symbol vocabulary plus role tokens. The output head is deliberately small: the mechanism result should not depend on a giant softmax. Use 64M processed input tokens per run, fresh procedural examples, five training seeds, and lambda in {0, 0.1, 1}. This is 45 small runs. On the state-correlated condition add a fixed 2,000-episode repeated pool: 15 more runs. Evaluate 2,000 held-out episodes at horizons 8, 16, and 32, report each family separately, action NLL, closed-loop success, and observation NLL. Test streams and latent instances are disjoint from training. Do not assume which objective wins.

Optional action-set boundary check: train/evaluate an explicitly role-conditioned predictor that must also generate observations. Report per-role metrics rather than changing the aggregate score and presenting an observation-NLL advantage as an agent-success gain.

### E2. Main natural-trace comparison: matched theoretical compute

Primary corpus: audited Nemotron-Agentic-v1. Sizes: 150M, 340M, 1.2B. CLM anchor budgets: 1B, 4B, 16B non-padding processed input tokens. Use the same absolute anchor budgets across sizes, not an overnight runtime allocation. Within each size/budget, train BLM to the same theoretical FLOP budget. Determine its token count from the precomputed sequence-length and actual target-mask ledger, and enforce at most 0.5% endpoint compute mismatch. Both methods share initialization, tokenizer, data stream, and sequence construction within pairs. Three paired training seeds. This is 54 primary runs.

These are a planned budget surface, not asserted Chinchilla optima. The 1.2B model may remain undertrained even at the top point. If the goal changes to a compute-optimal scaling claim, this grid is insufficient and a larger independently justified study is required.

Let U be audited unique training tokens. Explicitly report D/U, unique trajectory coverage, repeated passes, processed observation tokens and action targets. With a finite real corpus, BLM may consume repeated examples rather than additional unique actions. Do not call the entire grid data-rich. A 16B run is not authorized simply by recording it in this proposal; total resource cost requires profiling and review of an experiment manifest before launching.

Each budget is trained independently with its own schedule. Use 17 checkpoints including initialization; compare held-out action NLL on a shared, fixed stratified sample of 2,048 trajectories and final NLL on the full held-out set. Report micro token-weighted and macro trajectory-weighted results, domain and response-section breakdowns, and training-seed variation separately from trajectory bootstrap intervals.

### E3. Is the difference the objective, extra exposure, or loss scaling?

At the 4B CLM anchor, add an equal-data BLM run for each size and seed. Reuse the CLM controls from E2. Same input tokens, updates, batches and schedules: 9 extra runs. This is distinct from E2's theoretical compute matching.

At 340M/4B add lambda in {0.1, 0.3} at equal exposure, three seeds: 6 extra runs. Use the weighted-token-normalized loss (sum action losses + lambda times sum observation losses)/(number of action targets + lambda times number of observation targets). Lambda 0 and 1 recover the chosen standard BLM and CLM normalization. Include a global loss-rescaling diagnostic so clipping/normalization is not mistaken for observation information. Any positive observation weight requires full observation head evaluation in the FLOP ledger; FLOPs must not be linearly discounted by the numerical value of lambda.

### E4. Does the result extend beyond a single corpus and vocabulary convention?

On the audited Nemotron-Terminal skill-based stream, run 340M at a 4B CLM anchor, CLM versus BLM at matched theoretical compute, three seeds: 6 runs. Recompute the ledger for that dataset rather than reuse the tool-use action fraction. The same training-only tokenizer is shared by both corpora.

At 340M on the primary corpus, repeat the mid-budget pair with tied embeddings, three seeds: 6 runs. Recompute parameter counts and FLOPs. This tests sensitivity to input/output parameter sharing; tying does not remove the output projection or its per-position matrix multiplication. No large architecture sweep or new recurrent architecture is required.

### E5. Does the objective change actual behavior in capable models?

Primary: Qwen3-4B-Base, separately adapted on ALFWorld and WebShop demonstrations. Three paired seeds, action-only versus full-trajectory SFT, equal data exposure of five complete passes through each training subset: 12 runs. Use native 8K context and a shared representation/action protocol within each environment. Checkpoints after passes 1, 2, and 5 are descriptive trajectories, not three independently optimized budgets. Add unadapted base-model evaluation.

Independent-family replication: SmolLM2-1.7B base on the same two domains and exposure, three seeds: 12 runs. This changes both family and size; it is replication, not an isolated size comparison. Add matched-theoretical-compute BLM on Qwen3-4B for ALFWorld, three seeds: 3 runs. The equal-data BLM already supplies the other comparator.

Use official held-out tasks, all available eligible cases, a pinned evaluator, greedy decoding, no extra self-reflection or format repair, a 50-action cap, and at most 256 generated tokens per action. Report success/reward, valid-action rate, action count and truncation separately. Also evaluate the reference action protocol with common constrained decoding as a labeled diagnostic to distinguish formatting from policy failures. It is not a replacement headline score. Determine prompt and parsing choices on development data and freeze them for all methods before test evaluation.

Teacher replay must succeed on a separately selected development sample. If all learned policies remain at floor, report that result and move behavioral claims to a smaller specified domain; do not quietly filter the test set to solvable tasks. Increasing capability or changing benchmark becomes a new documented protocol, not a hidden rescue.

### E6. Scope check for downstream RL

Not required for a paper whose claim is behavioral cloning efficiency. Observation-supervised initialization has direct prior evidence of helping RL, so the paper cannot imply that its offline winner is necessarily the best RL initialization. If making an RL claim, add a paired fixed-budget RL continuation on ALFWorld from the E5 checkpoints, with the same algorithm, rollout budget and hyperparameter search. Otherwise explicitly leave this claim out.

Relevant prior work: https://arxiv.org/html/2609.20715

## Common protocol

- Split before constructing windows or formatting variants. Group by underlying task/scenario, source prompt, tool/domain family, repository and copied variants as available. Publish remaining unresolved identity coverage. Use official benchmark partitions for behavior. Exclude known evaluation sources from training; test family-held-out likelihood separately from within-family new-instance likelihood.
- BLM supervises every model-authored action token, including reasoning, arguments, final answers, and termination tokens actually emitted by the policy. Harness-supplied headers are not policy actions. Keep parsing and serialization identical across objectives.
- For intermediate lambda, use positive-weight target counts in the theoretical cost ledger, not weighted fractional target counts. Include all context reading, attention and prefix replay under one explicit convention. Dense actual execution stays unchanged; do not claim measured runtime savings.
- Fresh training for each standalone budget. AdamW, clipping, warmup/cosine schedule and batch construction fixed within each pair. Nominal scratch LR search {1e-4, 3e-4, 1e-3}; adaptation {3e-6, 1e-5, 3e-5}; allocate the same development-only tuning budget to both objectives. Refit the schedule horizon to each run. Publish tuning costs separately.
- Select by a predefined validation action metric; never use test task success to pick a checkpoint. Include final-budget results regardless of which checkpoint is best.
- Confidence across training seeds is distinct from uncertainty across test trajectories/tasks. Report individual seed outcomes, paired differences, and the validation/test sampling unit. A tokenizer change invalidates direct raw NLL comparisons across tokenizations; byte-normalized evaluation is a separate required diagnostic if comparing tokenizer variants.

## Execution order and cost

This is a full confirmatory study, not an overnight job list. E2 alone has 54 substantial scratch runs, before tuning and controls; it requires profiling and an explicit resource allocation. Execute a data/protocol audit and a small development-only pilot first. Then freeze budgets, metrics and hypotheses. Mainline work is E1, E2, E3, and E5; E4 adds domain/architecture robustness. Resource reductions should be declared before confirmatory outcomes, for example two scratch sizes rather than three, not determined by which objective wins.

Do not cross every corpus, model, lambda, context length and data fraction. The listed controls each answer a specific competing explanation. No jobs are launched by this document.

## Proposed paper figures

1. The action-set formulation and a short annotated interaction trace.
2. Controlled mechanism: objective differences across observation regimes and fresh versus repeated data, with success and action NLL.
3. Primary measured action-NLL curves against theoretical FLOPs; companion absolute input positions, action-target counts and data-repetition information.
4. Budget-by-size objective difference surface, with independent-seed results and equal-data controls.
5. Real closed-loop success/reward and failure decomposition, with base-model references.

The theoretical head ledger and exact training budgets belong in a concise table/appendix. The framing remains the organizing contribution; every experimental figure should test one of its consequences or limits.
