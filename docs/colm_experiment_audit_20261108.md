# COLM experiment audit, 2026-11-08

The implementation remains unchanged. Output-head savings are theoretical compute savings, with the existing explicit accounting convention. The paper must not report these as measured runtime savings. No additional experiments were scheduled by this audit.

## Award-paper evidence

The official 2026 award list names these three papers: https://colm.eventhosts.cc/Conferences/2026/AcceptedPapers

- Message Passing Enables Efficient Reasoning: theoretical analysis, controlled Sudoku and 3-SAT experiments, serial and fork-join baselines, plus long-context QA. The structured-task experiments fine-tune Qwen3-0.6B-Base and report correctness alongside efficiency measures. This is a useful model for combining a framing with controlled tasks and an external application. https://arxiv.org/html/2607.01077
- What Do Language Models Learn and When? The Implicit Curriculum Hypothesis: four model families, approximately 20 checkpoints per model, 91 elemental/composite tasks, alternative emergence definitions, and held-out trajectory prediction. Its central experiments test specific predictions about learning trajectories rather than fit a new compute-optimal frontier. https://arxiv.org/html/2604.08510
- How Can We Synthesize High-Quality Pretraining Data?: a fixed 1.2B student and roughly 21B-token training setup for core comparisons, controlled prompt/generator/source changes, 12 evaluation benchmarks, then scale/seed and mixture robustness checks. The lesson is factor isolation plus robustness, rather than changing every dimension at once. https://arxiv.org/html/2604.13977

The 2024 outstanding paper Auxiliary task demands mask the capabilities of smaller language models contrasts demanding and reduced-demand evaluation across four domains, model sizes, and training checkpoints. This is directly relevant to distinguishing generation/formatting failure from action prediction. It does not imply that action NLL establishes task success. https://arxiv.org/html/2404.02418
Award listing: https://2024.colmweb.org/AcceptedPapers.html

## Recommended BLM evidence package

1. Main controlled result: CLM versus BLM at predefined matched theoretical FLOP budgets, within each model size. Use the same initialization, data ordering and validation records within pairs. Retain complete action-NLL trajectories and explicit token/FLOP budgets. Replicate the headline comparisons across training seeds; trajectory-bootstrap bands do not substitute for this.
2. Equal-exposure control: compare the objectives at equal non-padding input tokens, using comparable learning-rate schedules. This separates changing the supervised token set from allocating the theoretical head savings to additional data. Existing checkpoints offer descriptive comparisons, but intermediate cosine-schedule checkpoints are not independently optimized shorter-budget runs.
3. Regime control: at 191M and 504M, compare at least a shorter and a longer predefined training budget. The target is whether the objective comparison changes reliably with budget, not estimating a Chinchilla-optimal ratio for either objective. The overnight 504M runs are exploratory points, not evidence of a capacity threshold.
4. Framing-specific mechanism: use a small controlled interaction environment with varying predictable versus irrelevant observation content, or compare plentiful unique data against a fixed repeated subset. Hold the action task fixed where possible. Predefine the competing predictions; the present reversal alone does not identify why observation supervision may help.
5. External validity: add another interaction dataset or a setting with measurable nonzero task success. Preserve action NLL as the primary behavior-cloning metric if that is the claim; present terminal failures as limitations, not evidence of a downstream gain. Broader deployment claims need broader evidence.

A full compute-optimal scaling-law fit, implementing output-head skipping, or an extensive RL project is not a prerequisite implied by these award examples. These are recommendations inferred from their experimental structure, not COLM acceptance rules. A framing contribution still needs consequences that distinguish it from the already familiar practice of assistant-only loss masking.

## Figures

- Primary: held-out action NLL against matched theoretical FLOPs, with independent-seed results clearly separated from trajectory uncertainty.
- Companion: absolute non-padding tokens and action-target counts; current allocated-position plots are labeled accordingly.
- Mechanism: objective difference against controlled observation content or data repetition, including regimes where CLM wins.
- Behavior: task-success curves only when performance is measurable; distinguish valid commands, executing commands, and successful tasks.

The 504M final reversal is retained. Its interpretation remains conditional on budget, seed, dataset, and compute convention.
