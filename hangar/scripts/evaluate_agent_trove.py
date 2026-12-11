import argparse
import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from boonta.datasets.agent_trove import AgentTrove, windows
from boonta.utils.checkpoint import load_checkpoint, resolve_checkpoint
from hangar import resolvers  # noqa: F401
from hangar.recipes.recurrent_bc_agent_trove import make_network

SECTIONS = ("think", "analysis", "plan", "keystrokes", "structure", "unstructured")
FIELDS = (
    "assistant_nll",
    "assistant_entropy",
    "assistant_targets",
    "other_nll",
    "other_entropy",
    "other_targets",
    *(f"{section}_{kind}" for section in SECTIONS for kind in ("nll", "targets")),
)
REPLY_VALUE = re.compile(
    r'"(analysis|plan|keystrokes)"\s*:\s*"((?:[^"\\]|\\.)*)"?',
    re.DOTALL,
)
THINK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)


def load_run(run_directory):
    config = OmegaConf.load(Path(run_directory) / ".hydra" / "config.yaml")
    checkpoint = Path(resolve_checkpoint(str(run_directory))) / "algorithm_state"
    state = load_checkpoint(checkpoint)
    step = int(np.asarray(state["step"]))
    if step != int(config.num_steps):
        raise ValueError(f"{run_directory} stopped at step {step}, not {config.num_steps}")
    return config, state["params"], step


def check_pair(clm_config, blm_config):
    clm_kwargs = OmegaConf.to_container(clm_config.dataset.kwargs)
    blm_kwargs = OmegaConf.to_container(blm_config.dataset.kwargs)
    if clm_kwargs.pop("assistant_only") or not blm_kwargs.pop("assistant_only"):
        raise ValueError("Expected --clm with assistant_only=false and --blm with assistant_only=true")
    clm_kwargs.setdefault("packing", False)
    blm_kwargs.setdefault("packing", False)
    if clm_kwargs != blm_kwargs:
        raise ValueError("The two runs used different dataset settings")
    for section in ("cell", "stack", "network", "optimizer", "seed"):
        if OmegaConf.select(clm_config, section) != OmegaConf.select(blm_config, section):
            raise ValueError(f"The two runs differ in {section}")


def make_validation(config):
    kwargs = config.dataset.kwargs
    dataset = AgentTrove(
        tokenizer_id=kwargs.tokenizer_id,
        length=int(config.cell.context_length),
        pool_size=1,
        split="validation",
        assistant_only=False,
        seed=int(config.seed),
        revision=kwargs.revision,
        cache_dir=kwargs.cache_dir,
        sampling="permutation",
        split_manifest=kwargs.split_manifest,
    )
    list(dataset.rows.sample_rows(dataset.length, 0, dataset.seed))
    return dataset, int((dataset.rows.index["length"] <= dataset.length).sum())


def label_sections(tokens, mask, token_text):
    labels = np.full(len(tokens), -1, np.int8)
    boundaries = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    for start, end in zip(boundaries[::2], boundaries[1::2]):
        pieces = [token_text(int(token)) for token in tokens[start:end]]
        offsets = np.cumsum([0, *map(len, pieces)])
        text = "".join(pieces)
        matches = list(REPLY_VALUE.finditer(text))
        section = SECTIONS.index("structure" if matches else "unstructured")
        labels[start:end] = section
        spans = [(match.span(2), match.group(1)) for match in matches]
        spans.extend((match.span(), "think") for match in THINK.finditer(text))
        for span, name in spans:
            first, last = np.searchsorted(offsets[:-1], span, side="left")
            labels[start + first : start + last] = SECTIONS.index(name)
    return labels[1:]


def blank_observations(tokens, mask, blank, im_start, im_end, pad_id):
    if blank == "none":
        return tokens
    starts = np.flatnonzero(tokens == im_start)
    ends = np.flatnonzero(tokens == im_end)
    kept = mask.astype(bool).copy()
    for position in (*starts, *(starts + 1), *(starts + 2), *ends, *(ends + 1)):
        if position < len(tokens):
            kept[position] = True
    if blank == "responses":
        kept[: int(np.argmax(mask))] = True
    return np.where(kept, tokens, pad_id)


def make_scorer(network):
    @jax.jit
    def score(params, first, targets):
        _, dist = network.apply(
            params,
            first.obs,
            first.action,
            first.reward,
            first.done,
            carry=None,
            temperature=1.0,
        )
        log_prob, entropy = dist.statistics(targets)
        return -log_prob[0], entropy[0]

    return score


def evaluate(name, config, params, dataset, count, blank):
    score = make_scorer(make_network(config))
    rows = dataset.rows.ordered_rows(dataset.length, 0, count, dataset.seed)
    totals = np.zeros((count, len(FIELDS)), np.float64)
    indices = np.zeros(count, np.int64)
    tokenizer = dataset.tokenizer
    im_start = tokenizer.token_to_id("<|im_start|>")
    im_end = tokenizer.token_to_id("<|im_end|>")
    text_by_token = {}

    def token_text(token):
        if token not in text_by_token:
            text_by_token[token] = tokenizer.decode([token], skip_special_tokens=False)
        return text_by_token[token]

    for position, row in enumerate(rows):
        window = next(windows(row, tokenizer, dataset.length, dataset.pad_id, False))
        tokens, mask = np.asarray(row["_tokens"]), np.asarray(row["_mask"])
        size = len(tokens) - 1
        blanked = blank_observations(tokens, mask, blank, im_start, im_end, dataset.pad_id)
        observed = window.first.obs.copy()
        observed[:size] = blanked[:-1]
        window = window.replace(first=window.first.replace(obs=observed))
        batch = jax.tree.map(lambda leaf: jnp.asarray(leaf)[None], window)
        nll, entropy = score(params, batch.first, batch.second.action)
        nll = np.asarray(nll, np.float64)[:size]
        entropy = np.asarray(entropy, np.float64)[:size]
        assistant = mask[1:].astype(bool)
        labels = label_sections(tokens, mask, token_text)
        row_totals = [
            nll[assistant].sum(),
            entropy[assistant].sum(),
            assistant.sum(),
            nll[~assistant].sum(),
            entropy[~assistant].sum(),
            (~assistant).sum(),
        ]
        for section in range(len(SECTIONS)):
            chosen = labels == section
            row_totals.extend((nll[chosen].sum(), chosen.sum()))
        totals[position] = row_totals
        indices[position] = row["index"]
        if (position + 1) % 100 == 0 or position + 1 == count:
            done = totals[: position + 1]
            print(
                f"{name} {position + 1}/{count} "
                f"assistant_nll={done[:, 0].sum() / done[:, 2].sum():.4f}",
                flush=True,
            )
    return indices, totals


def summarize(totals):
    sums = totals.sum(0)
    assistant_nll, assistant_entropy, assistant, other_nll, other_entropy, other = sums[:6]
    return {
        "assistant_nll": assistant_nll / assistant,
        "assistant_entropy": assistant_entropy / assistant,
        "assistant_targets": int(assistant),
        "other_nll": other_nll / other,
        "other_entropy": other_entropy / other,
        "other_targets": int(other),
        "all_nll": (assistant_nll + other_nll) / (assistant + other),
        "sections": {
            section: {
                "nll": sums[FIELDS.index(f"{section}_nll")]
                / max(sums[FIELDS.index(f"{section}_targets")], 1),
                "targets": int(sums[FIELDS.index(f"{section}_targets")]),
            }
            for section in SECTIONS
        },
    }


def paired_difference(clm_totals, blm_totals, nll_field, target_field, resamples, seed):
    generator = np.random.default_rng(seed)
    count, *_ = clm_totals.shape
    clm_nll, blm_nll = clm_totals[:, nll_field], blm_totals[:, nll_field]
    targets = clm_totals[:, target_field]
    point = (blm_nll.sum() - clm_nll.sum()) / targets.sum()
    samples = np.empty(resamples)
    for resample in range(resamples):
        chosen = generator.integers(0, count, count)
        samples[resample] = (blm_nll[chosen].sum() - clm_nll[chosen].sum()) / targets[chosen].sum()
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"blm_minus_clm": point, "ci95_low": low, "ci95_high": high}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clm", type=Path, required=True)
    parser.add_argument("--blm", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/agent_trove_evaluation"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--blank", choices=("none", "responses", "all"), default="none")
    arguments = parser.parse_args()

    clm_config, clm_params, clm_step = load_run(arguments.clm)
    blm_config, blm_params, blm_step = load_run(arguments.blm)
    check_pair(clm_config, blm_config)
    dataset, eligible = make_validation(clm_config)
    count = min(arguments.limit or eligible, eligible)

    clm_indices, clm_totals = evaluate("clm", clm_config, clm_params, dataset, count, arguments.blank)
    del clm_params
    blm_indices, blm_totals = evaluate("blm", blm_config, blm_params, dataset, count, arguments.blank)
    if not np.array_equal(clm_indices, blm_indices):
        raise ValueError("The two runs were not scored on the same trajectories")

    report = {
        "trajectories": count,
        "blank": arguments.blank,
        "eligible_trajectories": eligible,
        "clm_run": str(arguments.clm),
        "blm_run": str(arguments.blm),
        "clm_step": clm_step,
        "blm_step": blm_step,
        "task_disjoint_certified": dataset.rows.split_manifest["task_disjoint_certified"],
        "clm": summarize(clm_totals),
        "blm": summarize(blm_totals),
        "assistant_nll_difference": paired_difference(
            clm_totals, blm_totals, 0, 2, arguments.resamples, int(clm_config.seed)
        ),
        "other_nll_difference": paired_difference(
            clm_totals, blm_totals, 3, 5, arguments.resamples, int(clm_config.seed)
        ),
        "section_nll_difference": {
            section: paired_difference(
                clm_totals,
                blm_totals,
                FIELDS.index(f"{section}_nll"),
                FIELDS.index(f"{section}_targets"),
                arguments.resamples,
                int(clm_config.seed),
            )
            for section in SECTIONS
        },
    }
    arguments.output.mkdir(parents=True, exist_ok=True)
    np.savez(
        arguments.output / "trajectories.npz",
        record_index=clm_indices,
        fields=np.asarray(FIELDS),
        clm=clm_totals,
        blm=blm_totals,
    )
    (arguments.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
