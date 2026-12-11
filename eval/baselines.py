"""The mean-imputation and forward-fill baselines, scored on both frozen holdouts.

    uv run python -m eval.baselines          # writes results/baselines.json
"""

from pathlib import Path

import numpy as np
import yaml

from .masking import CONFIG_PATH, BlockEvalMasker, EvalMasker
from .metrics import masked_mae, masked_rmse

_CONFIG = yaml.safe_load(Path(CONFIG_PATH).read_text())
GRID = (_CONFIG["data"]["n_timesteps"], _CONFIG["data"]["n_features"])
ROOT = Path(CONFIG_PATH).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "processed" / "physionet_set_a.npz"
RESULTS_PATH = ROOT / "results" / "baselines.json"

def check_grid(x):
    """Return ``x`` (an array or a CPU tensor) as an array, rejecting any shape but ``(N, 48, D)``.

    Upstream's ``(N, D, 48)`` layout would fill along the wrong axis and still give a plausible number.
    """
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1:] != GRID:
        raise ValueError(f"expected (N, {GRID[0]}, {GRID[1]}), got {x.shape}")
    return x

def mean_imputation(values):
    """Guess every variable's training mean, 0 in z-scores, everywhere: an ``(N, 48, D)`` float32 grid of zeros."""
    return np.zeros(check_grid(values).shape, dtype=np.float32)

def forward_fill(values, cond_mask):
    """Carry each variable's last visible value forward; returns an ``(N, 48, D)`` float32 grid.

    Only boxes where ``cond_mask == 1`` are read, so held-out targets cannot leak in. Hours before the first
    visible value take that value, and a variable never visible gets the training mean, 0.
    """
    values, cond = check_grid(values), check_grid(cond_mask) == 1
    if cond.shape != values.shape:
        raise ValueError(f"cond_mask {cond.shape} does not match values {values.shape}")
    hours = np.arange(values.shape[1])[None, :, None]
    last = np.maximum.accumulate(np.where(cond, hours, -1), axis=1)              # latest visible hour so far
    first = np.where(cond.any(axis=1, keepdims=True), cond.argmax(axis=1, keepdims=True), -1)
    source = np.where(last >= 0, last, first)                                    # -1: never visible
    filled = np.take_along_axis(values, np.maximum(source, 0), axis=1)
    return np.where(source >= 0, filled, 0).astype(np.float32)

# guess(values, cond_mask) for each baseline
BASELINES = {
    "mean_imputation": lambda values, cond_mask: mean_imputation(values),
    "forward_fill": forward_fill,
}

def score_holdout(dataset, masker, guessers=None):
    """Each guesser's val and test MAE and RMSE on ``masker``'s held-out targets, by split.

    ``guessers`` maps a name to ``guess(values, cond_mask) -> (N, 48, D)``; the default is the two baselines.
    """
    rows = {}
    for split in ("val", "test"):
        idx = dataset[f"{split}_idx"]
        values, mask = dataset["values"][idx], dataset["mask"][idx]
        cond, target = masker(mask, dataset["record_ids"][idx])
        row = {"n_patients": len(idx), "n_targets": int(target.sum())}
        for name, guesser in (guessers or BASELINES).items():
            guess = guesser(values, cond)
            row[name] = {"mae": round(masked_mae(guess, values, target), 6),
                         "rmse": round(masked_rmse(guess, values, target), 6)}
        rows[split] = row
    return rows

def baseline_results(dataset, guessers=None):
    """Each guesser's MAE and RMSE on both frozen holdouts: the record in ``RESULTS_PATH``.

    The random holdout is scored at 10%, 50% and 90%, the block holdout at 10%, each under
    ``<holdout>["fractions"][str(fraction)]``.
    """
    protocol = _CONFIG["protocol"]
    random = {"eval_masker_seed": protocol["eval_masker_seed"], "fractions": {}}
    block = {"block_eval_masker_seed": protocol["block_eval_masker_seed"],
             "block_window_hours": protocol["block_window_hours"],
             "fractions": {}}
    for fraction in (protocol["eval_holdout_fraction"], *protocol["robustness_fractions"]):
        masker = EvalMasker(protocol["eval_masker_seed"], fraction, GRID)
        random["fractions"][str(fraction)] = score_holdout(dataset, masker, guessers)
    block_masker = BlockEvalMasker.from_config()
    block["fractions"][str(block_masker.fraction)] = score_holdout(dataset, block_masker, guessers)
    return {
        "units": "standardized (train-split z-scores)",
        "split_seed": _CONFIG["data"]["split_seed"],
        "eval_holdout_fraction": protocol["eval_holdout_fraction"],
        "random": random,
        "block": block,
    }

def wandb_summary(results, name):
    """One guesser's scores, flattened for a wandb summary as ``<holdout>/<fraction>/<split>/<metric>``.

    ``val/mae`` and ``val/rmse`` repeat the random holdout's val scores under the keys CSDI runs log.
    """
    summary = {f"{holdout}/{fraction}/{split}/{metric}": value
               for holdout in ("random", "block")
               for fraction, rows in results[holdout]["fractions"].items()
               for split, row in rows.items()
               for metric, value in row[name].items()}
    headline = results["random"]["fractions"][str(results["eval_holdout_fraction"])]["val"][name]
    return summary | {f"val/{metric}": value for metric, value in headline.items()}

def log_to_wandb(results, mode=None):
    """Log one wandb run per baseline in ``results``, its scores as the summary."""
    import wandb

    tracking = _CONFIG["tracking"]
    row = results["random"]["fractions"][str(results["eval_holdout_fraction"])]["val"]
    for name in (key for key, scores in row.items() if isinstance(scores, dict)):
        with wandb.init(entity=tracking["wandb_entity"], project=tracking["wandb_project"], mode=mode,
                        name=name, job_type="baseline", tags=["baseline", name],
                        config={k: results[k] for k in ("units", "split_seed", "eval_holdout_fraction")}) as run:
            run.summary.update(wandb_summary(results, name))

if __name__ == "__main__":
    import argparse
    import json
    from data.physionet import load_dataset

    parser = argparse.ArgumentParser(description="Score mean imputation and forward fill; write RESULTS_PATH.")
    parser.add_argument("--wandb", choices=("online", "offline"),
                        help="also log each baseline as a wandb run (M3-3); off unless given")
    args = parser.parse_args()
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    results = baseline_results(load_dataset(DATASET_PATH))
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    if args.wandb:
        log_to_wandb(results, args.wandb)
