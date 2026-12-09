"""Keep each held-out position's posterior mean and spread, for the conformal intervals (M9-3).

    uv run python -m diffusion.posterior outputs/sweep/ext1+2_random_seed42 [more run folders ...]

PROJECT_PLAN §4.3: the studentized score s = |x - mu| / (sigma + eps) needs, at every position, the
mean mu and standard deviation sigma of K = 50 posterior draws. ``diffusion.score`` keeps only the
median of its 100 draws, so this is a pass of its own over a finished run's final weights. It is the
frozen sampler (``eval_sampling_seed``, ``eval_batch_size``, PROJECT_PLAN §3.3) at K = 50 draws in
place of the protocol's 100, on the frozen holdout's conditioning mask, so no held-out value reaches
the draws. The model is rebuilt and checked as ``diffusion.score`` does: a run without
``summary.json`` is refused, and so is a ``model.pt`` that is not the final weights it records.

Each run folder gets three files per holdout, named for what was drawn (e.g. ``test_random_0.1``):

- ``posterior_test_random_0.1.npz``: ``mean`` and ``std``, ``(N, 48, 35)`` float32 in the split's
  patient order (``dataset["test_idx"]``). ``std`` is the sample standard deviation (ddof 1) over the
  K draws. Small (about 10 MB): what the conformal analysis reads.
- ``draws_test_random_0.1.npy``: the K draws themselves, ``(K, N, 48, 35)`` float32 (about 270 MB at
  K = 50 on the test split), for M10-1's fan plots. ``--no-draws`` skips it.
- ``posterior_test_random_0.1.json``: the holdout's and sampler's settings, the GPU, TF32,
  ``model_sha256``, seconds, and two sanity checks on the held-out values: the MAE of the K draws'
  median (compare with ``scores_test_random_0.1.json``'s 100-draw MAE) and of their mean.

A holdout already drawn for the same weights, draw count and frozen settings is skipped, so a
lost session restarts where it stopped. Not a paired comparison, so no GPU is enforced; every record
names its GPU, and one GPU model should draw every run of one study.
"""

import argparse
import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from data.physionet import load_dataset
from diffusion.run import CONFIG_PATH, DATASET_PATH, gpu_name, pick_device
from diffusion.score import HOLDOUTS, holdout_masker, scores_name
from diffusion.train import use_deterministic_kernels, use_tf32
from eval import EvalSampler, masked_mae, median_imputation
from models.build import build_model

N_DRAWS = 50        # PROJECT_PLAN §4.3's K
STD_DDOF = 1

def load_final_model(run_dir, device):
    """``run_dir``'s final weights in its own model, and their hash; refused as ``diffusion.score`` refuses."""
    run_dir = Path(run_dir)
    if not (run_dir / "summary.json").exists():
        raise FileNotFoundError(f"{run_dir} has no summary.json: the run has not finished, "
                                "so its model.pt is not its final weights")
    summary = json.loads((run_dir / "summary.json").read_text())
    run_config = yaml.safe_load((run_dir / "config.yaml").read_text())
    weights = (run_dir / "model.pt").read_bytes()
    model_sha256 = hashlib.sha256(weights).hexdigest()
    if summary.get("model_sha256", model_sha256) != model_sha256:
        raise ValueError(f"{run_dir}'s model.pt is not the final weights its summary.json records")
    model = build_model(run_config, device)
    model.load_state_dict(torch.load(io.BytesIO(weights), map_location=device))
    return model, run_config, summary, model_sha256

def _save_atomically(path, write):
    """Write ``path`` through a temporary file, so a lost session never leaves half a file behind."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)

def draw_posterior(run_dir, dataset, device, holdout="random", fraction=None, split="test", n_draws=N_DRAWS,
                   keep_draws=True, config_path=CONFIG_PATH, log=print):
    """Draw ``n_draws`` imputations per patient of ``split`` under the frozen ``holdout``; writes and returns the record.

    ``fraction`` defaults to ``protocol.eval_holdout_fraction`` (10%). Skips the pass, returning the
    record already written, if this holdout was drawn before for the same weights and settings.
    """
    use_deterministic_kernels()                 # before any CUDA work (README, Training)
    protocol = yaml.safe_load(Path(config_path).read_text())["protocol"]
    tf32 = protocol.get("tf32", False)
    use_tf32(tf32)
    run_dir = Path(run_dir)
    fraction = protocol["eval_holdout_fraction"] if fraction is None else fraction
    model, run_config, summary, model_sha256 = load_final_model(run_dir, device)
    grid = (run_config["data"]["n_timesteps"], run_config["data"]["n_features"])
    masker, settings = holdout_masker(protocol, grid, holdout, fraction)
    sampler = EvalSampler(protocol["eval_sampling_seed"], n_draws, protocol["eval_batch_size"])
    sampler_settings = {"eval_sampling_seed": sampler.seed, "n_draws": n_draws, "eval_batch_size": sampler.batch_size}

    name = scores_name(split, holdout, fraction)
    record_path = run_dir / f"posterior_{name}.json"
    arrays_path = run_dir / f"posterior_{name}.npz"
    draws_path = run_dir / f"draws_{name}.npy"
    if record_path.exists() and arrays_path.exists() and (draws_path.exists() or not keep_draws):
        done = json.loads(record_path.read_text())
        if (done["model_sha256"], done["holdout_settings"], done["sampler"]) == (model_sha256, settings, sampler_settings):
            log(f"{run_dir.name} {name}: already drawn, skipped")
            return done

    idx = dataset[f"{split}_idx"]
    values, mask = dataset["values"][idx], dataset["mask"][idx]
    cond, target = masker(mask, dataset["record_ids"][idx])
    mean = np.zeros(values.shape, dtype=np.float32)
    std = np.zeros(values.shape, dtype=np.float32)
    median = np.zeros(values.shape, dtype=np.float32)
    draws = None                                # (K, N, T, D), sized from the first batch
    n_batches = -(-len(idx) // sampler.batch_size)
    started = time.time()
    for i, (rows, samples) in enumerate(sampler.batches(model, values, mask, cond), start=1):
        samples64 = samples.astype(np.float64)
        mean[rows] = samples64.mean(axis=0)
        std[rows] = samples64.std(axis=0, ddof=STD_DDOF)
        median[rows] = median_imputation(samples)
        if keep_draws:
            if draws is None:
                draws = np.zeros((len(samples), *values.shape), dtype=np.float32)
            draws[:, rows] = samples
        elapsed = time.time() - started
        log(f"{run_dir.name} {name}: batch {i}/{n_batches}  [{elapsed:.0f}s, about {elapsed / i * (n_batches - i):.0f}s left]")

    record = {
        "run": run_dir.name,
        "variant": summary["variant"],
        "seed": summary["seed"],
        "d_model": run_config["diffusion"]["channels"],
        "split": split,
        "holdout": holdout,
        "fraction": fraction,
        "units": "standardized (train-split z-scores)",
        "n_patients": len(idx),
        "n_targets": int(target.sum()),
        "std_ddof": STD_DDOF,
        "mae_of_median": masked_mae(median, values, target),
        "mae_of_mean": masked_mae(mean, values, target),
        "holdout_settings": settings,
        "sampler": sampler_settings,
        "device": device,
        "gpu": gpu_name(device),
        "tf32": tf32,
        "seconds": round(time.time() - started, 1),
        "model_sha256": model_sha256,
        "draws_kept": keep_draws,
    }
    _save_atomically(arrays_path, lambda f: np.savez(f, mean=mean, std=std))
    if keep_draws:
        _save_atomically(draws_path, lambda f: np.save(f, draws))
    record_path.write_text(json.dumps(record, indent=1) + "\n")     # last: its presence means the pass finished
    return record

def main(argv=None):
    """The command line: keep each held-out position's posterior mean and spread (M9-3)."""
    parser = argparse.ArgumentParser(description="Keep each held-out position's posterior mean and spread (M9-3).")
    parser.add_argument("run_dirs", type=Path, nargs="+", help="finished run folders, e.g. outputs/sweep/ext1+2_random_seed42")
    parser.add_argument("--holdouts", nargs="+", choices=HOLDOUTS, default=["random", "block"])
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--n-draws", type=int, default=N_DRAWS, help=f"draws per patient (default {N_DRAWS}, §4.3's K)")
    parser.add_argument("--no-draws", action="store_true", help="keep only the mean and spread, not the draws")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="where the frozen protocol is read from")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--device", default="auto", help="cuda, mps, cpu, or auto (the first available)")
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    dataset = load_dataset(args.dataset)
    for run_dir in args.run_dirs:
        for holdout in args.holdouts:
            print(f"drawing {run_dir} on {device}: {args.split} split, {holdout} holdout, K = {args.n_draws}", flush=True)
            record = draw_posterior(run_dir, dataset, device, holdout, split=args.split, n_draws=args.n_draws,
                                    keep_draws=not args.no_draws, config_path=args.config,
                                    log=lambda line: print(line, flush=True))
            print(json.dumps({key: record[key] for key in ("run", "holdout", "n_targets", "mae_of_median",
                                                           "mae_of_mean", "gpu", "seconds")}), flush=True)

if __name__ == "__main__":
    main()
