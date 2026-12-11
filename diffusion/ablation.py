"""Train and score the ablation's three one-factor studies, as the sweep is.

    uv run python -m diffusion.ablation --study d_model --tag ablation --out <folder>

Each study moves one setting away from the sweep's, at seeds 42-44: ``d_model`` (64 / 128 / 256) and the
diffusion steps T (50 / 100 / 200) on Ext 1+2 in the random regime, and the mask encoder's layers
(1 / 2 / 3) on Ext 1+2 random and Ext 1 block-aware. The sweep's runs stand for each study's own value, so
24 runs in all, each value in ``<out>/<study>_<value>``. Like ``diffusion.sweep``, the command resumes where
a session stopped; ``--seeds`` and ``--unpaired`` retrain a cell elsewhere. Runs validate every
``VALIDATE_EVERY`` epochs, since validation only tracks training and is slow at T = 200.
"""

import argparse
import copy
from pathlib import Path

import yaml

from data.physionet import load_dataset
from diffusion.run import CONFIG_PATH, DATASET_PATH, OUTPUTS, pick_device
from diffusion.sweep import cells, sweep

SEEDS = (42, 43, 44)
VALIDATE_EVERY = 50
# Each study: its setting (config block, key), values, variants per regime (random first) and holdouts.
STUDIES = {
    "d_model": {"setting": ("diffusion", "channels"), "values": (64, 128, 256),
                "runs": {"random": ("ext1+2",)}, "holdouts": ("random",)},
    "steps": {"setting": ("diffusion", "num_steps"), "values": (50, 100, 200),
              "runs": {"random": ("ext1+2",)}, "holdouts": ("random",)},
    "encoder_layers": {"setting": ("model", "mask_encoder_layers"), "values": (1, 2, 3),
                       "runs": {"random": ("ext1+2",), "block-aware": ("ext1",)}, "holdouts": ("random", "block")},
}

def setting(config, study):
    """``study``'s setting in ``config``."""
    block, key = STUDIES[study]["setting"]
    return config[block][key]

def study_config(config, study, value):
    """A copy of ``config`` with ``study``'s setting at ``value``, validated every ``VALIDATE_EVERY`` epochs."""
    config = copy.deepcopy(config)
    block, key = STUDIES[study]["setting"]
    config[block][key] = value
    config["validation"]["every_n_epochs"] = VALIDATE_EVERY
    return config

def trained_values(config, study):
    """The values ``study`` trains: all but ``config``'s own, whose runs the sweep already holds."""
    values, own = STUDIES[study]["values"], setting(config, study)
    if own not in values:
        raise ValueError(f"the config's {'.'.join(STUDIES[study]['setting'])} is {own}, not one of the {study} "
                         f"study's {list(values)}: the sweep's runs would be no cell of it")
    return [value for value in values if value != own]

def study_cells(config, study, seeds=SEEDS):
    """``[(regime, variant, seed), ...]``: the cells each of ``study``'s values trains, regime by regime."""
    return [found for regime, variants in STUDIES[study]["runs"].items()
            for found in cells(config, [regime], list(variants), list(seeds))]

def value_name(study, value):
    """``<study>_<value>``, e.g. ``d_model_128``: the value's folder in ``out`` and its runs' wandb tag."""
    return f"{study}_{value}"

def ablate(config, dataset, out, study, tag, device, seeds=SEEDS, paired=True, wandb_mode=None,
           config_path=CONFIG_PATH, log=print):
    """Train and score ``study``'s cells in ``out``, one folder per value; returns their run folders."""
    plan, run_dirs = STUDIES[study], []
    for value in trained_values(config, study):
        cell, name = study_config(config, study, value), value_name(study, value)
        folder = Path(out) / name
        log(f"{'.'.join(plan['setting'])} = {value} -> {folder}")
        run_dirs += sweep(cell, dataset, folder, tag, device, study_cells(cell, study, seeds), plan["holdouts"],
                          paired=paired, wandb_mode=wandb_mode, config_path=config_path, tags=[name], log=log)
    return run_dirs

def main(argv=None):
    """The command line: train and score one ablation study, resuming where a session stopped."""
    parser = argparse.ArgumentParser(description="Train and score one of M8-1's ablation studies, going on where a "
                                                 "session stopped.")
    parser.add_argument("--study", required=True, choices=list(STUDIES))
    parser.add_argument("--tag", required=True, help="the wandb tag every ablation run shares, e.g. ablation")
    parser.add_argument("--out", type=Path, help="the ablation's folder (default outputs/<tag>); on Colab, a folder "
                                                 "on Google Drive")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--device", default="auto", help="cuda, mps, cpu, or auto (the first available)")
    parser.add_argument("--wandb", choices=("online", "disabled"),
                        help="wandb mode (default: WANDB_MODE if set, else online)")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS,
                        help="only these of the study's seeds (default all three), e.g. 42 to retrain one cell")
    parser.add_argument("--unpaired", action="store_true",
                        help="train and score on any GPU, from code with uncommitted changes too: a reproduction "
                             "check, not the ablation (as diffusion.sweep's --unpaired)")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text())
    out, device, plan = args.out or OUTPUTS / args.tag, pick_device(args.device), STUDIES[args.study]
    seeds = tuple(args.seeds) if args.seeds else SEEDS
    runs = "; ".join(f"{', '.join(variants)} {regime}" for regime, variants in plan["runs"].items())
    print(f"{args.study}: {'.'.join(plan['setting'])} = {trained_values(config, args.study)} on {runs} "
          f"at seeds {' '.join(map(str, seeds))}, on {device}{' (unpaired)' if args.unpaired else ''} -> {out}",
          flush=True)
    ablate(config, load_dataset(args.dataset), out, args.study, args.tag, device, seeds=seeds,
           paired=not args.unpaired, wandb_mode=args.wandb, config_path=args.config,
           log=lambda line: print(line, flush=True))

if __name__ == "__main__":
    main()
