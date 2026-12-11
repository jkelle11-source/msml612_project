"""The record of single-seed health runs: every variant trains and validates end to end.

    uv run python -m diffusion.health bqoimtqw t504tr0f 8m16obhn --note base="the gate run, reused"

Reads each run from wandb, so a teammate's run needs no output folder, and writes
``results/health_seed<seed>.json``: for each variant where it ran, the 500-step health report checked
against the run's own, the tracked val MAE and curve, timings, and each extension encoder's gate. Health
only: one seed says nothing about whether a variant helps. Timings compare only between runs on one
machine, and the record says which do.
"""

import argparse
import json
import math
import statistics
import tempfile
from pathlib import Path

import torch

from diffusion.gate import flatten
from diffusion.run import ROOT, TRACKING, health_report
from diffusion.train import REGIMES

RESULTS = ROOT / "results"
STATUS = "health only, not an effect measurement"
LABELS = ("out_dir", "variant")     # name a run, not what it trains: left out of config_differences
VALIDATION_KEYS = ("validation.n_samples", "validation.batch_size", "protocol.eval_masker_seed",
                   "protocol.eval_sampling_seed", "protocol.eval_holdout_fraction")
# Each extension's toggle: its gate's name in model.pt and its field in the record.
GATES = {"use_mask_embedding": ("mask_encoder.gate", "mask_encoder_gate"),     # Ext 1, MissingnessEncoder
         "use_time_encoding": ("time_encoder.gate", "time_encoder_gate")}      # Ext 2, ContinuousTimeEncoding

def record_path(seed):
    """Where a seed's health record goes: ``results/health_seed<seed>.json``."""
    return RESULTS / f"health_seed{seed}.json"

def wandb_path(run):
    """``entity/project/id`` for a wandb path or a bare run id in the config's tracking project."""
    return run if "/" in run else f"{TRACKING['wandb_entity']}/{TRACKING['wandb_project']}/{run}"

def fetch(path):
    """A finished run's logged numbers from wandb, as the plain dict ``run_entry`` reads."""
    import wandb
    run = wandb.Api(timeout=60).run(path)
    weights = None
    if any(f.name == "model.pt" for f in run.files()):
        with tempfile.TemporaryDirectory() as tmp:
            run.file("model.pt").download(root=tmp)
            weights = torch.load(Path(tmp) / "model.pt", map_location="cpu", weights_only=True)
    return {"path": "/".join(run.path), "name": run.name, "state": run.state, "tags": list(run.tags),
            "config": dict(run.config), "summary": dict(run.summary._json_dict),
            "metadata": run.metadata or {}, "history": list(run.scan_history(page_size=10000)),
            "weights": weights}

def machine(metadata):
    """The hardware a run ran on, from wandb's metadata: the Apple chip, else the NVIDIA GPU."""
    apple = metadata.get("apple")
    if apple:
        return f"{apple['name']} ({apple['gpuCores']}-core GPU, {apple['memoryGb']} GB)"
    return metadata.get("gpu")

def summary_block(summary, name):
    """``summary[name]``, whether wandb kept the block nested or flattened it to ``name.key``."""
    if isinstance(summary.get(name), dict):
        return summary[name]
    prefix = f"{name}."
    return {key[len(prefix):]: value for key, value in summary.items() if key.startswith(prefix)}

def same(a, b):
    """Equal, with floats compared to 1e-12: wandb's summary can round a float's last digit."""
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-12)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b

def run_entry(run, note=None):
    """One run's part of the record; raises ``ValueError`` listing everything wrong with it."""
    config, summary = run["config"], run["summary"]
    rows = sorted(run["history"], key=lambda row: row["_step"])
    steps = [{"loss": row["train/loss"], "grad_norm": row["train/grad_norm"]}
             for row in rows if row.get("train/loss") is not None]
    epochs = [row for row in rows if row.get("epoch/seconds") is not None]
    scored = [row for row in epochs if row.get("val/mae") is not None]
    health = health_report(steps)

    problems = []
    if run["state"] != "finished":
        problems.append(f"state {run['state']!r}, not finished")
    if len(epochs) != config["train"]["epochs"]:
        problems.append(f"{len(epochs)} epochs logged, not the config's {config['train']['epochs']}")
    if not scored:
        problems.append("no validation pass logged")
    if not same(health, summary_block(summary, "health")):
        problems.append("the summary's health report is not what the logged steps give")
    if scored and not same(scored[-1]["val/mae"], summary.get("final_val_mae")):
        problems.append(f"summary final_val_mae {summary.get('final_val_mae')} is not the last val MAE "
                        f"logged, {scored[-1]['val/mae']}")
    encoders = [GATES[toggle] for toggle in GATES if config["model"].get(toggle, False)]
    gates = {field: None for _, field in encoders}
    weights = run.get("weights")
    if weights is not None:
        if not encoders:
            problems.append("weights given for a run without an encoder")
        for key, field in encoders:
            if key in weights:
                gates[field] = round(float(weights[key]), 4)
            else:
                problems.append(f"its weights have no {key}")
    if problems:
        raise ValueError(f"{run['path']} ({run['name']}): " + "; ".join(problems))

    seconds = [row["epoch/seconds"] for row in epochs]
    slowest = max(epochs, key=lambda row: row["epoch/seconds"])
    final = scored[-1]["val/mae"]
    bar = summary.get("forward_fill_val_mae")
    entry = {
        "run": run["name"],
        "wandb_run": run["path"],
        "tags": run["tags"],
        "commit": (run["metadata"].get("git") or {}).get("commit"),
        "device": config["device"],
        "machine": machine(run["metadata"]),
        **({"note": note} if note else {}),
        "health": health,
        "final_val_mae": final,
        "forward_fill_val_mae": bar,
        "below_forward_fill": None if bar is None else final < bar,
        "val_mae_by_epoch": {str(row["epoch"]): row["val/mae"] for row in scored},
        "train_seconds": round(sum(seconds), 1),
        "val_seconds": round(sum(row["val/seconds"] for row in scored), 1),
        "val_passes": len(scored),
        "epoch_seconds_median": round(statistics.median(seconds), 1),
        "slowest_epoch": {"epoch": slowest["epoch"], "seconds": slowest["epoch/seconds"]},
        **gates,
    }
    return entry

def timings(entries):
    """Whether the runs' timings compare: all on one machine, or which of them share one."""
    by_machine = {}
    for variant, entry in entries.items():
        by_machine.setdefault(entry["machine"], []).append(variant)
    if None in by_machine:
        return "unknown: a run's machine is not in its wandb metadata"
    if len(by_machine) == 1:
        return f"comparable: every run is on {next(iter(by_machine))}"
    shared = [f"{', '.join(variants[:-1])} and {variants[-1]} compare, on {name}"
              for name, variants in by_machine.items() if len(variants) > 1]
    return "; ".join(["not comparable across runs: they ran on different machines (each run's machine)", *shared])

def record(runs, notes=None, ticket="M5-3"):
    """The health record of ``runs`` (``fetch``'s dicts) at one seed; see the module docstring."""
    notes = notes or {}
    configs = {run["config"]["variant"]: run["config"] for run in runs}
    problems = []
    if len(configs) != len(runs):
        problems.append(f"two runs of one variant: {[run['config']['variant'] for run in runs]}")
    for key in ("seed", "regime"):
        if len({run["config"][key] for run in runs}) > 1:
            problems.append(f"runs at different {key}s: {[run['config'][key] for run in runs]}")
    flat = {variant: flatten({k: v for k, v in config.items() if k not in LABELS})
            for variant, config in configs.items()}
    for key in VALIDATION_KEYS:
        if len({repr(leaves.get(key)) for leaves in flat.values()}) > 1:
            problems.append(f"runs validated with different {key}: {[leaves.get(key) for leaves in flat.values()]}")
    regime = runs[0]["config"]["regime"]
    if regime not in REGIMES:
        problems.append(f"no validation holdout known for regime {regime!r}")
    unknown = set(notes) - set(configs)
    if unknown:
        problems.append(f"notes for variants not given: {sorted(unknown)}")
    if problems:
        raise ValueError("; ".join(problems))

    entries = {run["config"]["variant"]: run_entry(run, notes.get(run["config"]["variant"])) for run in runs}
    first = runs[0]["config"]
    keys = sorted(set().union(*flat.values()))
    return {
        "status": STATUS,
        "ticket": ticket,
        "seed": first["seed"],
        "regime": regime,
        "validation": {"split": "val", "holdout": REGIMES[regime]["holdout"],
                       "fraction": first["protocol"]["eval_holdout_fraction"],
                       "n_samples": first["validation"]["n_samples"],
                       "batch_size": first["validation"]["batch_size"]},
        "timings": timings(entries),
        "runs": entries,
        "config_differences": {key: {variant: leaves.get(key) for variant, leaves in flat.items()}
                               for key in keys if len({repr(leaves.get(key)) for leaves in flat.values()}) > 1},
    }

def pairs(items, flag):
    """``["variant=value", ...]`` from the command line as ``{variant: value}``."""
    out = {}
    for item in items:
        variant, sep, value = item.partition("=")
        if not sep or not value:
            raise SystemExit(f"{flag} wants VARIANT=VALUE, got {item!r}")
        out[variant] = value
    return out

def main(argv=None, fetch=fetch):
    """The command line: record single-seed health runs from wandb."""
    parser = argparse.ArgumentParser(description="Record single-seed health runs from wandb (M5-3).")
    parser.add_argument("runs", nargs="+", help="wandb run paths (entity/project/id) or bare ids in the tracking project")
    parser.add_argument("--weights", action="append", default=[], metavar="VARIANT=PATH",
                        help="a run's local model.pt, for its encoders' gates when the wandb run has none (repeatable)")
    parser.add_argument("--note", action="append", default=[], metavar="VARIANT=TEXT",
                        help="a line saying where a run comes from, e.g. base='the M4-1 gate run, reused' (repeatable)")
    parser.add_argument("--ticket", default="M5-3")
    parser.add_argument("--out", type=Path, help="record path (default results/health_seed<seed>.json)")
    args = parser.parse_args(argv)

    runs = [fetch(wandb_path(run)) for run in args.runs]
    weights = pairs(args.weights, "--weights")
    by_variant = {run["config"]["variant"]: run for run in runs}
    for variant, path in weights.items():
        if variant not in by_variant:
            raise SystemExit(f"--weights for {variant!r}, which is not among the runs given")
        by_variant[variant]["weights"] = torch.load(path, map_location="cpu", weights_only=True)
    result = record(runs, pairs(args.note, "--note"), args.ticket)
    out = args.out or record_path(result["seed"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {out}")
    return result

if __name__ == "__main__":
    main()
