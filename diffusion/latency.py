"""M8-2: inference latency per variant, d_model and T, joined with each setting's test MAE.

    uv run python -m diffusion.latency measure      # on the GPU: results/latency.json (about 1.5 h on an A100)
    uv run python -m diffusion.latency table        # anywhere: results/latency.md, from latency.json + the MAE records
    uv run --group plots python -m diffusion.latency_plot      # results/latency.png and .pdf

**What is timed.** One batch of the frozen scoring pass, exactly as ``diffusion.score`` runs it:
``EvalSampler.batches`` on ``protocol.eval_batch_size`` (16) test patients, ``protocol.eval_n_samples``
(100) draws of T denoising steps each, with deterministic kernels and ``protocol.tf32``, the draws
copied back to the CPU. The unit reported is seconds per patient: a batch's seconds over its patients.

**Which settings** (``POINTS``): the four variants at the sweep's setting (d_model 64, T 50), and Ext 1+2,
the ablation's variant, at d_model 128 and 256 and at T 100 and 200 (M8-1's studies), 8 in all. Encoder
depth is left out: the encoders run once per batch, not once per denoising step (``CSDI_base.evaluate``),
so depth 1 and 3 scored in the same time as each other (``results/ablation.json``).

**The weights are untrained**, each model built from its config at seed ``MODEL_SEED``. How long a pass
takes depends on the model's shape (the operations it runs and their sizes), not on its weights' values,
so no trained run folder is needed. ``table`` checks this against the ablation's own scoring passes of
the trained models, timed on RunPod's A100 (``recorded``): measured on the same kind of machine, the two
should agree to within a few percent.

**The protocol**, so that the settings are compared fairly:

- all 8 models are timed in one session on one machine, since the same GPU model ran the same pass at
  different speeds on two machines (d_model 64: 2,343 s on Colab's G4, about 1,815 s on RunPod);
- ``torch.cuda.synchronize()`` before each clock reading (``time.perf_counter``), so the clock stops when
  the GPU has finished, not when the work was queued;
- ``warmup`` untimed rounds first (their seconds are kept apart in the record), each setting's first
  batch paying one-time costs: loading kernels, picking algorithms, reserving memory;
- then ``rounds`` timed rounds, each running every setting once, in an order shuffled per round from
  ``order_seed``, so a slow drift (heat, a neighbour on the host) falls on every setting alike. Round r
  gives every setting the same patients, the test split's batch r;
- the median of the rounds is reported, with its interquartile range;
- CPU threads are capped (``--max-threads``): torch sizes its thread pool from the host's CPUs (128 on a
  RunPod A100 host) rather than the pod's share (about 15), and contention for them slowed training
  4-fold in M8-1 (README, The ablation). Set ``OMP_NUM_THREADS`` and the like to 6, as M8-1's pods did.

The record is written after every round (``complete`` false until the last), so a lost session keeps
what it measured. A rerun starts again rather than resuming, since resuming would mix two sessions.

**MAE** (``rows``): test MAE at 10% on the random holdout, mean ± SE over seeds 42-44 for every point,
the ablation's seeds, so the same model has one value wherever it appears. The variants come from
``results/sweep.json``, d_model 128 and 256 from ``results/ablation.json``. The T points use the MAE
without the 12 test patients whose record holds a known bad value (``ablation.json``'s ``mae_without``,
planned before any M8 run), on all three T values: two impossible pH readings blow up T 100's and
T 200's MAE over all patients (README, The ablation: "Caveat: the T table").
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from data.physionet import load_dataset
from diffusion.ablation import SEEDS, study_config
from diffusion.run import CONFIG_PATH, DATASET_PATH, ROOT, gpu_name, pick_device, with_variant
from diffusion.score import holdout_masker
from diffusion.train import use_deterministic_kernels, use_tf32
from eval import EvalSampler
from models.build import build_model

RESULTS = ROOT / "results"
LATENCY = RESULTS / "latency.json"
SWEEP = RESULTS / "sweep.json"
ABLATION = RESULTS / "ablation.json"
TABLE = RESULTS / "latency.md"
MODEL_SEED = 42
TEST_PATIENTS = 800                 # the test split (data.physionet.make_split): a recorded pass's patients
HOLDOUT = "random/0.1"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

POINTS = {
    "base": {"variant": "base", "d_model": 64, "steps": 50},
    "ext1": {"variant": "ext1", "d_model": 64, "steps": 50},
    "ext2": {"variant": "ext2", "d_model": 64, "steps": 50},
    "ext1+2": {"variant": "ext1+2", "d_model": 64, "steps": 50},
    "ext1+2_d128": {"variant": "ext1+2", "d_model": 128, "steps": 50},
    "ext1+2_d256": {"variant": "ext1+2", "d_model": 256, "steps": 50},
    "ext1+2_T100": {"variant": "ext1+2", "d_model": 64, "steps": 100},
    "ext1+2_T200": {"variant": "ext1+2", "d_model": 64, "steps": 200},
}

# What the figure and table show, panel by panel: (panel, label, point, where its MAE comes from). The
# Ext 1+2 model at d_model 64 and T 50 appears in both panels, read over all patients in one and without
# the bad-value patients in the other.
ROWS = [
    ("size", "base", "base", ("sweep", "base")),
    ("size", "Ext 1", "ext1", ("sweep", "ext1")),
    ("size", "Ext 2", "ext2", ("sweep", "ext2")),
    ("size", "Ext 1+2", "ext1+2", ("sweep", "ext1+2")),
    ("size", "Ext 1+2, d_model 128", "ext1+2_d128", ("ablation", "d_model", 128, "mae")),
    ("size", "Ext 1+2, d_model 256", "ext1+2_d256", ("ablation", "d_model", 256, "mae")),
    ("steps", "Ext 1+2, T 50", "ext1+2", ("ablation", "steps", 50, "mae_without")),
    ("steps", "Ext 1+2, T 100", "ext1+2_T100", ("ablation", "steps", 100, "mae_without")),
    ("steps", "Ext 1+2, T 200", "ext1+2_T200", ("ablation", "steps", 200, "mae_without")),
]
READS = {"mae": "all 800 test patients", "mae_without": "without the 12 bad-value test patients"}

# The ablation's scoring passes of the trained models on RunPod's A100, for the cross-check: (study,
# values) whose ext1+2 random-regime runs have the point's shape. d_model 64 at the sweep's depth was not
# run there; encoder depths 1 and 3 have its shape but for the mask encoder, which runs once per batch.
RECORDED = {
    "ext1+2": ("encoder_layers", ("1", "3"), "encoder layers 1 and 3"),
    "ext1+2_d128": ("d_model", ("128",), "the same shape"),
    "ext1+2_d256": ("d_model", ("256",), "the same shape"),
    "ext1+2_T100": ("steps", ("100",), "the same shape"),
    "ext1+2_T200": ("steps", ("200",), "the same shape"),
}

def point_config(config, point):
    """A copy of ``config`` set to ``point``'s variant, d_model and T, as the sweep and the ablation set them."""
    config = study_config(with_variant(config, point["variant"]), "d_model", point["d_model"])
    return study_config(config, "steps", point["steps"])

def round_orders(names, rounds, seed):
    """For each round, every name once, in an order shuffled from ``seed``."""
    rng = random.Random(seed)
    orders = []
    for _ in range(rounds):
        order = list(names)
        rng.shuffle(order)
        orders.append(order)
    return orders

def synchronizer(device):
    """A function that waits until ``device`` has finished the work queued on it."""
    if str(device).startswith("cuda"):
        return torch.cuda.synchronize
    if str(device) == "mps":
        return torch.mps.synchronize
    return lambda: None

def time_batch(work, sync, clock=time.perf_counter):
    """Seconds ``work()`` takes, the device synchronized before each clock reading."""
    sync()
    started = clock()
    work()
    sync()
    return clock() - started

def summarize(seconds, batch_size):
    """The median of a setting's timed batches, its interquartile range and extremes, and seconds per patient."""
    q1, median, q3 = (float(np.percentile(seconds, q)) for q in (25, 50, 75))
    return {"median_batch_seconds": median, "q1": q1, "q3": q3, "min": float(min(seconds)),
            "max": float(max(seconds)), "seconds_per_patient": median / batch_size,
            "iqr_per_patient": [q1 / batch_size, q3 / batch_size]}

def git_state():
    """The checked-out commit, and whether tracked files differ from it (None for either outside git)."""
    def git(*args):
        """One git command's output in the repo, or None if git fails."""
        found = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return found.stdout.strip() if found.returncode == 0 else None
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": None if status is None else bool(status)}

def machine(device, tf32):
    """What the timing ran on: device, GPU, torch and CUDA versions, threads, CPUs, TF32."""
    try:
        usable = len(os.sched_getaffinity(0))
    except AttributeError:                      # macOS has no affinity call
        usable = None
    return {"device": str(device), "gpu": gpu_name(device), "torch": torch.__version__, "cuda": torch.version.cuda,
            "torch_threads": torch.get_num_threads(), "thread_variables": {v: os.environ.get(v) for v in THREAD_VARIABLES},
            "host_cpus": os.cpu_count(), "usable_cpus": usable, "tf32": tf32, "deterministic_kernels": True}

def measure(config, dataset, device, points=POINTS, rounds=10, warmup=1, order_seed=0, n_samples=None,
            batch_size=None, path=None, max_threads=16, log=print, clock=time.perf_counter):
    """Time one scoring batch of every setting in ``points``, ``warmup`` untimed rounds then ``rounds`` timed
    ones (see the module docstring); returns the record, written to ``path`` after every round if given.

    ``n_samples`` and ``batch_size`` default to the frozen protocol's; set them only for a quick check."""
    if torch.get_num_threads() > max_threads:
        raise RuntimeError(f"torch uses {torch.get_num_threads()} CPU threads, more than {max_threads}: set "
                           f"{', '.join(THREAD_VARIABLES)} (6 on a RunPod A100 pod) before starting")
    use_deterministic_kernels()                     # as diffusion.score: before any CUDA work
    protocol = config["protocol"]
    tf32 = protocol.get("tf32", False)
    use_tf32(tf32)
    n_samples = protocol["eval_n_samples"] if n_samples is None else n_samples
    batch_size = protocol["eval_batch_size"] if batch_size is None else batch_size
    sampler = EvalSampler(protocol["eval_sampling_seed"], n_samples, batch_size)

    grid = (config["data"]["n_timesteps"], config["data"]["n_features"])
    masker, _ = holdout_masker(protocol, grid, "random", protocol["eval_holdout_fraction"])
    idx = dataset["test_idx"]
    values, mask = dataset["values"][idx], dataset["mask"][idx]
    cond, _ = masker(mask, dataset["record_ids"][idx])
    n_batches = len(idx) // batch_size

    models, weights = {}, {}
    for name, point in points.items():
        torch.manual_seed(MODEL_SEED)
        models[name] = build_model(point_config(config, point), device)
        weights[name] = sum(p.numel() for p in models[name].parameters())
    sync = synchronizer(device)

    def timed(name, batch):
        """Time one scoring batch of setting ``name``: the batch's seconds."""
        rows = slice(batch * batch_size, (batch + 1) * batch_size)
        def work():
            """One frozen scoring batch, its draws brought back to the CPU."""
            for _ in sampler.batches(models[name], values[rows], mask[rows], cond[rows]):
                pass                                # one batch: draws back on the CPU, the model handed back
        return time_batch(work, sync, clock)

    record = {"note": "seconds of one frozen scoring batch per setting, untrained weights (diffusion.latency)",
              "units": "seconds", "machine": machine(device, tf32), **git_state(),
              "protocol": {"n_samples": n_samples, "batch_size": batch_size, "eval_sampling_seed": sampler.seed,
                           "warmup_rounds": warmup, "rounds": rounds, "order_seed": order_seed,
                           "model_seed": MODEL_SEED, "batches": f"test split batch r in round r, mod {n_batches}"},
              "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "finished": None,
              "complete": False, "orders": [], "points": {}}
    for name, point in points.items():
        record["points"][name] = {**point, "weights": weights[name], "warmup_seconds": [], "seconds": []}

    def save():
        """Write the record so far to ``path`` (none if ``path`` is None)."""
        if path is not None:
            Path(path).write_text(json.dumps(record, indent=1) + "\n")

    for _ in range(warmup):
        for name in points:
            record["points"][name]["warmup_seconds"].append(timed(name, 0))
    log(f"warm-up done ({warmup} round(s)), timing {rounds} round(s) of {len(points)} settings")
    for r, order in enumerate(round_orders(points, rounds, order_seed)):
        for name in order:
            record["points"][name]["seconds"].append(timed(name, r % n_batches))
        record["orders"].append(order)
        save()
        log(f"round {r + 1}/{rounds}: " + ", ".join(f"{n} {record['points'][n]['seconds'][-1]:.2f}s" for n in order))
    for name in points:
        record["points"][name].update(summarize(record["points"][name]["seconds"], batch_size))
    record["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record["complete"] = True
    save()
    return record

def mean_se(values):
    """Mean, standard error (ddof 1) and count over seeds."""
    values = list(values)
    return {"mean": statistics.mean(values), "se": statistics.stdev(values) / len(values) ** 0.5, "n_seeds": len(values)}

def mae_of(source, sweep, ablation, seeds=SEEDS):
    """``{"mean", "se", "n_seeds", "read"}`` for one of ``ROWS``' sources."""
    if source[0] == "sweep":
        runs = sweep["runs"]["random"][source[1]]
        return {**mean_se(runs[str(seed)]["scores"][HOLDOUT]["mae"] for seed in seeds), "read": "mae"}
    _, study, value, read = source
    cell = ablation["studies"][study]["cells"]["random"]["ext1+2"][HOLDOUT][str(value)]
    if cell[read]["n_seeds"] != len(seeds):
        raise ValueError(f"the ablation's {study} {value} has {cell[read]['n_seeds']} seeds, not {len(seeds)}")
    return {**cell[read], "read": read}

def recorded_per_patient(point, ablation):
    """The ablation's recorded scoring seconds per patient for ``point``'s shape on RunPod, or None."""
    if point not in RECORDED:
        return None, None
    study, values, source = RECORDED[point]
    passes = [run["seconds"]["scoring"][HOLDOUT]
              for value in values for run in ablation["runs"][study][value]["random"]["ext1+2"].values()]
    return statistics.mean(passes) / TEST_PATIENTS, source

def rows(latency, sweep, ablation):
    """Every row of the table and figure: its latency, its MAE and the recorded cross-check."""
    if not latency.get("complete"):
        raise ValueError("the latency record is not complete: its session stopped before the last round")
    points = latency["points"]
    found = []
    for panel, label, point, source in ROWS:
        timing = points[point]
        recorded, recorded_source = recorded_per_patient(point, ablation)
        found.append({"panel": panel, "label": label, "point": point, "variant": timing["variant"],
                      "d_model": timing["d_model"], "steps": timing["steps"],
                      "seconds_per_patient": timing["seconds_per_patient"], "iqr_per_patient": timing["iqr_per_patient"],
                      "times_base": timing["seconds_per_patient"] / points["base"]["seconds_per_patient"],
                      "mae": mae_of(source, sweep, ablation),
                      "recorded_per_patient": recorded, "recorded_source": recorded_source,
                      "measured_over_recorded": None if recorded is None else timing["seconds_per_patient"] / recorded})
    return found

def markdown(latency, found):
    """``results/latency.md``: the latency and test-MAE table with how it was measured."""
    m, p = latency["machine"], latency["protocol"]
    lines = ["# Inference latency and test MAE (M8-2)", "",
             "Generated by `uv run python -m diffusion.latency table` from `results/latency.json`, "
             "`results/sweep.json` and `results/ablation.json`; do not edit by hand.", "",
             f"**Latency:** seconds per patient for one frozen scoring batch ({p['batch_size']} test patients, "
             f"{p['n_samples']} draws of T denoising steps each), the median of {p['rounds']} timed rounds after "
             f"{p['warmup_rounds']} untimed warm-up round(s), every setting once a round in a shuffled order, all in one "
             f"session on {m['gpu'] or m['device']} (torch {m['torch']}, TF32 {'on' if m['tf32'] else 'off'}, "
             f"{m['torch_threads']} CPU threads), commit {str(latency.get('commit'))[:7]}. The weights are untrained: "
             "speed depends on a model's shape, not its weights' values.", "",
             "**MAE:** test MAE at 10% on the random holdout (standardized), mean ± SE over seeds 42–44.", ""]
    titles = {"size": "## Model size: the variants and d_model (MAE over all 800 test patients)",
              "steps": "## Diffusion steps T, Ext 1+2 at d_model 64 (MAE without the 12 bad-value test patients)"}
    for panel in ("size", "steps"):
        lines += [titles[panel], "",
                  "| Setting | d_model | T | Seconds per patient (IQR) | × base | Test MAE ± SE |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for row in (r for r in found if r["panel"] == panel):
            q1, q3 = row["iqr_per_patient"]
            lines.append(f"| {row['label']} | {row['d_model']} | {row['steps']} | {row['seconds_per_patient']:.3f} "
                         f"({q1:.3f}–{q3:.3f}) | {row['times_base']:.2f} | "
                         f"{row['mae']['mean']:.4f} ± {row['mae']['se']:.4f} |")
        lines.append("")
    lines += ["## Cross-check against the ablation's recorded passes", "",
              "Each recorded value is a full scoring pass of the trained models, at seeds 42–44, on RunPod's "
              "A100 (`results/ablation.json`), over 800 patients. Measured on the same kind of machine with untrained "
              "weights, the ratio should be close to 1.", "",
              "| Setting | Measured s per patient | Recorded s per patient | Measured / recorded | Recorded from |",
              "| --- | --- | --- | --- | --- |"]
    seen = set()
    for row in found:
        if row["recorded_per_patient"] is None or row["point"] in seen:
            continue
        seen.add(row["point"])
        lines.append(f"| {row['label'].replace(', T 50', '')} | {row['seconds_per_patient']:.3f} | "
                     f"{row['recorded_per_patient']:.3f} | {row['measured_over_recorded']:.3f} | {row['recorded_source']} |")
    return "\n".join(lines) + "\n"

def main(argv=None):
    """The command line: inference latency per variant, d_model and T (M8-2)."""
    parser = argparse.ArgumentParser(description="Inference latency per variant, d_model and T (M8-2).")
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("measure", help="time every setting on this GPU (about 1.5 h on an A100)")
    m.add_argument("--rounds", type=int, default=10, help="timed rounds (default 10)")
    m.add_argument("--warmup", type=int, default=1, help="untimed warm-up rounds first (default 1)")
    m.add_argument("--order-seed", type=int, default=0, help="seeds each round's shuffled order")
    m.add_argument("--out", type=Path, default=LATENCY, help="where to write the record")
    m.add_argument("--overwrite", action="store_true", help="replace a record already at --out")
    m.add_argument("--max-threads", type=int, default=16, help="refuse to start with more torch CPU threads")
    m.add_argument("--config", type=Path, default=CONFIG_PATH)
    m.add_argument("--dataset", type=Path, default=DATASET_PATH)
    m.add_argument("--device", default="auto")
    m.add_argument("--any-device", action="store_true", help="allow a device other than CUDA (slow; for a check)")
    t = commands.add_parser("table", help="write results/latency.md from the record and the MAE records")
    t.add_argument("--latency", type=Path, default=LATENCY)
    t.add_argument("--sweep", type=Path, default=SWEEP)
    t.add_argument("--ablation", type=Path, default=ABLATION)
    t.add_argument("--out", type=Path, default=TABLE)
    args = parser.parse_args(argv)

    if args.command == "measure":
        device = pick_device(args.device)
        if not str(device).startswith("cuda") and not args.any_device:
            raise SystemExit(f"no CUDA GPU here ({device}): latency is measured on the GPU (--any-device to check anyway)")
        if args.out.exists() and not args.overwrite:
            raise SystemExit(f"{args.out} exists: --overwrite to replace it")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        config = yaml.safe_load(args.config.read_text())
        print(f"timing {len(POINTS)} settings on {gpu_name(device) or device} -> {args.out}", flush=True)
        measure(config, load_dataset(args.dataset), device, rounds=args.rounds, warmup=args.warmup,
                order_seed=args.order_seed, path=args.out, max_threads=args.max_threads,
                log=lambda line: print(line, flush=True))
        print(f"wrote {args.out}", flush=True)
    else:
        found = rows(*(json.loads(path.read_text()) for path in (args.latency, args.sweep, args.ablation)))
        args.out.write_text(markdown(json.loads(args.latency.read_text()), found))
        print(f"wrote {args.out}")

if __name__ == "__main__":
    main()
