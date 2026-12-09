"""The paired sweep's results store (M6-2): every run's test scores, kept only if the runs are paired.

    uv run python -m diffusion.results --tag sweep                       # writes results/sweep.json
    uv run python -m diffusion.results --tag dry-run --seeds 42 43       # writes results/dry-run.json

Reads every finished run with the tag from the config's ``tracking`` project on wandb, where
``diffusion.run`` streams each training run and ``diffusion.score`` adds each test scoring to the
run's summary (``random/0.1/test/mae``, ``.../rmse``, ``.../gpu``, the sampler's and holdout's
settings and the per-variable MAE), so runs trained in different Colab sessions are collected
without their output folders. Writes ``results/<tag>.json``:

- ``runs[regime][variant][seed]``: the run, its wandb path, commit and training GPU, and under
  ``scores`` the MAE, RMSE, scoring GPU and per-variable MAE of each holdout scored
  (``random/0.1``, ``block/0.1``, base's ``random/0.5`` and ``random/0.9`` once M7-1 scores
  them, and any other holdout ``diffusion.score`` knows). M7-2's table reads these;
- ``configs[regime]``: the config every run of the regime trained with, extension toggles aside;
- ``gpu``: the one GPU every run trained and was scored on (``protocol.paired_gpu``);
- ``unscored``: the runs still missing a 10% holdout, whose score is null meanwhile, so the store
  can be written while the sweep runs;
- ``missing``: the cells ``sweep.regimes`` plans at ``protocol.run_seeds`` (``--seeds`` for fewer:
  ``42 43`` for the dry run) with no finished run: one still training, one wandb lists as crashed
  or failed, or a seed the sweep never reached, so M7-2's table never drops a cell unnoticed.

The store is written only if the runs are paired (PROJECT_PLAN §3.3). Within a regime and seed,
every variant's pairing hashes (``diffusion.run``, ``summary.pairing``) must be equal: the batches
in their order, the train masks, the diffusion timesteps and noise, and the shared parts' starting
weights; and each encoder's starting weights must be equal in every variant that has it (Ext 1's in
ext1 and ext1+2, Ext 2's in ext2 and ext1+2). Every run of a regime must have the same config but
for the toggles (how a run is validated aside: it does not touch training) and come from the same
git commit, and every run must have trained, and every holdout been scored, on
``protocol.paired_gpu``, the same for all. Every scoring must have used the frozen sampler and
holdout of ``configs/config.yaml``, as the gate requires of its runs, and its ``protocol.tf32``,
which every run must have trained with too. Refused besides: two runs in
one cell, which wandb allows (a rerun gets the same name). Untag the one to leave out.
"""

import argparse
import json
import re
from pathlib import Path

import yaml

from diffusion.gate import TRACKING_ONLY, flatten
from diffusion.health import summary_block
from diffusion.run import CONFIG_PATH, ENCODERS, PAIRED_STREAMS, ROOT, TRACKING, VARIANTS
from diffusion.score import holdout_settings

RESULTS = ROOT / "results"
UNITS = "standardized (train-split z-scores)"
HEADLINE = ("random/0.1", "block/0.1")      # the two frozen holdouts every run is scored on (PROJECT_PLAN §3.1)
TOGGLES = tuple(VARIANTS["base"])           # the only config a seed's variants may differ in
LABELS = ("out_dir", "variant", "seed", "regime", "device", "gpu")     # which run, where: not what it trains
# <holdout>/<fraction>/test/<field>, as diffusion.score.attach_to_wandb writes them, for any holdout;
# a field with a dot is one key of a block: sampler.eval_n_samples, per_variable_mae.HR
SCORE_KEY = re.compile(r"([A-Za-z0-9_-]+)/([0-9.]+)/test/(.+)")
STREAMS = (*PAIRED_STREAMS, "init_shared")
KEPT = ("mae", "rmse", "gpu", "per_variable_mae")     # what the store keeps of a scoring; the settings are checked

def fetch(tag):
    """Every finished run tagged ``tag`` in the tracking project, as the plain dicts ``record`` reads."""
    import wandb
    runs = wandb.Api(timeout=60).runs(f"{TRACKING['wandb_entity']}/{TRACKING['wandb_project']}",
                                      filters={"tags": {"$in": [tag]}, "state": "finished"})
    return [{"path": "/".join(run.path), "name": run.name, "config": dict(run.config),
             "summary": dict(run.summary._json_dict), "metadata": run.metadata or {}} for run in runs]

def frozen_protocol(path=CONFIG_PATH):
    """The frozen ``protocol`` block every scoring is checked against (``configs/config.yaml``)."""
    return yaml.safe_load(Path(path).read_text())["protocol"]

def sweep_plan(path=CONFIG_PATH):
    """``{regime: [variant, ...]}``: the cells the sweep trains (``configs/config.yaml``'s ``sweep.regimes``)."""
    return yaml.safe_load(Path(path).read_text())["sweep"]["regimes"]

def frozen_sampler(protocol):
    """The sampler settings a protocol scoring records (``diffusion.score``: 100 draws, batch 16)."""
    return {key: protocol[key] for key in ("eval_sampling_seed", "eval_n_samples", "eval_batch_size")}

def scored_holdouts(summary):
    """``{"random/0.1": {"mae", "rmse", "gpu", "sampler", "holdout_settings", "per_variable_mae"}, ...}``:
    each test scoring ``diffusion.score`` added, with its blocks rebuilt from their flat keys."""
    found = {}
    for key, value in summary.items():
        match = SCORE_KEY.fullmatch(key)
        if match:
            holdout, fraction, field = match.groups()
            scores = found.setdefault(f"{holdout}/{fraction}", {})
            block, dot, name = field.partition(".")
            if dot:
                scores.setdefault(block, {})[name] = value
            else:
                scores[field] = value
    return found

def commit(run):
    """The git commit wandb recorded for ``run``; None if it recorded none."""
    return ((run.get("metadata") or {}).get("git") or {}).get("commit")

def shared_config(config):
    """What a run trained with, but for the toggles: equal across a regime's runs if they are paired."""
    config = {key: value for key, value in config.items() if key not in LABELS + TRACKING_ONLY}
    return {**config, "model": {key: value for key, value in config["model"].items() if key not in TOGGLES}}

def problems(runs, protocol=None):
    """Everything that unpairs ``runs`` or keeps one out of the store; empty if the store may be written.

    Scorings are checked against ``protocol`` (default: ``configs/config.yaml``'s, ``frozen_protocol``).
    """
    protocol = frozen_protocol() if protocol is None else protocol
    found = []
    cells, regimes, seeds = {}, {}, {}
    for run in runs:
        config = run["config"]
        cells.setdefault((config["regime"], config["variant"], config["seed"]), []).append(run["path"])
        regimes.setdefault(config["regime"], []).append(run)
        seeds.setdefault((config["regime"], config["seed"]), []).append(run)
    found += [f"two runs of {variant} in the {regime} regime at seed {seed}: {paths}"
              for (regime, variant, seed), paths in cells.items() if len(paths) > 1]

    gpus = {run["config"]["protocol"].get("paired_gpu") for run in runs}
    if None in gpus:
        found.append("protocol.paired_gpu is not set in every run's config: M6-2's timing test picks it")
    elif len(gpus) > 1:
        found.append(f"runs set to different GPUs: {sorted(gpus)}")
    else:
        [gpu] = gpus
        for run in runs:
            if run["summary"].get("gpu") != gpu:
                found.append(f"{run['name']} trained on {run['summary'].get('gpu')}, not a {gpu}")
            found += [f"{run['name']}'s {holdout} was scored on {scores.get('gpu')}, not a {gpu}"
                      for holdout, scores in scored_holdouts(run["summary"]).items() if scores.get("gpu") != gpu]

    sampler, tf32 = frozen_sampler(protocol), protocol.get("tf32", False)
    for run in runs:
        trained = run["config"]["protocol"].get("tf32", False)         # none: a config from before M6-2, float32
        if trained != tf32:
            found.append(f"{run['name']} trained with tf32 {trained}, not the protocol's {tf32}")
        for holdout, scores in scored_holdouts(run["summary"]).items():
            try:
                settings = holdout_settings(protocol, holdout.split("/")[0])
            except ValueError:
                found.append(f"{run['name']} was scored on {holdout}, a holdout diffusion.score does not know")
                continue
            if scores.get("sampler") != sampler:
                found.append(f"{run['name']}'s {holdout} was scored with sampler {scores.get('sampler')}, "
                             f"not the frozen {sampler}")
            if scores.get("holdout_settings") != settings:
                found.append(f"{run['name']}'s {holdout} was scored on holdout {scores.get('holdout_settings')}, "
                             f"not the frozen {settings}")
            if scores.get("tf32") != tf32:
                found.append(f"{run['name']}'s {holdout} was scored with tf32 {scores.get('tf32')}, "
                             f"not the protocol's {tf32}")

    for regime, group in regimes.items():
        configs = [flatten(shared_config(run["config"])) for run in group]
        keys = sorted(set().union(*configs))
        differ = [key for key in keys if len({repr(config.get(key)) for config in configs}) > 1]
        if differ:
            found.append(f"the {regime} regime's runs differ in more than their toggles: {differ}")
        commits = {}
        for run in group:
            commits.setdefault(commit(run), []).append(run["name"])
        if None in commits:
            found.append(f"no git commit was recorded for the {regime} regime's {sorted(commits.pop(None))}")
        if len(commits) > 1:
            found.append(f"the {regime} regime's runs come from different commits: {commits}")

    for (regime, seed), group in seeds.items():
        found += unpaired(regime, seed, {run["config"]["variant"]: summary_block(run["summary"], "pairing")
                                         for run in group})
    return found

def unpaired(regime, seed, hashes):
    """What unpairs a regime's variants at one seed, from ``hashes``, ``{variant: summary["pairing"]}``.

    Every stream and the shared starting weights must be equal in every variant, and each encoder's
    starting weights in every variant that has it. Also run by ``diffusion.sweep`` as each cell ends.
    """
    found = []
    for stream in STREAMS:
        values = {variant: pairing.get(stream) for variant, pairing in hashes.items()}
        if None in values.values() or len(set(values.values())) > 1:      # None: a run from before M6-2
            found.append(f"{stream} is missing or differs across the {regime} regime's variants "
                         f"at seed {seed}: {values}")
    for encoder in ENCODERS:
        key = f"init_{encoder}"
        have = {variant: pairing.get(key) for variant, pairing in hashes.items() if key in pairing}
        if len(set(have.values())) > 1:
            found.append(f"{encoder} starts from different weights across the {regime} regime's variants "
                         f"at seed {seed}: {have}")
    return found

def record(runs, tag, protocol=None, plan=None, seeds=None):
    """The store of ``runs`` (``fetch``'s dicts); raises ``ValueError`` listing what unpairs them.

    ``plan`` is the sweep's cells, ``{regime: [variant, ...]}`` (default: ``sweep_plan``'s), and
    ``seeds`` the seeds it trains them at (default: ``protocol.run_seeds``): ``missing`` lists every
    planned cell at them with no finished run, a seed with none at all too (review of #58).
    """
    protocol = frozen_protocol() if protocol is None else protocol
    plan = sweep_plan() if plan is None else plan
    seeds = protocol["run_seeds"] if seeds is None else seeds
    if not runs:
        raise ValueError(f"no finished run is tagged {tag!r}")
    found = problems(runs, protocol)
    if found:
        raise ValueError("; ".join(found))
    order = list(VARIANTS)
    runs = sorted(runs, key=lambda run: (run["config"]["regime"], order.index(run["config"]["variant"]),
                                         run["config"]["seed"]))
    store = {"tag": tag, "units": UNITS, "gpu": runs[0]["config"]["protocol"]["paired_gpu"],
             "configs": {}, "runs": {}, "unscored": [], "missing": []}
    for run in runs:
        config, scores = run["config"], scored_holdouts(run["summary"])
        store["configs"].setdefault(config["regime"], shared_config(config))
        store["runs"].setdefault(config["regime"], {}).setdefault(config["variant"], {})[str(config["seed"])] = {
            "run": run["name"],
            "wandb_run": run["path"],
            "commit": commit(run),
            "gpu": run["summary"]["gpu"],
            "scores": {holdout: None if holdout not in scores else {key: scores[holdout].get(key) for key in KEPT}
                       for holdout in sorted(set(HEADLINE) | set(scores))},
        }
        store["unscored"] += [f"{run['name']}: {holdout}" for holdout in HEADLINE if holdout not in scores]
    store["missing"] = [f"{variant}_{regime}_seed{seed}" for regime, variants in plan.items() for seed in seeds
                        for variant in variants if str(seed) not in store["runs"].get(regime, {}).get(variant, {})]
    return store

def main(argv=None, fetch=fetch):
    """The command line: collect the paired sweep's test scores from wandb, checked (M6-2)."""
    parser = argparse.ArgumentParser(description="Collect the paired sweep's test scores from wandb, checked (M6-2).")
    parser.add_argument("--tag", required=True, help="the runs' wandb tag, e.g. dry-run or sweep")
    parser.add_argument("--out", type=Path, help="store path (default results/<tag>.json)")
    parser.add_argument("--seeds", type=int, nargs="+",
                        help="the seeds the runs were planned at, for its missing runs (default protocol.run_seeds; "
                             "42 43 for the dry run)")
    args = parser.parse_args(argv)

    store = record(fetch(args.tag), args.tag, seeds=args.seeds)
    out = args.out or RESULTS / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(store, indent=1) + "\n")
    n_runs = sum(len(seeds) for variants in store["runs"].values() for seeds in variants.values())
    print(f"wrote {out}: {n_runs} paired runs on {store['gpu']}, {len(store['unscored'])} holdout(s) not scored yet, "
          f"{len(store['missing'])} planned run(s) missing")
    return store

if __name__ == "__main__":
    main()
