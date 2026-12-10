"""Studentized, patient-level split-conformal intervals around Ext 1+2's posterior (M9-3).

    uv run python -m diffusion.conformal outputs/sweep/ext1+2_random_seed4{2,3,4,5,6} \\
        outputs/ablation/d_model_128/ext1+2_random_seed4{2,3,4}

PROJECT_PLAN §4.3, with the choices settled in M9-3 (Dec 8):

- **Draws:** each run's ``posterior_test_<holdout>_0.1.npz`` from ``diffusion.posterior`` (K = 50
  draws, the frozen sampler): every held-out value's posterior mean mu and spread sigma.
- **Score:** s = |x - mu| / (sigma + eps), eps = 1e-6, a guard against dividing by 0 only
  (``eval.conformal``).
- **Patient level:** one score per patient, the ceil(0.9 m)-th smallest of its m held-out scores, so a
  covered patient has at least 90% of its held-out values inside mu +/- qhat (sigma + eps). The max
  over its values (every value inside) is calibrated and reported beside it. The one test patient with
  no held-out value is dropped: whether a patient has any depends on its mask alone, never on a value.
- **Split:** the scored test patients, 400 calibrating and the rest covered, over 1,000 random
  splits drawn from ``SPLIT_SEED``, the same splits for every run and holdout. Each holdout is
  calibrated on its own targets: random and block gaps are not exchangeable with each other.
- **Report:** patient-level coverage (the guarantee, target >= 90%), the max rule's, position-level
  coverage (secondary), mean interval width beside 2 x the RMSE of mu (§6's width target; also without
  the test patients whose record holds a known bad value, §3.5's second read, since a bad value hidden
  in a block window inflates the block holdout's RMSE several-fold, as seed 42 showed), each as
  the mean over splits with its 5th-95th percentiles; and patient coverage by missingness quartile.
  Beside them, a reference: the same recipe and splits with the plain score |x - mu| (sigma left
  out), whose width at the same guarantee shows what the spread buys (added Dec 8, before the
  results, after a 32-patient preview).
  A patient's missingness is the share of its 48 x 35 cells never recorded; the quartile cuts are
  fixed once on the scored test patients' masks. Each run's first split's qhat is kept as
  ``reference_split``, one concrete cutoff; M10-1's fan plots calibrate their own, with the plotted
  patients left out (``diffusion.fan_plot``).

Writes ``results/conformal.json`` (one entry per run and holdout) and ``results/conformal.md``
(per seed, then mean +/- SE over seeds, for each d_model and holdout). A posterior file is used only
if it was drawn from the run's ``model.pt``, on the frozen holdout, by the frozen sampler at K = 50.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from data.physionet import load_dataset
from diffusion.headline import bad_value_patients
from diffusion.posterior import N_DRAWS
from diffusion.run import CONFIG_PATH, DATASET_PATH
from diffusion.score import HOLDOUTS, holdout_masker, scores_name
from eval import masked_rmse
from eval.conformal import EPS, evaluate_split, patient_scores, studentized_scores

ALPHA = 0.10
LEVEL = 0.9
N_SPLITS = 1000
N_CAL = 400
N_GROUPS = 4
SPLIT_SEED = 7070           # frozen; distinct from 2012, 8080, 9090, 2021, 612 and the run seeds 42-46
OUT = Path(__file__).resolve().parents[1] / "results" / "conformal"
METRICS = ("patient_coverage", "patient_coverage_max", "position_coverage", "mean_width", "qhat", "qhat_max")

def missingness_groups(mask, scored, n_groups=N_GROUPS):
    """Each patient's missingness quartile (0..n_groups-1; -1 if not scored) and the cuts used.

    Missingness is the share of a patient's T x D cells never recorded. The cuts are the scored
    patients' quantiles, so they depend on the masks alone, never on a value.
    """
    missing = 1 - np.asarray(mask, dtype=np.float64).sum(axis=(1, 2)) / (mask.shape[1] * mask.shape[2])
    cuts = np.quantile(missing[scored], np.arange(1, n_groups) / n_groups)
    groups = np.digitize(missing, cuts)
    groups[~scored] = -1
    return groups, cuts

def splits(scored_idx, n_cal=N_CAL, n_splits=N_SPLITS, seed=SPLIT_SEED):
    """The ``n_splits`` (cal, test) index pairs: random permutations of the scored patients from ``seed``."""
    rng = np.random.default_rng(seed)
    for _ in range(n_splits):
        order = rng.permutation(scored_idx)
        yield order[:n_cal], order[n_cal:]

def summarize(values):
    """Mean and 5th/95th percentiles over splits, ignoring NaN (None if every split's value is NaN).

    The percentiles are split values themselves (inverted CDF, no interpolation), so an infinite
    cutoff (too few calibration patients) stays infinite rather than turning into inf - inf = NaN.
    """
    values = np.asarray(values, dtype=np.float64)
    if np.isnan(values).all():
        return {"mean": None, "p5": None, "p95": None}
    return {"mean": float(np.nanmean(values)), "p5": float(np.nanpercentile(values, 5, method="inverted_cdf")),
            "p95": float(np.nanpercentile(values, 95, method="inverted_cdf"))}

def load_posterior(run_dir, protocol, grid, holdout, fraction):
    """The run's posterior arrays and record, checked against its ``model.pt``, the frozen holdout and the
    frozen sampler at §4.3's K = 50 draws, so a quick pass with fewer draws is never read as the real one."""
    run_dir = Path(run_dir)
    name = scores_name("test", holdout, fraction)
    record = json.loads((run_dir / f"posterior_{name}.json").read_text())
    _, settings = holdout_masker(protocol, grid, holdout, fraction)
    if record["holdout_settings"] != settings:
        raise ValueError(f"{run_dir.name}'s {name} posterior was not drawn on the frozen {holdout} holdout")
    sampler = {"eval_sampling_seed": protocol["eval_sampling_seed"], "n_draws": N_DRAWS,
               "eval_batch_size": protocol["eval_batch_size"]}
    if record["sampler"] != sampler:
        raise ValueError(f"{run_dir.name}'s {name} posterior was not drawn by the frozen sampler at K = {N_DRAWS} "
                         f"draws: {record['sampler']}")
    if record["model_sha256"] != hashlib.sha256((run_dir / "model.pt").read_bytes()).hexdigest():
        raise ValueError(f"{run_dir.name}'s model.pt is not the weights its {name} posterior was drawn from")
    arrays = np.load(run_dir / f"posterior_{name}.npz")
    return arrays["mean"], arrays["std"], record

def conformal_run(run_dir, dataset, holdout="random", config_path=CONFIG_PATH, n_cal=N_CAL, n_splits=N_SPLITS,
                  seed=SPLIT_SEED, alpha=ALPHA, level=LEVEL, eps=EPS):
    """One run's conformal results under one holdout, over every split; returns the entry for the report."""
    run_dir = Path(run_dir)
    protocol = yaml.safe_load(Path(config_path).read_text())["protocol"]
    run_config = yaml.safe_load((run_dir / "config.yaml").read_text())
    grid = (run_config["data"]["n_timesteps"], run_config["data"]["n_features"])
    fraction = protocol["eval_holdout_fraction"]
    mean, std, record = load_posterior(run_dir, protocol, grid, holdout, fraction)

    idx = dataset["test_idx"]
    values, mask = dataset["values"][idx], dataset["mask"][idx]
    masker, _ = holdout_masker(protocol, grid, holdout, fraction)
    _, target = masker(mask, dataset["record_ids"][idx])
    target = target.astype(bool)
    if mean.shape != values.shape:
        raise ValueError(f"{run_dir.name}'s posterior has shape {mean.shape}, the test split {values.shape}")

    bad = bad_value_patients(dataset)                # (N_test,): a known bad value anywhere in the record
    clean = target & ~bad[:, None, None]
    scores = studentized_scores(values, mean, std, eps)
    rule = patient_scores(scores, target, rule="quantile", level=level)
    most = patient_scores(scores, target, rule="max")
    scored = ~np.isnan(rule)
    groups, cuts = missingness_groups(mask, scored)
    pairs = list(splits(np.flatnonzero(scored), n_cal, n_splits, seed))
    results = [evaluate_split(rule, most, scores, std, target, groups, cal, test, alpha=alpha, eps=eps,
                              n_groups=N_GROUPS) for cal, test in pairs]

    # The reference: the same patient-level recipe and splits with the plain score |x - mu|, sigma left
    # out (a spread of 1 everywhere, eps 0), so its width is 2 qhat for every value: what sigma buys
    ones = np.ones(std.shape)
    plain = studentized_scores(values, mean, ones, eps=0)
    plain_rule = patient_scores(plain, target, rule="quantile", level=level)
    plain_most = patient_scores(plain, target, rule="max")
    plain_results = [evaluate_split(plain_rule, plain_most, plain, ones, target, groups, cal, test, alpha=alpha,
                                    eps=0, n_groups=N_GROUPS) for cal, test in pairs]

    group_coverage = np.array([r["group_coverage"] for r in results], dtype=np.float64)       # (splits, groups)
    plain_groups = np.array([r["group_coverage"] for r in plain_results], dtype=np.float64)
    return {
        "run": run_dir.name,
        "variant": record["variant"],
        "seed": record["seed"],
        "d_model": record["d_model"],
        "holdout": holdout,
        "fraction": fraction,
        "units": "standardized (train-split z-scores)",
        "n_test_patients": int(len(idx)),
        "n_scored": int(scored.sum()),
        "n_cal": int(n_cal),
        "n_targets": int(target[scored].sum()),
        "settings": {"alpha": alpha, "level": level, "eps": eps, "n_splits": n_splits, "split_seed": seed},
        "rmse_of_mean": masked_rmse(mean, values, target),
        # §6's width target again without the test patients whose record holds a known bad value (§3.5's
        # second read, settled in M9-3 after seed 42's block RMSE came out at 3.3): the verdict stays on all
        "rmse_of_mean_without_bad_value_patients": (masked_rmse(mean, values, clean) if clean.any() else None),
        "n_bad_value_patients": int(bad.sum()),
        "missingness_cuts": [float(c) for c in cuts],
        "summary": {metric: summarize([r[metric] for r in results]) for metric in METRICS},
        "group_coverage": [summarize(group_coverage[:, g]) for g in range(N_GROUPS)],
        "plain_score": {"summary": {metric: summarize([r[metric] for r in plain_results]) for metric in METRICS},
                        "group_coverage": [summarize(plain_groups[:, g]) for g in range(N_GROUPS)]},
        "reference_split": {"qhat": results[0]["qhat"], "qhat_max": results[0]["qhat_max"]},
        "posterior": {key: record[key] for key in ("model_sha256", "gpu", "tf32", "sampler", "std_ddof")},
    }

def _pct(x):
    """A share as a percentage with one decimal; a dash for None or NaN."""
    return "–" if x is None or np.isnan(x) else f"{100 * x:.1f}%"

def _twice(rmse):
    """2 x an RMSE to 3 decimals; a dash for None (no held-out value left once bad-value patients are dropped)."""
    return "–" if rmse is None else f"{2 * rmse:.3f}"

def _group_mean(group_lists, g):
    """Mean over seeds of quartile ``g``'s coverage; None if no seed had a test patient in it."""
    means = [groups[g]["mean"] for groups in group_lists if groups[g]["mean"] is not None]
    return float(np.mean(means)) if means else None

def _mean_se(values):
    """Mean and standard error (ddof 1) over seeds; the SE is NaN for one seed."""
    values = np.asarray(values, dtype=np.float64)
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
    return values.mean(), se

def report(entries):
    """``results/conformal.md``: per seed, then mean +/- SE over seeds, for each d_model and holdout."""
    lines = ["# Conformal intervals (M9-3)", "",
             "Studentized, patient-level split conformal around Ext 1+2's posterior at 1 - alpha = 0.90 "
             "(PROJECT_PLAN §4.3; `diffusion.conformal`). Each cell is the mean over "
             f"{entries[0]['settings']['n_splits']:,} random splits of the {entries[0]['n_scored']} scored test "
             f"patients ({entries[0]['n_cal']} calibrating), with the 5th-95th percentiles over splits in "
             "brackets. **Patient coverage** is the guarantee: the share of test patients with at least 90% "
             "of their held-out values inside mu +/- qhat (sigma + eps). **All values** is the same with "
             "every value inside, calibrated on its own. **Position coverage** is the share of held-out "
             "values inside (secondary). **Width** is the mean full interval width, standardized units, "
             "beside 2 x the RMSE of mu, §6's width target, over all test patients and, after the slash, without "
             "the test patients whose record holds a known bad value (§3.5's second read; the target's verdict "
             "stays on all patients). **Plain width** is the reference: the same "
             "patient-level recipe and splits with the plain score |x - mu|, sigma left out, so every value "
             "gets the same width 2 qhat; set beside Width, it shows what using the posterior's spread buys "
             "(added Dec 8, after a 32-patient preview and before these results).", ""]
    width = lambda x: f"{x:.3f}"
    for d_model in sorted({e["d_model"] for e in entries}):
        for holdout in HOLDOUTS:
            rows = sorted((e for e in entries if e["d_model"] == d_model and e["holdout"] == holdout),
                          key=lambda e: e["seed"])
            if not rows:
                continue
            lines += [f"## d_model {d_model}, {holdout} holdout", "",
                      "| Seed | Patient coverage | All values | Position coverage | Width | Plain width | 2 x RMSE, all / without bad values | qhat |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            for e in rows:
                s, p = e["summary"], e["plain_score"]["summary"]
                cell = lambda d, m, f: f"{f(d[m]['mean'])} [{f(d[m]['p5'])}, {f(d[m]['p95'])}]"
                lines.append(f"| {e['seed']} | {cell(s, 'patient_coverage', _pct)} | "
                             f"{cell(s, 'patient_coverage_max', _pct)} | {cell(s, 'position_coverage', _pct)} | "
                             f"{cell(s, 'mean_width', width)} | {cell(p, 'mean_width', width)} | "
                             f"{2 * e['rmse_of_mean']:.3f} / {_twice(e['rmse_of_mean_without_bad_value_patients'])} | "
                             f"{cell(s, 'qhat', width)} |")
            if len(rows) > 1:
                stats = {m: _mean_se([e["summary"][m]["mean"] for e in rows]) for m in METRICS}
                plain_width = _mean_se([e["plain_score"]["summary"]["mean_width"]["mean"] for e in rows])
                rmse = _mean_se([2 * e["rmse_of_mean"] for e in rows])
                clean_rmses = [e["rmse_of_mean_without_bad_value_patients"] for e in rows]
                rmse_clean = _mean_se([2 * r for r in clean_rmses]) if None not in clean_rmses else None
                pct = lambda m: f"{_pct(stats[m][0])} ± {100 * stats[m][1]:.1f}"
                num = lambda pair: f"{pair[0]:.3f} ± {pair[1]:.3f}"
                lines.append(f"| **Mean ± SE** | {pct('patient_coverage')} | {pct('patient_coverage_max')} | "
                             f"{pct('position_coverage')} | {num(stats['mean_width'])} | {num(plain_width)} | "
                             f"{num(rmse)} / {num(rmse_clean) if rmse_clean else '–'} | {num(stats['qhat'])} |")
            cuts = ", ".join(_pct(c) for c in rows[0]["missingness_cuts"])
            quartiles = lambda group_lists: " | ".join(_pct(_group_mean(group_lists, g)) for g in range(N_GROUPS))
            lines += ["", f"Patient coverage by missingness quartile (cuts {cuts}), mean over seeds of each "
                          "seed's mean over splits:", "",
                      "| Score | Q1 (least missing) | Q2 | Q3 | Q4 (most missing) |", "| --- | --- | --- | --- | --- |",
                      f"| Studentized | {quartiles([e['group_coverage'] for e in rows])} |",
                      f"| Plain | {quartiles([e['plain_score']['group_coverage'] for e in rows])} |", ""]
    return "\n".join(lines) + "\n"

def main(argv=None):
    """The command line: studentized patient-level split-conformal intervals (M9-3)."""
    parser = argparse.ArgumentParser(description="Studentized patient-level split-conformal intervals (M9-3).")
    parser.add_argument("run_dirs", type=Path, nargs="+", help="run folders holding diffusion.posterior's files")
    parser.add_argument("--holdouts", nargs="+", choices=HOLDOUTS, default=["random", "block"])
    parser.add_argument("--out", type=Path, default=OUT, help="writes <out>.json and <out>.md")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--n-cal", type=int, default=N_CAL, help=f"calibration patients per split (default {N_CAL})")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS, help=f"random splits (default {N_SPLITS})")
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    entries = []
    for run_dir in args.run_dirs:
        for holdout in args.holdouts:
            entry = conformal_run(run_dir, dataset, holdout, config_path=args.config, n_cal=args.n_cal,
                                  n_splits=args.n_splits)
            s = entry["summary"]
            print(f"{entry['run']} {holdout}: patient coverage {_pct(s['patient_coverage']['mean'])}, "
                  f"position {_pct(s['position_coverage']['mean'])}, width {s['mean_width']['mean']:.3f}", flush=True)
            entries.append(entry)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(entries, indent=1) + "\n")
    args.out.with_suffix(".md").write_text(report(entries))
    print(f"wrote {args.out.with_suffix('.json')} and {args.out.with_suffix('.md')}")

if __name__ == "__main__":
    main()
