"""The per-variable analysis (M9-2): each of the 35 variables' paired Δ, the top and bottom improvers, and
whether Ext 2's gains concentrate on high-autocorrelation variables.

    uv run python -m diffusion.per_variable                    # writes results/per_variable.json and .md
    uv run python -m diffusion.per_variable --skip-post-hoc    # without the sweep's medians: no post-hoc column
    uv run --group plots python -m diffusion.per_variable_plot # the figures

Reads each run's per-variable test MAE at 10% (random regime, random holdout) from the results store
(``results/sweep.json``), in standardized units, and the dataset, for each variable's scaling, its
held-out count and its autocorrelation. The paired statistics and the verdict are ``diffusion.headline``'s
(PROJECT_PLAN §3.3, §3.5): a Δ is taken seed by seed, its SE is over seeds 42-46, "SE-separated" means
Δ ± SE clears 0, and the 95% CI uses t at 4 df.

- **Contrasts.** The best variant against base (``Ext 1+2 − base``; PROJECT_PLAN §3.5: "lowest mean test
  MAE, not separated from base"), and Ext 2's effect, alone (``Ext 2 − base``) and beside Ext 1
  (``Ext 1+2 − Ext 1``).
- **Relative Δ** is the Δ over the subtracted variant's mean MAE for that variable. The top and bottom
  improvers are ranked by it, since a variable's MAE in standardized units ranges over tenfold and an
  absolute Δ would rank the badly imputed variables first. Each comes with its SE, its CI and its number
  of held-out values; fewer than ``FEW_TARGETS`` is flagged, as is every variable in ``UNTRUSTED``.
- **Chance.** With no true effect, a Δ clears ±1 SE at 4 df 37% of the time, so about 13 of 35 would
  separate by chance. The record counts how many did, and nothing corrects for the 35 comparisons.
- **The split** between separated gains and harms (exploratory, chosen after the rankings were seen) is
  tested at the level of seeds, not variables: every variable's Δ comes from the same 5 pairs of runs,
  so the 35 move together seed by seed and are not independent coin flips. The p-value flips the sign
  of whole seeds' Δs, over all 2^5 = 32 patterns, and counts the patterns whose |gains − harms| is at
  least the one observed. Flipping every seed swaps gains and harms, so 5 seeds cannot give less than
  2/32 = 0.0625.
- **Autocorrelation** of a variable is the correlation of its standardized values one hour apart, over
  every pair of consecutive hours both observed in a training patient, with the known bad values left
  out. Only variables charted often enough to give ``MIN_PAIRS`` such pairs get one: the vitals and the
  blood gases. The labs, charted every 7-18 hours, have too few hourly pairs (at most 344) to measure it
  at the lag Ext 2's staleness works on, and a correlation over successive values at any gap would rank
  them highest only because their variance is mostly between patients. That pooled correlation still
  counts some between-patient variance (a patient whose HR sits high all stay gives high pairs), so a
  within-patient version, each patient's mean over its observed values removed first, is kept beside it.
- **The hypothesis** (PROJECT_PLAN §4.2): Ext 2's gains concentrate on high-autocorrelation variables,
  HR and SysABP named. Two checks: the named variables' Δs, and the Spearman rank correlation between
  autocorrelation and relative Δ over the variables that have one, without ``UNTRUSTED``, with a
  permutation p-value. Under the hypothesis it is negative (higher autocorrelation, larger gain). The
  same ρ against the within-patient autocorrelation is a robustness check.
- **Post-hoc** (PROJECT_PLAN §3.5): each Δ again without the 12 test patients whose record holds a known
  bad value (``diffusion.headline.bad_value_patients``). It needs each random-regime run's
  ``median_test_random_0.1.npy`` in ``--sweep-dir`` (``outputs/sweep``, from Drive), each checked to give
  the store's MAE. The cut was fixed on Nov 25, after the sweep's pooled results were seen, so it is
  post-hoc for these contrasts, as in ``diffusion.headline``, and changes no verdict.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import yaml

from data.physionet import known_bad_values, load_dataset
from diffusion.headline import bad_value_patients, contrast_name, contrast_values, difference, paired, signed
from diffusion.results import RESULTS, UNITS
from diffusion.run import CONFIG_PATH, DATASET_PATH, OUTPUTS
from diffusion.score import holdout_masker
from eval import masked_mae, per_variable_mae

REGIME, HOLDOUT = "random", "random/0.1"
BEST = "ext1+2"                             # PROJECT_PLAN §3.5: lowest mean test MAE, not separated from base
CONTRASTS = {"best": difference(BEST, "base"), "ext2": difference("ext2", "base"),
             "ext2_beside_ext1": difference("ext1+2", "ext1")}
# Per-variable MAE not to trust (README, Dataset): known bad values widen pH's and Temp's scaling and can
# dominate their MAE; PaCO2 and PaO2 are exposed to a visible bad pH at the same hour.
UNTRUSTED = ("pH", "Temp", "PaCO2", "PaO2")
NAMED = ("HR", "SysABP")                    # §4.2's high-autocorrelation variables (SysABP for SpO2)
FEW_TARGETS = 30
MIN_PAIRS = 1000
TOP = 5
PERMUTATIONS = 100_000
PERMUTATION_SEED = 9                        # the p-value's own stream; not a protocol seed
NULL_SEPARATION = 0.374                     # P(|T| > 1), T Student's t at 4 df (diffusion.headline)

def autocorrelation(dataset):
    """``{variable: {"lag1": r or None, "lag1_within": r or None, "pairs": n, "observed": rate,
    "median_gap_hours": h}}`` on the train split. ``lag1_within`` removes each patient's own mean first."""
    rows = dataset["train_idx"]
    values = dataset["values"][rows].astype(np.float64)
    seen = (dataset["mask"][rows] == 1) & ~known_bad_values(dataset)[rows]
    # each patient's mean over its observed (not bad) values, (N, D); 0 where it has none
    own_mean = (values * seen).sum(axis=1) / np.maximum(seen.sum(axis=1), 1)
    within = values - own_mean[:, None, :]
    found = {}
    for j, variable in enumerate(str(f) for f in dataset["features"]):
        both = seen[:, :-1, j] & seen[:, 1:, j]
        pairs = int(both.sum())
        r, r_within = None, None
        if pairs >= MIN_PAIRS:
            r = float(np.corrcoef(values[:, :-1, j][both], values[:, 1:, j][both])[0, 1])
            r_within = float(np.corrcoef(within[:, :-1, j][both], within[:, 1:, j][both])[0, 1])
        gaps = np.concatenate([np.diff(np.flatnonzero(patient)) for patient in seen[:, :, j]] or [np.array([])])
        found[variable] = {"lag1": r, "lag1_within": r_within, "pairs": pairs, "observed": float(seen[:, :, j].mean()),
                           "median_gap_hours": float(np.median(gaps)) if len(gaps) else None}
    return found

def ranks(x):
    """Ranks of ``x`` from 1, ties given their mean rank."""
    x = np.asarray(x, dtype=np.float64)
    order = x.argsort(kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for value in np.unique(x):
        tied = x == value
        r[tied] = r[tied].mean()
    return r

def spearman(x, y, permutations=PERMUTATIONS, seed=PERMUTATION_SEED):
    """Spearman's ρ of ``x`` and ``y`` and its two-sided permutation p-value, with the permutations' count
    and seed, so the record says how its p-value was drawn."""
    rx, ry = ranks(x), ranks(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    generator = np.random.default_rng(seed)
    shuffled = np.array([np.corrcoef(rx, generator.permutation(ry))[0, 1] for _ in range(permutations)])
    return {"rho": rho, "p": float((np.sum(np.abs(shuffled) >= abs(rho) - 1e-12) + 1) / (permutations + 1)),
            "n": len(rx), "permutations": permutations, "seed": seed}

def separated_split(deltas):
    """``(gains, harms)``: how many columns of ``deltas`` (seeds × variables) clear ±1 SE, by sign."""
    mean = deltas.mean(axis=0)
    se = deltas.std(axis=0, ddof=1) / np.sqrt(len(deltas))
    separated = np.abs(mean) > se
    return int((separated & (mean < 0)).sum()), int((separated & (mean > 0)).sum())

def seed_flip_test(per_seed):
    """Two-sided p-value of the gains-vs-harms split, flipping whole seeds' signs.

    ``per_seed`` is each variable's ``{seed: Δ}``. Every variable's Δ comes from the same runs, so a seed
    whose extension run happened to do well tilts every variable at once; flipping a seed's sign for all
    variables together keeps that shared noise, where a binomial test over variables would treat them as
    independent. Exact over all 2^n sign patterns; flipping every seed gives the same |gains − harms|, so
    the smallest possible p is 2 / 2^n.
    """
    seeds = sorted(per_seed[0], key=int)
    deltas = np.array([[row[seed] for seed in seeds] for row in per_seed]).T     # (seeds, variables)
    gains, harms = separated_split(deltas)
    hits = sum(abs(np.subtract(*separated_split(deltas * np.array(signs)[:, None]))) >= abs(gains - harms)
               for signs in itertools.product((1, -1), repeat=len(seeds)))
    patterns = 2 ** len(seeds)
    return {"p": float(hits / patterns), "patterns": patterns, "smallest_p": 2 / patterns, "gains": gains, "harms": harms}

def held_out_counts(dataset, protocol):
    """Each variable's number of held-out test values under the frozen 10% random holdout."""
    idx = dataset["test_idx"]
    masker, _ = holdout_masker(protocol, dataset["values"].shape[1:], "random", 0.1)
    _, target = masker(dataset["mask"][idx], dataset["record_ids"][idx])
    return dict(zip((str(f) for f in dataset["features"]), target.sum(axis=(0, 1)).astype(int).tolist()))

def without_bad_value_patients(store, sweep_dir, dataset, protocol):
    """The store's random-regime per-variable MAEs again without the 12 patients (post-hoc, §3.5)."""
    idx = dataset["test_idx"]
    values, mask = dataset["values"][idx], dataset["mask"][idx]
    masker, _ = holdout_masker(protocol, values.shape[1:], "random", 0.1)
    _, target = masker(mask, dataset["record_ids"][idx])
    kept = target * ~bad_value_patients(dataset)[:, None, None]
    clean, problems = {"runs": {REGIME: {}}}, []
    for variant, runs in store["runs"][REGIME].items():
        for seed, run in runs.items():
            path = Path(sweep_dir) / run["run"] / "median_test_random_0.1.npy"
            if not path.exists():
                problems.append(f"{path} is missing: copy it from the sweep's Drive folder")
                continue
            median = np.load(path)
            if masked_mae(median, values, target) != run["scores"][HOLDOUT]["mae"]:
                problems.append(f"{path} does not give the store's MAE")
                continue
            per_variable = per_variable_mae(median, values, kept)
            clean["runs"][REGIME].setdefault(variant, {})[seed] = {"run": run["run"], "scores": {HOLDOUT: {
                "per_variable_mae": {str(f): float(m) for f, m in zip(dataset["features"], per_variable)}}}}
    if problems:
        raise ValueError("; ".join(problems))
    return clean

def variable_row(store, variable, std, clean=None):
    """One variable's MAEs and its three contrasts."""
    def mae(variant):
        """One variant's MAE on this variable: standardized and raw means over seeds, and the SE."""
        found = contrast_values(store, REGIME, HOLDOUT, {variant: 1}, variable)
        values = list(found.values())
        return {"standardized": float(np.mean(values)), "raw": float(np.mean(values) * std),
                "se_standardized": float(np.std(values, ddof=1) / np.sqrt(len(values)))}

    maes = {variant: mae(variant) for variant in ("base", "ext1", "ext2", BEST)}
    row = {"mae": maes, "contrasts": {}}
    for key, weights in CONTRASTS.items():
        delta = paired(contrast_values(store, REGIME, HOLDOUT, weights, variable))
        reference = maes[next(v for v, w in weights.items() if w == -1)]["standardized"]
        entry = {"name": contrast_name(weights), "delta": delta["mean"], "se": delta["se"], "ci95": delta["ci95"],
                 "per_seed": delta["per_seed"], "reference_mae": reference, "relative": delta["mean"] / reference,
                 "relative_se": delta["se"] / reference, "raw": delta["mean"] * std,
                 "se_separated": abs(delta["mean"]) > delta["se"],
                 "ci_excludes_0": delta["ci95"][0] > 0 or delta["ci95"][1] < 0}
        if clean is not None:
            values = contrast_values(clean, REGIME, HOLDOUT, weights, variable)
            if any(np.isnan(v) for v in values.values()):      # every held-out value was a left-out patient's
                entry["without_bad_value_patients"] = None
            else:
                without = paired(values)
                entry["without_bad_value_patients"] = {"delta": without["mean"], "se": without["se"],
                                                       "ci95": without["ci95"]}
        row["contrasts"][key] = entry
    return row

def per_variable(store, dataset, protocol, clean=None):
    """The whole record: every variable's row, the rankings, the chance count, and the hypothesis checks."""
    features = [str(f) for f in dataset["features"]]
    targets, ac = held_out_counts(dataset, protocol), autocorrelation(dataset)
    variables = {}
    for j, variable in enumerate(features):
        row = variable_row(store, variable, float(dataset["std"][j]), clean)
        flags = (["untrusted"] if variable in UNTRUSTED else []) + (["few targets"] if targets[variable] < FEW_TARGETS else [])
        variables[variable] = {**row, "held_out": targets[variable], "autocorrelation": ac[variable], "flags": flags}

    def ranked(key):
        """The top and bottom variables by relative Δ for contrast ``key``."""
        order = sorted(features, key=lambda v: variables[v]["contrasts"][key]["relative"])
        return {"improvers": order[:TOP], "worst": order[::-1][:TOP]}

    def tally(key):
        """Contrast ``key``'s count of SE-separated gains and harms, against chance, with the seed-flip
        test.
        """
        rows = [variables[v]["contrasts"][key] for v in features]
        gains = sum(r["se_separated"] and r["delta"] < 0 for r in rows)
        harms = sum(r["se_separated"] and r["delta"] > 0 for r in rows)
        flip = seed_flip_test([r["per_seed"] for r in rows])
        return {"gains": gains, "harms": harms,
                "expected_by_chance": round(NULL_SEPARATION * len(rows), 1), "of": len(rows),
                "ci_excludes_0": sum(r["ci_excludes_0"] for r in rows),
                "negative": sum(r["delta"] < 0 for r in rows),
                # exploratory, chosen after the rankings were seen: is the split uneven beyond what the
                # seeds' shared noise gives? Flips whole seeds, since the variables are not independent.
                "split_test": {"note": "exploratory: chosen after the rankings were seen",
                               "p": flip["p"], "patterns": flip["patterns"], "smallest_p": flip["smallest_p"]}}

    measured = [v for v in features if ac[v]["lag1"] is not None and v not in UNTRUSTED]
    hypothesis = {
        "named": {v: variables[v]["contrasts"]["ext2"] for v in NAMED},
        "variables": measured,
        "spearman": {key: spearman([ac[v]["lag1"] for v in measured],
                                   [variables[v]["contrasts"][key]["relative"] for v in measured])
                     for key in ("ext2", "ext2_beside_ext1")},
        # robustness: the same ρ with each patient's own mean removed before pairing
        "spearman_within": {key: spearman([ac[v]["lag1_within"] for v in measured],
                                          [variables[v]["contrasts"][key]["relative"] for v in measured])
                            for key in ("ext2", "ext2_beside_ext1")},
    }
    # Exploratory, chosen after the rankings were seen (the top improvers are sparsely charted labs): does
    # any contrast's relative Δ follow how densely a variable is charted, over every trusted variable?
    trusted = [v for v in features if v not in UNTRUSTED]
    density = {"note": "exploratory: chosen after the rankings were seen", "variables": len(trusted),
               "spearman": {key: spearman([ac[v]["observed"] for v in trusted],
                                          [variables[v]["contrasts"][key]["relative"] for v in trusted])
                            for key in CONTRASTS}}
    return {
        "units": UNITS, "regime": REGIME, "holdout": HOLDOUT, "seeds": sorted(store["runs"][REGIME]["base"], key=int),
        "best_variant": {"variant": BEST, "label": "lowest mean test MAE, not separated from base (PROJECT_PLAN §3.5)"},
        "contrasts": {key: contrast_name(weights) for key, weights in CONTRASTS.items()},
        "untrusted": list(UNTRUSTED), "few_targets": FEW_TARGETS,
        "autocorrelation_rule": f"correlation of standardized values one hour apart, over training pairs of consecutive "
                                f"hours both observed, known bad values left out; only with at least {MIN_PAIRS} pairs",
        "post_hoc": None if clean is None else "each Δ again without the 12 test patients whose record holds a known bad value",
        "rankings": {key: ranked(key) for key in CONTRASTS},
        "tally": {key: tally(key) for key in CONTRASTS},
        "hypothesis": hypothesis,
        "density": density,
        "variables": variables,
    }

def percent(x):
    """A relative change as a signed percentage, with a true minus sign."""
    return f"{100 * x:+.1f}%".replace("-", "−")

def markdown(record):
    """``results/per_variable.md``: generated from the record; not to be edited by hand."""
    v = record["variables"]
    post_hoc = record["post_hoc"] is not None

    def mark(name):
        """A variable's name with † if untrusted and ‡ if it has few targets."""
        return name + ("†" if "untrusted" in v[name]["flags"] else "") + ("‡" if "few targets" in v[name]["flags"] else "")

    def delta(name, key):
        """A contrast's Δ ± SE and relative Δ as text, bold if SE-separated."""
        c = v[name]["contrasts"][key]
        text = f"{signed(c['delta'])} ± {c['se']:.4f} ({percent(c['relative'])})"
        return f"**{text}**" if c["se_separated"] else text

    lines = [
        "# Per-variable analysis (M9-2)", "",
        "Generated by `uv run python -m diffusion.per_variable` from `results/sweep.json` and the dataset; do not edit "
        "by hand. Test MAE at 10% on the random holdout, random regime, seeds 42–46, in standardized units "
        "(train-split z-scores); raw units are the standardized MAE times the variable's train-split SD. "
        f"The best variant is Ext 1+2: {record['best_variant']['label']}.", "",
        "A Δ is paired by seed; negative is a gain. **Bold**: Δ ± SE clears 0 (SE-separated). The percentage is the Δ "
        "relative to the subtracted variant's MAE. † per-variable MAE not to trust (README, Dataset: known bad values). "
        f"‡ fewer than {record['few_targets']} held-out values.", "",
    ]
    for key, title in (("best", "Ext 1+2 − base"), ("ext2", "Ext 2 − base")):
        t = record["tally"][key]
        split = t["split_test"]
        lines += [f"**{title}:** {t['gains']} variables SE-separated as gains and {t['harms']} as harms, of {t['of']}; "
                  f"about {t['expected_by_chance']} would separate by chance with no true effect, split evenly. "
                  f"Is the split uneven beyond chance? Exploratory, chosen after the rankings were seen: flipping the "
                  f"sign of whole seeds' Δs (all {split['patterns']} patterns; the variables share their seeds' runs, "
                  f"so they are not independent), p = {split['p']:.4f}"
                  + (f", the smallest {len(record['seeds'])} seeds can give. " if split["p"] <= split["smallest_p"] else
                     f" ({len(record['seeds'])} seeds cannot give less than {split['smallest_p']:.4f}). ")
                  + f"{t['ci_excludes_0']} have a 95% CI that excludes 0. Δ is negative for {t['negative']} of {t['of']}.", ""]

    lines += ["## Top and bottom 5: Ext 1+2 − base, by relative Δ", "",
              "| Rank | Most improved | Δ ± SE (relative) | Least improved | Δ ± SE (relative) |", "| --- | --- | --- | --- | --- |"]
    ranking = record["rankings"]["best"]
    for i, (good, bad) in enumerate(zip(ranking["improvers"], ranking["worst"]), 1):
        lines.append(f"| {i} | {mark(good)} | {delta(good, 'best')} | {mark(bad)} | {delta(bad, 'best')} |")

    h = record["hypothesis"]
    lines += ["", "## Does Ext 2 help most where autocorrelation is high?", "",
              "Autocorrelation: " + record["autocorrelation_rule"] + ".", "",
              "| Check | Ext 2 − base | Ext 1+2 − Ext 1 |", "| --- | --- | --- |"]
    for name in NAMED:
        r = v[name]["autocorrelation"]["lag1"]
        lines.append(f"| {name} (named in §4.2; r = {'—' if r is None else f'{r:.2f}'}) | "
                     f"{delta(name, 'ext2')} | {delta(name, 'ext2_beside_ext1')} |")
    s, w = h["spearman"], h["spearman_within"]
    lines.append(f"| Spearman ρ, autocorrelation vs. relative Δ, {s['ext2']['n']} variables | "
                 f"ρ = {signed(s['ext2']['rho'], 2)}, p = {s['ext2']['p']:.2f} | "
                 f"ρ = {signed(s['ext2_beside_ext1']['rho'], 2)}, p = {s['ext2_beside_ext1']['p']:.2f} |")
    lines.append(f"| The same, within-patient autocorrelation (each patient's mean removed; robustness) | "
                 f"ρ = {signed(w['ext2']['rho'], 2)}, p = {w['ext2']['p']:.2f} | "
                 f"ρ = {signed(w['ext2_beside_ext1']['rho'], 2)}, p = {w['ext2_beside_ext1']['p']:.2f} |")
    lines += ["", f"Variables in ρ: {', '.join(h['variables'])}. Under the hypothesis ρ is negative. The p-value is "
              f"two-sided, from {s['ext2']['permutations']:,} permutations. The pooled autocorrelation also counts "
              "differences between patients (a patient whose value sits high all stay gives high pairs), so the "
              "within-patient one removes each patient's mean over its observed values first.", ""]
    d = record["density"]
    lines += [f"**Exploratory, chosen after the rankings were seen:** Spearman ρ of relative Δ against the share of "
              f"hours a variable is charted, over the {d['variables']} trusted variables: "
              + "; ".join(f"{record['contrasts'][key]} ρ = {signed(s['rho'], 2)}, p = {s['p']:.2f}"
                          for key, s in d["spearman"].items()) + ".", ""]

    header = ["Variable", "Held out", "r (1 h)", "r within (1 h)", "Base MAE", "Ext 1+2 MAE", "Base MAE (raw)",
              "Ext 1+2 − base", "Ext 2 − base", "Ext 1+2 − Ext 1"]
    if post_hoc:
        header += ["Ext 1+2 − base, without the 12 (post-hoc)", "Ext 2 − base, without the 12 (post-hoc)"]
    lines += ["## All 35 variables", "", "Sorted by Ext 1+2 − base, relative.", "",
              "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for name in ranking["improvers"] + [n for n in sorted(v, key=lambda n: v[n]["contrasts"]["best"]["relative"])
                                        if n not in ranking["improvers"]]:
        row, ac = v[name], v[name]["autocorrelation"]
        cells = [mark(name), str(row["held_out"]), *("—" if ac[k] is None else f"{ac[k]:.2f}" for k in ("lag1", "lag1_within")),
                 f"{row['mae']['base']['standardized']:.4f}", f"{row['mae'][BEST]['standardized']:.4f}",
                 f"{row['mae']['base']['raw']:.3g}", delta(name, "best"), delta(name, "ext2"), delta(name, "ext2_beside_ext1")]
        if post_hoc:
            for key in ("best", "ext2"):
                without = row["contrasts"][key]["without_bad_value_patients"]
                cells.append("—" if without is None else f"{signed(without['delta'])} ± {without['se']:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"

def main(argv=None):
    """The command line: the per-variable analysis (M9-2)."""
    parser = argparse.ArgumentParser(description="The per-variable analysis (M9-2).")
    parser.add_argument("--store", type=Path, default=RESULTS / "sweep.json")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--sweep-dir", type=Path, default=OUTPUTS / "sweep", help="the sweep's folder, for the post-hoc column")
    parser.add_argument("--skip-post-hoc", action="store_true")
    parser.add_argument("--out", type=Path, default=RESULTS / "per_variable.json")
    parser.add_argument("--md", type=Path, default=RESULTS / "per_variable.md")
    args = parser.parse_args(argv)

    store, dataset = json.loads(args.store.read_text()), load_dataset(args.dataset)
    protocol = yaml.safe_load(args.config.read_text())["protocol"]
    clean = None if args.skip_post_hoc else without_bad_value_patients(store, args.sweep_dir, dataset, protocol)
    record = per_variable(store, dataset, protocol, clean)
    args.out.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    args.md.write_text(markdown(record))
    print(f"wrote {args.out} and {args.md}")
    for key in ("best", "ext2"):
        print(record["contrasts"][key], record["tally"][key], record["rankings"][key])
    print(json.dumps({k: {"rho": round(s["rho"], 3), "p": round(s["p"], 3)} for k, s in record["hypothesis"]["spearman"].items()}))
    return record

if __name__ == "__main__":
    main()
