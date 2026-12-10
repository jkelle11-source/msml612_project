"""The final results table (M9-1): M7-2's headline table, with each variant's best config from M8-1's ablation
and each variant's inference time from M8-2.

    uv run python -m diffusion.final_table      # writes results/final.json and results/final.md

Reads ``results/headline.json``, ``results/ablation.json`` and ``results/latency.json`` as written, after
checking them: the headline record must be the one ``diffusion.headline`` rebuilds from the sweep's results
store (``results/sweep.json``); each ablation study's sweep value must be the sweep's own runs, with the same
read without the bad-value patients as the headline's; and the latency record must be complete and timed on
the sweep's GPU with the scoring protocol's draws and batch. The reads without the bad-value patients are
taken as recorded: each table checked them against the runs' saved medians, which are not in Git.

**Best config** (settled at the M9-1 review; PROJECT_PLAN §3.5). A study's value replaces the sweep's only if
it is better than the sweep's value with a 95% CI that excludes 0 on every holdout it was scored on. This is
a stricter bar than the ±1 SE verdict rule, because it picks one value out of several at 3 seeds, where a
value with no true effect looks better by 1 SE about one time in five. Of the values that pass, the cheapest
(a study's values cost more as they grow) stays unless a costlier one is better than it by the same bar,
paired over the same seeds. A variant no study trained keeps the sweep's config. Two settings that each beat
the sweep's alone were never trained together, so they are refused rather than combined. The rule reads every
contrast over all test patients; the read without the bad-value patients is reported beside each (§3.5).

The paired table stays at the sweep's config (d_model 64, T 50, 2 encoder layers), the only config all four
variants were trained at, so every Δ and verdict is M7-2's. A best config that differs from it is a row of
its own, from the ablation's runs (seeds 42–44), paired only with its variant at the sweep's config on the
same seeds. Its read without the bad-value patients was planned (§3.5); the sweep's contrasts' is post-hoc.
"""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from diffusion.ablation_table import LABELS
from diffusion.headline import (
    NAMES,
    contrast_key,
    contrast_tables,
    headline,
    mean_and_se,
    mean_table,
    ms,
    paired,
    signed,
    without_by_contrast,
)
from diffusion.results import RESULTS, sweep_plan
from diffusion.run import CONFIG_PATH

SOURCES = ("headline.json", "ablation.json", "sweep.json", "latency.json")

def consistent(headline_record, ablation, store, manifest, baselines, learned, protocol, regimes):
    """Refuse a headline or ablation record that is not of the sweep's results store."""
    fresh = json.loads(json.dumps(headline(store, manifest, baselines, learned, protocol, regimes), ensure_ascii=False))
    stale = sorted(key for key, value in fresh.items() if headline_record.get(key) != value)
    if stale:
        raise ValueError(f"results/headline.json is not the store's ({', '.join(stale)} differ): rerun diffusion.headline")
    if (ablation["gpu"], ablation["units"]) != (headline_record["gpu"], headline_record["units"]):
        raise ValueError(f"the ablation ran on {ablation['gpu']} in {ablation['units']!r}, the sweep on "
                         f"{headline_record['gpu']} in {headline_record['units']!r}")
    hoc, problems = headline_record["post_hoc"], []
    for study, found in ablation["studies"].items():
        own = str(found["sweep_value"])
        for regime, variants in found["cells"].items():
            for variant, holdouts in variants.items():
                for holdout, values in holdouts.items():
                    cell, where = values[own], f"{study}'s {variant} {regime} under {holdout}"
                    runs = store["runs"][regime][variant]
                    if cell["per_seed"] != {seed: runs[seed]["scores"][holdout]["mae"] for seed in cell["per_seed"]}:
                        problems.append(f"{where}: its {own} is not the sweep's runs")
                    elif hoc is not None and cell["mae_without"] != mean_and_se(
                            [hoc["mae_without"][regime][variant][seed][holdout] for seed in cell["per_seed"]]):
                        problems.append(f"{where}: its read without the bad-value patients is not the headline's")
    if problems:
        raise ValueError("the ablation is not of the sweep's runs: " + "; ".join(problems))

def excludes_0_better(delta):
    """Better (a lower MAE) with a 95% CI that excludes 0."""
    return delta["ci95"][1] < 0

def se_separated(delta):
    """Whether a paired Δ clears 0 by more than its SE (PROJECT_PLAN §3.5's ±1 SE rule)."""
    return abs(delta["mean"]) > delta["se"]

def versus(study, value, against, holdout, value_row, against_row):
    """``value − against`` on one holdout, paired over the seeds both were run at, over all test patients and
    without the bad-value patients: each a difference of the two values' contrasts against the sweep's."""
    def difference(key):
        """The paired Δ of ``key`` between the two rows, seed by seed; refused if they ran at different
        seeds.
        """
        a, b = value_row[key]["per_seed"], against_row[key]["per_seed"]
        if set(a) != set(b):
            raise ValueError(f"{study} {value} and {against} were run at different seeds")
        return paired({seed: a[seed] - b[seed] for seed in a})
    delta = difference("delta")
    return {"study": study, "value": value, "against": against, "holdout": holdout, "delta": delta,
            "delta_without": difference("delta_without"), "better": excludes_0_better(delta)}

def best_config(ablation, regime, variant):
    """One cell's best config: ``settings`` (study → value), ``why`` per study it was in, every contrast the rule
    read (``read``, and ``versus`` for a costlier value against a cheaper one that passed), and for a setting that
    moved, which (``moved``), its ``rows`` (the ablation's contrasts of the chosen value) and ``mae`` by holdout."""
    settings, why, read, compared, moved = {}, [], [], [], {}
    for study, found in ablation["studies"].items():
        own = settings[study] = found["sweep_value"]
        if variant not in found["runs"].get(regime, ()):
            continue
        label = LABELS[study]
        rows = [row for row in found["contrasts"] if (row["regime"], row["variant"]) == (regime, variant)]
        by_value = {value: [row for row in rows if row["value"] == value] for value in sorted(found["values"])
                    if value != own}
        passing = [value for value, value_rows in by_value.items()
                   if value_rows and all(excludes_0_better(row["delta"]) for row in value_rows)]
        read += [{"study": study, "value": row["value"], "against": own, "holdout": row["holdout"],
                  "delta": row["delta"], "delta_without": row["delta_without"],
                  "passes": row["value"] in passing} for value_rows in by_value.values() for row in value_rows]
        if not passing:
            why.append(f"{label}: none of {', '.join(map(str, by_value))} is better than {own} with a 95% CI "
                       "excluding 0 on every holdout scored")
            continue
        pick, steps = passing[0], []
        for value in passing[1:]:                  # cheapest first: a costlier value must beat the pick
            found_versus = [versus(study, value, pick, row["holdout"], row,
                                   next(r for r in by_value[pick] if r["holdout"] == row["holdout"]))
                            for row in by_value[value]]
            compared += found_versus
            beats = all(v["better"] for v in found_versus)
            steps.append(f"{value} − {pick} " + "; ".join(f"{v['holdout']} {signed(v['delta']['mean'])} ± "
                                                          f"{v['delta']['se']:.4f}" for v in found_versus)
                         + (f", so {value}" if beats else f", not better, so {pick} stays"))
            if beats:
                pick = value
        if len(passing) == 1:
            why.append(f"{label}: {pick} is better than {own} with a 95% CI excluding 0 on every holdout scored")
        else:
            why.append(f"{label}: {' and '.join(map(str, passing))} are better than {own} with a 95% CI excluding 0 on "
                       f"every holdout scored; the cheaper stays unless a costlier one beats it ({'; '.join(steps)})")
        settings[study] = pick
        moved[study] = {"rows": by_value[pick],
                        "mae": {holdout: {"value": cells[str(pick)]["mae"], "sweep": cells[str(own)]["mae"]}
                                for holdout, cells in found["cells"][regime][variant].items()}}
    if len(moved) > 1:
        raise ValueError(f"{variant} ({regime})'s {sorted(moved)} each beat the sweep's value alone, but were never "
                         "trained together")
    best = {"settings": settings, "why": why, "read": read, "versus": compared}
    if moved:
        [(study, found)] = moved.items()
        best.update(moved=study, **found)
    return best

def inference(latency, record, protocol):
    """Each variant's inference time at the sweep's config and each best config's (M8-2's ``results/latency.json``),
    refused unless the record is complete and was timed as the runs were scored: on the sweep's GPU, with TF32 as
    the protocol sets it, and with the scoring protocol's draws and batch."""
    machine, timing = latency["machine"], latency["protocol"]
    problems = []
    if not latency.get("complete"):
        problems.append("its session stopped before the last round")
    if machine["gpu"] != record["gpu"]:
        problems.append(f"it was timed on {machine['gpu']}, the runs on {record['gpu']}")
    if machine["tf32"] != protocol["tf32"]:
        problems.append(f"it was timed with TF32 {'on' if machine['tf32'] else 'off'}, against the protocol's")
    if (timing["n_samples"], timing["batch_size"]) != (protocol["eval_n_samples"], protocol["eval_batch_size"]):
        problems.append(f"it timed {timing['n_samples']} draws at batch {timing['batch_size']}, the scoring "
                        f"{protocol['eval_n_samples']} at batch {protocol['eval_batch_size']}")
    if problems:
        raise ValueError("the latency record is not of the runs' scoring: " + "; ".join(problems))
    sweep = record["sweep_config"]

    def point(variant, settings):
        """The timed setting with this variant and config, or None (encoder depth was timed at the sweep's only)."""
        if settings["encoder_layers"] != sweep["encoder_layers"]:
            return None
        found = [p for p in latency["points"].values()
                 if (p["variant"], p["d_model"], p["steps"]) == (variant, settings["d_model"], settings["steps"])]
        return found[0] if found else None

    base = point("base", sweep)
    rows = []
    for variant in NAMES:
        timed = point(variant, sweep)
        if timed is None:
            raise ValueError(f"the latency record has no {variant} at the sweep's config")
        rows.append({"label": NAMES[variant], "variant": variant, "settings": dict(sweep), "best_config": False,
                     "timing": timed})
    for regime, variants in record["best_config"].items():
        for variant, best in variants.items():
            if "moved" in best:
                timed = point(variant, best["settings"])
                if timed is not None:
                    rows.append({"label": f"{NAMES[variant]} at {LABELS[best['moved']]} "
                                          f"{best['settings'][best['moved']]} (best config, {regime} regime)",
                                 "variant": variant, "settings": dict(best["settings"]), "best_config": True,
                                 "timing": timed})
    for row in rows:
        timed = row.pop("timing")
        own = point(row["variant"], sweep)
        row.update(weights=timed["weights"], seconds_per_patient=timed["seconds_per_patient"],
                   iqr_per_patient=timed["iqr_per_patient"],
                   times_base=timed["seconds_per_patient"] / base["seconds_per_patient"],
                   times_sweep_config=timed["seconds_per_patient"] / own["seconds_per_patient"])
    return {"source": "results/latency.json", "gpu": machine["gpu"], "torch": machine["torch"],
            "tf32": machine["tf32"], "n_samples": timing["n_samples"], "batch_size": timing["batch_size"],
            "rounds": timing["rounds"], "commit": latency["commit"], "rows": rows}

def effect(delta):
    """``−0.0002 ± 0.0018 (95% CI −0.0053 to +0.0049)``."""
    return f"{signed(delta['mean'])} ± {delta['se']:.4f} (95% CI {signed(delta['ci95'][0])} to {signed(delta['ci95'][1])})"

def verdict_phrase(delta):
    """``no significant effect``, or ``an SE-separated harm, not established at 95%``."""
    if not se_separated(delta):
        return "no significant effect"
    excludes = delta["ci95"][0] > 0 or delta["ci95"][1] < 0
    return (f"an SE-separated {'gain' if delta['mean'] < 0 else 'harm'}, "
            + ("its 95% CI excluding 0" if excludes else "not established at 95%"))

def counted(n, singular, plural):
    """``none has``, ``1 has``, ``3 have``."""
    return f"{'none' if n == 0 else n} {singular if n <= 1 else plural}"

def kinds(rows):
    """``all of them harms``, ``all of them gains`` or ``2 gains and 1 harm`` (a gain lowers MAE)."""
    gains = sum(row["mean"] < 0 for row in rows)
    harms = len(rows) - gains
    if not harms:
        return "all of them gains"
    if not gains:
        return "all of them harms"
    return f"{gains} gain{'s' * (gains > 1)} and {harms} harm{'s' * (harms > 1)}"

def described(row):
    """``Ext 2 − base, HR (random regime, random holdout)``."""
    return f"{row['name']} ({row['regime']} regime, {row['holdout'].split('/')[0]} holdout)"

def summary(record):
    """The one-paragraph results summary: the verdict first, then each confirmatory and primary Δ with the largest
    gain its CI allows, the post-hoc read, the interaction with its post-hoc read, the gates, and the best configs
    with their inference time."""
    rows, n = record["contrasts"], len(record["post_hoc"]["excluded"]["record_ids"])
    without = without_by_contrast(record)
    group = lambda name: [row for row in rows if row["group"] == name]
    vs_base = [row for row in rows if row["group"] != "interaction"]
    separated = [row for row in vs_base if row["se_separated"]]
    gains = [row for row in separated if row["delta"]["mean"] < 0]
    excluding = sum(row["ci_excludes_0"] for row in vs_base)
    plus = lambda row: row["variable"] or NAMES[next(v for v, w in row["weights"].items() if w == 1)]
    [ext1_primary] = [row for row in group("block") if row["regime"] == "block-aware"]
    parts = [
        ("No extension separates from base as a gain: of" if not gains else "Of")
        + f" the {len(vs_base)} contrasts against base, {len(separated)} are SE-separated"
        + (f" ({kinds([row['delta'] for row in separated])})" if separated else "")
        + f" and {counted(excluding, 'has', 'have')} a 95% CI that excludes 0.",
        "The confirmatory main effects, in the random regime on the random holdout: "
        + "; ".join(f"{plus(row)} {effect(row['delta'])}, {verdict_phrase(row['delta'])}" for row in group("main")) + ".",
        f"Ext 1's primary test, its block contrast in the block-aware regime, is {effect(ext1_primary['delta'])}, "
        f"{verdict_phrase(ext1_primary['delta'])}, so M8-4's attribution checks "
        + ("ran." if record["m8_4"]["triggered"] else "did not run (a null needs no control)."),
        "Ext 2's primary test, on high-autocorrelation variables: "
        + "; ".join(f"{plus(row)} {effect(row['delta'])}, {verdict_phrase(row['delta'])}"
                    for row in group("ext2_variables")) + ".",
    ]
    stated = [(NAMES[next(v for v, w in row["weights"].items() if w == 1)], row) for row in group("main")]
    stated += [("Ext 1's block contrast", ext1_primary)] + [(f"Ext 2 on {row['variable']}", row)
                                                            for row in group("ext2_variables")]
    allowed = [(name, row) for name, row in stated if not (row["ci_excludes_0"] and row["delta"]["mean"] < 0)]
    if allowed:
        parts.append("The largest gain each of these CIs allows: " + ", ".join(
            f"{max(0.0, -row['delta']['ci95'][0]):.4f} ({name})" for name, row in allowed) + ".")
    stays = [row for row in separated if se_separated(without[contrast_key(row)])
             and (without[contrast_key(row)]["mean"] < 0) == (row["delta"]["mean"] < 0)]
    newly = [row for row in vs_base if not row["se_separated"] and se_separated(without[contrast_key(row)])]
    hoc = (f"Without the {n} test patients whose record holds a known bad value (post-hoc), "
           + (f"{'only ' if len(stays) < len(separated) else ''}{', '.join(map(described, stays))} "
              f"stay{'s' * (len(stays) == 1)} separated" if stays else "none of them stays separated"))
    if newly:
        hoc += ("; " + ", ".join(f"{described(row)} separates instead, at {effect(without[contrast_key(row)])}"
                                 for row in newly)
                + ", which, read after the results were seen, is not a claim")
    parts.append(hoc + ".")
    interaction = group("interaction")
    isep = [row for row in interaction if row["se_separated"]]
    wsep = sum(se_separated(without[contrast_key(row)]) for row in interaction)
    wexcl = sum(without[contrast_key(row)]["ci95"][0] > 0 or without[contrast_key(row)]["ci95"][1] < 0
                for row in interaction)
    parts.append(f"The interaction is exploratory: {len(isep)} of its {len(interaction)} contrasts are SE-separated"
                 + (f" ({kinds([row['delta'] for row in isep])})" if isep else "")
                 + f" and {counted(sum(row['ci_excludes_0'] for row in interaction), 'has', 'have')} a 95% CI that "
                 f"excludes 0, but without the {n} (post-hoc) {counted(wsep, 'stays', 'stay')} separated and "
                 f"{counted(wexcl, 'has', 'have')} a CI that excludes 0"
                 + (", so most of it comes from those patients" if 2 * wsep < len(isep) else "")
                 + "; it is not asserted.")
    gates = "; ".join(
        ", ".join(f"{NAMES[variant]}'s " + " and ".join(f"{field.replace('_gate', '').replace('_', ' ')} {ms(g['abs'], 3)}"
                                                         for field, g in found.items())
                  for variant, found in variants.items()) + f" ({regime} regime)"
        for regime, variants in record["gates"].items())
    parts.append(f"The extensions' gates, mean |g| ± SE over seeds: {gates}. Whether an extension helped is read "
                 "from its Δ, never its gate.")
    timed = {(row["variant"], tuple(row["settings"].items())): row for row in record["inference"]["rows"]}
    for regime, variants in record["best_config"].items():
        for variant, best in variants.items():
            if "moved" not in best:
                continue
            study, label = best["moved"], LABELS[best["moved"]]
            value, own = best["settings"][study], record["sweep_config"][study]
            seeds = sorted(best["rows"][0]["delta"]["per_seed"], key=int)
            text = (f"The best config moves for {NAMES[variant]} alone ({regime} regime), to {label} {value}: "
                    + "; ".join(f"{effect(row['delta'])} against {label} {own} on the {row['holdout'].split('/')[0]} "
                                f"holdout, without the {n} (planned) {signed(row['delta_without']['mean'])} ± "
                                f"{row['delta_without']['se']:.4f}" for row in best["rows"])
                    + f", at seeds {seeds[0]}–{seeds[-1]}")
            row = timed.get((variant, tuple(best["settings"].items())))
            if row is not None:
                text += f", for {row['times_sweep_config']:.2f} times its inference time at {label} {own}"
            text += "."
            if variant != "base":
                text += (f" Base was never trained at {label} {value}, so the gain comes from the {label} change "
                         "and says nothing about the extensions.")
            parts.append(text)
    parts.append(f"Every other variant keeps the sweep's config ({config_text(record['sweep_config'])}).")
    return " ".join(parts)

def config_text(settings):
    """``d_model 128, T 50, encoder layers 2``."""
    return ", ".join(f"{LABELS[study]} {value}" for study, value in settings.items())

def final(headline_record, ablation, latency, protocol, sources):
    """The final record (``results/final.json``): the headline record, each variant's best config, the inference
    times, the summary."""
    record = {**headline_record, "note": "M9-1's final table: M7-2's headline record with each variant's best config "
                                         "from M8-1's ablation and the inference times from M8-2", "sources": sources,
              "sweep_config": {study: found["sweep_value"] for study, found in ablation["studies"].items()},
              "ablation_excluded": ablation["excluded"],
              "best_config": {regime: {variant: best_config(ablation, regime, variant) for variant in variants}
                              for regime, variants in headline_record["variants"].items()}}
    record["inference"] = inference(latency, record, protocol)
    record["summary"] = summary(record)
    return record

def read_cell(delta, delta_without):
    """``−0.0048 ± 0.0010 | −0.0091 to −0.0005 | −0.0052 ± 0.0013 (−0.0109 to +0.0005), SE-separated |``."""
    w = delta_without
    return (f"{signed(delta['mean'])} ± {delta['se']:.4f} | {signed(delta['ci95'][0])} to {signed(delta['ci95'][1])} | "
            f"{signed(w['mean'])} ± {w['se']:.4f} ({signed(w['ci95'][0])} to {signed(w['ci95'][1])})"
            f"{', SE-separated' if se_separated(w) else ''} |")

def markdown(record):
    """``results/final.md``: the summary, the mean table with the best-config rows, the best configs and every
    contrast they read, every Δ vs. base, and the inference times."""
    random_n, hoc = record["baselines"]["random/0.1"], record["post_hoc"]
    n = len(record["ablation_excluded"]["record_ids"])
    moved = [(regime, variant, best) for regime, variants in record["best_config"].items()
             for variant, best in variants.items() if "moved" in best]
    lines = [
        "# Final results table (M9-1)", "",
        "Generated by `uv run python -m diffusion.final_table` from `results/headline.json` (M7-2), "
        "`results/ablation.json` (M8-1) and `results/latency.json` (M8-2), checked against `results/sweep.json`; "
        f"do not edit by hand. Test MAE at 10%, in standardized units (train-split z-scores), over the test split's "
        f"{random_n['n_patients']} patients ({random_n['n_targets']:,} held-out values under each holdout). Every run "
        f"trained and was scored on one {record['gpu']}. Every row and contrast is at the sweep's config "
        f"({config_text(record['sweep_config'])}), the only config all four variants were trained at, except the "
        "best-config rows: those come from the ablation's runs and are paired only with their own variant at the "
        "sweep's config, on the same seeds.", "",
        "## Summary", "", record["summary"], "",
        "## Mean ± SE", "",
        *mean_table(record),
    ]
    for regime, variant, best in moved:
        mae = {holdout: ms(found["value"]) for holdout, found in best["mae"].items()}
        seeds = next(iter(best["mae"].values()))["value"]["n_seeds"]
        lines.append(f"| **+ {NAMES[variant]} at {LABELS[best['moved']]} {best['settings'][best['moved']]}**, {regime} "
                     f"regime (best config; not paired with the rows above) | {mae.get('random/0.1', 'not scored')} | "
                     f"{mae.get('block/0.1', 'not scored')} | {seeds} | ablation (M8-1) |")
    lines += ["", "Notes on each row (what the ± covers, the regimes, the block holdout's pH of 733, the cited rows): "
              "`results/headline.md`."]
    for regime, variant, best in moved:
        if variant != "base":
            label = LABELS[best["moved"]]
            lines.append("")
            lines.append(f"The best-config row is {NAMES[variant]}'s alone: base was never trained at {label} "
                         f"{best['settings'][best['moved']]}, so its gain over the rows above comes from the {label} "
                         "change and says nothing about the extensions.")
    lines += ["", "## Best config per variant (M8-1)", "",
              "A study's value replaces the sweep's only if it is better than the sweep's value with a 95% CI that "
              "excludes 0 on every holdout it was scored on: a stricter bar than the ±1 SE verdict rule, because it "
              "picks one value out of several at 3 seeds, where a value with no true effect looks better by 1 SE "
              "about one time in five. Of the values that pass, the cheapest stays unless a costlier one is better "
              "than it by the same bar, paired over the same seeds. A variant no study trained keeps the sweep's "
              "config; two settings that each pass alone were never trained together, so they are refused. The rule "
              f"reads every contrast over all test patients; the read without the {n} bad-value test patients "
              "(planned, PROJECT_PLAN §3.5) is beside each.", "",
              "| Variant | Regime | Best config | Why |", "| --- | --- | --- | --- |"]
    for regime, variants in record["best_config"].items():
        for variant, best in variants.items():
            why = "; ".join(best["why"]) if best["why"] else "not in the ablation: the sweep's config"
            lines.append(f"| {NAMES[variant]} | {regime} | {config_text(best['settings'])} | {why} |")
    lines += ["", "Every contrast the rule read: a value against the sweep's (negative is a gain), at seeds 42–44.", "",
              f"| Variant | Regime | Study | Contrast | Holdout | Δ ± SE | 95% CI | Without the {n} (planned) | Passes |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for regime, variants in record["best_config"].items():
        for variant, best in variants.items():
            for row in best["read"]:
                lines.append(f"| {NAMES[variant]} | {regime} | {LABELS[row['study']]} | {row['value']} − {row['against']} "
                             f"| {row['holdout']} | {read_cell(row['delta'], row['delta_without'])} "
                             f"{'yes' if row['passes'] else 'no'} |")
            for row in best["versus"]:
                lines.append(f"| {NAMES[variant]} | {regime} | {LABELS[row['study']]} | {row['value']} − {row['against']} "
                             f"| {row['holdout']} | {read_cell(row['delta'], row['delta_without'])} "
                             f"{'yes' if row['better'] else 'no'}: {row['value']} is "
                             f"{'better than' if row['better'] else 'not better than'} {row['against']} |")
    steps = [row for variants in record["best_config"].values() for best in variants.values()
             for row in best["read"] if row["study"] == "steps"]
    if steps:
        worse = all(row["delta_without"]["mean"] > 0 for row in steps)
        lines += ["", "T's reads over all test patients are blown up by two held-out pH entries whose records show "
                  "the model an impossible pH reading (README, The ablation: \"Caveat: the T table\"). Without the "
                  "bad-value patients, both records among them, "
                  + " and ".join(f"T {row['value']} is {signed(row['delta_without']['mean'])} ± "
                                 f"{row['delta_without']['se']:.4f}" for row in steps)
                  + f" against T {steps[0]['against']}" + (": worse, as over all patients." if worse else ".")]
    if moved:
        lines += ["", f"| Variant | Regime | Holdout | Best config's MAE ± SE | The sweep's config, same seeds | Δ ± SE | "
                  f"95% CI | Without the {n} (planned) | Verdict |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for regime, variant, best in moved:
            for row in best["rows"]:
                mae = best["mae"][row["holdout"]]
                lines.append(f"| {NAMES[variant]} | {regime} | {row['holdout']} | {ms(mae['value'])} | {ms(mae['sweep'])} | "
                             f"{read_cell(row['delta'], row['delta_without'])} {row['verdict']} |")
    lines += ["", "## Paired Δ vs. base ± SE, 95% CI, verdict", "",
              "M7-2's contrasts, unchanged: a Δ is a per-seed difference of MAEs inside one regime; negative is a gain. "
              "The verdict is the ±1 SE error bar (PROJECT_PLAN §3.5); the 95% CI changes no verdict. Main effects and "
              "Ext 1's block contrast are confirmatory, the interaction exploratory.", "",
              f"**M8-4:** {record['m8_4']['line']}"]
    if hoc is not None:
        lines += ["", f"**Without the {len(hoc['excluded']['record_ids'])} (post-hoc)** leaves out the test patients "
                  "whose record holds a known bad value. For the sweep's contrasts it was chosen after the results were "
                  "seen, so it **changes no verdict** (`results/headline.md`, last section)."]
    lines += contrast_tables(record)
    timing = record["inference"]
    variants = [row for row in timing["rows"] if not row["best_config"]]
    extra = max(row["times_base"] for row in variants) - 1
    lines += ["", "## Inference time (M8-2)", "",
              f"Seconds per test patient to impute with {timing['n_samples']} draws: one frozen scoring batch "
              f"({timing['batch_size']} patients), the median of {timing['rounds']} timed rounds, all in one session on "
              f"one {timing['gpu']} with TF32 {'on' if timing['tf32'] else 'off'} (`results/latency.md`, which also plots "
              "MAE against time for every setting the ablation trained). The weights are untrained: speed depends on a "
              f"model's shape, not its weights. The extensions add at most {100 * extra:.1f}% to base's time"
              + "".join(f"; {row['label'].split(' (')[0]} takes {row['times_sweep_config']:.2f} times as long as at "
                        "the sweep's config" for row in timing["rows"] if row["best_config"])
              + ".", "",
              "| Setting | d_model | T | Weights | Seconds per patient (IQR) | × base |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in timing["rows"]:
        low, high = row["iqr_per_patient"]
        lines.append(f"| {row['label']} | {row['settings']['d_model']} | {row['settings']['steps']} | {row['weights']:,} | "
                     f"{row['seconds_per_patient']:.3f} ({low:.3f}–{high:.3f}) | {row['times_base']:.2f} |")
    return "\n".join(lines) + "\n"

def main(argv=None):
    """The command line: the final results table: the headline table with each variant's best config
    from the ablation and its inference time (M9-1).
    """
    parser = argparse.ArgumentParser(description="The final results table: the headline table with each variant's "
                                                 "best config from the ablation and its inference time (M9-1).")
    parser.add_argument("--out", type=Path, default=RESULTS / "final.json")
    parser.add_argument("--md", type=Path, default=RESULTS / "final.md")
    args = parser.parse_args(argv)

    read = lambda name: json.loads((RESULTS / name).read_text())
    headline_record, ablation, store, latency = (read(name) for name in SOURCES)
    protocol = yaml.safe_load(CONFIG_PATH.read_text())["protocol"]
    consistent(headline_record, ablation, store, read("sweep_manifest.json"), read("baselines.json"),
               read("learned_baseline.json"), protocol, list(sweep_plan(CONFIG_PATH)))
    sources = {f"results/{name}": hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() for name in SOURCES}
    record = final(headline_record, ablation, latency, protocol, sources)
    args.out.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    args.md.write_text(markdown(record))
    print(f"wrote {args.out} and {args.md}")
    print(record["summary"])
    return record

if __name__ == "__main__":
    main()
