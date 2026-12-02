"""The final results table (M9-1): M7-2's headline table, with each variant's best config from M8-1's ablation.

    uv run python -m diffusion.final_table      # writes results/final.json and results/final.md

Reads ``results/headline.json`` and ``results/ablation.json`` as written, after checking both against the
sweep's results store (``results/sweep.json``): the headline record must be the one ``diffusion.headline``
rebuilds from the store, and each ablation study's sweep value must be the sweep's own runs, with the same
read without the bad-value patients as the headline's. Those reads are taken as recorded: each table checked
them against the runs' saved medians, which are not in Git.

**Best config** (PROJECT_PLAN §3.3's ±1 SE rule). A study's value replaces the sweep's only if it is
SE-separated better than the sweep's value on every holdout it was scored on; of those, the one with the
largest gain. A variant no study trained keeps the sweep's config. Two settings that each beat the sweep's
alone were never trained together, so they are refused rather than combined.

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
    contrast_tables,
    headline,
    mean_and_se,
    mean_table,
    ms,
    signed,
)
from diffusion.results import RESULTS, sweep_plan
from diffusion.run import CONFIG_PATH

SOURCES = ("headline.json", "ablation.json", "sweep.json")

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

def best_config(ablation, regime, variant):
    """One cell's best config: ``settings`` (study → value), ``why`` per study it was in, and for a setting that
    moved, which (``moved``), its ``rows`` (the ablation's contrasts of the chosen value) and ``mae`` by holdout."""
    settings, why, moved = {}, [], {}
    for study, found in ablation["studies"].items():
        own = settings[study] = found["sweep_value"]
        if variant not in found["runs"].get(regime, ()):
            continue
        rows = [row for row in found["contrasts"] if (row["regime"], row["variant"]) == (regime, variant)]
        by_value = {value: [row for row in rows if row["value"] == value] for value in found["values"] if value != own}
        better = {value: sum(row["delta"]["mean"] for row in found_rows) for value, found_rows in by_value.items()
                  if found_rows and all(row["se_separated"] and row["delta"]["mean"] < 0 for row in found_rows)}
        deltas = "; ".join(f"{value} {row['holdout']} {signed(row['delta']['mean'])} ± {row['delta']['se']:.4f}"
                           for value, found_rows in by_value.items() for row in found_rows)
        verdict = (f"{' and '.join(map(str, better))} SE-separated better than {own}" if better
                   else f"none of {', '.join(map(str, by_value))} SE-separated better than {own}")
        why.append(f"{LABELS[study]}: {verdict} on every holdout scored ({deltas})")
        if better:
            value = settings[study] = min(better, key=better.get)
            moved[study] = {"rows": by_value[value],
                            "mae": {holdout: {"value": cells[str(value)]["mae"], "sweep": cells[str(own)]["mae"]}
                                    for holdout, cells in found["cells"][regime][variant].items()}}
    if len(moved) > 1:
        raise ValueError(f"{variant} ({regime})'s {sorted(moved)} each beat the sweep's value alone, but were never "
                         "trained together")
    best = {"settings": settings, "why": why}
    if moved:
        [(study, found)] = moved.items()
        best.update(moved=study, **found)
    return best

def stated(row):
    """``Ext 1 − base (random regime, random holdout): −0.0002 ± 0.0018, 95% CI …, no significant effect …``."""
    d, holdout = row["delta"], row["holdout"].split("/")[0]
    gain = f"the CI allows a gain of at most {max(0.0, -d['ci95'][0]):.4f}"
    text = (f"{row['name']} ({row['regime']} regime, {holdout} holdout): {signed(d['mean'])} ± {d['se']:.4f}, "
            f"95% CI {signed(d['ci95'][0])} to {signed(d['ci95'][1])}, ")
    if not row["se_separated"]:
        return text + f"no significant effect ({gain})"
    text += f"SE-separated, {'better' if d['mean'] < 0 else 'worse'} by {abs(d['mean']) / d['se']:.1f} SE"
    return text + ("" if row["ci_excludes_0"] else f", not established at 95% ({gain})")

def summary(record):
    """The one-paragraph results summary: each confirmatory Δ and Ext 2's primary regime with its verdict, the
    interaction's count, each extension's gate, and the best configs."""
    rows = [row for row in record["contrasts"] if row["group"] in ("main", "block", "ext2_variables")]
    interaction = [row for row in record["contrasts"] if row["group"] == "interaction"]
    gates = "; ".join(f"{NAMES[variant]}'s {field.replace('_gate', '').replace('_', ' ')} {ms(g['abs'], 3)} ({regime} regime)"
                      for regime, variants in record["gates"].items() for variant, found in variants.items()
                      for field, g in found.items())
    parts = ["Against base: " + "; ".join(map(stated, rows)) + ".",
             "M8-4's attribution checks " + ("ran." if record["m8_4"]["triggered"] else "did not run (a null needs no control)."),
             f"Exploratory: {sum(r['se_separated'] for r in interaction)} of the {len(interaction)} interaction "
             f"contrasts are SE-separated, {sum(r['se_separated'] and r['delta']['mean'] < 0 for r in interaction)} of "
             f"them gains, and {sum(r['ci_excludes_0'] for r in interaction)} have a 95% CI that excludes 0; nothing "
             "corrects for the number of contrasts.",
             f"Gates, mean |g| ± SE over seeds: {gates}; whether an extension helped is read from its Δ, never its gate."]
    for regime, variants in record["best_config"].items():
        for variant, best in variants.items():
            if "moved" in best:
                for row in best["rows"]:
                    seeds = sorted(row["delta"]["per_seed"], key=int)
                    name = f"{LABELS[best['moved']]} {row['value']} − {row['against']}"
                    parts.append(f"{NAMES[variant]}'s best config ({regime} regime) is {config_text(best['settings'])}: "
                                 f"{stated({**row, 'name': name})}, at seeds {seeds[0]}–{seeds[-1]}.")
    return " ".join(parts + ["Every other variant keeps the sweep's config."])

def config_text(settings):
    """``d_model 128, T 50, encoder layers 2``."""
    return ", ".join(f"{LABELS[study]} {value}" for study, value in settings.items())

def final(headline_record, ablation, sources):
    """The final record (``results/final.json``): the headline record, each variant's best config, the summary."""
    record = {**headline_record, "note": "M9-1's final table: M7-2's headline record with each variant's best config "
                                         "from M8-1's ablation", "sources": sources,
              "sweep_config": {study: found["sweep_value"] for study, found in ablation["studies"].items()},
              "ablation_excluded": ablation["excluded"],
              "best_config": {regime: {variant: best_config(ablation, regime, variant) for variant in variants}
                              for regime, variants in headline_record["variants"].items()}}
    record["summary"] = summary(record)
    return record

def markdown(record):
    """``results/final.md``: the summary, the mean table with the best-config rows, the best configs, every Δ."""
    random_n, hoc = record["baselines"]["random/0.1"], record["post_hoc"]
    moved = [(regime, variant, best) for regime, variants in record["best_config"].items()
             for variant, best in variants.items() if "moved" in best]
    lines = [
        "# Final results table (M9-1)", "",
        "Generated by `uv run python -m diffusion.final_table` from `results/headline.json` (M7-2) and "
        "`results/ablation.json` (M8-1), both checked against `results/sweep.json`; do not edit by hand. Test MAE at "
        f"10%, in standardized units (train-split z-scores), over the test split's {random_n['n_patients']} patients "
        f"({random_n['n_targets']:,} held-out values under each holdout). Every run trained and was scored on one "
        f"{record['gpu']}. Every row and contrast is at the sweep's config ({config_text(record['sweep_config'])}), the "
        "only config all four variants were trained at, except the best-config rows: those come from the ablation's "
        "runs and are paired only with their own variant at the sweep's config, on the same seeds.", "",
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
              "`results/headline.md`.",
              "", "## Best config per variant (M8-1)", "",
              "A study's value replaces the sweep's only if it is SE-separated better (±1 SE) on every holdout it was "
              "scored on; of those, the largest gain. A variant no study trained keeps the sweep's config.", "",
              "| Variant | Regime | Best config | Why |", "| --- | --- | --- | --- |"]
    for regime, variants in record["best_config"].items():
        for variant, best in variants.items():
            why = "; ".join(best["why"]) if best["why"] else "not in the ablation: the sweep's config"
            lines.append(f"| {NAMES[variant]} | {regime} | {config_text(best['settings'])} | {why} |")
    if moved:
        n = len(record["ablation_excluded"]["record_ids"])
        lines += ["", f"| Variant | Regime | Holdout | Best config's MAE ± SE | The sweep's config, same seeds | Δ ± SE | "
                  f"95% CI | Without the {n} (planned) | Verdict |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for regime, variant, best in moved:
            for row in best["rows"]:
                d, w, mae = row["delta"], row["delta_without"], best["mae"][row["holdout"]]
                lines.append(f"| {NAMES[variant]} | {regime} | {row['holdout']} | {ms(mae['value'])} | {ms(mae['sweep'])} | "
                             f"{signed(d['mean'])} ± {d['se']:.4f} | {signed(d['ci95'][0])} to {signed(d['ci95'][1])} | "
                             f"{signed(w['mean'])} ± {w['se']:.4f} ({signed(w['ci95'][0])} to {signed(w['ci95'][1])}) | "
                             f"{row['verdict']} |")
    lines += ["", "## Paired Δ vs. base ± SE, 95% CI, verdict", "",
              "M7-2's contrasts, unchanged: a Δ is a per-seed difference of MAEs inside one regime; negative is a gain. "
              "The verdict is the ±1 SE error bar (PROJECT_PLAN §3.3); the 95% CI changes no verdict. Main effects and "
              "Ext 1's block contrast are confirmatory, the interaction exploratory.", "",
              f"**M8-4:** {record['m8_4']['line']}"]
    if hoc is not None:
        lines += ["", f"**Without the {len(hoc['excluded']['record_ids'])} (post-hoc)** leaves out the test patients "
                  "whose record holds a known bad value. For the sweep's contrasts it was chosen after the results were "
                  "seen, so it **changes no verdict** (`results/headline.md`, last section)."]
    lines += contrast_tables(record)
    lines += ["", "## Inference time", "", "From M8-2, not yet measured."]
    return "\n".join(lines) + "\n"

def main(argv=None):
    parser = argparse.ArgumentParser(description="The final results table: the headline table with each variant's "
                                                 "best config from the ablation (M9-1).")
    parser.add_argument("--out", type=Path, default=RESULTS / "final.json")
    parser.add_argument("--md", type=Path, default=RESULTS / "final.md")
    args = parser.parse_args(argv)

    read = lambda name: json.loads((RESULTS / name).read_text())
    headline_record, ablation, store = read("headline.json"), read("ablation.json"), read("sweep.json")
    consistent(headline_record, ablation, store, read("sweep_manifest.json"), read("baselines.json"),
               read("learned_baseline.json"), yaml.safe_load(CONFIG_PATH.read_text())["protocol"],
               list(sweep_plan(CONFIG_PATH)))
    sources = {f"results/{name}": hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() for name in SOURCES}
    record = final(headline_record, ablation, sources)
    args.out.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    args.md.write_text(markdown(record))
    print(f"wrote {args.out} and {args.md}")
    print(record["summary"])
    return record

if __name__ == "__main__":
    main()
