"""M10-1's uncertainty fan plots: posterior draws with M9-3's 90% conformal band.

    uv run --group plots python -m diffusion.fan_plot     # results/fan_plots/fan_plots.png, .pdf and .json
    uv run --group plots python -m diffusion.fan_plot --report     # fan_plots_report.*: the final report's version

The same five test patients and three variables (HR, serum sodium, GCS) as M7-3's trajectory figure
(``results/trajectories/trajectories.json``), from Ext 1+2 at seed 42, the run whose 50 draws
``diffusion.posterior`` kept (``draws_test_random_0.1.npy``). Each panel, in clinical units over the 48
hours:

- visible values (what the model was shown): filled black dots;
- held-out values (what the holdout scores): open black rings;
- 20 of the posterior draws (thin blue), passing through the visible values;
- the posterior mean (solid blue), the centre of the band;
- the 90% conformal band (light blue): mu +/- qhat (sigma + eps) at every hidden hour, pinched to the
  value at every visible one (PROJECT_PLAN §4.3, M9-3). Its guarantee covers the held-out values only:
  at an hour never recorded there is no true value, and the band shows the posterior's spread alone.

**The band's qhat** is M9-3's patient-level cutoff (each patient's 90%-rule score, ``eval.conformal``),
calibrated on every scored test patient except the five plotted. So the five are new patients to their
own band, as the guarantee asks: each has at least 90% of its held-out values inside with probability at
least 90%. ``fan_plots.json`` records qhat, the calibration count, and how many of the plotted held-out
values fall inside. The run's posterior files are checked as ``diffusion.conformal`` checks them, and the
draws against the posterior mean they were averaged into.

**The report's version** (``--report``, M10-2) draws three of the five patients (``REPORT_PATIENTS``) at
print size, the report's full text width, as ``fan_plots_report.png``, ``.pdf`` and ``.json``. Its band
is the same one, calibrated without all five, so each of its panels is the full figure's; its record
counts the held-out values inside the band for the three alone.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from data.physionet import load_dataset
from diffusion.conformal import ALPHA, LEVEL, load_posterior
from diffusion.run import CONFIG_PATH, DATASET_PATH, OUTPUTS
from diffusion.score import holdout_masker, scores_name
from eval.conformal import EPS, conformal_quantile, patient_scores, studentized_scores

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "fan_plots"
RUN = OUTPUTS / "sweep" / "ext1+2_random_seed42"
TRAJECTORIES = RESULTS / "trajectories" / "trajectories.json"
VARIABLES = ("HR", "Na", "GCS")
N_SHOWN = 20
# The report's three (M10-2): a wide band before a first visible value (139841's HR), the sodium
# talking point (137542) and all three held-out values outside the band (137542's HR, 140743's GCS)
REPORT_PATIENTS = (137542, 139841, 140743)
PER_PATIENT = ("record_ids", "truth", "visible", "held_out", "centre", "low", "high")   # patient axis first

# The trajectory figure's style (diffusion.trajectories_plot), so the two figures read alike
DIFFUSION, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#5f5e59", "#e6e5e0"
TITLES = {"HR": "Heart rate (bpm)", "Na": "Serum sodium (mmol/L)", "GCS": "Glasgow Coma Score"}
# Sizes in inches and points: the full figure, and the report's version drawn at its print size
FULL = {"width": 12, "row": 2.3, "tick": 8, "title": 11, "label": 9, "legend": 9, "note": 9, "dot": 3.5,
        "ring": 8, "ring_edge": 1.6, "mean": 2, "draw": 0.5}
PRINT = {"width": 7.0, "row": 1.25, "tick": 6, "title": 7.5, "label": 6.5, "legend": 6.5, "note": 6, "dot": 2.2,
         "ring": 5, "ring_edge": 1.1, "mean": 1.3, "draw": 0.35}

def leave_out_qhat(scores, target, left_out, alpha=ALPHA, level=LEVEL):
    """M9-3's patient-level qhat from every scored patient but ``left_out`` (positions).

    Returns qhat, the number of patients it was calibrated on, and every patient's 90%-rule score.
    """
    rule = patient_scores(scores, target, rule="quantile", level=level)
    calibrating = ~np.isnan(rule)
    calibrating[list(left_out)] = False
    return conformal_quantile(rule[calibrating], alpha), int(calibrating.sum()), rule

def fan_data(run_dir, dataset, record_ids, holdout="random", variables=VARIABLES, n_shown=N_SHOWN,
             config_path=CONFIG_PATH, alpha=ALPHA):
    """The arrays behind the figure, in clinical units, and the record that goes beside it."""
    run_dir = Path(run_dir)
    protocol = yaml.safe_load(Path(config_path).read_text())["protocol"]
    run_config = yaml.safe_load((run_dir / "config.yaml").read_text())
    grid = (run_config["data"]["n_timesteps"], run_config["data"]["n_features"])
    fraction = protocol["eval_holdout_fraction"]
    mean, std, record = load_posterior(run_dir, protocol, grid, holdout, fraction)
    idx = dataset["test_idx"]
    values, mask = dataset["values"][idx], dataset["mask"][idx]
    masker, _ = holdout_masker(protocol, grid, holdout, fraction)
    cond, target = masker(mask, dataset["record_ids"][idx])
    cond, target = cond.astype(bool), target.astype(bool)

    test_ids = list(dataset["record_ids"][idx])
    rows = [test_ids.index(r) for r in record_ids]
    columns = [list(dataset["features"]).index(v) for v in variables]
    draws = np.load(run_dir / f"draws_{scores_name('test', holdout, fraction)}.npy", mmap_mode="r")
    if draws.shape[1:] != values.shape or len(draws) < n_shown:
        raise ValueError(f"{run_dir.name}'s draws have shape {draws.shape}: not {n_shown}+ draws of the test split")
    picked = np.asarray(draws[:, rows], dtype=np.float64)                   # (K, 5, T, D)
    if not np.allclose(picked.mean(axis=0), mean[rows], atol=1e-4):
        raise ValueError(f"{run_dir.name}'s draws are not the ones its posterior mean was averaged from")

    scores = studentized_scores(values, mean, std)
    qhat, n_cal, rule = leave_out_qhat(scores, target, rows, alpha)
    scale, shift = dataset["std"][columns], dataset["mean"][columns]        # z-scores back to clinical units
    at = lambda x: np.asarray(x)[rows][..., columns]
    raw = lambda z: z * scale + shift
    visible, held_out, truth = at(cond), at(target), raw(at(values))
    centre = raw(at(mean))
    half = qhat * (at(std).astype(np.float64) + EPS) * scale
    low = np.where(visible, truth, centre - half)
    high = np.where(visible, truth, centre + half)
    shown = np.where(visible, truth, raw(picked[:n_shown][..., columns]))
    data = {"hours": np.arange(grid[0]), "variables": np.array(variables), "record_ids": np.array(record_ids),
            "truth": truth, "visible": visible, "held_out": held_out, "centre": centre, "low": low, "high": high,
            "draws": shown}
    out = {
        "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "d_model": record["d_model"],
        "holdout": f"{holdout}/{fraction}", "split": "test", "units": "raw clinical units (train-split z-scores undone)",
        "variables": list(variables), "record_ids": [int(r) for r in record_ids],
        "draws_shown": n_shown, "draws_kept": int(len(draws)),
        "qhat": qhat, "n_calibrating": n_cal, "alpha": alpha, "level": LEVEL, "eps": EPS,
        "held_out_inside_band": inside_counts(data),
        # covered as the guarantee counts it: at least 90% of all the patient's held-out values, every variable
        "patients_covered": [bool(rule[r] <= qhat) for r in rows],
        "posterior": {key: record[key] for key in ("model_sha256", "gpu", "sampler")},
    }
    return data, out

def inside_counts(data):
    """Per variable: how many of ``data``'s held-out values fall inside the band, and how many there are."""
    held_out = data["held_out"]
    inside = held_out & (data["truth"] >= data["low"]) & (data["truth"] <= data["high"])
    return {str(v): [int(inside[..., j].sum()), int(held_out[..., j].sum())] for j, v in enumerate(data["variables"])}

def subset(data, record, record_ids):
    """``data`` and ``record`` for ``record_ids`` alone, some of the plotted patients, in that order.

    The band is the one ``fan_data`` calibrated without every plotted patient, so each patient's panels
    stay as they were; the record's per-patient entries are taken again for the patients kept.
    """
    plotted = [int(r) for r in data["record_ids"]]
    missing = [int(r) for r in record_ids if int(r) not in plotted]
    if missing:
        raise ValueError(f"patients {missing} are not among the plotted {plotted}")
    rows = [plotted.index(int(r)) for r in record_ids]
    kept = dict(data, **{key: data[key][rows] for key in PER_PATIENT}, draws=data["draws"][:, rows])
    kept_record = dict(record, record_ids=[int(r) for r in record_ids], held_out_inside_band=inside_counts(kept),
                       patients_covered=[record["patients_covered"][i] for i in rows])
    return kept, kept_record

def figure(data, record, style=FULL):
    """The patients x variables figure for ``data`` (``fan_data``'s arrays), at ``style``'s sizes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    hours, variables = data["hours"], [str(v) for v in data["variables"]]
    n_patients = len(data["record_ids"])
    fig, axes = plt.subplots(n_patients, len(variables), figsize=(style["width"], style["row"] * n_patients),
                             sharex=True, constrained_layout=True, squeeze=False)
    for i in range(n_patients):
        for j, variable in enumerate(variables):
            ax = axes[i, j]
            ax.fill_between(hours, data["low"][i, :, j], data["high"][i, :, j], color=DIFFUSION, alpha=0.16,
                            linewidth=0)
            for k in range(len(data["draws"])):
                ax.plot(hours, data["draws"][k, i, :, j], color=DIFFUSION, linewidth=style["draw"], alpha=0.3)
            ax.plot(hours, np.where(data["visible"][i, :, j], data["truth"][i, :, j], data["centre"][i, :, j]),
                    color=DIFFUSION, linewidth=style["mean"])
            visible, held_out = data["visible"][i, :, j], data["held_out"][i, :, j]
            # Not clipped: a value at hour 0 or 47 sits on the axis edge and would show as half a marker. An
            # empty unclipped series breaks constrained layout, so a panel with none gets no series.
            if visible.any():
                ax.plot(hours[visible], data["truth"][i, visible, j], "o", color=INK, markersize=style["dot"],
                        zorder=5, clip_on=False)
            if held_out.any():
                ax.plot(hours[held_out], data["truth"][i, held_out, j], "o", markerfacecolor="white",
                        markeredgecolor=INK, markeredgewidth=style["ring_edge"], markersize=style["ring"], zorder=6,
                        clip_on=False)
            if variable == "GCS":
                ax.set_ylim(2.3, 15.7)
                ax.set_yticks([3, 6, 9, 12, 15])
            ax.set_xlim(hours[0], hours[-1])
            ax.set_xticks(range(0, int(hours[-1]) + 1, 12))
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=style["tick"])
            if i == 0:
                ax.set_title(TITLES.get(variable, variable), color=INK, fontsize=style["title"])
            if j == 0:
                ax.set_ylabel(f"Patient {data['record_ids'][i]}", color=INK, fontsize=style["label"])
            if i == n_patients - 1:
                ax.set_xlabel("Hour since admission", color=MUTED, fontsize=style["label"])
    legend = [
        Line2D([], [], marker="o", linestyle="", color=INK, markersize=style["dot"] + 0.5, label="Visible to the model"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK,
               markeredgewidth=style["ring_edge"], markersize=style["ring"], label="Held out (scored)"),
        Line2D([], [], color=DIFFUSION, linewidth=style["mean"], label="Posterior mean (the band's centre)"),
        Patch(facecolor=DIFFUSION, alpha=0.16, label="90% conformal band (patient level)"),
        Line2D([], [], color=DIFFUSION, linewidth=style["draw"], alpha=0.5,
               label=f"{len(data['draws'])} posterior draws"),
    ]
    fig.legend(handles=legend, loc="outside upper center", ncol=5, frameon=False, fontsize=style["legend"],
               labelcolor=INK)
    fig.suptitle(f"{record['variant']}, d_model {record['d_model']}, seed {record['seed']}: "
                 f"{record['draws_shown']} of its {record['draws_kept']} draws; test split, 10% "
                 f"{record['holdout'].split('/')[0]} holdout\n"
                 f"Band: mu ± qhat (sigma + eps), qhat = {record['qhat']:.3f} calibrated on the other "
                 f"{record['n_calibrating']} scored test patients",
                 color=MUTED, fontsize=style["note"], y=-0.005, va="top")
    return fig

def main(argv=None):
    """The command line: M10-1's fan plots."""
    parser = argparse.ArgumentParser(description="M10-1's fan plots: posterior draws with M9-3's 90% conformal band.")
    parser.add_argument("--run", type=Path, default=RUN, help="the run folder holding diffusion.posterior's draws")
    parser.add_argument("--holdout", choices=("random", "block"), default="random")
    parser.add_argument("--trajectories", type=Path, default=TRAJECTORIES, help="M7-3's record: its five patients")
    parser.add_argument("--n-shown", type=int, default=N_SHOWN)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--report", action="store_true",
                        help=f"the final report's version: patients {', '.join(map(str, REPORT_PATIENTS))} at print "
                             "size, as fan_plots_report.png, .pdf and .json (the same band, calibrated without all five)")
    args = parser.parse_args(argv)

    record_ids = json.loads(args.trajectories.read_text())["patients"]["record_ids"]
    data, record = fan_data(args.run, load_dataset(args.dataset), record_ids, args.holdout, n_shown=args.n_shown,
                            config_path=args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    name = "fan_plots" if args.holdout == "random" else f"fan_plots_{args.holdout}"
    style = FULL
    if args.report:
        data, record = subset(data, record, REPORT_PATIENTS)
        name, style = f"{name}_report", PRINT
    fig = figure(data, record, style)
    for suffix in ("png", "pdf"):                   # no creation date in the PDF, so a rebuild is byte-identical
        fig.savefig(args.out / f"{name}.{suffix}", dpi=200, bbox_inches="tight", facecolor="white",
                    metadata={"CreationDate": None} if suffix == "pdf" else None)
    (args.out / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"qhat {record['qhat']:.3f} from {record['n_calibrating']} patients; held-out values inside the band: "
          + ", ".join(f"{v} {a}/{b}" for v, (a, b) in record["held_out_inside_band"].items()))
    print(f"wrote {args.out / name}.png, .pdf and .json")

if __name__ == "__main__":
    main()
