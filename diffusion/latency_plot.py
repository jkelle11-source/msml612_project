"""M8-2's figure: test MAE against inference time per patient, from ``results/latency.json``.

    uv run --group plots python -m diffusion.latency_plot      # results/latency.png and results/latency.pdf

Two panels, one y-axis each, sharing the time axis, which starts at 0 so the distances read as ratios:

- **Model size:** the four variants at the sweep's setting, and Ext 1+2 at d_model 128 and 256, its
  d_model points joined in order. MAE over all 800 test patients.
- **Diffusion steps T:** Ext 1+2 at d_model 64 with T 50, 100 and 200, joined in order. MAE without the
  12 test patients whose record holds a known bad value, for all three (``diffusion.latency``).

Each point carries its MAE ± SE (vertical) and the interquartile range of its timed batches
(horizontal, usually narrower than the marker). Ext 1+2's points are filled; base, Ext 1 and Ext 2 are hollow.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from diffusion.latency import ABLATION, LATENCY, READS, SWEEP, rows

OUT = Path(__file__).resolve().parents[1] / "results"
SERIES, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#5f5e59", "#e6e5e0"
TITLES = {"size": "Model size: the variants and d_model", "steps": "Diffusion steps T (Ext 1+2, d_model 64)"}

def style(ax):
    """The house style for an axis: muted spines and ticks, light grid behind."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.8)

def spread(ys, gap):
    """Label heights for points at ``ys`` (sorted ascending), at least ``gap`` apart, centred on theirs."""
    placed = []
    for y in ys:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    shift = sum(ys) / len(ys) - sum(placed) / len(placed)
    return [y + shift for y in placed]

def panel(ax, found, x_max):
    """One panel: each setting's test MAE ± SE against its inference time per patient."""
    lows = [r["mae"]["mean"] - r["mae"]["se"] for r in found]
    highs = [r["mae"]["mean"] + r["mae"]["se"] for r in found]
    pad = 0.15 * (max(highs) - min(lows))
    y_min, y_max = min(lows) - pad, max(highs) + pad
    ax.set_ylim(y_min, y_max)
    filled = [r for r in found if r["variant"] == "ext1+2"]
    key = (lambda r: r["d_model"]) if found[0]["panel"] == "size" else (lambda r: r["steps"])
    filled.sort(key=key)
    ax.plot([r["seconds_per_patient"] for r in filled], [r["mae"]["mean"] for r in filled],
            color=SERIES, linewidth=2, alpha=0.5, zorder=1)
    for r in found:
        x, y, se = r["seconds_per_patient"], r["mae"]["mean"], r["mae"]["se"]
        q1, q3 = r["iqr_per_patient"]
        colour = SERIES if r["variant"] == "ext1+2" else MUTED
        ax.plot([x, x], [y - se, y + se], color=colour, linewidth=1.2, zorder=2)
        ax.plot([q1, q3], [y, y], color=colour, linewidth=1.2, zorder=2)
        ax.plot(x, y, "o", markersize=8, markeredgewidth=1.5, markeredgecolor=colour,
                markerfacecolor=colour if r["variant"] == "ext1+2" else "white", zorder=3)

    # Labels: the points at the sweep's setting sit at almost one time, so their labels are spread apart
    # vertically, to the left; every other label sits beside its point, on the side with room.
    stacked = sorted((r for r in found if (r["d_model"], r["steps"]) == (64, 50)), key=lambda r: r["mae"]["mean"])
    heights = spread([r["mae"]["mean"] for r in stacked], 0.07 * (y_max - y_min))
    for r, height in zip(stacked, heights):
        ax.annotate(r["label"], (r["seconds_per_patient"], r["mae"]["mean"]),
                    xytext=(r["seconds_per_patient"] - 0.06 * x_max, height), ha="right", va="center",
                    fontsize=8, color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6,
                                                       "shrinkA": 1, "shrinkB": 5})
    for r in found:
        if r in stacked:
            continue
        right_side = r["seconds_per_patient"] < 0.75 * x_max
        ax.annotate(r["label"], (r["seconds_per_patient"], r["mae"]["mean"]), xytext=(9 if right_side else -9, 0),
                    textcoords="offset points", ha="left" if right_side else "right", va="center",
                    fontsize=8, color=INK)
    ax.set_title(TITLES[found[0]["panel"]], color=INK, fontsize=10.5, loc="left")
    ax.set_ylabel(f"Test MAE at 10%, {READS[found[0]['mae']['read']]}", color=MUTED, fontsize=8.5)

def figure(found, latency):
    """The figure: the size panel (variants and d_model) beside the steps panel (T)."""
    m, p = latency["machine"], latency["protocol"]
    x_max = 1.12 * max(r["iqr_per_patient"][1] for r in found)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, constrained_layout=True)
    for ax, name in zip(axes, ("size", "steps")):
        style(ax)
        panel(ax, [r for r in found if r["panel"] == name], x_max)
        ax.set_xlim(0, x_max)
        ax.set_xlabel(f"Inference time per patient (s), {p['n_samples']} draws", color=MUTED, fontsize=8.5)
    fig.text(0.5, -0.02,
             f"Time: median of {p['rounds']} timed batches of {p['batch_size']} test patients each after "
             f"{p['warmup_rounds']} warm-up round(s), all settings in one session on {m['gpu'] or m['device']} "
             f"(TF32 {'on' if m['tf32'] else 'off'}), untrained weights (time depends on shape only). "
             "MAE: mean ± SE over seeds 42–44, standardized units. Filled: Ext 1+2.",
             ha="center", va="top", fontsize=7.5, color=MUTED, wrap=True)
    return fig

def main(argv=None):
    """The command line: M8-2's MAE-vs-inference-time figure."""
    parser = argparse.ArgumentParser(description="M8-2's MAE-vs-inference-time figure.")
    parser.add_argument("--latency", type=Path, default=LATENCY)
    parser.add_argument("--sweep", type=Path, default=SWEEP)
    parser.add_argument("--ablation", type=Path, default=ABLATION)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    latency = json.loads(args.latency.read_text())
    found = rows(latency, *(json.loads(path.read_text()) for path in (args.sweep, args.ablation)))
    fig = figure(found, latency)
    for suffix in ("png", "pdf"):
        fig.savefig(args.out / f"latency.{suffix}", dpi=200, bbox_inches="tight", facecolor="white")
        print(f"wrote {args.out / f'latency.{suffix}'}")

if __name__ == "__main__":
    main()
