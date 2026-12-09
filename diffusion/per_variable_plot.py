"""M9-2's figures, from ``results/per_variable.json`` (``diffusion.per_variable``).

    uv run --group plots python -m diffusion.per_variable_plot     # results/per_variable_deltas and _autocorrelation, .png and .pdf

Needs only numpy and matplotlib, which the optional ``plots`` dependency group adds, as for
``diffusion.trajectories_plot``.

- ``per_variable_deltas``: every variable's relative Δ ± SE (the Δ and its SE over the subtracted
  variant's MAE), Ext 1+2 − base beside Ext 2 − base, in one order (Ext 1+2 − base's). Filled: the
  Δ ± SE clears 0. Labels carry † (MAE not to trust) and ‡ (few held-out values).
- ``per_variable_autocorrelation``: Ext 2 − base's relative Δ ± SE against each variable's hourly
  autocorrelation, for the variables that have one, with §4.2's named variables in bold.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
SERIES, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#5f5e59", "#e6e5e0"
LABEL_OFFSETS = {"RespRate": (-30, -17), "MAP": (6, -11)}        # points, so neighbouring labels don't collide

def label(name, row):
    """A variable's name with † if untrusted and ‡ if it has few targets."""
    return name + ("†" if "untrusted" in row["flags"] else "") + ("‡" if "few targets" in row["flags"] else "")

def relative(row, key):
    """Contrast ``key``'s relative Δ and its SE, in percent, and whether it is SE-separated."""
    c = row["contrasts"][key]
    return 100 * c["relative"], 100 * c["relative_se"], c["se_separated"]

def style(ax):
    """The house style for an axis: muted spines and ticks, light grid behind."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_axisbelow(True)

def deltas(record):
    """Figure: every variable's relative Δ ± SE, for the best variant and for Ext 2."""
    rows = record["variables"]
    order = sorted(rows, key=lambda n: rows[n]["contrasts"]["best"]["relative"])
    y = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 9.5), sharey=True, constrained_layout=True)
    for ax, key in zip(axes, ("best", "ext2")):
        values = [relative(rows[n], key) for n in order]
        for yi, (x, se, separated) in zip(y, values):
            ax.plot([x - se, x + se], [yi, yi], color=SERIES, linewidth=1.2, alpha=0.8)
            ax.plot(x, yi, "o", markersize=6, markeredgewidth=1.5, markeredgecolor=SERIES,
                    markerfacecolor=SERIES if separated else "white", zorder=3)
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_xlim(-25, 25)                                        # pH's Ext 2 Δ (+160%, †) runs off the edge
        clipped = [(yi, x) for yi, (x, _, _) in zip(y, values) if abs(x) > 25]
        for yi, x in clipped:
            ax.annotate(f"{x:+.0f}% →" if x > 0 else f"← {x:.0f}%", (24.5 if x > 0 else -24.5, yi),
                        ha="right" if x > 0 else "left", va="center", fontsize=7, color=MUTED)
        ax.set_title(record["contrasts"][key], color=INK, fontsize=11)
        ax.set_xlabel("Δ in test MAE, % of the reference variant's (negative is a gain)", color=MUTED, fontsize=8.5)
        style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label(n, rows[n]) for n in order], fontsize=8, color=INK)
    fig.text(0.5, -0.01, "Each variable's paired Δ ± SE over seeds 42–46, random regime, 10% random holdout. "
             "Filled: Δ ± SE clears 0. † MAE not to trust (known bad values). ‡ fewer than "
             f"{record['few_targets']} held-out values.", ha="center", va="top", fontsize=8, color=MUTED, wrap=True)
    return fig

def autocorrelation(record):
    """Figure: Ext 2's relative Δ against each variable's lag-1 autocorrelation."""
    rows, h = record["variables"], record["hypothesis"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    for name in h["variables"]:
        x = rows[name]["autocorrelation"]["lag1"]
        dy, se, separated = relative(rows[name], "ext2")
        ax.plot([x, x], [dy - se, dy + se], color=SERIES, linewidth=1.2, alpha=0.8)
        ax.plot(x, dy, "o", markersize=7, markeredgewidth=1.5, markeredgecolor=SERIES,
                markerfacecolor=SERIES if separated else "white", zorder=3)
        ax.annotate(name, (x, dy), xytext=LABEL_OFFSETS.get(name, (6, 3)), textcoords="offset points", fontsize=8, color=INK,
                    fontweight="bold" if name in h["named"] else "normal")
    ax.axhline(0, color=MUTED, linewidth=0.9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    s = h["spearman"]["ext2"]
    ax.set_title(f"Ext 2 − base by autocorrelation (Spearman ρ = {s['rho']:+.2f}, p = {s['p']:.2f})".replace("-", "−"),
                 color=INK, fontsize=10.5)
    ax.set_xlabel("Autocorrelation one hour apart (training split)", color=MUTED, fontsize=9)
    ax.set_ylabel("Δ in test MAE, % of base's (negative is a gain)", color=MUTED, fontsize=9)
    style(ax)
    return fig

def main(argv=None):
    """The command line: M9-2's figures."""
    parser = argparse.ArgumentParser(description="M9-2's figures.")
    parser.add_argument("--data", type=Path, default=OUT / "per_variable.json")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    record = json.loads(args.data.read_text())
    for name, fig in (("per_variable_deltas", deltas(record)), ("per_variable_autocorrelation", autocorrelation(record))):
        for suffix in ("png", "pdf"):
            fig.savefig(args.out / f"{name}.{suffix}", dpi=200, bbox_inches="tight", facecolor="white")
        print(f"wrote {args.out / name}.png and .pdf")

if __name__ == "__main__":
    main()
