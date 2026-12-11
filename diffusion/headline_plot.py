"""The report's forest plot of the headline contrasts, from ``results/headline.json``.

    uv run --group plots python -m diffusion.headline_plot     # results/headline_forest.png and .pdf

One row per contrast of the report's Table 2: each paired Δ vs. base (negative is a gain) with a thick bar
for ± SE and a thin one for the 95% CI, the marker filled when Δ ± SE clears 0. The dashed line is the
targeted gain of 0.01 (PROJECT_PLAN §6).
"""

import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
RECORD = RESULTS / "headline.json"
OUT = RESULTS / "headline_forest"
TARGET = -0.01                                             # §6's targeted gain, the dashed line
SERIES, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#5f5e59", "#e6e5e0"   # the other figures' colours

# (label, name, regime, holdout): the report's Table 2 rows, matched in headline.json's contrasts
ROWS = (
    ("Ext 1 − base", "Ext 1 − base", "random", "random/0.1"),
    ("Ext 2 − base", "Ext 2 − base", "random", "random/0.1"),
    ("Ext 1+2 − base", "Ext 1+2 − base", "random", "random/0.1"),
    ("Ext 1 − base (B)", "Ext 1 − base", "block-aware", "block/0.1"),
    ("Ext 2 − base, HR", "Ext 2 − base, HR", "random", "random/0.1"),
    ("Ext 2 − base, SysABP", "Ext 2 − base, SysABP", "random", "random/0.1"),
)

def rows(record, spec=ROWS):
    """The plotted contrasts, in ``spec``'s order: label, Δ, its SE, the 95% CI and the verdict.

    Each row must match exactly one of the record's contrasts by name, regime and holdout.
    """
    out = []
    for label, name, regime, holdout in spec:
        found = [c for c in record["contrasts"]
                 if (c["name"], c["regime"], c["holdout"]) == (name, regime, holdout)]
        if len(found) != 1:
            raise ValueError(f"{len(found)} contrasts named {name!r} ({regime} regime, {holdout} holdout), not 1")
        c = found[0]
        low, high = c["delta"]["ci95"]
        out.append({"label": label, "mean": c["delta"]["mean"], "se": c["delta"]["se"], "low": low, "high": high,
                    "se_separated": bool(c["se_separated"])})
    return out

def figure(plotted):
    """The forest plot of ``plotted`` (``rows``'s output), top row first."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 0.3 * len(plotted) + 0.65), constrained_layout=True)
    for i, row in enumerate(plotted):
        y = len(plotted) - 1 - i
        ax.plot([row["low"], row["high"]], [y, y], color=SERIES, linewidth=0.9, alpha=0.6, solid_capstyle="butt")
        ax.plot([row["mean"] - row["se"], row["mean"] + row["se"]], [y, y], color=SERIES, linewidth=3,
                solid_capstyle="butt")
        ax.plot(row["mean"], y, "o", markersize=4.5, markeredgewidth=1.2, markeredgecolor=SERIES,
                markerfacecolor=SERIES if row["se_separated"] else "white", zorder=3)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.axvline(TARGET, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.text(TARGET, len(plotted) - 0.45, " targeted gain", color=MUTED, fontsize=6, va="bottom", ha="left")
    ax.set_yticks(range(len(plotted)))
    minus = lambda s: s.replace("-", "−")           # a true minus sign, as on the axis
    ax.set_yticklabels([f"{row['label']}\n{minus(f'{row['mean']:+.4f}')} ± {row['se']:.4f}"
                        for row in reversed(plotted)])
    ax.set_ylim(-0.6, len(plotted) - 0.1)
    ax.set_xlim(-0.0125, 0.0105)
    ax.set_xlabel("Paired Δ test MAE vs. base (negative is a gain)", color=MUTED, fontsize=6.5)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="x", colors=MUTED, labelsize=6)
    ax.tick_params(axis="y", length=0, labelsize=6, labelcolor=INK)
    return fig

def main(argv=None):
    """The command line: the headline forest plot."""
    parser = argparse.ArgumentParser(description="The final report's forest plot of the headline contrasts.")
    parser.add_argument("--record", type=Path, default=RECORD, help="diffusion.headline's record")
    parser.add_argument("--out", type=Path, default=OUT, help="the figure's path, without a suffix")
    args = parser.parse_args(argv)
    fig = figure(rows(json.loads(args.record.read_text())))
    for suffix in ("png", "pdf"):                   # no creation date in the PDF, so a rebuild is byte-identical
        fig.savefig(args.out.with_suffix(f".{suffix}"), dpi=300, facecolor="white",
                    metadata={"CreationDate": None} if suffix == "pdf" else None)
    print(f"wrote {args.out}.png and .pdf")

if __name__ == "__main__":
    main()
