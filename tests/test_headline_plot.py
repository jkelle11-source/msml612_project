import json
from pathlib import Path

import pytest
from diffusion.headline_plot import ROWS, rows

RECORD = Path(__file__).resolve().parents[1] / "results" / "headline.json"
T_4DF = 2.7764451051977987                     # Student's t, 97.5% point at 4 degrees of freedom (tables)

def contrast(name, regime, holdout, mean, se=0.001, separated=False):
    return {"name": name, "regime": regime, "holdout": holdout, "se_separated": separated,
            "delta": {"mean": mean, "se": se, "ci95": [mean - 2 * se, mean + 2 * se]}}

def fake_record():
    """Every contrast the plot reads, with a distinct mean, plus three with a plotted name in another cell."""
    plotted = [contrast(name, regime, holdout, mean=0.001 * (i + 1), separated=i % 2 == 0)
               for i, (_, name, regime, holdout) in enumerate(ROWS)]
    others = [contrast("Ext 1 − base", "random", "block/0.1", mean=-0.5),
              contrast("Ext 1 − base", "block-aware", "random/0.1", mean=-0.6),
              contrast("Ext 2 − base", "random", "block/0.1", mean=-0.7)]
    return {"contrasts": others[:1] + plotted[::-1] + others[1:]}      # shuffled: order comes from ROWS

def test_rows_pick_each_contrast_by_name_regime_and_holdout():
    got = rows(fake_record())
    assert [r["label"] for r in got] == [label for label, *_ in ROWS]
    assert [r["mean"] for r in got] == pytest.approx([0.001 * (i + 1) for i in range(len(ROWS))])
    assert [r["se_separated"] for r in got] == [i % 2 == 0 for i in range(len(ROWS))]
    for r in got:
        assert (r["low"], r["high"]) == pytest.approx((r["mean"] - 2 * r["se"], r["mean"] + 2 * r["se"]))

def test_a_missing_or_doubled_contrast_is_refused():
    record = fake_record()
    doubled = {"contrasts": record["contrasts"] + [contrast("Ext 2 − base, HR", "random", "random/0.1", 0.0)]}
    with pytest.raises(ValueError, match="2 contrasts named 'Ext 2 − base, HR'"):
        rows(doubled)
    missing = {"contrasts": [c for c in record["contrasts"] if c["regime"] != "block-aware"]}
    with pytest.raises(ValueError, match="0 contrasts named 'Ext 1 − base' \\(block-aware"):
        rows(missing)

def test_the_committed_record_gives_the_reports_table_2():
    got = rows(json.loads(RECORD.read_text()))
    # Table 2 of Docs/final_report.tex, typed from results/headline.md
    table_2 = [(-0.0002, 0.0018, -0.0053, 0.0049), (0.0031, 0.0019, -0.0021, 0.0083),
               (-0.0011, 0.0013, -0.0047, 0.0024), (0.0007, 0.0009, -0.0018, 0.0031),
               (0.0008, 0.0005, -0.0005, 0.0021), (0.0001, 0.0005, -0.0014, 0.0016)]
    for row, (mean, se, low, high) in zip(got, table_2):
        assert [round(row[k], 4) for k in ("mean", "se", "low", "high")] == [mean, se, low, high]
        # the CI is the 5-seed t interval around the mean
        assert (row["low"], row["high"]) == pytest.approx((row["mean"] - T_4DF * row["se"],
                                                          row["mean"] + T_4DF * row["se"]), abs=1e-6)
    # Ext 2 and Ext 2 on HR clear ±1 SE (harms); the other four do not
    assert [r["se_separated"] for r in got] == [False, True, False, False, True, False]

def test_the_figure_fills_only_separated_contrasts():
    pytest.importorskip("matplotlib")                              # the optional ``plots`` dependency group
    from diffusion.headline_plot import SERIES, figure
    from matplotlib.colors import to_rgba
    got = rows(fake_record())
    fig = figure(got)
    ax = fig.axes[0]
    markers = [line for line in ax.lines if line.get_marker() == "o"]
    assert len(markers) == len(ROWS)
    for line, row in zip(markers, got):
        face = to_rgba(line.get_markerfacecolor())
        assert face == (to_rgba(SERIES) if row["se_separated"] else to_rgba("white"))
        assert line.get_xdata()[0] == pytest.approx(row["mean"])
    assert line.get_ydata()[0] == 0                                # the last row is drawn at the bottom
    dashed = [line for line in ax.lines if line.get_linestyle() not in ("-", "None")]
    assert [line.get_xdata()[0] for line in dashed] == [-0.01]                # §6's targeted gain of 0.01
    assert ax.get_yticklabels()[-1].get_text().startswith(ROWS[0][0])        # the first row is at the top
