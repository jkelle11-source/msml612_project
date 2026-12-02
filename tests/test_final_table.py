"""The final results table (M9-1): the committed record against its sources, the best-config rule, and the
refusal of a headline or ablation record that is not of the sweep's results store."""
import json

import pytest
from conftest import CONFIG, ROOT
from diffusion.final_table import best_config, consistent, main
from diffusion.results import sweep_plan

RESULTS = ROOT / "results"

def real(name):
    return json.loads((RESULTS / name).read_text())

def check(headline_record=None, ablation=None):
    consistent(headline_record if headline_record is not None else real("headline.json"),
               ablation if ablation is not None else real("ablation.json"), real("sweep.json"),
               real("sweep_manifest.json"), real("baselines.json"), real("learned_baseline.json"), CONFIG["protocol"],
               list(sweep_plan()))

def test_the_committed_record_matches_its_sources(tmp_path):
    out, md = tmp_path / "final.json", tmp_path / "final.md"
    main(["--out", str(out), "--md", str(md)])
    assert out.read_text() == (RESULTS / "final.json").read_text()
    assert md.read_text() == (RESULTS / "final.md").read_text()

def test_ext1_2_moves_to_d_model_128_and_no_other_cell_moves():
    ablation = real("ablation.json")
    best = best_config(ablation, "random", "ext1+2")
    assert best["settings"] == {"d_model": 128, "steps": 50, "encoder_layers": 2} and best["moved"] == "d_model"
    assert [row["value"] for row in best["rows"]] == [128] and set(best["mae"]) == {"random/0.1"}
    # Ext 1 block-aware's depths 1 and 3 are SE-separated, but worse: the sweep's 2 stays
    for regime, variant in (("random", "base"), ("random", "ext1"), ("random", "ext2"), ("block-aware", "base"),
                            ("block-aware", "ext1")):
        assert "moved" not in best_config(ablation, regime, variant)
    assert best_config(ablation, "random", "base")["why"] == []

def test_of_the_values_separated_better_the_largest_gain_wins():
    ablation = real("ablation.json")
    [row] = [r for r in ablation["studies"]["d_model"]["contrasts"] if r["value"] == 256]
    row["delta"]["mean"] = -0.01
    assert best_config(ablation, "random", "ext1+2")["settings"]["d_model"] == 256

def test_a_value_moves_only_if_separated_better_on_every_holdout_and_two_moves_are_refused():
    ablation = real("ablation.json")
    rows = [r for r in ablation["studies"]["encoder_layers"]["contrasts"] if (r["variant"], r["value"]) == ("ext1+2", 1)]
    by_holdout = {row["holdout"]: row for row in rows}
    by_holdout["random/0.1"]["delta"]["mean"] = -0.01          # better on the random holdout, null on the block one
    assert best_config(ablation, "random", "ext1+2")["settings"]["encoder_layers"] == 2
    by_holdout["block/0.1"].update(se_separated=True)
    by_holdout["block/0.1"]["delta"]["mean"] = -0.01           # now better on both, beside d_model 128
    with pytest.raises(ValueError, match="never trained together"):
        best_config(ablation, "random", "ext1+2")

def test_a_headline_record_not_of_the_store_is_refused():
    headline_record = real("headline.json")
    headline_record["variants"]["random"]["ext1+2"]["random/0.1"]["mae"]["mean"] += 1e-9
    with pytest.raises(ValueError, match="variants differ"):
        check(headline_record=headline_record)

@pytest.mark.parametrize(("field", "refusal"), [("per_seed", "not the sweep's runs"),
                                                ("mae_without", "not the headline's")])
def test_an_ablation_whose_sweep_value_is_not_the_sweeps_is_refused(field, refusal):
    ablation = real("ablation.json")
    cell = ablation["studies"]["d_model"]["cells"]["random"]["ext1+2"]["random/0.1"]["64"]
    cell[field]["42" if field == "per_seed" else "mean"] += 1e-9
    with pytest.raises(ValueError, match=refusal):
        check(ablation=ablation)
