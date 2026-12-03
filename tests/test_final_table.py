"""The final results table (M9-1): the committed record against its sources, the best-config rule, the
inference times, the summary's claims, and the refusal of a headline, ablation or latency record that is not
of the sweep's results store or the runs' scoring."""
import json

import pytest
from conftest import CONFIG, ROOT
from diffusion.final_table import best_config, consistent, final, main, summary
from diffusion.headline import paired
from diffusion.results import sweep_plan

RESULTS = ROOT / "results"

def real(name):
    return json.loads((RESULTS / name).read_text())

def check(headline_record=None, ablation=None):
    consistent(headline_record if headline_record is not None else real("headline.json"),
               ablation if ablation is not None else real("ablation.json"), real("sweep.json"),
               real("sweep_manifest.json"), real("baselines.json"), real("learned_baseline.json"), CONFIG["protocol"],
               list(sweep_plan()))

def record(latency=None):
    return final(real("headline.json"), real("ablation.json"), latency if latency is not None else real("latency.json"),
                 CONFIG["protocol"], {})

def contrast(ablation, study, variant, value, holdout):
    [row] = [r for r in ablation["studies"][study]["contrasts"]
             if (r["variant"], r["value"], r["holdout"]) == (variant, value, holdout)]
    return row

def set_delta(row, per_seed):
    """Give an ablation contrast these per-seed Δs, over all patients and without the bad-value patients."""
    row["delta"] = paired(per_seed)
    row["delta_without"] = paired(per_seed)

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
    # 256 passes too (95% CI −0.0068 to −0.0008 against 64), but 256 − 128 is +0.0010 ± 0.0009: not better.
    # Per seed, 256 − 128 = (+0.0028679, −0.0001627, +0.0002803) from the two contrasts' per-seed Δs
    assert {(row["value"], row["passes"]) for row in best["read"] if row["study"] == "d_model"} == {(128, True), (256, True)}
    [versus] = best["versus"]
    assert (versus["value"], versus["against"], versus["better"]) == (256, 128, False)
    assert versus["delta"]["mean"] == pytest.approx(0.0009952, abs=1e-7)
    # Ext 1 block-aware's depths 1 and 3 are worse than 2 on some holdout and pass on none: the sweep's 2 stays
    for regime, variant in (("random", "base"), ("random", "ext1"), ("random", "ext2"), ("block-aware", "base"),
                            ("block-aware", "ext1")):
        assert "moved" not in best_config(ablation, regime, variant)
    assert best_config(ablation, "random", "base")["why"] == []

def test_a_costlier_value_replaces_the_cheapest_only_if_it_beats_it():
    ablation = real("ablation.json")
    d128 = contrast(ablation, "d_model", "ext1+2", 128, "random/0.1")["delta"]["per_seed"]
    offsets = {"42": -0.010, "43": -0.011, "44": -0.012}
    set_delta(contrast(ablation, "d_model", "ext1+2", 256, "random/0.1"),
              {seed: d128[seed] + offsets[seed] for seed in d128})        # 256 − 128 about −0.011, CI excluding 0
    best = best_config(ablation, "random", "ext1+2")
    assert best["settings"]["d_model"] == 256 and best["versus"][0]["better"]
    # if 128 no longer passes, 256 is the cheapest that does and needs no comparison
    set_delta(contrast(ablation, "d_model", "ext1+2", 128, "random/0.1"), {"42": -0.006, "43": 0.001, "44": -0.004})
    best = best_config(ablation, "random", "ext1+2")
    assert best["settings"]["d_model"] == 256 and best["versus"] == []

def test_a_costlier_value_must_beat_the_cheaper_on_every_holdout():
    ablation = real("ablation.json")
    for holdout in ("random/0.1", "block/0.1"):     # depths 1 and 3 both pass against 2 for Ext 1 block-aware
        set_delta(contrast(ablation, "encoder_layers", "ext1", 1, holdout), {"42": -0.003, "43": -0.0031, "44": -0.0032})
    set_delta(contrast(ablation, "encoder_layers", "ext1", 3, "random/0.1"), {"42": -0.013, "43": -0.0132, "44": -0.0131})
    set_delta(contrast(ablation, "encoder_layers", "ext1", 3, "block/0.1"), {"42": -0.0035, "43": -0.0030, "44": -0.0029})
    # 3 − 1 per seed: (−0.0100, −0.0101, −0.0099) on random, better; (−0.0005, +0.0001, +0.0003) on block, not
    best = best_config(ablation, "block-aware", "ext1")
    assert [v["better"] for v in best["versus"]] == [True, False] and best["settings"]["encoder_layers"] == 1

def test_a_best_config_whose_depth_moved_has_no_inference_row():
    ablation = real("ablation.json")
    for holdout in ("random/0.1", "block/0.1"):     # Ext 1 block-aware moves to 1 layer, which M8-2 did not time
        set_delta(contrast(ablation, "encoder_layers", "ext1", 1, holdout), {"42": -0.003, "43": -0.0031, "44": -0.0032})
    found = final(real("headline.json"), ablation, real("latency.json"), CONFIG["protocol"], {})
    assert found["best_config"]["block-aware"]["ext1"]["moved"] == "encoder_layers"
    assert [row["label"] for row in found["inference"]["rows"] if row["best_config"]] == [
        "Ext 1+2 at d_model 128 (best config, random regime)"]

def test_a_harm_whose_post_hoc_read_is_a_gain_does_not_stay_separated():
    found = record()
    [row] = [r for r in found["post_hoc"]["contrasts"] if r["name"] == "Ext 2 − base, HR"]
    row["delta_without"] = paired({str(seed): -0.001 - 0.0001 * i for i, seed in enumerate(range(42, 47))})
    assert "none of them stays separated" in summary(found)

def test_a_value_better_by_one_se_with_a_ci_including_0_stays_put():
    ablation = real("ablation.json")
    for holdout in ("random/0.1", "block/0.1"):     # mean −0.0025, SE 0.0009: 2.9 SE, but CI −0.0062 to +0.0012
        set_delta(contrast(ablation, "encoder_layers", "ext1", 1, holdout), {"42": -0.004, "43": -0.001, "44": -0.0025})
    assert best_config(ablation, "block-aware", "ext1")["settings"]["encoder_layers"] == 2
    for holdout in ("random/0.1", "block/0.1"):     # CI −0.0033 to −0.0029: now it passes
        set_delta(contrast(ablation, "encoder_layers", "ext1", 1, holdout), {"42": -0.003, "43": -0.0031, "44": -0.0032})
    assert best_config(ablation, "block-aware", "ext1")["settings"]["encoder_layers"] == 1

def test_a_value_moves_only_if_better_on_every_holdout_and_two_moves_are_refused():
    ablation = real("ablation.json")
    better = {"42": -0.010, "43": -0.011, "44": -0.012}
    set_delta(contrast(ablation, "encoder_layers", "ext1+2", 1, "random/0.1"), better)   # the block one stays null
    assert best_config(ablation, "random", "ext1+2")["settings"]["encoder_layers"] == 2
    set_delta(contrast(ablation, "encoder_layers", "ext1+2", 1, "block/0.1"), better)    # now both, beside d_model 128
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

@pytest.mark.parametrize(("field", "value"), [("gpu", "NVIDIA RTX PRO 6000 Blackwell"), ("units", "raw")])
def test_an_ablation_on_another_gpu_or_in_other_units_is_refused(field, value):
    ablation = real("ablation.json")
    ablation[field] = value
    with pytest.raises(ValueError, match="the ablation ran on"):
        check(ablation=ablation)

def test_the_inference_rows_are_the_variants_at_the_sweeps_config_and_the_best_config():
    latency, timing = real("latency.json"), record()["inference"]
    assert [row["label"] for row in timing["rows"]] == ["base", "Ext 1", "Ext 2", "Ext 1+2",
                                                        "Ext 1+2 at d_model 128 (best config, random regime)"]
    points = latency["points"]
    for row, point in zip(timing["rows"], ("base", "ext1", "ext2", "ext1+2", "ext1+2_d128")):
        assert row["seconds_per_patient"] == points[point]["seconds_per_patient"]
        assert row["weights"] == points[point]["weights"]
    best = timing["rows"][-1]                       # 3.241 s against base's 2.266 and Ext 1+2's 2.273 at d_model 64
    assert round(best["times_base"], 2) == 1.43 and round(best["times_sweep_config"], 3) == 1.426
    assert max(row["times_base"] for row in timing["rows"][:4]) == pytest.approx(2.273 / 2.266, abs=1e-3)

@pytest.mark.parametrize("change", [
    lambda latency: latency.update(complete=False),
    lambda latency: latency["machine"].update(gpu="NVIDIA A100-SXM4-40GB"),
    lambda latency: latency["machine"].update(tf32=False),
    lambda latency: latency["protocol"].update(n_samples=50),
    lambda latency: latency["protocol"].update(batch_size=8),
])
def test_a_latency_record_not_of_the_runs_scoring_is_refused(change):
    latency = real("latency.json")
    change(latency)
    with pytest.raises(ValueError, match="not of the runs' scoring"):
        record(latency)

def test_the_summary_states_the_verdicts_and_their_caveats():
    text = record()["summary"]
    # of the 10 contrasts vs. base, 4 are SE-separated, all harms (Ext 2 on both holdouts, Ext 1's random-regime
    # block read, Ext 2 on HR), and no 95% CI excludes 0 (results/headline.md)
    assert text.startswith("No extension separates from base as a gain: of the 10 contrasts against base, 4 are "
                           "SE-separated (all of them harms) and none has a 95% CI that excludes 0.")
    assert "0.0053 (Ext 1), 0.0021 (Ext 2), 0.0047 (Ext 1+2), 0.0018 (Ext 1's block contrast)" in text
    assert "only Ext 2 − base, HR (random regime, random holdout) stays separated" in text
    # the interaction: 6 of 6 separated and 3 CIs excluding 0; without the 12, 1 separated and none excluding 0
    assert ("6 of its 6 contrasts are SE-separated (all of them gains) and 3 have a 95% CI that excludes 0, but "
            "without the 12 (post-hoc) 1 stays separated and none has a CI that excludes 0, so most of it comes from "
            "those patients; it is not asserted.") in text
    assert "for 1.43 times its inference time at d_model 64" in text
    assert "Base was never trained at d_model 128" in text

def test_the_summary_counts_a_gain_when_there_is_one():
    found = record()
    [row] = [r for r in found["contrasts"] if r["group"] == "main" and r["name"] == "Ext 1 − base"]
    row.update(se_separated=True, ci_excludes_0=True, delta=paired({"42": -0.004, "43": -0.0041, "44": -0.0042}))
    assert summary(found).startswith("Of the 10 contrasts against base, 5 are SE-separated (1 gain and 4 harms) and "
                                     "1 has a 95% CI that excludes 0.")
