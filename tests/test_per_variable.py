import copy
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import CONFIG, RAW_DIR
from data.physionet import known_bad_values
from diffusion.per_variable import (BEST, MIN_PAIRS, UNTRUSTED, autocorrelation, held_out_counts, markdown, per_variable,
                                    ranks, seed_flip_test, spearman, variable_row, without_bad_value_patients)
from diffusion.score import holdout_masker
from eval import masked_mae, per_variable_mae

needs_raw_data = pytest.mark.skipif(not RAW_DIR.exists(), reason="raw Set A not downloaded")
PROTOCOL = CONFIG["protocol"]
SEEDS = ("42", "43", "44", "45", "46")
VARIANTS = ("base", "ext1", "ext2", "ext1+2")

def fake_store(features, shift):
    """Random-regime runs whose per-variable MAE is 0.5, plus ``shift[variant][variable]`` and a seed wobble."""
    runs = {}
    for variant in VARIANTS:
        for i, seed in enumerate(SEEDS):
            per_variable = {f: 0.5 + shift.get(variant, {}).get(f, 0.0) + 0.001 * (i - 2) * (variant == "ext1+2")
                            for f in features}
            runs.setdefault(variant, {})[seed] = {"run": f"{variant}_random_seed{seed}", "scores": {"random/0.1": {
                "mae": float(np.mean(list(per_variable.values()))), "per_variable_mae": per_variable}}}
    return {"runs": {"random": runs}}

@pytest.fixture(scope="module")
def features(small_dataset):
    return [str(f) for f in small_dataset["features"]]

# --- statistics ---------------------------------------------------------------------------------

def test_ranks_give_ties_their_mean_rank():
    assert ranks([3.0, 1.0, 2.0, 2.0]).tolist() == [4.0, 1.0, 2.5, 2.5]

def test_spearman_of_a_monotone_pair_is_one_and_rare_under_permutation():
    x = np.arange(12.0)
    s = spearman(x, x ** 3, permutations=2000)
    assert s["rho"] == pytest.approx(1.0) and s["p"] < 0.01 and s["n"] == 12
    falling = spearman(x, -x, permutations=2000)
    assert falling["rho"] == pytest.approx(-1.0) and falling["p"] < 0.01        # two-sided: rare in either direction

def test_spearman_is_reproducible():
    x, y = np.random.default_rng(0).normal(size=(2, 10))
    assert spearman(x, y, permutations=500) == spearman(x, y, permutations=500)

def test_spearman_records_the_seed_its_p_value_was_drawn_with():
    x, y = np.random.default_rng(0).normal(size=(2, 10))
    assert spearman(x, y, permutations=50)["seed"] == 9                  # PERMUTATION_SEED (M10-1 review)
    other = spearman(x, y, permutations=50, seed=3)
    assert other["seed"] == 3 and other == spearman(x, y, permutations=50, seed=3)

def test_seed_flip_test_by_hand():
    """One variable whose Δ is −1 at all 5 seeds: a separated gain, |gains − harms| = 1. Flipped so that k seeds
    are negative: k = 0 or 5 gives SE 0 (separated); k = 1 or 4 gives |mean| 0.6 against SE 0.4 (separated);
    k = 2 or 3 gives |mean| 0.2 against SE 0.49 (not). So 1 + 5 + 5 + 1 = 12 of 32 patterns reach 1."""
    seeds = ("42", "43", "44", "45", "46")
    one = seed_flip_test([{s: -1.0 for s in seeds}])
    assert (one["gains"], one["harms"]) == (1, 0) and one["p"] == pytest.approx(12 / 32)
    assert one["patterns"] == 32 and one["smallest_p"] == pytest.approx(2 / 32)
    even = seed_flip_test([{s: -1.0 for s in seeds}, {s: 1.0 for s in seeds}])      # 1 gain, 1 harm: |0| always reached
    assert (even["gains"], even["harms"]) == (1, 1) and even["p"] == 1.0

# --- autocorrelation ----------------------------------------------------------------------------

def test_autocorrelation_is_one_hour_apart_and_needs_enough_pairs(small_dataset):
    dataset = copy.deepcopy(small_dataset)
    hr, na = list(dataset["features"]).index("HR"), list(dataset["features"]).index("Na")
    dataset["mask"][:, :, hr] = 1                                   # every hour charted: 47 pairs a patient
    level = np.random.default_rng(0).normal(size=(len(dataset["mask"]), 1))
    dataset["values"][:, :, hr] = level + 0.01 * np.arange(48)      # each patient its own slow line: r near 1
    found = autocorrelation(dataset)
    assert found["HR"]["pairs"] == 47 * len(dataset["train_idx"]) >= MIN_PAIRS
    assert found["HR"]["lag1"] > 0.99 and found["HR"]["observed"] == 1.0 and found["HR"]["median_gap_hours"] == 1.0
    assert found["Na"]["lag1"] is None and found["Na"]["pairs"] < MIN_PAIRS    # 8 values a patient: too few pairs
    assert found["Na"]["lag1_within"] is None
    assert dataset["mask"][:, :, na].sum() > 0

def test_within_patient_autocorrelation_removes_each_patients_level(small_dataset):
    """Each patient's HR is its own level plus independent hourly noise: pooled over patients, values one hour
    apart correlate through the levels (variance 1 against 0.01: r near 1); within a patient they don't
    (r near 0, a little below from removing the patient's own mean)."""
    dataset = copy.deepcopy(small_dataset)
    hr = list(dataset["features"]).index("HR")
    rng = np.random.default_rng(1)
    dataset["mask"][:, :, hr] = 1
    dataset["values"][:, :, hr] = rng.normal(size=(len(dataset["mask"]), 1)) + 0.1 * rng.normal(size=(len(dataset["mask"]), 48))
    found = autocorrelation(dataset)["HR"]
    assert found["lag1"] > 0.95 and abs(found["lag1_within"]) < 0.15

@needs_raw_data
def test_on_set_a_the_vitals_have_one_and_the_labs_do_not(set_a):
    found = autocorrelation(set_a)
    assert found["HR"]["lag1"] == pytest.approx(0.891, abs=0.001)
    assert found["HR"]["lag1_within"] == pytest.approx(0.670, abs=0.001)
    assert found["SysABP"]["lag1"] == pytest.approx(0.710, abs=0.001)
    assert all(found[lab]["lag1"] is None for lab in ("BUN", "Creatinine", "Na", "Albumin", "Cholesterol"))
    # the bad values are left out: with them, pH's r falls to 0.556 and Temp's to 0.489
    assert found["pH"]["lag1"] == pytest.approx(0.740, abs=0.001)
    assert found["Temp"]["lag1"] == pytest.approx(0.936, abs=0.001)

@needs_raw_data
def test_on_set_a_the_held_out_counts_are_the_random_holdouts(set_a):
    counts = held_out_counts(set_a, PROTOCOL)
    assert sum(counts.values()) == 26027                            # results/headline.md: 26,027 targets per holdout
    assert (counts["HR"], counts["pH"], counts["TroponinI"]) == (3490, 445, 7)

@needs_raw_data
def test_the_committed_record_is_the_stores(set_a):
    """results/per_variable.json is what the committed sweep store gives, apart from the post-hoc column (which
    needs the sweep's medians). TroponinT's 30 held-out values sit on the ‡ boundary: fewer than 30 is flagged."""
    root = Path(__file__).resolve().parents[1] / "results"
    committed = json.loads((root / "per_variable.json").read_text())
    record = json.loads(json.dumps(per_variable(json.loads((root / "sweep.json").read_text()), set_a, PROTOCOL)))
    for contrast in [*(c for row in committed["variables"].values() for c in row["contrasts"].values()),
                     *committed["hypothesis"]["named"].values()]:
        contrast.pop("without_bad_value_patients", None)
    assert {**committed, "post_hoc": None} == record
    rows = record["variables"]
    assert rows["TroponinT"]["held_out"] == 30 and "few targets" not in rows["TroponinT"]["flags"]
    assert "few targets" in rows["TroponinI"]["flags"]

# --- the record ---------------------------------------------------------------------------------

# Ext 1+2's seed wobble, 0.001 · (−2..2), gives every Ext 1+2 − base Δ an SE of 0.001 · 1.581 / √5 = 0.000707, so
# its 95% CI half-width is 2.776 · 0.000707 = 0.00196. K's −0.001 clears 1 SE but not 2 or the CI; Mg's +0.0002 is
# a harm by sign that does not separate.
SHIFT = {"ext1+2": {"HR": -0.05, "Na": 0.02, "GCS": -0.01, "K": -0.001, "Mg": 0.0002},
         "ext1": {"HR": -0.02}, "ext2": {"HR": 0.01, "pH": 0.3}}

@pytest.fixture(scope="module")
def record(small_dataset, features):
    return per_variable(fake_store(features, SHIFT), small_dataset, PROTOCOL)

def test_every_variable_has_its_three_contrasts(record, features, small_dataset):
    assert set(record["variables"]) == set(features) and len(features) == 35
    hr = record["variables"]["HR"]
    assert set(hr["contrasts"]) == {"best", "ext2", "ext2_beside_ext1"}
    best = hr["contrasts"]["best"]
    assert best["name"] == "Ext 1+2 − base" and best["delta"] == pytest.approx(-0.05)
    assert best["relative"] == pytest.approx(-0.1) and best["reference_mae"] == pytest.approx(0.5)
    assert best["se_separated"] and best["relative_se"] == pytest.approx(best["se"] / 0.5)
    assert hr["mae"][BEST]["standardized"] == pytest.approx(0.45)
    std = float(small_dataset["std"][features.index("HR")])
    assert hr["mae"]["base"]["raw"] == pytest.approx(0.5 * std) and best["raw"] == pytest.approx(-0.05 * std)
    beside = hr["contrasts"]["ext2_beside_ext1"]                    # Ext 1+2 − Ext 1: −0.05 − (−0.02)
    assert beside["name"] == "Ext 1+2 − Ext 1" and beside["delta"] == pytest.approx(-0.03)
    assert beside["relative"] == pytest.approx(-0.03 / 0.48)

def test_rankings_and_tally(record):
    ranking = record["rankings"]["best"]
    assert ranking["improvers"][:3] == ["HR", "GCS", "K"] and ranking["worst"][0] == "Na"
    assert record["rankings"]["ext2"]["worst"][0] == "pH"
    tally = record["tally"]["best"]
    assert tally["of"] == 35 and tally["expected_by_chance"] == pytest.approx(13.1)
    assert tally["gains"] == 3 and tally["harms"] == 1 and tally["negative"] == 3     # K a gain; Mg not separated
    assert tally["ci_excludes_0"] == 3                                               # HR, GCS, Na; not K
    assert tally["split_test"]["patterns"] == 32 and tally["split_test"]["note"].startswith("exploratory")

def test_untrusted_and_few_target_variables_are_flagged(record):
    for name in UNTRUSTED:
        assert "untrusted" in record["variables"][name]["flags"]
    assert "untrusted" not in record["variables"]["HR"]["flags"]
    assert all(("few targets" in row["flags"]) == (row["held_out"] < record["few_targets"])
               for row in record["variables"].values())

def test_the_hypothesis_uses_the_named_variables_and_leaves_the_untrusted_out(small_dataset, features, monkeypatch):
    """On the fake patients no variable reaches 1,000 hourly pairs, so the threshold is lowered and HR charted
    every hour: the untrusted PaCO2 and PaO2 (fake values in range) then have an autocorrelation to leave out."""
    dataset = copy.deepcopy(small_dataset)
    hr = features.index("HR")
    dataset["mask"][:, :, hr] = 1
    dataset["values"][:, :, hr] = np.random.default_rng(0).normal(size=(len(dataset["mask"]), 1)) + 0.01 * np.arange(48)
    monkeypatch.setattr("diffusion.per_variable.MIN_PAIRS", 5)
    # Ext 2's Δ differs by variable, so each ρ depends on its own autocorrelation's ranks
    shift = {**SHIFT, "ext2": {**{f: 0.001 * k for k, f in enumerate(features)}, "HR": 0.01}}
    record = per_variable(fake_store(features, shift), dataset, PROTOCOL)
    h, rows = record["hypothesis"], record["variables"]
    assert set(h["named"]) == {"HR", "SysABP"} and h["named"]["HR"]["delta"] == pytest.approx(0.01)
    assert rows["PaCO2"]["autocorrelation"]["lag1"] is not None and rows["PaO2"]["autocorrelation"]["lag1"] is not None
    assert "HR" in h["variables"] and not set(h["variables"]) & set(UNTRUSTED)
    assert set(h["spearman"]) == set(h["spearman_within"]) == {"ext2", "ext2_beside_ext1"}
    assert h["spearman"]["ext2"]["n"] == h["spearman_within"]["ext2"]["n"] == len(h["variables"])
    for key, field in (("spearman", "lag1"), ("spearman_within", "lag1_within")):          # each against its own r
        assert h[key]["ext2"]["rho"] == pytest.approx(spearman(
            [rows[v]["autocorrelation"][field] for v in h["variables"]],
            [rows[v]["contrasts"]["ext2"]["relative"] for v in h["variables"]], permutations=10)["rho"])
    # the density check ranks the share of hours charted (HR 1, every other variable 8 of 48), over the trusted 31
    train = dataset["train_idx"]
    share = ((dataset["mask"][train] == 1) & ~known_bad_values(dataset)[train]).mean(axis=(0, 1))
    trusted = [v for v in features if v not in UNTRUSTED]
    expected = spearman([share[features.index(v)] for v in trusted],
                        [rows[v]["contrasts"]["best"]["relative"] for v in trusted], permutations=10)["rho"]
    assert record["density"]["variables"] == 31 and record["density"]["note"].startswith("exploratory")
    assert record["density"]["spearman"]["best"]["rho"] == pytest.approx(expected)

def test_the_markdown_marks_what_not_to_trust(record):
    text = markdown(record)
    assert "| pH†" in text and "| PaCO2†" in text and "| HR" in text and "do not edit by hand" in text
    assert "Does Ext 2 help most where autocorrelation is high?" in text and "within-patient" in text
    assert "without the 12" not in text                             # no post-hoc column without the medians
    assert "**−0.0500 ± 0.0007 (−10.0%)**" in text                  # HR's separated gain is bold
    assert "| 0.0000 ± 0.0007 (+0.0%) |" in text and "**0.0000 ±" not in text     # an unseparated 0 is not

# --- post-hoc: without the patients whose record holds a known bad value -------------------------

def medians_for(store, small_dataset, tmp_path):
    """A saved median for every run, and the store rewritten so each run's MAE is its median's."""
    idx = small_dataset["test_idx"]
    values, mask = small_dataset["values"][idx], small_dataset["mask"][idx]
    masker, _ = holdout_masker(PROTOCOL, values.shape[1:], "random", 0.1)
    _, target = masker(mask, small_dataset["record_ids"][idx])
    rng = np.random.default_rng(3)
    for variant, runs in store["runs"]["random"].items():
        for seed, run in runs.items():
            median = (values + rng.normal(scale=0.1, size=values.shape)).astype(np.float32)
            (tmp_path / run["run"]).mkdir()
            np.save(tmp_path / run["run"] / "median_test_random_0.1.npy", median)
            run["scores"]["random/0.1"]["mae"] = masked_mae(median, values, target)
            run["scores"]["random/0.1"]["per_variable_mae"] = dict(zip(
                (str(f) for f in small_dataset["features"]), per_variable_mae(median, values, target).tolist()))
    return store

@pytest.fixture
def first_patient_bad(monkeypatch, small_dataset):
    """The fake patients' values sit around 100, so every pH is out of range; say only the first test patient's is."""
    excluded = np.zeros(len(small_dataset["test_idx"]), dtype=bool)
    excluded[0] = True
    monkeypatch.setattr("diffusion.per_variable.bad_value_patients", lambda dataset: excluded)
    return excluded

def test_post_hoc_leaves_out_the_patients_with_a_bad_value(small_dataset, features, tmp_path, first_patient_bad):
    store = medians_for(fake_store(features, {}), small_dataset, tmp_path)
    clean = without_bad_value_patients(store, tmp_path, small_dataset, PROTOCOL)
    idx = small_dataset["test_idx"]
    values, mask = small_dataset["values"][idx], small_dataset["mask"][idx]
    masker, _ = holdout_masker(PROTOCOL, values.shape[1:], "random", 0.1)
    _, target = masker(mask, small_dataset["record_ids"][idx])
    median = np.load(tmp_path / "base_random_seed42" / "median_test_random_0.1.npy")
    expected = per_variable_mae(median[1:], values[1:], target[1:])[features.index("HR")]
    run = clean["runs"]["random"]["base"]["42"]["scores"]["random/0.1"]["per_variable_mae"]
    assert run["HR"] == pytest.approx(expected)
    everyone = store["runs"]["random"]["base"]["42"]["scores"]["random/0.1"]["per_variable_mae"]
    assert any(run[f] != pytest.approx(everyone[f]) for f in features)    # the patient's held-out values are gone
    record = per_variable(store, small_dataset, PROTOCOL, clean)
    assert "without_bad_value_patients" in record["variables"]["HR"]["contrasts"]["best"]
    assert "without the 12 (post-hoc)" in markdown(record)

def test_post_hoc_refuses_a_missing_median_or_another_scorings(small_dataset, features, tmp_path, first_patient_bad):
    store = medians_for(fake_store(features, {}), small_dataset, tmp_path)
    store["runs"]["random"]["ext2"]["43"]["scores"]["random/0.1"]["mae"] += 0.001
    (tmp_path / "base_random_seed44" / "median_test_random_0.1.npy").unlink()
    with pytest.raises(ValueError, match="base_random_seed44.*is missing.*ext2_random_seed43.*does not give the store's MAE|"
                                         "ext2_random_seed43.*does not give.*base_random_seed44.*is missing"):
        without_bad_value_patients(store, tmp_path, small_dataset, PROTOCOL)

def test_post_hoc_has_no_delta_where_every_held_out_value_was_left_out(features):
    """A variable whose held-out values all belong to the left-out patients has no MAE without them (NaN):
    its post-hoc Δ is None, not a NaN that would make the record invalid JSON."""
    store = fake_store(features, {})
    clean = copy.deepcopy(store)
    for runs in clean["runs"]["random"].values():
        for run in runs.values():
            run["scores"]["random/0.1"]["per_variable_mae"]["Mg"] = float("nan")
    row = variable_row(store, "Mg", 1.0, clean)
    assert all(c["without_bad_value_patients"] is None for c in row["contrasts"].values())
    json.dumps(row, allow_nan=False)
    assert variable_row(store, "HR", 1.0, clean)["contrasts"]["best"]["without_bad_value_patients"] is not None

# --- the figures --------------------------------------------------------------------------------

def test_the_figures_are_drawn(record):
    pytest.importorskip("matplotlib")                               # only with the plots group
    from diffusion.per_variable_plot import autocorrelation as by_autocorrelation, deltas
    assert len(deltas(record).axes) == 2 and len(by_autocorrelation(record).axes) == 1
