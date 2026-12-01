import copy

import numpy as np
import pytest
from conftest import CONFIG, RAW_DIR
from diffusion.per_variable import (BEST, MIN_PAIRS, UNTRUSTED, autocorrelation, markdown, per_variable, ranks, sign_test,
                                    spearman, without_bad_value_patients)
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
    assert spearman(x, -x, permutations=2000)["rho"] == pytest.approx(-1.0)

def test_spearman_is_reproducible():
    x, y = np.random.default_rng(0).normal(size=(2, 10))
    assert spearman(x, y, permutations=500) == spearman(x, y, permutations=500)

def test_sign_test_by_hand():
    assert sign_test(12, 3) == pytest.approx(2 * (1 + 15 + 105 + 455) / 2 ** 15)
    assert sign_test(3, 12) == sign_test(12, 3) and sign_test(0, 0) == 1.0 and sign_test(4, 4) == 1.0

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
    assert dataset["mask"][:, :, na].sum() > 0

@needs_raw_data
def test_on_set_a_the_vitals_have_one_and_the_labs_do_not(set_a):
    found = autocorrelation(set_a)
    assert found["HR"]["lag1"] == pytest.approx(0.891, abs=0.001)
    assert found["SysABP"]["lag1"] == pytest.approx(0.710, abs=0.001)
    assert all(found[lab]["lag1"] is None for lab in ("BUN", "Creatinine", "Na", "Albumin", "Cholesterol"))
    assert found["pH"]["lag1"] < 0.8                                # the bad values are left out (with them, r ≈ 1)

# --- the record ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def record(small_dataset, features):
    shift = {"ext1+2": {"HR": -0.05, "Na": 0.02, "GCS": -0.01}, "ext2": {"HR": 0.01, "pH": 0.3}}
    return per_variable(fake_store(features, shift), small_dataset, PROTOCOL)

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

def test_rankings_and_tally(record):
    ranking = record["rankings"]["best"]
    assert ranking["improvers"][:2] == ["HR", "GCS"] and ranking["worst"][0] == "Na"
    assert record["rankings"]["ext2"]["worst"][0] == "pH"
    tally = record["tally"]["best"]
    assert tally["of"] == 35 and tally["expected_by_chance"] == pytest.approx(13.1)
    assert tally["gains"] == 2 and tally["harms"] == 1 and tally["negative"] == 2

def test_untrusted_and_few_target_variables_are_flagged(record):
    for name in UNTRUSTED:
        assert "untrusted" in record["variables"][name]["flags"]
    assert "untrusted" not in record["variables"]["HR"]["flags"]
    assert all(("few targets" in row["flags"]) == (row["held_out"] < record["few_targets"])
               for row in record["variables"].values())

def test_the_hypothesis_uses_the_named_variables_and_leaves_the_untrusted_out(record):
    h = record["hypothesis"]
    assert set(h["named"]) == {"HR", "SysABP"} and h["named"]["HR"]["delta"] == pytest.approx(0.01)
    assert not set(h["variables"]) & set(UNTRUSTED)
    assert set(h["spearman"]) == {"ext2", "ext2_beside_ext1"}
    assert record["density"]["note"].startswith("exploratory")

def test_the_markdown_marks_what_not_to_trust(record):
    text = markdown(record)
    assert "| pH†" in text and "| PaCO2†" in text and "| HR" in text and "do not edit by hand" in text
    assert "Does Ext 2 help most where autocorrelation is high?" in text
    assert "without the 12" not in text                             # no post-hoc column without the medians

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

# --- the figures --------------------------------------------------------------------------------

def test_the_figures_are_drawn(record):
    pytest.importorskip("matplotlib")                               # only with the plots group
    from diffusion.per_variable_plot import autocorrelation as by_autocorrelation, deltas
    assert len(deltas(record).axes) == 2 and len(by_autocorrelation(record).axes) == 1
