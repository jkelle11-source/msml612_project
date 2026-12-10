import copy
import hashlib
import json
import math
import shutil

import numpy as np
import pytest
import yaml
from conftest import CONFIG
from data.physionet import save_dataset
from diffusion.conformal import conformal_run, main, missingness_groups, report, splits, summarize
from eval import BlockEvalMasker, EvalMasker
from eval.conformal import EPS, conformal_quantile, evaluate_split, patient_scores, studentized_scores

# Patient 31 of the smoke test (M9-3, Lesson 3): 20 held-out scores. The 90% rule takes the
# ceil(0.9 * 20) = 18th smallest, 0.93; the max is 1.12; at level 0.5 the 10th smallest, 0.60.
P31 = [0.07, 0.19, 0.27, 0.27, 0.36, 0.36, 0.38, 0.40, 0.59, 0.60,
       0.61, 0.65, 0.67, 0.74, 0.84, 0.88, 0.92, 0.93, 1.04, 1.12]
SEVEN = [0.3, 1.1, 0.2, 0.9, 0.5, 0.8, 0.4]         # ceil(0.9 * 7) = 7: the 90% rule is the max, 1.1
HR = [0.005, 0.034, 0.054, 0.066, 0.104, 0.177, 0.236, 0.252, 0.717]     # Lesson 1's 9 residuals

# --- studentized_scores ------------------------------------------------------------------

def test_the_score_is_the_miss_in_spreads():
    s = studentized_scores(np.array([[[1.0, -0.5]]]), np.array([[[0.4, 0.5]]]), np.array([[[0.3, 0.25]]]), eps = 0)
    np.testing.assert_allclose(s, [[[2.0, 4.0]]])           # 0.6 / 0.3; 1.0 / 0.25

def test_eps_guards_a_zero_spread_and_widens_every_other():
    s = studentized_scores(np.array([[[1.0, 1.0]]]), np.array([[[0.4, 0.4]]]), np.array([[[0.0, 0.3]]]))
    np.testing.assert_allclose(s, [[[0.6 / EPS, 0.6 / (0.3 + EPS)]]])
    assert EPS == 1e-6 and np.isfinite(s).all()

def test_scores_are_float64_from_float32_inputs_which_are_left_alone():
    x, mu, sd = (np.full((2, 3, 4), v, np.float32) for v in (1.0, 0.5, 0.25))
    before = [a.copy() for a in (x, mu, sd)]
    s = studentized_scores(x, mu, sd)
    assert s.dtype == np.float64 and s.shape == (2, 3, 4)
    for a, b in zip((x, mu, sd), before):
        np.testing.assert_array_equal(a, b)

def test_float64_inputs_keep_their_precision():
    # 1 + 1e-9 is 1.0 in float32, which would make this miss 0 spreads instead of 1
    s = studentized_scores(np.array([[[1 + 1e-9]]]), np.array([[[1.0]]]), np.array([[[1e-9]]]), eps = 0)
    assert s[0, 0, 0] == pytest.approx(1.0, rel=1e-6)

# --- patient_scores ----------------------------------------------------------------------

@pytest.fixture
def three_patients():
    """(3, 4, 5): patient 31's 20 scores all held out; SEVEN held out among cells scored 99 (not held
    out, so they must never count); a patient with nothing held out. The target is float32, as
    EvalMasker gives it."""
    rng = np.random.default_rng(0)
    scores = np.full((3, 4, 5), 99.0)
    target = np.zeros((3, 4, 5), np.float32)
    scores[0], target[0] = rng.permutation(P31).reshape(4, 5), 1
    cells = rng.choice(20, 7, replace=False)
    scores[1].flat[cells], target[1].flat[cells] = SEVEN, 1
    return scores, target

def test_the_90_percent_rule_and_the_max(three_patients):
    scores, target = three_patients
    rule = patient_scores(scores, target)
    most = patient_scores(scores, target, rule = "max")
    np.testing.assert_allclose(rule[:2], [0.93, 1.1])
    np.testing.assert_allclose(most[:2], [1.12, 1.1])
    assert np.isnan(rule[2]) and np.isnan(most[2])
    assert isinstance(rule, np.ndarray) and rule.dtype == np.float64 and rule.shape == (3,)

def test_the_level_picks_the_ceil_level_m_th_smallest(three_patients):
    scores, target = three_patients
    np.testing.assert_allclose(patient_scores(scores, target, level = 0.5)[:2], [0.60, 0.5])   # 10th of 20; 4th of 7

def test_against_a_brute_force_on_random_patients():
    rng = np.random.default_rng(1)
    scores, target = rng.exponential(size=(30, 6, 7)), rng.random((30, 6, 7)) < 0.2
    rule, most = patient_scores(scores, target), patient_scores(scores, target, rule = "max")
    for i in range(30):
        held = sorted(scores[i][target[i]].tolist())
        if not held:
            assert np.isnan(rule[i])
            continue
        assert rule[i] == held[math.ceil(0.9 * len(held)) - 1] and most[i] == held[-1]

def test_an_unknown_rule_is_refused(three_patients):
    with pytest.raises(ValueError, match="quantile"):
        patient_scores(*three_patients, rule = "mean")

# --- conformal_quantile ------------------------------------------------------------------

def test_lesson_ones_residuals():
    assert conformal_quantile(HR) == pytest.approx(0.717)                      # k = ceil(10 * 0.9) = 9
    assert conformal_quantile(HR, alpha = 0.2) == pytest.approx(0.252)          # k = ceil(10 * 0.8) = 8
    assert conformal_quantile(list(reversed(HR))) == pytest.approx(0.717)       # order does not matter

def test_too_few_scores_give_an_infinite_cutoff():
    assert conformal_quantile(HR[:8]) == np.inf                                 # k = ceil(9 * 0.9) = 9 > 8
    assert conformal_quantile([]) == np.inf

@pytest.mark.parametrize("n, alpha", [(399, 0.1), (400, 0.1), (19, 0.1), (57, 0.2), (1000, 0.05)])
def test_against_numpys_inverted_cdf_quantile(n, alpha):
    scores = np.random.default_rng(n).exponential(size=n)
    level = math.ceil((n + 1) * (1 - alpha)) / n          # the k-th smallest is the k/n inverted-CDF quantile
    assert conformal_quantile(scores, alpha) == np.quantile(scores, level, method="inverted_cdf")

def test_nan_is_refused():
    with pytest.raises(ValueError, match="NaN"):
        conformal_quantile([0.1, np.nan, 0.3])

# --- evaluate_split ----------------------------------------------------------------------

def worked_example():
    """M9-3's hand case: six patients of two held-out values each, cal 0-3, test 4-5, alpha 0.2, eps 0."""
    scores = np.array([[[0.5, 1.0]], [[0.2, 2.0]], [[1.5, 0.1]], [[0.8, 0.9]], [[1.2, 0.3]], [[2.5, 0.4]]])
    std = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.25])[:, None, None] * np.ones((6, 1, 2))
    rule = np.array([0.5, 0.2, 0.1, 0.8, 0.3, 0.4])      # each patient's smaller score
    most = np.array([1.0, 2.0, 1.5, 0.9, 1.2, 2.5])
    return rule, most, scores, std, np.ones((6, 1, 2), np.float32), np.array([-1, -1, -1, -1, 0, 1])

def test_the_worked_example():
    out = evaluate_split(*worked_example(), np.arange(4), np.array([4, 5]), alpha = 0.2, eps = 0)
    assert out["qhat"] == 0.8 and out["qhat_max"] == 2.0                        # k = ceil(5 * 0.8) = 4 = n
    assert out["patient_coverage"] == 1.0                                       # 0.3, 0.4 <= 0.8
    assert out["patient_coverage_max"] == 0.5                                   # 1.2 <= 2.0 < 2.5
    assert out["position_coverage"] == 0.5                                      # 0.3, 0.4 of 1.2, 0.3, 2.5, 0.4
    assert out["mean_width"] == pytest.approx(2 * 0.8 * 0.375)                  # mean std 0.375
    np.testing.assert_equal(out["group_coverage"], [1.0, 1.0, np.nan, np.nan])

def test_the_width_carries_the_same_eps_as_the_score():
    out = evaluate_split(*worked_example(), np.arange(4), np.array([4, 5]), alpha = 0.2, eps = 0.1)
    assert out["mean_width"] == pytest.approx(2 * 0.8 * (0.375 + 0.1))

def test_a_tie_with_the_cutoff_is_covered():
    rule, most, scores, std, target, groups = worked_example()
    rule[4], scores[4, 0, 1] = 0.8, 0.8                     # exactly qhat
    out = evaluate_split(rule, most, scores, std, target, groups, np.arange(4), np.array([4]), alpha = 0.2, eps = 0)
    assert out["patient_coverage"] == 1.0 and out["position_coverage"] == 0.5   # 0.8 in, 1.2 out

def test_only_held_out_values_count_toward_position_coverage_and_width():
    rule, most, scores, std, target, groups = worked_example()
    scores = np.concatenate([scores, np.full((6, 1, 1), 50.0)], axis=2)        # a third cell, never held out
    std = np.concatenate([std, np.full((6, 1, 1), 9.0)], axis=2)
    target = np.concatenate([target, np.zeros((6, 1, 1), np.float32)], axis=2)
    out = evaluate_split(rule, most, scores, std, target, groups, np.arange(4), np.array([4, 5]), alpha = 0.2, eps = 0)
    assert out["position_coverage"] == 0.5 and out["mean_width"] == pytest.approx(0.6)

def test_coverage_averages_k_over_n_plus_1_on_exchangeable_patients():
    # i.i.d. continuous patient scores: over random calibration sets, expected coverage is k / (n + 1),
    # here k = ceil(20 * 0.9) = 18 of n = 19, so exactly 0.90 (an off-by-one k gives 0.85 or 0.95).
    rng = np.random.default_rng(2)
    s = rng.exponential(size=(2019, 1, 1))
    rule = s[:, 0, 0]
    covered = []
    for _ in range(600):
        order = rng.permutation(2019)
        out = evaluate_split(rule, rule, s, np.ones_like(s), np.ones_like(s), np.zeros(2019, int),
                             order[:19], order[19:], alpha = 0.1, eps = 0, n_groups = 1)
        covered.append(out["patient_coverage"])
    assert np.mean(covered) == pytest.approx(0.90, abs=0.01)

# --- the driver --------------------------------------------------------------------------

def test_missingness_quartiles_by_hand():
    mask = np.zeros((6, 2, 5))                    # 10 cells each; recorded 9, 8, 7, 6, 5 and 0
    for i, n in enumerate([9, 8, 7, 6, 5, 0]):
        mask[i].flat[:n] = 1
    scored = np.array([True] * 5 + [False])
    groups, cuts = missingness_groups(mask, scored)
    np.testing.assert_allclose(cuts, [0.2, 0.3, 0.4])          # quartiles of 0.1, 0.2, 0.3, 0.4, 0.5
    np.testing.assert_array_equal(groups, [0, 1, 2, 3, 3, -1])

def test_the_splits_are_seeded_disjoint_and_cover_every_scored_patient():
    scored = np.array([0, 2, 3, 5, 7, 8, 9])
    first, again = list(splits(scored, 4, 5, seed=11)), list(splits(scored, 4, 5, seed=11))
    for (cal, test), (cal2, test2) in zip(first, again):
        np.testing.assert_array_equal(cal, cal2)
        assert len(cal) == 4 and len(test) == 3 and not set(cal) & set(test)
        assert sorted(np.concatenate([cal, test])) == scored.tolist()
    assert any(not np.array_equal(a[0], b[0]) for a, b in zip(first, list(splits(scored, 4, 5, seed=12))))

def holdout_target(dataset, holdout):
    protocol = CONFIG["protocol"]
    idx = dataset["test_idx"]
    masker = (EvalMasker(protocol["eval_masker_seed"], protocol["eval_holdout_fraction"], (48, 35)) if holdout == "random"
              else BlockEvalMasker(protocol["block_eval_masker_seed"], protocol["eval_holdout_fraction"],
                                   protocol["block_window_hours"], (48, 35)))
    return masker(dataset["mask"][idx], dataset["record_ids"][idx])[1].astype(bool)

@pytest.fixture
def dataset(small_dataset):
    """The small dataset with its first test patient emptied (no recorded value, so none held out)."""
    data = {key: value.copy() for key, value in small_dataset.items()}
    data["mask"][data["test_idx"][0]] = 0
    return data

def fake_run(tmp_path, dataset, offsets, std=0.5, name="ext1+2_random_seed42", seed=42, d_model=64):
    """A run folder with posterior files: mu = x + offsets[holdout] at that holdout's targets, x elsewhere."""
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True)
    (run_dir / "model.pt").write_bytes(f"weights {seed}".encode())
    config = copy.deepcopy(CONFIG)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))
    values = dataset["values"][dataset["test_idx"]]
    protocol = CONFIG["protocol"]
    settings = {"random": {"eval_masker_seed": protocol["eval_masker_seed"]},
                "block": {"block_eval_masker_seed": protocol["block_eval_masker_seed"],
                          "block_window_hours": protocol["block_window_hours"]}}
    for holdout, offset in offsets.items():
        target = holdout_target(dataset, holdout)
        mean = np.where(target, values + offset, values).astype(np.float32)
        np.savez(run_dir / f"posterior_test_{holdout}_0.1.npz", mean=mean, std=np.full(values.shape, std, np.float32))
        record = {"variant": "ext1+2", "seed": seed, "d_model": d_model, "holdout_settings": settings[holdout],
                  "model_sha256": hashlib.sha256((run_dir / "model.pt").read_bytes()).hexdigest(),
                  "gpu": "NVIDIA A100-SXM4-80GB", "tf32": True, "std_ddof": 1,
                  "sampler": {"eval_sampling_seed": 2021, "n_draws": 50, "eval_batch_size": 16}}
        (run_dir / f"posterior_test_{holdout}_0.1.json").write_text(json.dumps(record))
    return run_dir

def test_a_run_is_scored_on_its_own_holdouts_targets_without_the_empty_patient(tmp_path, dataset):
    run_dir = fake_run(tmp_path, dataset, {"random": 0.25, "block": 1.0})       # std 0.5: s = 0.5 and 2.0
    n_test = len(dataset["test_idx"])
    for holdout, s in (("random", 0.5), ("block", 2.0)):
        entry = conformal_run(run_dir, dataset, holdout, n_cal=n_test // 2, n_splits=7, alpha=0.5)   # finite k
        assert entry["n_scored"] == n_test - 1                                  # the emptied patient is dropped
        assert entry["n_targets"] == int(holdout_target(dataset, holdout).sum())
        assert entry["summary"]["qhat"]["mean"] == pytest.approx(s, rel=1e-5)  # every held-out score is s
        # (s up to float32 rounding, so coverage at the median cutoff is left to the tests above)
        assert entry["summary"]["mean_width"]["mean"] == pytest.approx(2 * s * (0.5 + EPS), rel=1e-5)
        assert entry["rmse_of_mean"] == pytest.approx(s * 0.5, rel=1e-5)
        assert entry["reference_split"]["qhat"] == pytest.approx(s, rel=1e-5)
        # the plain score is |x - mu| = s * 0.5 everywhere: with one spread for every value, leaving
        # sigma out changes nothing, so the plain width is the studentized width
        assert entry["plain_score"]["summary"]["qhat"]["mean"] == pytest.approx(s * 0.5, rel=1e-5)
        assert entry["plain_score"]["summary"]["mean_width"]["mean"] == pytest.approx(
            entry["summary"]["mean_width"]["mean"], rel=1e-5)

def test_the_summary_is_the_mean_over_the_seeded_splits(tmp_path, dataset):
    rng = np.random.default_rng(3)
    run_dir = fake_run(tmp_path, dataset, {"random": 0.0})
    values = dataset["values"][dataset["test_idx"]]
    target = holdout_target(dataset, "random")
    mean = (values + rng.normal(size=values.shape)).astype(np.float32)
    std = rng.uniform(0.2, 1.0, size=values.shape).astype(np.float32)
    np.savez(run_dir / "posterior_test_random_0.1.npz", mean=mean, std=std)
    # 7 scored patients, 3 calibrating: alpha 0.5 gives k = ceil(4 * 0.5) = 2, a finite cutoff
    entry = conformal_run(run_dir, dataset, "random", n_cal=3, n_splits=9, seed=5, alpha=0.5)
    # independently: the scores, each patient's, and every split, written out without eval.conformal
    s = np.abs(values.astype(np.float64) - mean) / (std.astype(np.float64) + EPS)
    rule, most = [], []
    for i in range(len(values)):
        held = sorted(s[i][target[i]].tolist())
        rule.append(held[math.ceil(0.9 * len(held)) - 1] if held else np.nan)
        most.append(held[-1] if held else np.nan)
    rule, most = np.array(rule), np.array(most)
    order_rng, got = np.random.default_rng(5), {"qhat": [], "patient_coverage": [], "patient_coverage_max": [],
                                                 "position_coverage": [], "mean_width": []}
    for _ in range(9):
        order = order_rng.permutation(np.flatnonzero(~np.isnan(rule)))
        cal, test = order[:3], order[3:]
        q, q_max = np.sort(rule[cal])[1], np.sort(most[cal])[1]                # the 2nd smallest of 3
        held_s = np.concatenate([s[i][target[i]] for i in test])
        held_std = np.concatenate([std[i][target[i]].astype(np.float64) for i in test])
        got["qhat"].append(q)
        got["patient_coverage"].append(np.mean(rule[test] <= q))
        got["patient_coverage_max"].append(np.mean(most[test] <= q_max))
        got["position_coverage"].append(np.mean(held_s <= q))
        got["mean_width"].append(np.mean(2 * q * (held_std + EPS)))
    for metric, per_split in got.items():
        assert entry["summary"][metric]["mean"] == pytest.approx(np.mean(per_split)), metric
        assert entry["summary"][metric]["p5"] == pytest.approx(np.percentile(per_split, 5, method="inverted_cdf")), metric
    assert 0 < entry["summary"]["patient_coverage"]["mean"] < 1                 # a real test, not all-or-nothing
    # the plain-score reference over the same splits: |x - mu|, so every value's width is 2 qhat
    plain = np.abs(values.astype(np.float64) - mean)
    plain_rule = np.array([sorted(plain[i][target[i]].tolist())[math.ceil(0.9 * target[i].sum()) - 1]
                           if target[i].any() else np.nan for i in range(len(values))])
    order_rng, plain_got = np.random.default_rng(5), {"qhat": [], "patient_coverage": [], "mean_width": []}
    for _ in range(9):
        order = order_rng.permutation(np.flatnonzero(~np.isnan(plain_rule)))
        q = np.sort(plain_rule[order[:3]])[1]
        plain_got["qhat"].append(q)
        plain_got["patient_coverage"].append(np.mean(plain_rule[order[3:]] <= q))
        plain_got["mean_width"].append(2 * q)
    for metric, per_split in plain_got.items():
        assert entry["plain_score"]["summary"][metric]["mean"] == pytest.approx(np.mean(per_split)), metric
    assert entry["plain_score"]["summary"]["mean_width"]["mean"] != pytest.approx(entry["summary"]["mean_width"]["mean"])
    # the missingness quartiles, for both scores: each patient's share of its cells never recorded (the
    # whole record, not just what the holdout left visible), cut at the scored patients' quartiles, and
    # each split's coverage among its test patients in each quartile (NaN when it has none there)
    mask = dataset["mask"][dataset["test_idx"]]
    missing = 1 - mask.sum(axis=(1, 2)) / mask[0].size
    scored = np.flatnonzero(~np.isnan(rule))
    cuts = np.quantile(missing[scored], [0.25, 0.5, 0.75])
    # the cuts too: a patient's held-out count rises with its recorded count, so quartiles of the held-out
    # share would put patients in nearly the same quartiles, but at cuts near 100% missing
    np.testing.assert_allclose(entry["missingness_cuts"], cuts)
    quartile = (missing[:, None] >= cuts).sum(axis=1)
    for name, patient_rule, cutoffs, reported in (
            ("studentized", rule, got["qhat"], entry["group_coverage"]),
            ("plain", plain_rule, plain_got["qhat"], entry["plain_score"]["group_coverage"])):
        order_rng, per_split = np.random.default_rng(5), []
        for q in cutoffs:
            test = order_rng.permutation(scored)[3:]
            per_split.append([np.mean(patient_rule[test][quartile[test] == g] <= q)
                              if (quartile[test] == g).any() else np.nan for g in range(4)])
        per_split = np.array(per_split)
        for g in range(4):
            if np.isnan(per_split[:, g]).all():
                assert reported[g]["mean"] is None, (name, g)
            else:
                assert reported[g]["mean"] == pytest.approx(np.nanmean(per_split[:, g])), (name, g)
    assert [g["mean"] for g in entry["group_coverage"]] != [g["mean"] for g in entry["plain_score"]["group_coverage"]]

def test_a_posterior_from_other_weights_or_another_holdout_is_refused(tmp_path, dataset):
    run_dir = fake_run(tmp_path, dataset, {"random": 0.25})
    record_path = run_dir / "posterior_test_random_0.1.json"
    record = json.loads(record_path.read_text())
    record_path.write_text(json.dumps(record | {"holdout_settings": {"eval_masker_seed": 1}}))
    with pytest.raises(ValueError, match="frozen random holdout"):
        conformal_run(run_dir, dataset, "random", n_cal=3, n_splits=2)
    record_path.write_text(json.dumps(record))
    (run_dir / "model.pt").write_bytes(b"retrained")
    with pytest.raises(ValueError, match="not the weights"):
        conformal_run(run_dir, dataset, "random", n_cal=3, n_splits=2)

@pytest.mark.parametrize("change", [{"n_draws": 3}, {"eval_sampling_seed": 1}, {"eval_batch_size": 8}])
def test_a_posterior_from_another_sampler_or_draw_count_is_refused(tmp_path, dataset, change):
    # a quick pass (diffusion.posterior --n-draws 3) left in the run folder must not stand in for K = 50
    run_dir = fake_run(tmp_path, dataset, {"random": 0.25})
    record_path = run_dir / "posterior_test_random_0.1.json"
    record = json.loads(record_path.read_text())
    record_path.write_text(json.dumps(record | {"sampler": record["sampler"] | change}))
    with pytest.raises(ValueError, match="frozen sampler at K = 50"):
        conformal_run(run_dir, dataset, "random", n_cal=3, n_splits=2)

def test_the_summary_percentiles_are_split_values_and_keep_an_infinite_cutoff():
    # 20 splits valued 1 to 20: the inverted-CDF 5th and 95th percentiles are the 1st and 19th values
    # (linear interpolation would give 1.95 and 19.05)
    assert summarize(np.arange(1.0, 21.0)) == {"mean": 10.5, "p5": 1.0, "p95": 19.0}
    # two splits with too few calibrating patients have an infinite cutoff: the 95th percentile is that
    # cutoff itself, where interpolating between them would give inf - inf = NaN
    s = summarize([*range(1, 19), np.inf, np.inf])
    assert s["p5"] == 1.0 and s["p95"] == np.inf and s["mean"] == np.inf
    assert summarize([np.nan, 2.0, 4.0])["mean"] == 3.0          # a split with no test patient in a quartile
    assert summarize([np.nan, np.nan]) == {"mean": None, "p5": None, "p95": None}

def entry(seed, coverage, d_model=64, holdout="random"):
    """A report entry with every metric's mean set from ``coverage``."""
    summary = {m: {"mean": coverage, "p5": coverage - 0.01, "p95": coverage + 0.01}
               for m in ("patient_coverage", "patient_coverage_max", "position_coverage", "mean_width", "qhat", "qhat_max")}
    return {"seed": seed, "d_model": d_model, "holdout": holdout, "summary": summary, "rmse_of_mean": 0.5,
            "rmse_of_mean_without_bad_value_patients": 0.4, "n_bad_value_patients": 12,
            "n_scored": 799, "n_cal": 400, "settings": {"n_splits": 1000},
            "missingness_cuts": [0.782, 0.802, 0.823],
            "group_coverage": [{"mean": coverage}] * 4,
            "plain_score": {"summary": {m: {"mean": coverage + 1, "p5": coverage + 0.99, "p95": coverage + 1.01}
                                        for m in summary},
                            "group_coverage": [{"mean": coverage - 0.1}] * 4}}

def test_the_report_gives_each_seed_and_the_mean_and_se_over_seeds():
    md = report([entry(43, 0.92), entry(42, 0.90), entry(42, 0.88, d_model=128)])
    # 0.90 and 0.92: mean 91.0%; SE = sd(ddof 1) / sqrt(2) = 0.014142 / 1.4142 = 1.0 point
    assert "| **Mean ± SE** | 91.0% ± 1.0 |" in md
    assert md.index("| 42 | 90.0% [89.0%, 91.0%]") < md.index("| 43 | 92.0%")
    assert "## d_model 128, random holdout" in md and "78.2%, 80.2%, 82.3%" in md
    one_seed = md.split("## d_model 128, random holdout")[1]
    assert "Mean ± SE" not in one_seed                                          # one seed has no SE
    # the plain width beside the width (0.900 and 1.900 for seed 42), and its quartile row
    assert "| 0.900 [0.890, 0.910] | 1.900 [1.890, 1.910] | 1.000 / 0.800 |" in md   # 2 x RMSE, all / without bad values
    assert "| 1.000 ± 0.000 / 0.800 ± 0.000 |" in md                               # its mean ± SE over the two seeds
    assert "| Plain | 81.0% | 81.0% | 81.0% | 81.0% |" in md                   # d_model 64: mean of 0.80 and 0.82
    assert "| Plain | 78.0% | 78.0% | 78.0% | 78.0% |" in md                   # d_model 128: its one seed's 0.78

def test_the_command_writes_both_files(tmp_path, dataset):
    dataset_path = tmp_path / "small.npz"
    save_dataset(dataset, dataset_path)
    runs = [fake_run(tmp_path / "runs", dataset, {"random": 0.25, "block": 1.0}, name=f"ext1+2_random_seed{s}", seed=s)
            for s in (42, 43)]
    out = tmp_path / "results" / "conformal"
    main([*map(str, runs), "--dataset", str(dataset_path), "--out", str(out), "--n-cal", "3", "--n-splits", "4"])
    entries = json.loads(out.with_suffix(".json").read_text())
    assert [(e["seed"], e["holdout"]) for e in entries] == [(42, "random"), (42, "block"), (43, "random"), (43, "block")]
    md = out.with_suffix(".md").read_text()
    assert "## d_model 64, random holdout" in md and "## d_model 64, block holdout" in md

def test_the_width_target_is_also_read_without_the_bad_value_patients(tmp_path, dataset, monkeypatch):
    rng = np.random.default_rng(4)
    run_dir = fake_run(tmp_path, dataset, {"random": 0.0})
    values = dataset["values"][dataset["test_idx"]]
    target = holdout_target(dataset, "random")
    mean = (values + rng.normal(size=values.shape)).astype(np.float32)
    np.savez(run_dir / "posterior_test_random_0.1.npz", mean=mean, std=np.ones(values.shape, np.float32))
    bad = np.zeros(len(values), bool)
    bad[[2, 5]] = True                                       # two patients with a known bad value
    monkeypatch.setattr("diffusion.conformal.bad_value_patients", lambda data: bad)
    entry = conformal_run(run_dir, dataset, "random", n_cal=3, n_splits=2, alpha=0.5)
    # independently: the RMSE of mu over every held-out value, then over those of the other patients
    errors = (mean.astype(np.float64) - values)[target]
    keep = np.repeat(~bad, target.sum(axis=(1, 2)))
    assert entry["rmse_of_mean"] == pytest.approx(np.sqrt(np.mean(errors ** 2)))
    assert entry["rmse_of_mean_without_bad_value_patients"] == pytest.approx(np.sqrt(np.mean(errors[keep] ** 2)))
    assert entry["n_bad_value_patients"] == 2
    monkeypatch.setattr("diffusion.conformal.bad_value_patients", lambda data: np.ones(len(values), bool))
    entry = conformal_run(run_dir, dataset, "random", n_cal=3, n_splits=2, alpha=0.5)
    assert entry["rmse_of_mean_without_bad_value_patients"] is None               # nobody left: no number, no crash
    assert "/ – |" in report([entry])
