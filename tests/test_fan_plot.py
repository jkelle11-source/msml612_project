import copy
import hashlib
import json
import math
import warnings

import numpy as np
import pytest
import yaml
from conftest import CONFIG
from diffusion.fan_plot import fan_data, leave_out_qhat
from eval import EvalMasker
from eval.conformal import EPS

# The small dataset's test split is 8 patients; two are plotted and the other 6 calibrate. At
# alpha 0.5, k = ceil(7 * 0.5) = 4 of 6: a finite cutoff (at 0.1, k = 7 > 6 would make it infinite).
ALPHA = 0.5
OFFSETS = np.linspace(-0.3, 0.3, 50)            # 50 draws around the posterior mean (K, as the real pass): they average to it
STD = 0.5

def targets(dataset):
    protocol = CONFIG["protocol"]
    idx = dataset["test_idx"]
    cond, target = EvalMasker(protocol["eval_masker_seed"], protocol["eval_holdout_fraction"], (48, 35))(
        dataset["mask"][idx], dataset["record_ids"][idx])
    return cond.astype(bool), target.astype(bool)

@pytest.fixture
def run_dir(tmp_path, small_dataset):
    """A run folder with random-holdout posterior files: each patient's held-out values are missed by
    0.1 x (its position + 1) standardized units, the spread is 0.5 everywhere, and 50 draws sit around the mean."""
    run = tmp_path / "ext1+2_random_seed42"
    run.mkdir()
    (run / "model.pt").write_bytes(b"weights")
    (run / "config.yaml").write_text(yaml.safe_dump(copy.deepcopy(CONFIG)))
    values = small_dataset["values"][small_dataset["test_idx"]]
    _, target = targets(small_dataset)
    miss = 0.1 * (np.arange(len(values)) + 1)[:, None, None]
    mean = np.where(target, values + miss, values).astype(np.float32)
    np.savez(run / "posterior_test_random_0.1.npz", mean=mean, std=np.full(values.shape, STD, np.float32))
    np.save(run / "draws_test_random_0.1.npy", (mean[None] + OFFSETS[:, None, None, None]).astype(np.float32))
    record = {"variant": "ext1+2", "seed": 42, "d_model": 64,
              "holdout_settings": {"eval_masker_seed": CONFIG["protocol"]["eval_masker_seed"]},
              "model_sha256": hashlib.sha256(b"weights").hexdigest(), "gpu": "NVIDIA A100-SXM4-80GB",
              "sampler": {"eval_sampling_seed": 2021, "n_draws": 50, "eval_batch_size": 16}}
    (run / "posterior_test_random_0.1.json").write_text(json.dumps(record))
    return run

def plotted(dataset, positions=(1, 5)):
    return [int(dataset["record_ids"][dataset["test_idx"][p]]) for p in positions]

def test_qhat_leaves_the_plotted_patients_out():
    # 5 patients of one held-out value each, scored 1 to 5; leave out patients 1 and 3 (scores 2 and 4):
    # alpha 0.5 over the other 3 (1, 3, 5) takes k = ceil(4 * 0.5) = 2, so qhat = 3
    scores = np.arange(1.0, 6.0).reshape(5, 1, 1)
    target = np.ones((5, 1, 1), bool)
    qhat, n, rule = leave_out_qhat(scores, target, [1, 3], alpha=0.5)
    assert (qhat, n) == (3.0, 3)
    np.testing.assert_array_equal(rule, [1, 2, 3, 4, 5])

def test_the_band_is_the_conformal_interval_in_clinical_units(run_dir, small_dataset):
    data, record = fan_data(run_dir, small_dataset, plotted(small_dataset), n_shown=3, alpha=ALPHA)
    # independently: each patient's held-out scores are all 0.1 (p + 1) / (0.5 + eps), so its 90%-rule score
    # is that; the 6 calibrating patients (all but positions 1 and 5) give the 4th smallest
    scored = [p for p in range(8) if p not in (1, 5)]
    expected_qhat = sorted(0.1 * (p + 1) / (STD + EPS) for p in scored)[math.ceil(7 * ALPHA) - 1]
    assert record["qhat"] == pytest.approx(expected_qhat) and record["n_calibrating"] == 6
    cond, target = targets(small_dataset)
    columns = [list(small_dataset["features"]).index(v) for v in ("HR", "Na", "GCS")]
    scale = small_dataset["std"][columns].astype(np.float64)       # float32 x a Python float stays float32
    for i, p in enumerate((1, 5)):
        visible, held = cond[p][:, columns], target[p][:, columns]
        np.testing.assert_allclose(data["low"][i][visible], data["truth"][i][visible])
        np.testing.assert_allclose(data["high"][i][visible], data["truth"][i][visible])
        half = (data["high"][i] - data["low"][i]) / 2
        hidden = ~visible
        # tight enough to see eps (1e-6 of a 0.5 spread): the band is computed in float64
        # against the record's qhat (checked above), so float32 rounding in the scores does not blur eps
        np.testing.assert_allclose(half[hidden], (record["qhat"] * (STD + EPS) * scale * np.ones((48, 3)))[hidden],
                                   rtol=1e-9)
        np.testing.assert_allclose(data["centre"][i][held],
                                   (data["truth"][i] + 0.1 * (p + 1) * scale)[held], rtol=1e-4)

def test_the_draws_shown_pass_through_the_visible_values(run_dir, small_dataset):
    data, record = fan_data(run_dir, small_dataset, plotted(small_dataset), n_shown=3, alpha=ALPHA)
    assert data["draws"].shape == (3, 2, 48, 3) and (record["draws_shown"], record["draws_kept"]) == (3, 50)
    cond, _ = targets(small_dataset)
    columns = [list(small_dataset["features"]).index(v) for v in ("HR", "Na", "GCS")]
    visible = cond[[1, 5]][..., columns]
    for k in range(3):
        np.testing.assert_allclose(data["draws"][k][visible], data["truth"][visible])
        spread = (data["draws"][k] - data["centre"])[~visible]
        np.testing.assert_allclose(spread, (OFFSETS[k] * np.ones((2, 48, 3)) * small_dataset["std"][columns])[~visible],
                                   rtol=1e-4, atol=1e-4)

def test_inside_counts_and_coverage(run_dir, small_dataset):
    data, record = fan_data(run_dir, small_dataset, plotted(small_dataset), n_shown=2, alpha=ALPHA)
    # patient 1 misses by 0.2 (score 0.4 <= qhat 1.0): every held-out value inside; patient 5 by 0.6
    # (score 1.2 > qhat): none inside
    assert record["qhat"] == pytest.approx(0.1 * 5 / (STD + EPS))        # the 4th smallest of 0.2 0.6 0.8 1.0 1.4 1.6
    assert record["patients_covered"] == [True, False]
    held = data["held_out"]
    assert {v: tuple(n) for v, n in record["held_out_inside_band"].items()} == {
        v: (int(held[0, :, j].sum()), int(held[:, :, j].sum())) for j, v in enumerate(("HR", "Na", "GCS"))}

def test_draws_that_do_not_match_the_posterior_are_refused(run_dir, small_dataset):
    draws = np.load(run_dir / "draws_test_random_0.1.npy")
    np.save(run_dir / "draws_test_random_0.1.npy", draws + 0.01)
    with pytest.raises(ValueError, match="averaged from"):
        fan_data(run_dir, small_dataset, plotted(small_dataset), n_shown=2, alpha=ALPHA)
    with pytest.raises(ValueError, match="draws have shape"):
        fan_data(run_dir, small_dataset, plotted(small_dataset), n_shown=51, alpha=ALPHA)

def test_a_posterior_from_other_weights_is_refused(run_dir, small_dataset):
    (run_dir / "model.pt").write_bytes(b"retrained")
    with pytest.raises(ValueError, match="not the weights"):
        fan_data(run_dir, small_dataset, plotted(small_dataset), alpha=ALPHA)

def test_the_figure_lays_out_even_with_a_panel_without_held_out_values(run_dir, small_dataset):
    pytest.importorskip("matplotlib")                              # the optional ``plots`` dependency group
    from diffusion.fan_plot import figure
    # not GCS: its panels are fixed to 3-15, and the fake dataset puts every variable near 100
    data, record = fan_data(run_dir, small_dataset, plotted(small_dataset), variables=("HR", "Na", "K"), n_shown=2,
                            alpha=ALPHA)
    data["held_out"][0, :, 1] = False                              # an empty panel broke constrained layout once
    fig = figure(data, record)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()
    assert not [w for w in caught if "collapsed" in str(w.message)]
    assert len(fig.axes) == 6
