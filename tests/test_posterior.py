import copy
import json
import shutil

import numpy as np
import pytest
import yaml
from conftest import CONFIG
from diffusion.posterior import N_DRAWS, draw_posterior, load_final_model, main
from diffusion.run import run
from eval import BlockEvalMasker, EvalMasker, EvalSampler

# Each draw misses a held-out value by one of these. By hand: mean (0.5 + 2 - 1 + 3) / 4 = 1.125;
# deviations -0.625, 0.875, -2.125, 1.875, squares summing to 9.1875, / (4 - 1) = 3.0625, so the
# sample std (ddof 1) is 1.75 (ddof 0 would give 1.5155); the lower middle of -1, 0.5, 2, 3, the
# median CSDI scores, is 0.5. Every other box is missed by 7 in every draw: mean +7, std 0.
TARGET_MISSES = np.array([0.5, 2.0, -1.0, 3.0], dtype=np.float32)
ELSEWHERE = 7.0

def tiny_config():
    """A model small enough to train in a second on the 40 fake patients (as tests/test_score.py)."""
    config = copy.deepcopy(CONFIG)
    config["diffusion"].update(channels=16, layers=1, num_steps=10)
    config["train"].update(epochs=1, batch_size=8)
    config["validation"].update(every_n_epochs=1, n_samples=2, batch_size=8)
    return config

def quiet(line):
    pass

@pytest.fixture(scope="module")
def finished_run(small_dataset, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("runs") / "ext1+2_random_seed42"
    run(tiny_config(), small_dataset, 42, "cpu", out_dir, log=quiet, wandb_mode="disabled")
    return out_dir

@pytest.fixture
def run_dir(finished_run, tmp_path):
    """A fresh copy of the finished run, so a test can change it."""
    return shutil.copytree(finished_run, tmp_path / finished_run.name)

@pytest.fixture
def fake_sampler(monkeypatch):
    """``EvalSampler.batches`` replaced by draws that miss by known amounts; records what it was given."""
    seen = []

    def batches(self, model, values, mask, cond_mask):
        seen.append({"seed": self.seed, "n_samples": self.n_samples, "batch_size": self.batch_size,
                     "values": values, "mask": mask, "cond_mask": cond_mask})
        for start in range(0, len(values), self.batch_size):
            rows = slice(start, start + self.batch_size)
            target = mask[rows] - cond_mask[rows]
            miss = np.where(target[None] == 1, TARGET_MISSES[:, None, None, None], ELSEWHERE)
            yield rows, (values[rows][None] + miss).astype(np.float32)

    monkeypatch.setattr(EvalSampler, "batches", batches)
    return seen

def holdout_target(dataset, holdout, split="test"):
    protocol = CONFIG["protocol"]
    idx = dataset[f"{split}_idx"]
    if holdout == "random":
        masker = EvalMasker(protocol["eval_masker_seed"], protocol["eval_holdout_fraction"], (48, 35))
    else:
        masker = BlockEvalMasker(protocol["block_eval_masker_seed"], protocol["eval_holdout_fraction"],
                                 protocol["block_window_hours"], (48, 35))
    cond, target = masker(dataset["mask"][idx], dataset["record_ids"][idx])
    return idx, cond, target.astype(bool)

# --- what is kept -----------------------------------------------------------------------

@pytest.mark.parametrize("holdout", ["random", "block"])
def test_mean_and_sample_std_of_the_draws_at_every_position(run_dir, small_dataset, fake_sampler, holdout):
    draw_posterior(run_dir, small_dataset, "cpu", holdout, log=quiet)
    kept = np.load(run_dir / f"posterior_test_{holdout}_0.1.npz")
    idx, _, target = holdout_target(small_dataset, holdout)
    values = small_dataset["values"][idx]
    assert target.any() and (~target).any()
    np.testing.assert_allclose(kept["mean"][target], values[target] + 1.125, atol=1e-5)
    np.testing.assert_allclose(kept["std"][target], 1.75, atol=1e-5)
    np.testing.assert_allclose(kept["mean"][~target], values[~target] + ELSEWHERE, atol=1e-5)
    np.testing.assert_allclose(kept["std"][~target], 0.0, atol=1e-6)
    assert kept["mean"].dtype == kept["std"].dtype == np.float32 and kept["mean"].shape == values.shape

def test_the_record_checks_the_median_and_mean_on_the_held_out_values_only(run_dir, small_dataset, fake_sampler):
    record = draw_posterior(run_dir, small_dataset, "cpu", log=quiet)
    assert record["mae_of_median"] == pytest.approx(0.5, abs=1e-5)
    assert record["mae_of_mean"] == pytest.approx(1.125, abs=1e-5)
    _, _, target = holdout_target(small_dataset, "random")
    assert record["n_targets"] == int(target.sum()) and record["std_ddof"] == 1
    assert json.loads((run_dir / "posterior_test_random_0.1.json").read_text()) == record

def test_the_draws_are_kept_unless_told_not_to(run_dir, small_dataset, fake_sampler):
    draw_posterior(run_dir, small_dataset, "cpu", log=quiet)
    draws = np.load(run_dir / "draws_test_random_0.1.npy")
    idx, _, target = holdout_target(small_dataset, "random")
    values = small_dataset["values"][idx]
    assert draws.shape == (4, *values.shape)
    np.testing.assert_allclose(draws[:, target], values[target][None] + TARGET_MISSES[:, None], atol=1e-5)
    record = draw_posterior(run_dir, small_dataset, "cpu", holdout="block", keep_draws=False, log=quiet)
    assert not (run_dir / "draws_test_block_0.1.npy").exists() and record["draws_kept"] is False

# --- what the sampler gets --------------------------------------------------------------

def test_the_frozen_sampler_at_fifty_draws(run_dir, small_dataset, fake_sampler):
    record = draw_posterior(run_dir, small_dataset, "cpu", log=quiet)
    protocol = CONFIG["protocol"]
    assert N_DRAWS == 50
    assert fake_sampler[0]["n_samples"] == 50
    assert fake_sampler[0]["seed"] == protocol["eval_sampling_seed"]
    assert fake_sampler[0]["batch_size"] == protocol["eval_batch_size"]
    assert record["sampler"] == {"eval_sampling_seed": protocol["eval_sampling_seed"], "n_draws": 50,
                                 "eval_batch_size": protocol["eval_batch_size"]}

@pytest.mark.parametrize("holdout", ["random", "block"])
def test_the_model_sees_only_the_holdouts_conditioning_mask(run_dir, small_dataset, fake_sampler, holdout):
    draw_posterior(run_dir, small_dataset, "cpu", holdout, log=quiet)
    idx, cond, _ = holdout_target(small_dataset, holdout)
    np.testing.assert_array_equal(fake_sampler[0]["cond_mask"], cond)
    np.testing.assert_array_equal(fake_sampler[0]["values"], small_dataset["values"][idx])

def test_it_draws_the_validation_split_when_told(run_dir, small_dataset, fake_sampler):
    record = draw_posterior(run_dir, small_dataset, "cpu", split="val", log=quiet)
    idx, cond, _ = holdout_target(small_dataset, "random", split="val")
    np.testing.assert_array_equal(fake_sampler[0]["cond_mask"], cond)
    assert record["n_patients"] == len(idx) and (run_dir / "posterior_val_random_0.1.npz").exists()

# --- the real sampler -------------------------------------------------------------------

def test_with_the_real_sampler_mean_and_std_match_an_independent_pass(run_dir, small_dataset):
    draw_posterior(run_dir, small_dataset, "cpu", n_draws=3, log=quiet)
    model, *_ = load_final_model(run_dir, "cpu")
    idx, cond, _ = holdout_target(small_dataset, "random")
    protocol = CONFIG["protocol"]
    samples = EvalSampler(protocol["eval_sampling_seed"], 3, protocol["eval_batch_size"])(
        model, small_dataset["values"][idx], small_dataset["mask"][idx], cond)
    kept = np.load(run_dir / "posterior_test_random_0.1.npz")
    np.testing.assert_allclose(kept["mean"], samples.mean(axis=0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(kept["std"], samples.std(axis=0, ddof=1), rtol=1e-4, atol=1e-6)
    np.testing.assert_array_equal(np.load(run_dir / "draws_test_random_0.1.npy"), samples)

def test_drawing_twice_gives_identical_files(run_dir, small_dataset, tmp_path):
    other = shutil.copytree(run_dir, tmp_path / "copy" / run_dir.name)
    for folder in (run_dir, other):
        draw_posterior(folder, small_dataset, "cpu", n_draws=2, log=quiet)
    for name in ("posterior_test_random_0.1.npz", "draws_test_random_0.1.npy"):
        assert (run_dir / name).read_bytes() == (other / name).read_bytes()

# --- refusals and restarts --------------------------------------------------------------

def test_an_unfinished_run_is_refused(run_dir, small_dataset, fake_sampler):
    (run_dir / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="has not finished"):
        draw_posterior(run_dir, small_dataset, "cpu", log=quiet)

def test_weights_that_are_not_the_runs_final_ones_are_refused(run_dir, small_dataset, fake_sampler, tmp_path):
    other = tmp_path / "other"                      # a run at another seed stands in for an earlier epoch's weights
    run(tiny_config(), small_dataset, 43, "cpu", other, log=quiet, wandb_mode="disabled")
    shutil.copy(other / "model.pt", run_dir / "model.pt")
    passes = len(fake_sampler)                      # the other run's validation passes drew from it too
    with pytest.raises(ValueError, match="not the final weights"):
        draw_posterior(run_dir, small_dataset, "cpu", log=quiet)
    assert len(fake_sampler) == passes and not list(run_dir.glob("posterior_*"))

def test_a_holdout_already_drawn_is_skipped_but_another_draw_count_is_not(run_dir, small_dataset, fake_sampler):
    first = draw_posterior(run_dir, small_dataset, "cpu", log=quiet)
    assert draw_posterior(run_dir, small_dataset, "cpu", log=quiet) == first and len(fake_sampler) == 1
    draw_posterior(run_dir, small_dataset, "cpu", n_draws=10, log=quiet)
    assert len(fake_sampler) == 2 and fake_sampler[1]["n_samples"] == 10

def test_a_record_for_other_weights_is_not_reused(run_dir, small_dataset, fake_sampler):
    draw_posterior(run_dir, small_dataset, "cpu", log=quiet)
    record_path = run_dir / "posterior_test_random_0.1.json"
    record = json.loads(record_path.read_text())
    record_path.write_text(json.dumps(record | {"model_sha256": "0" * 64}))
    draw_posterior(run_dir, small_dataset, "cpu", log=quiet)
    assert len(fake_sampler) == 2

def test_the_command_draws_every_run_under_both_holdouts_by_default(run_dir, small_dataset, fake_sampler, tmp_path, capsys):
    from data.physionet import save_dataset
    dataset_path = tmp_path / "small.npz"
    save_dataset(small_dataset, dataset_path)
    main([str(run_dir), "--dataset", str(dataset_path), "--device", "cpu", "--no-draws"])
    assert len(fake_sampler) == 2
    for holdout in ("random", "block"):
        assert (run_dir / f"posterior_test_{holdout}_0.1.npz").exists()
        assert not (run_dir / f"draws_test_{holdout}_0.1.npy").exists()
