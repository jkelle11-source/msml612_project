"""M8-2's latency record: the settings, the protocol's parts worked out by hand, a CPU run, and the join with the MAE records."""
import copy
import json
import statistics

import numpy as np
import pytest
from conftest import CONFIG, ROOT
from diffusion.latency import (POINTS, ROWS, markdown, measure, point_config, round_orders, rows, summarize,
                               time_batch, main)
from diffusion.run import DATASET_PATH, VARIANTS

SWEEP = json.loads((ROOT / "results" / "sweep.json").read_text())
ABLATION = json.loads((ROOT / "results" / "ablation.json").read_text())
# The RunPod pass times, per patient, that the ablation recorded (2,593.0 s / 800 at d_model 128, and so on):
# stand-ins for a measured record.
PER_PATIENT = {"base": 2.268, "ext1": 2.271, "ext2": 2.266, "ext1+2": 2.270, "ext1+2_d128": 3.241,
               "ext1+2_d256": 5.514, "ext1+2_T100": 4.515, "ext1+2_T200": 9.044}

def fake_latency(per_patient=PER_PATIENT, complete=True):
    return {"complete": complete, "commit": "abc1234",
            "machine": {"gpu": "Some GPU", "device": "cuda", "torch": "2", "tf32": True, "torch_threads": 6},
            "protocol": {"n_samples": 100, "batch_size": 16, "rounds": 10, "warmup_rounds": 1},
            "points": {name: {**point, "seconds_per_patient": per_patient[name],
                              "iqr_per_patient": [per_patient[name] * 0.99, per_patient[name] * 1.01]}
                       for name, point in POINTS.items()}}

@pytest.mark.parametrize("name", list(POINTS))
def test_each_setting_changes_only_its_variant_d_model_and_t(name):
    point = POINTS[name]
    config = point_config(CONFIG, point)
    assert {key: config["model"][key] for key in VARIANTS[point["variant"]]} == VARIANTS[point["variant"]]
    assert (config["diffusion"]["channels"], config["diffusion"]["num_steps"]) == (point["d_model"], point["steps"])
    rest = copy.deepcopy(config)
    expected = copy.deepcopy(CONFIG)
    for c in (rest, expected):
        for key in VARIANTS[point["variant"]]:
            c["model"].pop(key, None)
        c["diffusion"].pop("channels"), c["diffusion"].pop("num_steps"), c["validation"].pop("every_n_epochs")
    assert rest == expected

def test_the_settings_are_the_sweeps_variants_and_the_ablations_d_model_and_t():
    assert sorted((p["variant"], p["d_model"], p["steps"]) for p in POINTS.values()) == sorted(
        [(v, 64, 50) for v in ("base", "ext1", "ext2", "ext1+2")]
        + [("ext1+2", 128, 50), ("ext1+2", 256, 50), ("ext1+2", 64, 100), ("ext1+2", 64, 200)])

def test_every_round_runs_every_setting_once_in_a_seeded_order():
    orders = round_orders(POINTS, 10, seed=0)
    assert len(orders) == 10 and all(sorted(order) == sorted(POINTS) for order in orders)
    assert orders == round_orders(POINTS, 10, seed=0) != round_orders(POINTS, 10, seed=1)
    assert len({tuple(order) for order in orders}) > 1                  # shuffled each round, not once

def test_the_clock_is_read_only_once_the_device_has_finished():
    calls, readings = [], iter([10.0, 12.5])
    def clock():
        calls.append("clock")
        return next(readings)
    seconds = time_batch(lambda: calls.append("work"), lambda: calls.append("sync"), clock)
    assert calls == ["sync", "clock", "work", "sync", "clock"]
    assert seconds == 2.5

def test_a_summary_worked_out_by_hand():
    # sorted: 36 37 38 40 100; median 38, quartiles 37 and 40 (numpy's linear rule lands on the 2nd and 4th)
    found = summarize([40, 36, 38, 37, 100], batch_size=16)
    assert found == {"median_batch_seconds": 38.0, "q1": 37.0, "q3": 40.0, "min": 36.0, "max": 100.0,
                     "seconds_per_patient": 2.375, "iqr_per_patient": [2.3125, 2.5]}

def test_too_many_cpu_threads_are_refused_before_anything_runs():
    with pytest.raises(RuntimeError, match="OMP_NUM_THREADS"):
        measure(CONFIG, None, "cpu", max_threads=0)

@pytest.mark.skipif(not DATASET_PATH.exists(), reason="the processed dataset is not here")
def test_a_quick_run_on_the_cpu(tmp_path):
    from data.physionet import load_dataset
    points = {name: POINTS[name] for name in ("base", "ext1+2", "ext1+2_T100")}
    path, seen = tmp_path / "latency.json", []
    def log(line):
        if line.startswith("round 1/"):
            seen.append(json.loads(path.read_text()))                   # written after the first round
    record = measure(CONFIG, load_dataset(DATASET_PATH), "cpu", points=points, rounds=2, warmup=1,
                     n_samples=1, batch_size=2, path=path, log=log)
    assert seen[0]["complete"] is False and len(seen[0]["orders"]) == 1
    assert record["complete"] and json.loads(path.read_text()) == record
    assert [sorted(order) for order in record["orders"]] == [sorted(points)] * 2
    for name, timing in record["points"].items():
        assert len(timing["warmup_seconds"]) == 1 and len(timing["seconds"]) == 2
        assert timing["seconds_per_patient"] == pytest.approx(float(np.median(timing["seconds"])) / 2)
    # Ext 1's encoder adds 106,305 weights (PROJECT_PLAN §4.1), Ext 2's 1,121 (diffusion.timing)
    assert record["points"]["ext1+2"]["weights"] - record["points"]["base"]["weights"] == 106_305 + 1_121
    # twice the steps, about twice the time
    ratio = record["points"]["ext1+2_T100"]["seconds_per_patient"] / record["points"]["ext1+2"]["seconds_per_patient"]
    assert 1.6 < ratio < 2.4
    assert record["protocol"]["n_samples"] == 1 and record["machine"]["device"] == "cpu"

def test_the_mae_of_each_row_from_the_records():
    found = {row["label"]: row for row in rows(fake_latency(), SWEEP, ABLATION)}
    assert len(found) == len(ROWS) == 9
    base = [SWEEP["runs"]["random"]["base"][seed]["scores"]["random/0.1"]["mae"] for seed in ("42", "43", "44")]
    assert found["base"]["mae"]["mean"] == pytest.approx(np.mean(base), abs=1e-12)
    assert found["base"]["mae"]["se"] == pytest.approx(np.std(base, ddof=1) / 3 ** 0.5, abs=1e-12)
    # Ext 1+2 at the sweep's setting: one model, the same value from the sweep's record and the ablation's
    d64 = ABLATION["studies"]["d_model"]["cells"]["random"]["ext1+2"]["random/0.1"]["64"]["mae"]
    assert found["Ext 1+2"]["mae"]["mean"] == pytest.approx(d64["mean"], abs=1e-12)
    assert found["Ext 1+2"]["mae"]["se"] == pytest.approx(d64["se"], abs=1e-12)
    # results/ablation.md's rows, rounded as there
    assert round(found["Ext 1+2, d_model 128"]["mae"]["mean"], 4) == 0.2134
    assert round(found["Ext 1+2, d_model 128"]["mae"]["se"], 4) == 0.0009
    assert round(found["Ext 1+2, d_model 256"]["mae"]["mean"], 4) == 0.2144
    for t in (50, 100, 200):                                            # T: every point without the bad-value patients
        assert found[f"Ext 1+2, T {t}"]["mae"]["read"] == "mae_without"
    assert round(found["Ext 1+2, T 200"]["mae"]["mean"], 4) == 0.2538
    assert all(found[label]["mae"]["read"] == "mae" for label in ("base", "Ext 1", "Ext 2", "Ext 1+2, d_model 256"))

def test_times_base_and_the_recorded_cross_check():
    found = {row["label"]: row for row in rows(fake_latency(), SWEEP, ABLATION)}
    assert found["Ext 1+2, d_model 256"]["times_base"] == pytest.approx(5.514 / 2.268)
    assert found["base"]["times_base"] == 1.0
    # d_model 128's three recorded passes on RunPod: 2,592-2,594 s, 2,593.0 s on average, over 800 patients
    passes = [run["seconds"]["scoring"]["random/0.1"] for run in ABLATION["runs"]["d_model"]["128"]["random"]["ext1+2"].values()]
    assert statistics.mean(passes) == pytest.approx(2593.0, abs=1.0)
    assert found["Ext 1+2, d_model 128"]["recorded_per_patient"] == pytest.approx(statistics.mean(passes) / 800)
    assert found["Ext 1+2, d_model 128"]["measured_over_recorded"] == pytest.approx(3.241 / (statistics.mean(passes) / 800))
    assert found["base"]["recorded_per_patient"] is None                # never run on RunPod

def test_an_unfinished_record_is_refused():
    with pytest.raises(ValueError, match="not complete"):
        rows(fake_latency(complete=False), SWEEP, ABLATION)

def test_the_table():
    latency = fake_latency()
    text = markdown(latency, rows(latency, SWEEP, ABLATION))
    assert "| Ext 1+2, d_model 128 | 128 | 50 | 3.241 (3.209–3.273) | 1.43 | 0.2134 ± 0.0009 |" in text
    assert "| Ext 1+2, T 200 | 64 | 200 | 9.044 (8.954–9.134) | 3.99 | 0.2538 ± 0.0085 |" in text
    assert text.count("| Ext 1+2 | 2.270 |") == 1                      # the cross-check lists each model once

def test_the_figure():
    pytest.importorskip("matplotlib")                                   # the optional ``plots`` dependency group
    from diffusion.latency_plot import figure, spread
    # pushed apart: 0, 0.1, 0.15 (0.105 moves up to 0.1 + 0.05); centred: means 0.0683 and 0.0833, so down 0.015
    assert spread([0.0, 0.1, 0.105], 0.05) == pytest.approx([-0.015, 0.085, 0.135])
    latency = fake_latency()
    fig = figure(rows(latency, SWEEP, ABLATION), latency)
    left, right = fig.axes
    assert left.get_xlim()[0] == 0 and left.get_xlim() == right.get_xlim()
    assert [t.get_text() for t in left.texts] and "T 200" in " ".join(t.get_text() for t in right.texts)

def test_measuring_is_refused_off_the_gpu_and_over_a_record(tmp_path):
    with pytest.raises(SystemExit, match="no CUDA GPU"):
        main(["measure", "--device", "cpu", "--out", str(tmp_path / "latency.json")])
    (tmp_path / "latency.json").write_text("{}")
    with pytest.raises(SystemExit, match="exists"):
        main(["measure", "--device", "cpu", "--any-device", "--out", str(tmp_path / "latency.json")])
