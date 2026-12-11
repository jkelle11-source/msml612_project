# Training, scoring and the reproduction gate

## Random streams (seed pairing)

Variants are compared as paired differences on a shared run seed (PROJECT_PLAN §3.3). That only works
if every variant draws the same random numbers for the same purpose, and the global RNG cannot promise
it: one extra draw, such as an extension's layer init, shifts every draw after it.
`diffusion.streams.RunStreams(run_seed)` therefore gives each source of training randomness its own
stream, seeded from `(run_seed, stream, epoch)`:

| Stream | Used for | In the training loop |
| --- | --- | --- |
| `streams.data_order` | shuffling | `DataLoader(..., shuffle=True, generator=streams.data_order)` |
| `streams.train_masker` | conditioning/target split of each batch, in the regime's strategy ([Training regimes](#training-regimes)) | `cond, target = streams.train_masker(mask)`; `cond` goes in `batch["gt_mask"]` |
| `streams.diffusion` | diffusion timestep and noise | `model(batch, generator=streams.diffusion)` |
| global RNG | model init, dropout | `streams.seed_model_init()`, `streams.start_epoch(epoch)` |

Rules:

- Call `streams.seed_model_init()` right before building the model, and build the parts every variant
  shares before any extension module, so shared weights start identical.
- **Each extension starts from the same draws in every variant that has it.** `models.build_model`
  saves the init RNG's state right after the shared parts and restores it before building each
  extension, so the time encoder starts from the same weights in Ext 2 and Ext 1+2, and the mask
  encoder in Ext 1 and Ext 1+2. Without the restore, whichever encoder is built second would be dealt
  later draws: at seed 42, Ext 1+2's time encoder would start with `w0` = −0.9452 instead of Ext 2's
  −0.5433.
- Call `streams.start_epoch(epoch)` at the top of every epoch, after the model is built. It re-seeds
  all four streams in place, so a DataLoader built once keeps working, and the train masker keeps the
  strategy it was built with.
- **Dropout is paired only between variants with the same dropout layers.** It draws from the global
  RNG, and a variant with extra dropout layers consumes more of it. Ext 1's encoder has dropout
  layers, so dropout is not paired between base and Ext 1 (or Ext 2 and Ext 1+2). Ext 2's encoder has
  none, and `start_epoch` re-seeds the global RNG, so base and Ext 2 (and Ext 1 and Ext 1+2) draw
  identical dropout masks. Ext 1-blind has exactly Ext 1's layers, so the two are paired in every
  stream. Shuffling, masks, timesteps and noise stay identical regardless.
- **Resuming needs no RNG state.** Every stream is a function of the run seed and the epoch, so a
  checkpoint taken at an epoch boundary needs only the model, the optimizer, the learning-rate
  scheduler and the epoch number, and the resumed run ends with the same weights as an unbroken one
  ([Launching a run](#launching-a-run)).
- **Evaluation noise is frozen.** `eval.EvalSampler` runs one evaluation pass of the reused sampler:
  `samples = EvalSampler.from_config()(model, values, mask, cond_mask)`, shape `(K, N, 48, D)`. It
  re-seeds a private generator with `protocol.eval_sampling_seed` at the start of every pass, so a
  checkpoint's samples depend on its weights alone, every variant, run seed and epoch is scored with
  the same noise, and a validation pass during training draws nothing from the global RNG. A
  patient's noise depends on its position in the pass, which is why the batch size is frozen with the
  seed.

## Training

`diffusion.train.train(config, dataset, run_seed, device, on_epoch_end=None)` trains one model and
returns `(model, history)`:

```python
from pathlib import Path

import yaml
from data.physionet import load_dataset
from diffusion.train import train

config = yaml.safe_load(Path("configs/config.yaml").read_text())
dataset = load_dataset("data/processed/physionet_set_a.npz")
model, history = train(config, dataset, run_seed=42, device="cuda")
```

What one run does:

- Builds the model with `models.build_model(config, device)`, right after `streams.seed_model_init()`.
  `build_model` converts our config to upstream's layout (`models.build.config_to_dict`).
- Feeds the training split only, shuffled on `streams.data_order` (`diffusion.data.train_loader`), as
  upstream's four batch keys (`diffusion.data.to_batch`).
- Each step: `TrainMasker` split, then `model(batch, generator=streams.diffusion)` (upstream's
  forward noising and masked loss), backward, `clip_grad_norm_`, Adam step. Clipping is off by default
  (`train.clip_grad_norm: null`, as upstream), but the gradient norm is still recorded.
- Steps the learning-rate schedule once per epoch (×0.1 at 75% and 90% of `train.epochs`, rounded
  down but never before epoch 1: a [departure from upstream](../README.md#frozen-protocol-constants)
  that changes 1-epoch runs only), then calls `on_epoch_end(epoch, model)` if given; `diffusion.run`
  validates there. Nothing the hook does can shift training, because `start_epoch` re-seeds every
  stream at the top of the next epoch and `train` puts the model back in train mode.
- `history` has one record per step, `{"epoch", "loss", "grad_norm", "lr"}`.

On the CPU, the same config, dataset and run seed give bit-identical weights and history. On an Apple
GPU (MPS) they did too: two runs of 525 real-data steps (3 epochs) matched bit for bit, weights
included. Some CUDA kernels add floating-point numbers in whatever order their threads finish, so
`train` first calls `diffusion.train.use_deterministic_kernels()`:
`torch.use_deterministic_algorithms(True)`, with `CUBLAS_WORKSPACE_CONFIG=:4096:8` unless that is
already set. cuBLAS reads that variable when CUDA first runs a matrix multiply, so in a notebook that
has already used CUDA, restart the runtime first. With it, CUDA reruns match bit for bit too: two
2-epoch runs on a Colab T4 did ([`Docs/M3_debug_log.md`](M3_debug_log.md)). `on_step_end(record)` gets
a copy of each history record as it is made, for the run log and wandb; `on_checkpoint(state)` gets
the epoch and the model's, optimizer's and schedule's states at the end of every epoch, and
`resume=state` goes on from one.

### Training regimes

`train.regime` picks how a run trains and what its validation tracks (PROJECT_PLAN §3.1).
`diffusion.train.REGIMES` maps each regime to its settings, and `diffusion.run --regime` sets it:

| `train.regime` | `TrainMasker` strategy | Validation holdout | Trains | Run name |
| --- | --- | --- | --- | --- |
| `random` (the config's) | `random` | `EvalMasker`'s | all four variants: the headline sweep and the gate | `base_random_seed42` |
| `block-aware` | `mix` | `BlockEvalMasker`'s | base and Ext 1 | `ext1_block-aware_seed42` |

Test scoring is the same in both: every run is scored under both holdouts
([Scoring a run](#scoring-a-run)). Each regime is paired only within itself, and the results store keeps
them apart ([Paired sweep checks](sweep.md#paired-sweep-checks)). At a seed, a block-aware run draws the
same data order, diffusion draws and starting weights as a random-regime run of the same variant; only
its train masks differ. A config without `train.regime` (an older one) is `random`, and an unknown
regime is refused before anything runs.

`eval.TrainMasker(seed, strategy="random", window=None)` draws a fresh split every call from its own
generator:

- `random` (upstream's): per patient, a ratio `r ~ U(0, 1)`, and `round(r · n_observed)` of its
  observed values hidden, picked uniformly.
- `mix`: the same split, then a fair coin per patient keeps it (heads) or hides the same
  `round(r · n_observed)` values in whole `window`-hour slots across all features, apart from one
  trimmed slot (tails): `block_targets`' slot walk on `BlockEvalMasker`'s 16-slot grid, with
  `protocol.block_window_hours` (3) as the window. Over 1,600 test patients, 50.4% came up tails.

Each call reads, in this order, `B` ratios and `B × T·D` scores (all that `random` reads), then, for
`mix` only, `B` coins and one seed per tails patient. The order is part of the protocol: `random`'s
output is byte-identical to before `mix` existed, and `mix`'s stream is pinned, each by a SHA-256
fingerprint of five calls. Because `mix` trains on the holdout's own slot grid, the block-aware regime
is matched to our synthetic block pattern (PROJECT_PLAN §8, Limitations).

### Launching a run

```text
uv run python -m diffusion.run --seed 42
```

`diffusion/run.py` trains one model from `configs/config.yaml` and a run seed, scores the validation
split as it goes, and writes to `outputs/<run name>/` (git-ignored), e.g. `outputs/base_random_seed42/`,
the run's name on wandb ([Experiment tracking](#experiment-tracking)). Options: `--device` (`cuda`,
`mps`, `cpu`; default the first available), `--epochs`, `--validate-every`, `--variant`
([The four variants](method.md#the-four-variants)), `--regime` ([Training regimes](#training-regimes)),
`--config`, `--dataset`, `--out`, `--overwrite`, `--resume`, `--wandb`, `--tag`, and `--paired` (a sweep
run: refused on any GPU but `protocol.paired_gpu`). The output folder must be empty or new, so two runs'
files never mix; `--overwrite` first deletes the files listed below, and nothing else. Everything is
written as the run goes, so a stopped run keeps what it has done:

| File | Contents |
| --- | --- |
| `config.yaml` | the resolved config, `--epochs`, `--validate-every`, `--regime` and the variant flags included, `tracking` left out. `--config` on it reruns the run. |
| `history.jsonl` | one line per training step: `epoch`, `loss`, `grad_norm`, `lr` |
| `curve.json` | one row per epoch: mean loss, largest gradient norm, training seconds, the epoch's `data_order_sha256`, `train_mask_sha256` and `diffusion_sha256`, and `val_mae` / `val_rmse` / `val_seconds` when scored |
| `model.pt` | weights after the latest scored epoch. The last epoch is always scored, so a finished run's are its final weights, the ones that are scored (no best-epoch checkpoint; PROJECT_PLAN §3.1). |
| `summary.json` | the 500-step health report, the final val MAE, forward fill's val MAE, `below_forward_fill`, the `validation` settings, the `gpu` it trained on and its `pairing` hashes ([Paired sweep checks](sweep.md#paired-sweep-checks)), `model_sha256` (the SHA-256 of the final `model.pt`, checked by [`diffusion.score`](#scoring-a-run)), and `wandb_run`, the run's path on wandb (null when untracked) |
| `checkpoint.pt` | the model, optimizer and learning-rate schedule, the epoch, the number of steps so far, the run's wandb path, and the device and GPU it was written on, rewritten whole after every validated epoch but the last |

**Resuming a run.** `checkpoint.pt` is written beside itself and then renamed, so a session lost
mid-save leaves the last one whole. It is written after every validated epoch (every 10, when
`model.pt` is saved too), so a lost session redoes at most 10 epochs, about 1–2 minutes on the G4. It
is not written after the last epoch: the summary follows that one, so the final `model.pt` whose hash
the summary records is always written in the same session as the summary.

`--resume` (`run(..., resume=True)`) continues the unfinished run in the output folder from its
checkpoint. The model is still built from the run seed and hashed as built, then given the checkpoint;
the steps and epochs after the checkpoint are redone; and the run goes on as the same wandb run, ending
with the same files, numbers and weights as one never stopped. A folder with no usable checkpoint is
started again, which is always correct: one with no checkpoint yet; one whose checkpoint was written on
another device or GPU, since float rounding differs between them; and one whose `history.jsonl` and
`curve.json` do not reach its checkpoint's epoch (Google Drive uploads each file in the background, so
a lost session can leave a newer `checkpoint.pt` than those two). A finished run is refused, and so is
a run started with another config. [`diffusion.sweep`](sweep.md#running-the-paired-sweep) resumes every
run it finds unfinished.

**Validation while training is for tracking, not reporting.** Every `validation.every_n_epochs` epochs,
and on the last, the run scores the val split's targets at 10% on the holdout its regime trains for,
exactly as the baselines are scored, with the median of `validation.n_samples` draws (5). The frozen
protocol uses 100 draws, but one draw over the 400 val patients takes about 130 s on MPS, so 100 would
take hours. Fewer draws make the median noisier, which raises MAE slightly, so a tracked MAE below
forward fill is a conservative claim.

**The health report** (`diffusion.run.health_report`) checks the first 500 steps. They pass if all 500
were run, every loss and gradient norm is finite, the loss over the last tenth is below the first
tenth, it has not collapsed toward 0 (below 1e-3, which would mean targets are leaked or skipped), and
the gradient norm has not exploded (the last tenth's median more than 10× the overall median). Isolated
spikes above 10× the median are listed, not failed, since the known bad values in Set A cause some
([Dataset](../README.md#dataset)). The base reproduction's runs and checks are logged in
[`Docs/M3_debug_log.md`](M3_debug_log.md).

### Experiment tracking

Every run also streams to wandb while it trains, so any run can be watched from any machine: team
`DATA612`, project `msml612-csdi` ([wandb.ai/DATA612/msml612-csdi](https://wandb.ai/DATA612/msml612-csdi)),
set under `tracking:` in [`configs/config.yaml`](../configs/config.yaml).

Log in once per machine with `uv run wandb login`. On Colab, add the key as a Colab secret named
`WANDB_API_KEY` and pass it to the shell cell that launches the run:

```text
from google.colab import userdata
import os; os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")
!uv run python -m diffusion.run --seed 42
```

`--wandb` picks the mode: `online`, `offline` (files only, under `wandb/`; upload later with
`uv run wandb sync wandb/offline-run-*`) or `disabled`. Without it, wandb follows `WANDB_MODE` if set,
else goes online, and `run()` called from Python does the same unless given `wandb_mode`, so the sweep,
which loops over it, is tracked too. `tests/conftest.py` sets `WANDB_MODE=disabled`, so the tests never
reach wandb's servers.

Runs are named `<variant>_<regime>_seed<seed>`, e.g. `base_random_seed42` or `ext1_block-aware_seed42`,
the same as their output folder, and tagged with the variant, regime and seed. Every run of a cell gets
the same name, so say what a run is for with `--tag` (e.g. `--tag sweep`) and filter on it. What a run
sends, all of it also in its `outputs/` files:

| wandb key | Sent | From |
| --- | --- | --- |
| `train/loss`, `train/grad_norm`, `train/lr`, `epoch` | every step (step = steps since the start, 175 per epoch) | `history.jsonl` |
| `epoch/loss_mean`, `epoch/grad_norm_max`, `epoch/seconds` | at the end of every epoch | `curve.json` |
| `val/mae`, `val/rmse`, `val/seconds` | on every scored epoch | `curve.json` |
| config (without `tracking`), plus `seed`, `variant`, `regime`, `device`, `gpu`, `out_dir` | once, at the start | `config.yaml`, and the output folder's path |
| summary: `health.*`, `final_val_mae`, `forward_fill_val_mae`, `below_forward_fill`, `gpu`, `pairing.*`, `wandb_run` | at the end | `summary.json` |

Run names aren't unique (a rerun gets the same one), so the two copies of a run point at each other:
`wandb_run` in `summary.json` is the run's path on wandb, and `out_dir` in its wandb config is its
folder. Test scoring finds the run from `wandb_run`.

A run that raises once wandb has started is closed on wandb as failed; a run whose machine goes away (a
lost Colab session) is marked crashed by wandb. Nothing is written to the output folder until wandb has
started, so a run that cannot start it (not logged in) leaves the folder empty, and the same command
works again once logged in.

Tracking doesn't change training: a tracked run's history and weights are bit-identical to an untracked
one's, on the CPU with wandb offline and on a Colab T4 with wandb online (the check run
[`85b9o6ls`](https://wandb.ai/DATA612/msml612-csdi/runs/85b9o6ls), [`Docs/M3_debug_log.md`](M3_debug_log.md)).
Any `--epochs` works for a quick check, 1 included.

### Scoring a run

```text
uv run python -m diffusion.score outputs/base_random_seed42
```

`diffusion/score.py` gives a finished run the protocol's number; the validation it tracks while
training is only for watching it. It rebuilds the model from the run's saved `config.yaml`, loads its
`model.pt` (the final weights, PROJECT_PLAN §3.1) and scores the test split's held-out values with
`eval.EvalSampler.from_config()`: 100 draws per patient with the frozen `eval_sampling_seed`, 16
patients at a time, the median scored in standardized units exactly as the baselines are. A run
without `summary.json` has not finished, so it is refused, and so is a `model.pt` that is not the final
weights `summary.json` records (`model_sha256`): on Google Drive, a session lost just after a run
finished can leave its summary beside an earlier epoch's weights.

The holdout is the frozen random one at 10% unless told otherwise: `--fraction 0.5` or `0.9` for CSDI's
robustness rates, `--holdout block` for `BlockEvalMasker`'s (10% only), `--split val` for the
validation split. Other options: `--device`, `--config` (where the frozen protocol is read from),
`--dataset`, `--wandb`, `--paired` (a sweep run's scoring: refused on any GPU but
`protocol.paired_gpu`). After every batch it prints the running MAE and the time left. Two files go into
the run folder, named for what was scored:

| File | Contents |
| --- | --- |
| `scores_test_random_0.1.json` | MAE, RMSE and per-variable MAE (standardized), target count, the holdout's and sampler's settings, device, seconds, and `model_sha256`, the hash of the weights scored |
| `median_test_random_0.1.npy` | the median imputation, `(N, 48, 35)` float32, in `dataset["test_idx"]` order, for checks that need more than the pooled scores (the gate's PaCO2/PaO2 check, the per-variable analysis) |

The scores are also added to the run's wandb summary under the baselines' keys, e.g.
`random/0.1/test/mae`, with what the sweep's results store collects and checks
([Paired sweep checks](sweep.md#paired-sweep-checks)): the GPU, whether the pass ran in TF32, the
sampler's and holdout's settings and the per-variable MAE. That needs wandb online. Retraining a run with
`--overwrite` leaves its score files behind; their `model_sha256` no longer matches `model.pt`, and the
gate refuses them until the run is scored again. A scoring pass draws all its noise from `EvalSampler`'s
frozen generator, so rescoring the same weights gives the same numbers bit for bit.

### The reproduction gate

```text
uv run python -m diffusion.gate outputs/base_random_seed42 outputs/base_random_seed43 outputs/base_random_seed44
```

`diffusion/gate.py` reads the runs' random 10% test scores and writes
[`results/gate.json`](../results/gate.json): each seed's MAE and RMSE, their mean ± SE (sample standard
deviation over √n) and the status, PASS when at least `protocol.gate_min_seeds` (3) seeds average at
most `protocol.gate_mae_at_10pct` (0.24), FAIL when they average more, INCOMPLETE with fewer seeds. It
refuses runs that would make the number mean something else: a variant other than base, a seed given
twice, configs that differ between the runs (the tracking-only `validation` block aside), scores not
taken with the frozen holdout and sampler, scores of other weights than the run's `model.pt`, or a
median that does not give the recorded MAE. Every departure of the runs' config from the repo's
(upstream's published setup) is listed under `config_departures`.

The record also carries the PaCO2/PaO2 check (`bad_values` per seed; see
[Learned baseline](baselines.md#learned-baseline-brits) for why): PaCO2's and PaO2's MAE and largest
miss, every PaCO2 or PaO2 target at an hour where the patient's pH is visible and bad, the pooled MAE and
RMSE with and without the patients who show a bad value, and the five largest misses. A patient shows a
bad value when one of `data.physionet.known_bad_values` (the [Dataset](../README.md#dataset) section's
list) is visible to the model.

**Result: PASS.** Base CSDI on upstream's configuration with nothing changed (`config_departures` is
empty), seeds 42–44, 200 epochs each on an Apple M4 Pro (MPS), final weights scored on the random 10%
test holdout (800 patients, 26,027 targets). The runs and their training curves are in
[`Docs/M3_debug_log.md`](M3_debug_log.md):

| Seed | Test MAE | Test RMSE | wandb run |
| --- | --- | --- | --- |
| 42 | 0.2288 | 1.1842 ‡ | [`bqoimtqw`](https://wandb.ai/DATA612/msml612-csdi/runs/bqoimtqw) |
| 43 | 0.2178 | 0.4933 | [`xki8hsx9`](https://wandb.ai/DATA612/msml612-csdi/runs/xki8hsx9) |
| 44 | 0.2185 | 0.4880 | [`c754hh0k`](https://wandb.ai/DATA612/msml612-csdi/runs/c754hh0k) |
| **mean ± SE** | **0.2217 ± 0.0036** | 0.7218 ± 0.2312 | |

That is inside the 0.22–0.24 band (PROJECT_PLAN §3.4), 2% above the paper's 0.217 and just below the
independent reimplementation's 0.228 (CFMI 2025). On the same split and holdout BRITS scores
0.2667 ± 0.0010 and forward fill 0.4487. As with BRITS, the SE reflects training randomness only, since
the test split is fixed.

‡ **A visible bad pH is carried along pH, not across features.** CSDI's feature attention does not drag
same-hour PaCO2 and PaO2 guesses off a visible bad pH, as BRITS's feature regression does. On this
holdout the one such target, record 140525's PaO2 of 54 at hour 22 next to its pH of 735, is guessed at
106, 111 and 107 mmHg by the three seeds, misses of 0.60–0.66 standardized units (BRITS guesses 5,204
mmHg, a miss of 60). PaCO2's and PaO2's largest misses (1.9–2.3 and 3.0–3.1) are in patients who show no
bad value. Instead, through its temporal attention, CSDI carries a bad pH along pH, as forward fill
does, by an amount that depends on the seed:

| Held-out pH | Visible bad pH | Seed 42 | Seed 43 | Seed 44 |
| --- | --- | --- | --- | --- |
| record 140525, hour 25: 7.33 | 734 and 735 at hours 19 and 22 | 220.5 (miss 152.8) | 8.78 (1.0) | 7.46 (0.1) |
| record 141680, hour 38: 7.46 | 187 at hour 8 | 125.9 (84.8) | 12.87 (3.9) | 9.35 (1.4) |

Misses are in standardized units. In seed 42 those two values are 84% of the squared error. Without the
12 test patients who show a bad value, seed 42's RMSE would be 0.4795 and its MAE 0.2198, and the
three-seed mean MAE would be 0.2187 instead of 0.2217. So MAE, the headline metric, hardly moves, and
seed 42's RMSE is mostly two values. pH stays on the list of per-variable MAEs not to trust
([Dataset](../README.md#dataset)).

## Health runs

```text
uv run python -m diffusion.health bqoimtqw t504tr0f 8m16obhn --note base="..." --note ext1="..."
```

**Health only, not an effect measurement.** Before the sweep, each variant trained its 200 epochs at
seed 42 through `diffusion.run`, validated as it went, to show that it trains and evaluates end to end.
`diffusion/health.py` reads the runs from wandb, so a teammate's run is recorded without its output
folder, and writes [`results/health_seed42.json`](../results/health_seed42.json), with each run's
provenance, its 500-step health report checked against the run's own, the final val MAE against forward
fill's, the val curve, timings, and each extension encoder's gate, read from the run's `model.pt`. The
`--note`s record why base reuses the gate run and why Ext 1 was rerun (below).

All three runs are on one Apple M4 Pro (20-core GPU), validated every 25 epochs:

| Variant | Run | 500-step health | Gate | Training | Validation pass | Final val MAE @10% (5 draws) |
|---|---|---|---|---|---|---|
| base | `bqoimtqw`, the gate run, reused | healthy | — | 6,048 s | 337 s | 0.2464 |
| Ext 1 | `t504tr0f` | healthy | −0.159 | 7,570 s (+25%) | 338 s | 0.2433 |
| Ext 2 | `8m16obhn` | healthy | −0.053 | 6,254 s (+3.4%) | 341 s | 0.2469 |

Validation here is tracking only (5 draws on the val split), against forward fill's 0.4366. Each number
is one seed, so they say nothing about whether either extension helps (PROJECT_PLAN §3.3).

- **The runs stand for the current code.** They trained at three commits: base (the gate run) at
  `9314475`, Ext 2 at `c41b890`, and Ext 1 at `a6e4deb`, whose training code is `c41b890`'s. Base at
  `c41b890` retrains bit for bit identically to the gate run over the first 500 steps on this M4 Pro:
  every loss, gradient norm and learning rate. The runs' configs differ only in the extension toggles
  and in `model.time_encoding_dk`, which older runs do not have.
- **Both gates have moved from 0**, so both encoders are in use: Ext 1's to −0.159 and Ext 2's to
  −0.053, read from the `model.pt` uploaded to each wandb run.
- **What the encoders cost** (one run each, one machine). Ext 1 trains 25% longer than base (a median
  epoch of 37.8 s against 30.1 s), in line with the 24% per step measured for the encoder; Ext 2, 3.4%
  longer (31.2 s), in line with its short health check. A validation pass costs about the same for all
  three, 337–341 s.
- **Ext 1 was rerun on this machine.** An earlier Ext 1 run (`gwx2us22`, at `dd787a5`), on an Apple M4
  with an 8-core GPU and validated every 10 epochs, was also healthy, with final val MAE 0.2456 and gate
  −0.156 (read from its `model.pt`, which is not on wandb). It took 5.0 h to train and 868 s a
  validation pass, 2.6 times as long as here, so that was the machine, not the encoder. The two Ext 1
  runs share their code and seed but first differ at step 8 by float rounding: training is
  bit-identical only on one kind of chip, which is why every paired run goes on one GPU model
  (PROJECT_PLAN §3.3).
