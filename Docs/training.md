# Training, scoring and the reproduction gate

These sections were moved out of the [README](../README.md) on Dec 8 (M10-1), to keep it short. The README's [documentation index](../README.md#documentation) lists each one by name with a summary, so a citation such as "README, Training" still finds it. The text is as it was, apart from its links.

## Random streams (seed pairing)

Variants are compared as paired differences on a shared run seed (PROJECT_PLAN §3.3). That
only works if every variant draws the same random numbers for the same purpose, and the
global RNG cannot promise it: one extra draw, such as an extension's layer init, shifts
every draw after it. `diffusion.streams.RunStreams(run_seed)` therefore gives each source of
training randomness its own stream, seeded from `(run_seed, stream, epoch)`:

| Stream | Used for | In the training loop |
| --- | --- | --- |
| `streams.data_order` | shuffling | `DataLoader(..., shuffle=True, generator=streams.data_order)` |
| `streams.train_masker` | conditioning/target split of each batch, in the regime's strategy ([Training regimes](#training-regimes-m6-2)) | `cond, target = streams.train_masker(mask)`; `cond` goes in `batch["gt_mask"]` |
| `streams.diffusion` | diffusion timestep and noise | `model(batch, generator=streams.diffusion)` |
| global RNG | model init, dropout | `streams.seed_model_init()`, `streams.start_epoch(epoch)` |

Rules:

- Call `streams.seed_model_init()` right before building the model, and build the parts every
  variant shares before any extension module, so shared weights start identical.
- **Each extension starts from the same draws in every variant that has it** (M5-2).
  `models.build_model` saves the init RNG's state right after the shared parts
  (`torch.get_rng_state()`) and restores it before building each extension, so the time encoder
  starts from the same weights in Ext 2 and Ext 1+2, and the mask encoder from the same weights
  in Ext 1 and Ext 1+2 as it did in M4-2. Without the restore, whichever encoder is built second
  would be dealt later draws: at seed 42, Ext 1+2's time encoder would start with
  `w0` = −0.9452 instead of Ext 2's −0.5433.
- Call `streams.start_epoch(epoch)` at the top of every epoch, after the model is built. It
  re-seeds all four streams in place, so a DataLoader built once keeps working, and the train
  masker keeps the strategy it was built with (a masker rebuilt as `TrainMasker(seed)` would be
  `random`, the default, from then on).
- **Dropout is paired only between variants with the same dropout layers.** It draws from the
  global RNG, and a variant with extra dropout layers consumes more of it. Ext 1's encoder has
  dropout layers, so dropout is not paired between base and Ext 1 (or Ext 2 and Ext 1+2). Ext 2's
  encoder has none, and `start_epoch` re-seeds the global RNG, so base and Ext 2 (and Ext 1 and
  Ext 1+2) draw identical dropout masks (M5-2, tested). Ext 1-blind (M6-3) has exactly Ext 1's
  layers, so Ext 1 and Ext 1-blind draw identical dropout masks too, and are paired in every
  stream (tested). Shuffling, masks, timesteps and noise stay identical regardless.
- **Resuming needs no RNG state.** Because every stream is a function of the run seed and the
  epoch, a checkpoint taken at an epoch boundary needs only the model, the optimizer (plus
  the learning-rate scheduler) and the epoch number; the resumed run then ends
  with the same weights as an uninterrupted one. A run is resumed from its last checkpoint,
  taken after its last validated epoch, and redoes the epochs since. `run(..., resume=True)` does
  this (M6-2,
  [Launching a run](#launching-a-run-m3-1)).
- **Evaluation noise is frozen.** `eval.EvalSampler` runs one evaluation pass of the reused
  sampler: `samples = EvalSampler.from_config()(model, values, mask, cond_mask)`, shape
  `(K, N, 48, D)`. It re-seeds a private generator with `protocol.eval_sampling_seed` at the
  start of every pass, so a checkpoint's samples depend on its weights alone, every variant,
  run seed and epoch is scored with the same noise, and a validation pass during training
  draws nothing from the global RNG. Patients go through in the order given,
  `protocol.eval_batch_size` at a time; the noise a patient receives depends on its position
  in the pass, which is why the batch size is frozen with the seed. The model is put in eval
  mode for the pass and handed back as it was.


## Training

`diffusion.train.train(config, dataset, run_seed, device, on_epoch_end=None)` trains one model
and returns `(model, history)` (M2-1):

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

- Builds the model with `models.build_model(config, device)`, right after
  `streams.seed_model_init()`. `build_model` is the only place a model is built. It converts
  our config to upstream's layout (`models.build.config_to_dict`), and while an extension does
  not exist yet, turning on its toggle raises (see the input-hook contract).
- Feeds the training split only, shuffled on `streams.data_order`
  (`diffusion.data.train_loader`), as upstream's four batch keys (`diffusion.data.to_batch`).
- Each step: `TrainMasker` split → `model(batch, generator=streams.diffusion)`, which is
  upstream's forward noising and masked loss → backward → `clip_grad_norm_` → Adam step.
  Clipping is off by default (`train.clip_grad_norm: null`, as upstream), but the gradient norm
  is still computed and recorded.
- Steps the learning-rate schedule once per epoch (×0.1 at 75% and 90% of `train.epochs`,
  rounded down but never before epoch 1: a [departure from upstream](../README.md#frozen-protocol-constants)
  that changes 1-epoch runs only; below 5 epochs both drops land in the same epoch), then calls
  `on_epoch_end(epoch, model)` if one is given. M3 attaches validation there. Nothing the
  hook does can shift training, because `start_epoch` re-seeds every stream at the top of the
  next epoch and `train` puts the model back in train mode.
- `history` has one record per step, `{"epoch", "loss", "grad_norm", "lr"}`, as plain numbers.

On the CPU, the same config, dataset and run seed give bit-identical weights and history (tested).
On an Apple M-series GPU (MPS) they did too: two runs of 525 real-data steps (3 epochs) matched
bit for bit, weights included (M3-1). Some CUDA kernels are nondeterministic by default (they add
floating-point numbers in whatever order their threads finish), so `train` first calls
`diffusion.train.use_deterministic_kernels()`: `torch.use_deterministic_algorithms(True)`, with
`CUBLAS_WORKSPACE_CONFIG=:4096:8` unless that is already set. cuBLAS reads that variable when
CUDA first runs a matrix multiply, so in a notebook that has already used CUDA, restart the
runtime first. The switch is process-wide, so a run's validation passes are covered; a separate
scoring script must call it before any CUDA work. With it, CUDA reruns match bit for bit too: two
2-epoch runs on a Colab T4 did ([`Docs/M3_debug_log.md`](M3_debug_log.md)). `on_step_end(record)`, if
given, is called with a copy of each history record as it is made (M3-1); the run log uses it,
and wandb (M3-2) does. `on_checkpoint(state)` is called at the end of every epoch with the epoch
and the model's, optimizer's and schedule's states (`diffusion.run` writes one to disk after each
validated epoch but the last), and `resume=state` goes on from one (M6-2,
[Launching a run](#launching-a-run-m3-1)).

### Training regimes (M6-2)

`train.regime` in the config picks how a run trains and what its validation tracks (PROJECT_PLAN
§3.1). `diffusion.train.REGIMES` maps each regime to its settings, and `diffusion.run --regime`
sets it:

| `train.regime` | `TrainMasker` strategy | Validation holdout | Trains | Run name |
| --- | --- | --- | --- | --- |
| `random` (the config's) | `random` | `EvalMasker`'s | all four variants: the headline sweep and the gate | `base_random_seed42` |
| `block-aware` | `mix` | `BlockEvalMasker`'s | base and Ext 1, and Ext 1-blind if M8-4 is triggered | `ext1_block-aware_seed42` |

Test scoring is the same in both: every run is scored under both holdouts
([Scoring a run](#scoring-a-run-m4-1)). Each regime is paired only within itself, and the store
keeps them apart ([Paired sweep checks](sweep.md#paired-sweep-checks-m6-2)). At a seed, a block-aware run
draws the same data order, diffusion draws and starting weights as a random-regime run of the
same variant; only its train masks differ (tested). A config without `train.regime`, such as one
saved before M6-2, is `random`, which is how those runs trained. An unknown regime is refused
before anything runs, from Python and from the command line.

`eval.TrainMasker(seed, strategy="random", window=None)` draws a fresh split every call from its
own generator:

- `random` (upstream's): per patient, a ratio `r ~ U(0, 1)`, and `round(r · n_observed)` of their
  observed values hidden, picked uniformly.
- `mix`: the same split, then a fair coin per patient keeps it (heads) or hides the same
  `round(r · n_observed)` values in whole `window`-hour slots across all features, apart from one
  trimmed slot (tails). That is `block_targets`' slot walk on `BlockEvalMasker`'s 16-slot grid, with
  a NumPy generator seeded from the masker's own. `RunStreams` passes `protocol.block_window_hours`
  (3) as the window. Over 1,600 test patients, 50.4% came up tails.

Each call reads, in this order, `B` ratios and `B × T·D` scores (all that `random` reads), then,
for `mix` only, `B` coins and one seed per tails patient. The order is part of the protocol:
`random`'s output is byte-identical to before `mix` existed, and `mix`'s stream is pinned, each by
a SHA-256 fingerprint of five calls. Because `mix` trains on the holdout's own slot grid, the
block-aware regime is matched to our synthetic block pattern (PROJECT_PLAN §8, Limitations; §4.1's
grid check).

Tests:

- `tests/test_train_masker.py`: both fingerprints (`mix`'s worked out by replaying the documented
  reads, not by running `TrainMasker`), a hand-checked example, heads keeping `random`'s split and
  tails its count, tails in whole slots bar one, a fair coin read from the masks, pairing under
  other random draws, valid splits (a patient with nothing observed too), GPU matching CPU, bad
  arguments, and dry runs in both strategies on the built dataset and Set A.
- `tests/test_streams.py`: `RunStreams` builds its masker with the strategy given, and a `mix`
  masker is still `mix` after `start_epoch`, at epochs 0 to 199.
- `tests/test_run.py`: names, the default for an old config, the validation holdout built from
  the run's own config, a block-aware run training on `mix` masks every epoch and validating on
  the block holdout, the two regimes' hashes, an unknown regime refused before `--overwrite`
  deletes anything, and `--regime` recorded so a rerun of the saved config keeps it.
- `tests/test_health.py`: a block-aware health record names the block holdout.

### Launching a run (M3-1)

```text
uv run python -m diffusion.run --seed 42
```

`diffusion/run.py` trains one model from `configs/config.yaml` and a run seed, scores the
validation split as it goes, and writes to `outputs/<run name>/` (git-ignored), e.g.
`outputs/base_random_seed42/`, the run's name on wandb
([Experiment tracking](#experiment-tracking-m3-2)). Options: `--device` (`cuda`, `mps`, `cpu`,
default the first available), `--epochs` to override `train.epochs`, `--validate-every` to
override `validation.every_n_epochs`, `--variant` to set the extension toggles
([The four variants](method.md#the-four-variants-m6-1)), `--regime` to set `train.regime`
([Training regimes](#training-regimes-m6-2)), `--config`, `--dataset`, `--out`, `--overwrite`,
`--resume` (below),
`--wandb`, `--tag`, `--paired` (a sweep run: refused on any GPU but `protocol.paired_gpu`,
[Paired sweep checks](sweep.md#paired-sweep-checks-m6-2)). The output folder must be empty or new, so two runs' files never mix; `--overwrite`
first deletes the files listed below from it, and nothing else.
Everything is written while the run is going, so a stopped run keeps what it has done:

| File | Contents |
| --- | --- |
| `config.yaml` | the resolved config, `--epochs`, `--validate-every`, `--regime` and the variant flags included, `tracking` left out (where a run is logged isn't part of it). `--config` on it reruns the run. |
| `history.jsonl` | one line per training step: `epoch`, `loss`, `grad_norm`, `lr` |
| `curve.json` | one row per epoch: mean loss, largest gradient norm, training seconds, the epoch's `data_order_sha256`, `train_mask_sha256` and `diffusion_sha256` (M6-2), and `val_mae` / `val_rmse` / `val_seconds` when scored |
| `model.pt` | weights after the latest scored epoch. The last epoch is always scored, so a finished run's are its final weights, the ones that are scored (no best-epoch checkpoint; PROJECT_PLAN §3.1). |
| `summary.json` | the 500-step health report, the final val MAE, forward fill's val MAE, `below_forward_fill`, the `validation` settings (split, holdout, draws, batch size), the `gpu` it trained on and its `pairing` hashes (M6-2, [Paired sweep checks](sweep.md#paired-sweep-checks-m6-2)), `model_sha256`, the SHA-256 of the final `model.pt` (M6-2, checked by [`diffusion.score`](#scoring-a-run-m4-1)), and `wandb_run`, the run's path on wandb (`entity/project/id`; null when untracked) |
| `checkpoint.pt` | the model, optimizer and learning-rate schedule, the epoch, the number of steps so far, the run's wandb path, and the device and GPU it was written on (M6-2), rewritten whole after every validated epoch but the last |

**Resuming a run (M6-2).** `checkpoint.pt` is written beside itself and then renamed, so a
session lost mid-save leaves the last one whole. It is written after every validated epoch (every
`validation.every_n_epochs`, 10, when `model.pt` is saved too), a tenth of the Google Drive uploads
of one every epoch, so a lost session redoes at most 10 epochs, about 1–2 minutes on the G4. It is
not written after the last epoch: the summary follows that one, so a run stopped between the two
redoes its last 10 epochs, and the final `model.pt` whose hash the summary records is always written
in the same session as the summary.

`--resume` (`run(..., resume=True)`) continues the unfinished run in the output folder from its
checkpoint. The model is still built from the run seed and hashed as built (`on_start`), then given
the checkpoint; the steps and epochs after the checkpoint are dropped and redone; and the run goes
on as the same wandb run. Every stream is a function of the run seed and the epoch
([Random streams](#random-streams-seed-pairing)), so a resumed run ends with the same files,
numbers and weights as one never stopped. The tests check that for a session lost right after a
checkpoint, between an epoch's files and its checkpoint, and in the middle of an epoch.

A folder with no usable checkpoint is started again, which is always correct: one with no checkpoint
yet; one whose checkpoint was written on another device or GPU, since float rounding differs from
one to another, so a run trained on two is neither one never stopped nor paired, though its summary
would name only the GPU it finished on; and one whose `history.jsonl` and `curve.json` do not reach
its checkpoint's epoch. Google Drive uploads each file in the background, so a session lost on it
can leave a newer `checkpoint.pt` than those two, and a run resumed from it would lack the steps
and epochs in between. A last `history.jsonl` line cut short (a session lost while writing it) is
ignored. The tests check the checkpoints' epochs and step counts, and that a `curve.json` a row
short, missing or cut short, a `history.jsonl` an epoch short, or a checkpoint from a T4, from
`mps` or from before checkpoints recorded the device, each start the run again and end as one never
stopped, while a line cut short after the checkpoint resumes. A
finished run is refused, and so is a run started with another config: give `--resume` the flags the
run started with. [`diffusion.sweep`](sweep.md#running-the-paired-sweep-m6-2) resumes every run it finds
unfinished.

**Validation while training is for tracking, not reporting.** Every `validation.every_n_epochs`
epochs (and on the last), the run scores the val split's targets at 10% on the holdout its
regime trains for, `EvalMasker`'s in the random regime and `BlockEvalMasker`'s in the block-aware
one ([Training regimes](#training-regimes-m6-2)), exactly as the baselines are scored, using the median of `validation.n_samples` draws (default 5). The
frozen protocol uses 100 draws (`eval.EvalSampler.from_config()`), but one draw over the 400 val
patients takes about 130 s on MPS, so 100 would take hours. Fewer draws make the median
noisier, which raises MAE slightly, so a tracked MAE below forward fill is a conservative claim.

**The health report** (`diffusion.run.health_report`) checks the first 500 steps. They pass if
all 500 were run (`complete`; a shorter run is not reported healthy), every loss and gradient
norm is finite, the loss over the last tenth is below the first tenth
(learning), it has not collapsed toward 0 (below 1e-3, which would mean targets are leaked or
skipped), and the gradient norm has not exploded (the last tenth's median more than 10× the
overall median). Isolated spikes above 10× the median are listed, not failed, since the known bad
values in Set A cause some (see [Dataset](../README.md#dataset)). The thresholds are ours.

Run results and seam issues are recorded in [`Docs/M3_debug_log.md`](M3_debug_log.md).

### Experiment tracking (M3-2)

Every run also streams to wandb while it trains, so all three of us can watch any run from any
machine: team **`DATA612`**, project **`msml612-csdi`**
([wandb.ai/DATA612/msml612-csdi](https://wandb.ai/DATA612/msml612-csdi)), set under `tracking:`
in [`configs/config.yaml`](../configs/config.yaml). `DATA612` is the wandb *team*; the organization
around it, `DATA612-org`, can't hold runs. Ask Sankha for an invite to the team.

Log in once per machine with `uv run wandb login` (the key is at
[wandb.ai/authorize](https://wandb.ai/authorize)). On Colab, add the key as a Colab secret named
`WANDB_API_KEY` instead and pass it to the shell cell that launches the run:

```text
from google.colab import userdata
import os; os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")
!uv run python -m diffusion.run --seed 42
```

`--wandb` picks the mode: `online`, `offline` (files only, under `wandb/`; upload later with
`uv run wandb sync wandb/offline-run-*`) or `disabled`. Without it, wandb follows the
`WANDB_MODE` environment variable if set, else goes online, so a real run is tracked unless
told otherwise. `run()` called from Python follows the same rule unless given `wandb_mode`, so
a harness looping over it (M6-2) is tracked too. `tests/conftest.py` sets
`WANDB_MODE=disabled`, so the tests never reach wandb's servers.

Runs are named `<variant>_<regime>_seed<seed>`, e.g. `base_random_seed42` or
`ext1+2_random_seed46`, the same as their output folder, and tagged with the variant, regime and
seed. The regime is the config's `train.regime`, `random` or `block-aware`
([Training regimes](#training-regimes-m6-2)), e.g. `ext1_block-aware_seed42`. Every run of a variant, regime
and seed gets the same name, so say what a run is for with `--tag` (repeatable; `tags=` on
`run()`), e.g. `--tag gate`, `--tag sweep`, `--tag dry-run` or `--tag debug`, and filter on it
in the workspace. What a run sends, all of it also in its `outputs/` files:

| wandb key | Sent | From |
| --- | --- | --- |
| `train/loss`, `train/grad_norm`, `train/lr`, `epoch` | every step (step = steps since the start, 175 per epoch) | `history.jsonl` |
| `epoch/loss_mean`, `epoch/grad_norm_max`, `epoch/seconds` | at the end of every epoch | `curve.json` |
| `val/mae`, `val/rmse`, `val/seconds` | on every scored epoch | `curve.json` |
| config (without `tracking`), plus `seed`, `variant`, `regime`, `device`, `gpu`, `out_dir` | once, at the start | `config.yaml`, and the output folder's path |
| summary: `health.*`, `final_val_mae`, `forward_fill_val_mae`, `below_forward_fill`, `gpu`, `pairing.*`, `wandb_run` | at the end | `summary.json` |

Run names aren't unique (a rerun gets the same one), so the two copies of a run point at each
other instead: `wandb_run` in `summary.json` is the run's path on wandb, and `out_dir` in its
wandb config is the folder its files are in. A later step, such as the gate's test-split scoring
(M4-1), finds the run from `wandb_run`. Two tracked reruns differ only in `wandb_run`.

A run that raises once wandb has started (out of memory, Ctrl-C) is closed on wandb as failed
rather than left "running". A run whose machine goes away (a lost Colab session) can't close
itself: wandb marks it crashed once it stops hearing from it. Nothing is written to the output
folder until wandb has started, so a run that can't start it (not logged in, no Colab secret)
leaves the folder empty, and the same command works again once you're logged in, without
`--overwrite`.

Tracking doesn't change training: a tracked run's history and weights are bit-identical to an
untracked one's, on the CPU with wandb offline (`tests/test_run.py`) and on a Colab T4 with wandb
online (M3-2's check run, [`Docs/M3_debug_log.md`](M3_debug_log.md)).

Any `--epochs` works for a quick check, 1 included (see [Training](#training)). The record that
logging works is M3-2's check run, `base_random_seed42` tagged `check`
([run 85b9o6ls](https://wandb.ai/DATA612/msml612-csdi/runs/85b9o6ls)): seed 42 for 3 epochs on a
Colab T4. The earlier `m3-2_smoke_check` (tagged `smoke`) trained its one epoch at lr 1e-5,
before the learning-rate fix, so its val MAE means nothing.

Tests:

- `tests/test_build_model.py`: config → upstream's dict, defaults equal upstream's published
  values, extension toggles raise, no hidden seeding, weights on the requested device.
- `tests/test_diffusion_data.py`: training patients only and each exactly once, values and masks
  shuffled together, the shuffle a function of run seed and epoch, `timepoints` as in
  `EvalSampler`.
- `tests/test_train.py`: one step on a real batch, upstream's masking never runs, the loss
  scores exactly `TrainMasker`'s targets, every step replayed from scratch at `lr = 0`,
  same-seed reproducibility, clipping, the learning-rate schedule (no drop before a 1-epoch run
  has trained), the epoch hook, deterministic
  kernels switched on (an existing `CUBLAS_WORKSPACE_CONFIG` kept).
- `tests/test_run.py` (M3-1): the health report on made-up histories (healthy, one spike,
  explosion, flat, collapsed, NaN, too short); validation scoring exactly `EvalMasker`'s targets
  without showing them to the model; a run's output files; validation every n epochs and on the
  last; the command line rerunning a run from its saved config with identical results;
  `--validate-every` recorded in the saved config; a folder that is not empty refused, and
  `--overwrite` deleting only a run's own files; the step hook, which gets a copy of each record.
  For wandb (M3-2), with a fake wandb that records what it's sent: run names from the toggles and
  seed; one log per step matching `history.jsonl`; epoch rows, with val scores only on scored
  epochs; the config, seed, toggles and output folder; `summary.json` as the summary, with the
  run's wandb path; a run that raises closed as failed; a wandb start that fails (no login)
  writing nothing, so the same command reruns without `--overwrite`; a run that fails before
  training (no folder, no masker) never left open on wandb or started twice; Python calls and
  the command line both following `WANDB_MODE`; `--tag` and `tags=` added to the run's tags; the
  default output folder named like the wandb run; the `tracking` block left out of the saved
  config and the wandb config. With real wandb offline: a tracked
  run's history and weights bit-identical to an untracked one's, and its summary too except
  `wandb_run`, which names the offline run (null untracked).
- `tests/test_forward_noising.py`: the schedule check described under
  [Reused CSDI implementation](method.md#reused-csdi-implementation).

### Scoring a run (M4-1)

```text
uv run python -m diffusion.score outputs/base_random_seed42
```

`diffusion/score.py` gives a finished run the protocol's number; the validation it tracks while
training (5 draws) is only for watching it. It rebuilds the model from the run's saved
`config.yaml`, loads its `model.pt` (the final weights, PROJECT_PLAN §3.1) and scores the test
split's held-out values with `eval.EvalSampler.from_config()`: 100 draws per patient with the
frozen `eval_sampling_seed`, 16 patients at a time, the median of the draws scored in standardized
units exactly as the baselines are. A run without `summary.json` has not finished, so its
`model.pt` is an earlier epoch's, and it is refused. So is a `model.pt` that is not the final
weights `summary.json` records (`model_sha256`, M6-2): on Google Drive, a session lost just after a
run finished can leave its summary beside an earlier epoch's weights, which would otherwise be
scored as the final ones. A run from before the summary recorded them is not checked.

The holdout is the frozen random one at 10% unless told otherwise: `--fraction 0.5` or `0.9` for
CSDI's robustness rates, `--holdout block` for `BlockEvalMasker`'s (10% only), `--split val` for
the validation split. Other options: `--device`, `--config` (where the frozen protocol is read
from), `--dataset`, `--wandb`, `--paired` (a sweep run's scoring: refused on any GPU but
`protocol.paired_gpu`). After every batch it prints the running MAE and the time left.
Two files go into the run folder, named for what was scored:

| File | Contents |
| --- | --- |
| `scores_test_random_0.1.json` | MAE, RMSE and per-variable MAE (standardized), target count, the holdout's and sampler's settings, device, seconds, and `model_sha256`, the hash of the weights scored |
| `median_test_random_0.1.npy` | the median imputation, `(N, 48, 35)` float32, in `dataset["test_idx"]` order, for checks that need more than the pooled scores (the gate's PaCO2/PaO2 check, M9-2) |

The MAE and RMSE are also added to the run's wandb summary (its `wandb_run`) under the baselines'
keys, e.g. `random/0.1/test/mae`, so CSDI runs line up with the baselines in the runs table.
Beside them go what the sweep's results store collects and checks (M6-2,
[Paired sweep checks](sweep.md#paired-sweep-checks-m6-2)): the GPU (`random/0.1/test/gpu`), whether the pass
ran in TF32 (`.../tf32`, from the frozen `protocol.tf32`, which the pass applies), the sampler's
and holdout's settings (`.../sampler.eval_n_samples`, `.../holdout_settings.eval_masker_seed`, ...)
and the per-variable MAE (`.../per_variable_mae.HR`, ...).
That needs wandb online: `--wandb disabled`, or `WANDB_MODE` set to anything but `online`, skips
it. Retraining a run with `--overwrite` leaves its score files behind; their `model_sha256` no
longer matches `model.pt`, and the gate refuses them until the run is scored again.

A scoring pass draws all its noise from `EvalSampler`'s frozen generator, through
`EvalSampler.batches`, the same pass one batch at a time, so rescoring the same weights gives
the same numbers bit for bit.

### The reproduction gate (M4-1)

```text
uv run python -m diffusion.gate outputs/base_random_seed42 outputs/base_random_seed43 outputs/base_random_seed44
```

`diffusion/gate.py` reads the runs' random 10% test scores and writes
[`results/gate.json`](../results/gate.json): each seed's MAE and RMSE, their mean ± SE (sample
standard deviation over √n, as in BRITS's record) and the status, **PASS** when at least
`protocol.gate_min_seeds` (3) seeds average at most `protocol.gate_mae_at_10pct` (0.24), FAIL
when they average more, INCOMPLETE with fewer seeds. It refuses runs that would make the number
mean something else: a variant other than base, a seed given twice, configs that differ between
the runs (the tracking-only `validation` block aside), scores not taken with the frozen holdout
and sampler, scores of other weights than the run's `model.pt`, or a median that does not give
the recorded MAE. Every departure of the runs' config from the repo's (upstream's published
setup) is listed in the record under `config_departures`.

The record also carries the PaCO2/PaO2 check (`bad_values` per seed; see
[Learned baseline](baselines.md#learned-baseline-brits-m3-3) for why): PaCO2's and PaO2's MAE and largest
miss, every PaCO2 or PaO2 target at an hour where the patient's pH is visible and bad, the
pooled MAE and RMSE with and without the patients who show a bad value, and the five largest
misses with their share of the squared error and any visible bad value of their own feature.
A patient *shows* a bad value when one of
`data.physionet.known_bad_values` (the [Dataset](../README.md#dataset) section's list, as raw-unit ranges in
`KNOWN_BAD_RANGES`) is visible to the model.

**Result: PASS.** Base CSDI on upstream's configuration with nothing changed
(`config_departures` is empty), seeds 42–44, 200 epochs each on an Apple M4 Pro (MPS), final
weights scored on the random 10% test holdout (800 patients, 26,027 targets). The runs, their
training curves and their cost are in [`Docs/M3_debug_log.md`](M3_debug_log.md):

| Seed | Test MAE | Test RMSE | wandb run |
| --- | --- | --- | --- |
| 42 | 0.2288 | 1.1842 ‡ | [`bqoimtqw`](https://wandb.ai/DATA612/msml612-csdi/runs/bqoimtqw) |
| 43 | 0.2178 | 0.4933 | [`xki8hsx9`](https://wandb.ai/DATA612/msml612-csdi/runs/xki8hsx9) |
| 44 | 0.2185 | 0.4880 | [`c754hh0k`](https://wandb.ai/DATA612/msml612-csdi/runs/c754hh0k) |
| **mean ± SE** | **0.2217 ± 0.0036** | 0.7218 ± 0.2312 | |

That is inside the 0.22–0.24 band (PROJECT_PLAN §3.4), 2% above the paper's 0.217 and just below
the independent reimplementation's 0.228 (CFMI 2025). On the same split and holdout BRITS scores
0.2667 ± 0.0010 and forward fill 0.4487. As with BRITS, the SE reflects training randomness only,
since the test split is fixed.

‡ **A visible bad pH is carried along pH, not across features.** M4-1 asked whether CSDI's
feature attention drags same-hour PaCO2 and PaO2 guesses off a visible bad pH, as BRITS's feature
regression does. It does not. On this holdout the one such target, record 140525's PaO2 of 54 at
hour 22 next to its pH of 735, is guessed at 106, 111 and 107 mmHg by the three seeds, misses of
0.60–0.66 standardized units (BRITS guesses 5,204 mmHg, a miss of 60). PaCO2's and PaO2's largest
misses (1.9–2.3 and 3.0–3.1) are in patients who show no bad value. What CSDI does instead,
through its temporal attention, is carry a bad pH along pH, as forward fill does, by an amount
that depends on the seed:

| Held-out pH | Visible bad pH | Seed 42 | Seed 43 | Seed 44 |
| --- | --- | --- | --- | --- |
| record 140525, hour 25: 7.33 | 734 and 735 at hours 19 and 22 | 220.5 (miss 152.8) | 8.78 (1.0) | 7.46 (0.1) |
| record 141680, hour 38: 7.46 | 187 at hour 8 | 125.9 (84.8) | 12.87 (3.9) | 9.35 (1.4) |

Misses are in standardized units. In seed 42 those two values are 84% of the squared error.
Without the 12 test patients who show a bad value, seed 42's RMSE would be 0.4795 and its MAE
0.2198, and the three-seed mean MAE would be 0.2187 instead of 0.2217. So MAE, the headline
metric, hardly moves, and seed 42's RMSE is mostly two values. pH stays on M9-2's list of
per-variable MAEs not to trust (see [Dataset](../README.md#dataset)).

Tests:

- `tests/test_score.py`: a stand-in sampler whose draws miss each held-out value by known amounts
  gives exactly MAE 0.5 (the lower middle of four draws, not their mean) on exactly the targets;
  the test split by default, in its order; the frozen holdouts' conditioning masks, the
  robustness rates and the block holdout, and nothing outside the protocol; the frozen sampler
  (2021, 100 draws, 16); the run's own weights; a run without `summary.json` refused; held-out
  values never reaching the guess; rescoring identical; the files and their names; the running
  MAE; the wandb keys, and nothing sent unless online.
- `tests/test_gate.py`: mean ± SE and PASS/FAIL/INCOMPLETE worked by hand, the threshold itself
  passing; every refusal above; departures listed, the tracking-only blocks skipped; the
  PaCO2/PaO2 check on a hand-built pair of patients, its largest misses including a bad pH
  carried along pH and never an unscored box; the recorded `results/gate.json` on the frozen
  sampler and holdout, with `baselines.json`'s patient and target counts, adding up.
- `tests/test_known_bad_values.py`: values outside each range flagged and the bounds not, raw
  units judged rather than standardized, unmeasured boxes never flagged, Set A's 10 pH, 73 Temp,
  1 K and 2 PaO2.
- `tests/test_eval_sampler.py`: `batches` byte-identical to `__call__`, and an abandoned pass
  handing the model back.


## Health runs (M5-3)

```text
uv run python -m diffusion.health bqoimtqw t504tr0f 8m16obhn \
    --note "base=the M4-1 gate run, reused: base at dd787a5 and at c41b890 retrains bit for bit identically to it over the first 500 steps on the same M4 Pro (M5-3 review)" \
    --note "ext1=rerun on the M4 Pro so every run is on one machine; replaces Sankha's run gwx2us22 on an Apple M4 (healthy, final val MAE 0.2456, gate -0.156 as he read it), which diverges from this one from step 8 (M5-3)"
```

**Health only, not an effect measurement.** Before the sweep, each variant trains its 200
epochs at seed 42 through `diffusion.run`, validated as it goes, to show that it trains and
evaluates end to end. `diffusion/health.py` reads the runs from wandb, so a teammate's run is
recorded without its output folder, and writes
[`results/health_seed42.json`](../results/health_seed42.json). For each variant the record has:

- **Where the run came from:** its wandb path, tags, commit, device and machine.
- **The 500-step health report:** recomputed from the logged steps and checked against the one
  in the run's summary.
- **Validation:** the final val MAE @10% against forward fill's, and the val curve.
- **Timings:** training and validation seconds, the median epoch and the slowest one; and which
  runs shared a machine, since only those compare.
- **Each extension encoder's gate:** read from the run's `model.pt` on wandb (or a local one
  given with `--weights`). A gate starts at 0, so one that has moved shows the encoder in use.

It refuses runs that are unfinished, at different seeds or regimes, or validated with different
settings; runs whose summary does not match their logged steps; and weights for a run without an
encoder, or without its encoder's gate.

All three runs are on one Apple M4 Pro (20-core GPU), validated every 25 epochs:

| Variant | Run | 500-step health | Gate | Training | Validation pass | Final val MAE @10% (5 draws) |
|---|---|---|---|---|---|---|
| base | `bqoimtqw`, the M4-1 gate run, reused | healthy | — | 6,048 s | 337 s | 0.2464 |
| Ext 1 | `t504tr0f` | healthy | −0.159 | 7,570 s (+25%) | 338 s | 0.2433 |
| Ext 2 | `8m16obhn` | healthy | −0.053 | 6,254 s (+3.4%) | 341 s | 0.2469 |

Validation here is tracking only: 5 draws on the val split ([Launching a run](#launching-a-run-m3-1)),
against forward fill's 0.4366. Each number is one seed, so they say nothing about whether either
extension helps (PROJECT_PLAN §3.3).

- **The runs stand for the current code.** They trained at three commits: base (the M4-1 gate
  run) at `9314475`, Ext 2 at `c41b890`, after M5-2 had changed `models/build.py` and
  `models/csdi/main_model.py`, and Ext 1 at `a6e4deb`, whose training code is `c41b890`'s. Base
  at `c41b890` retrains bit for bit identically to the gate run over the first 500 steps on this
  M4 Pro, as it does at `dd787a5`: every loss, gradient norm and learning rate (M5-3 review). The
  runs' configs differ only in the extension toggles and in `model.time_encoding_dk`, which runs
  from before M5-2 do not have.
- **Both gates have moved from 0**, so both encoders are in use: Ext 1's to −0.159
  (`mask_encoder_gate`) and Ext 2's to −0.053 (`time_encoder_gate`), read from the `model.pt`
  uploaded to each wandb run.
- **What the encoders cost** (one run each, one machine). Ext 1 trains 25% longer than base
  (a median epoch of 37.8 s against 30.1 s), in line with PROJECT_PLAN §8's 24% per step; Ext 2,
  3.4% longer (31.2 s), in line with M5-2's short check. A validation pass costs about the same
  for all three, 337–341 s.
- **Ext 1 was rerun on this machine.** Sankha's run (`gwx2us22`, at `dd787a5`) was on an Apple
  M4 with an 8-core GPU, validated every 10 epochs: also healthy, with final val MAE 0.2456 and
  gate −0.156 as he read it from its `model.pt`, which is not on wandb. It took 5.0 h to train
  and 868 s a validation pass, 2.6 times as long as here, so that was the machine, not the
  encoder. The two Ext 1 runs share their code and seed but first differ at step 8 by float
  rounding: training is bit-identical only on one kind of chip, which is why every paired run
  goes on one GPU model (PROJECT_PLAN §3.3). The rerun itself repeats, bit for bit over its first
  500 steps, a separate 500-step run of Ext 1 at `c41b890` on this M4 Pro, which in turn matches
  Ext 1 at `dd787a5`.

Tests:

- `tests/test_health.py`: the record of hand-built runs, worked out by hand (health report,
  val curve, timings, machine, config differences); which runs share a machine; wandb's row order
  and a nested or flattened summary making no difference; a float wandb rounded in its last digit
  not counting as a mismatch; each refusal; each encoder's gate read from a run's weights (Ext 1's,
  Ext 2's, both in Ext 1+2, null with no file), a run from before M5-2 reading as without Ext 2,
  and weights refused for a run without an encoder or without its encoder's gate; the command line
  resolving bare ids to the tracking project.
