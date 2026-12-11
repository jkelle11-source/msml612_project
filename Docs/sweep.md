# The paired sweep

These sections were moved out of the [README](../README.md) on Dec 8 (M10-1), to keep it short. The README's [documentation index](../README.md#documentation) lists each one by name with a summary, so a citation such as "README, Running the paired sweep" still finds it. The text is as it was, apart from its links.

## Running the paired sweep (M6-2)

`diffusion/sweep.py` is the driver that trains and scores the paired sweep (PROJECT_PLAN §3.3).
A cell is a regime, a variant and a seed. The config's `sweep` block names each regime's variants
([Training regimes](training.md#training-regimes-m6-2)), and the seeds are `protocol.run_seeds`:

```yaml
sweep:
  regimes:
    random: [base, ext1, ext2, ext1+2]     # 20 cells at seeds 42-46: the headline sweep
    block-aware: [base, ext1]              # 10 cells
  holdouts: [random, block]                # every run's test scorings, at 10%
```

The block says which runs to launch, not what one trains, so `diffusion.run` leaves it out of
every run's saved and wandb config, as it does `tracking`: a variant added to it later (M8-4's
`ext1blind`) changes no run already trained. Cells run regime by regime (random first), then seed
by seed, then variant by variant, so a sweep cut short leaves whole seeds behind it, and the
block-aware runs come after the 20 headline ones (PROJECT_PLAN §8). `--regime`, `--variants` and
`--seeds` run some of the cells. `--variants` alone runs each variant only in the regimes that plan
it, so `--variants ext2` never trains a block-aware ext2; with `--regime` it takes any variant
(M8-4's `ext1blind`), and a variant no regime plans needs one. For each cell, in
`<out>/<run name>`, the driver:

1. trains it with `run(..., paired=True, resume=True)`, tagged with `--tag`. A run a lost session
   stopped goes on from its last checkpoint ([Resuming a run](training.md#launching-a-run-m3-1)); a finished
   one is kept, once its saved config is checked to be the cell's and, in a paired sweep, the GPU
   it trained on the paired one (an `--unpaired` session's run in the folder is refused: move it
   out, and the cell is trained again);
2. checks its pairing hashes against those of the regime's other variants at its seed already in
   `<out>`, with the store's own check (`diffusion.results.unpaired`), and stops at the first cell
   that unpairs, not when the store is written after the last;
3. scores its final weights on test under both holdouts with `score(..., paired=True)`, unless
   `<out>` already holds a scoring of those weights done the frozen way, with the protocol's
   sampler, holdout and TF32 setting and on the paired GPU, as the store checks (a scoring by hand
   is done again, not kept), and with its median imputation beside it (`span_mae` reads it), and
   adds every scoring to the run's wandb summary (`attach_to_wandb`), where the store reads it.

So the same command, run again in a new session, finishes what the last one started, redoing at
most 10 epochs or the scoring pass a session was lost in. `<out>/sweep.json` records the tag and
git commit the folder was started with, and another is refused: the store refuses a regime trained
from two commits, so a `git pull` between sessions is caught before it costs a run. The commit is
all the store checks, so a paired sweep also refuses code with changes the commit does not hold
(tracked files edited, deleted or staged; untracked files such as data and outputs are fine):
commit them or undo them first. The driver refuses to start on any GPU but `protocol.paired_gpu`;
`--unpaired` lifts that and the commit check, for a check on another machine, whose runs the store
refuses.

On Colab's G4 runtime, after the setup in [Environment](../README.md#environment), put `<out>` on Google
Drive, since a session's own disk goes with it. The setup clones `main`, so a later session checks
out the commit the folder was started from (`sweep.json`) before it goes on; otherwise a merge into
`main` between sessions has the driver refuse to start. Drive uploads files in the background, so
flush it before you end a session on purpose (a session that is lost cannot, and the driver redoes
what it lost):

```text
from google.colab import drive, userdata
import json, os, pathlib, subprocess
drive.mount("/content/drive")
os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")
OUT = "/content/drive/MyDrive/msml612/dry-run"
started = pathlib.Path(OUT) / "sweep.json"
if started.exists():        # a later session: the folder's commit, not main's newest
    subprocess.run(["git", "checkout", json.loads(started.read_text())["commit"]], check=True)
!uv run python -m diffusion.sweep --tag dry-run --epochs 20 --seeds 42 43 --out {OUT}
drive.flush_and_unmount()   # before ending the session yourself
```

| What | `uv run python -m diffusion.sweep ...` | Cells | Hours on the G4 |
| --- | --- | --- | --- |
| the dry run (M6-2) | `--tag dry-run --epochs 20 --seeds 42 43 --out <Drive>/dry-run` | 12 | about 16.4 |
| its rerun check | `--tag rerun --epochs 20 --regime random --variants base --seeds 42 --out <Drive>/rerun` | 1 | about 1.4 |
| the sweep (M7-1) | `--tag sweep --out <Drive>/sweep` | 30 | about 67.5 |
| M8-4's control, if triggered | `--tag sweep --out <Drive>/sweep --regime block-aware --variants ext1blind --seeds 42 43 44 --holdouts block` | 3 | about 4.5 |
| M8-4's grid check, if triggered | `--tag sweep --out <Drive>/sweep --regime block-aware --variants base ext1 --seeds 42 43 44 --holdouts offgrid` | 6 scorings, no training | about 3.9 |

The hours are the timing test's ([The timing test](gpu_timing.md#the-timing-test-m6-2)). The sweep's 67.5 h
includes base's ten 50% and 90% scoring passes (about 6.5 h), which run after the driver, and the
finished sweep measured 67.5 h ([The run manifest](#the-run-manifest-m7-1)). Then
`uv run python -m diffusion.results --tag dry-run --seeds 42 43` collects and checks the runs
(below), and
`--compare` checks the rerun:

```text
uv run python -m diffusion.sweep --regime random --variants base --seeds 42 --out <Drive>/dry-run --compare <Drive>/rerun
```

It trains nothing. For each cell finished in both folders it checks that the two runs left the same
numbers: every training step, every epoch's row but its seconds, the summary but its wandb run, the
final weights, and each scoring's MAE, RMSE, per-variable MAE and target count. It exits non-zero
if any differ, or if no cell is in both. Base's 50% and 90% scorings (M7-1) are not the driver's:
`diffusion.score <run folder> --fraction 0.5 --paired` scores one.

Tests (`tests/test_sweep.py`): the cells and their order (30 for the sweep, 12 for the dry run, 3
for M8-4), and `--variants` alone only in the regimes that plan each; every cell trained, scored
under both holdouts with the final weights and attached, and tagged; the same command again
training and scoring nothing more; a sweep a lost session stopped, in training or in scoring,
ending with the same numbers as one never stopped; a cell that unpairs its seed stopping the sweep
before it is scored; a scoring of other weights done again, one whose median imputation is missing,
and one with fewer draws, another holdout, the other TF32 setting or no settings recorded, ending
as the frozen scoring; a paired sweep keeping only a scoring on the paired GPU; a finished run with
another config, another tag or another commit refused, and in a paired sweep one trained on another
GPU, until it is moved out; a paired sweep only on the picked GPU, scoring paired, and never from code with
uncommitted changes (`uncommitted` against a scratch git repository: changed and deleted tracked
files named, untracked ones not); and `--compare` naming what differs.


## Paired sweep checks (M6-2)

The parts of M6-2's harness that show its runs are paired and keep their numbers: pairing
hashes, the paired GPU, and the results store. The driver, `diffusion.sweep`
([Running the paired sweep](#running-the-paired-sweep-m6-2)), calls `run()` and `score()` with
`paired=True` (`--paired` on either command line), and `diffusion.score.attach_to_wandb` after
every `score()`, since the store reads wandb.

**Pairing hashes.** Every run hashes what its random streams gave it, as training draws it, so
a seed's variants are shown to be paired rather than assumed to be (PROJECT_PLAN §3.3):

| Hash | Of | Where |
| --- | --- | --- |
| `data_order_sha256` | the epoch's batches in order (values and observation mask) | each `curve.json` row |
| `train_mask_sha256` | the epoch's train masks (`TrainMasker`'s conditioning masks) | each `curve.json` row |
| `diffusion_sha256` | the diffusion generator's state after each step's timesteps and noise | each `curve.json` row |
| `pairing.data_order`, `pairing.train_mask`, `pairing.diffusion` | one SHA-256 over the run's per-epoch hashes, in order | `summary.json`, wandb summary |
| `pairing.init_shared` | the starting weights of the parts every variant shares | `summary.json`, wandb summary |
| `pairing.init_mask_encoder`, `pairing.init_time_encoder` | each encoder's starting weights, in the variants that have it | `summary.json`, wandb summary |

`train()` has two hooks for these, and hands both copies, so a hook cannot change training
(tested): `on_start` gets the weights once, right after the model is built from the run seed,
and `on_batch` gets each step's batch, mask and train mask, and the diffusion generator's state
once the model has drawn that step's timesteps and noise. The generator is re-seeded every epoch,
so equal states at every step mean equal draws; an extension that drew once more from it would
change every hash after. A hashed run's history equals an unhashed one's (tested). Dropout is
not hashed: it is unpaired between some variants by design
([Random streams](training.md#random-streams-seed-pairing)). A run resumed from a checkpoint keeps its
pairing: it loads the checkpoint after `on_start` has hashed the weights as built, and rebuilds
each stream's chain from the per-epoch hashes in its `curve.json`.

**The paired GPU.** `protocol.paired_gpu` names the one GPU model every paired run trains and
is scored on, as `torch.cuda.get_device_name()` names it: `NVIDIA A100-SXM4-80GB`, picked by
M6-2's timing test ([Environment](../README.md#environment)). `run(..., paired=True)` and
`score(..., paired=True)` (`--paired` on the command line) refuse to start on any other GPU, before
writing or sending anything,
and refuse to start at all while it is `null`. Every run records the GPU it trained on (`gpu`
in `summary.json` and in its wandb config and summary; null off CUDA), and every scoring the GPU
it was scored on (`gpu` in its scores file, `<holdout>/<fraction>/test/gpu` in the run's wandb
summary). Runs without `paired` (health checks, debugging) still go anywhere.

**The results store.** `diffusion/results.py` collects the runs from wandb, so runs from
different Colab sessions need no shared folder:

```text
uv run python -m diffusion.results --tag dry-run --seeds 42 43    # results/dry-run.json
uv run python -m diffusion.results --tag sweep                    # results/sweep.json, as M7-1's runs land
```

It reads every finished run with the tag and writes `results/<tag>.json`:
`runs[regime][variant][seed]` holds each run's wandb path, commit, training GPU, and the MAE,
RMSE, scoring GPU and per-variable MAE of every holdout scored (`random/0.1`, `block/0.1`, base's
`random/0.5` and `random/0.9` once M7-1 scores them, and any other holdout `diffusion.score`
knows, such as M6-3's off-grid one); `configs[regime]` the config the regime's runs share,
toggles aside; `gpu` the paired GPU; `unscored` the runs still missing a 10% holdout, whose
scores are null meanwhile, so the store can be written while the sweep runs; and `missing` the
cells `sweep.regimes` plans at `protocol.run_seeds` with no finished run yet (one still
training, one wandb lists as crashed or failed, or a seed the sweep never reached), so M7-2's
table never drops a cell unnoticed. `--seeds` checks fewer seeds, `42 43` for the dry run. The
per-variable MAE is there for Ext 2's high-autocorrelation variables (HR, SysABP; PROJECT_PLAN
§4.2) and M9-2, so no run folder has to outlive its Colab session. It writes nothing, and lists
every reason, unless:

- within each regime and seed, every variant's data order, train masks, diffusion draws and
  shared starting weights hash the same, and each encoder's starting weights hash the same in
  every variant that has it;
- every run of a regime has the same config but for the toggles (validation settings aside:
  they do not touch training), and comes from the same git commit (as wandb recorded it), so
  run each regime from one pinned commit;
- every run trained, and every holdout was scored, on `protocol.paired_gpu`, one GPU for all;
- every holdout was scored with the frozen sampler and holdout of `configs/config.yaml`
  (`eval_sampling_seed`, `eval_n_samples`, `eval_batch_size`, and the holdout's seed and window),
  as the gate requires of its runs, and with its `protocol.tf32`, which every run trained with
  too; a holdout `diffusion.score` does not know is refused too;
- no cell has two runs. A rerun gets the same name on wandb; untag the one to leave out, or tag
  a rerun apart (`rerun`) when checking that a cell reproduces.

Tests:

- `tests/test_train.py`: `on_start` gets the weights the run seed builds, once, before any step;
  hooks that edit what they are given leave training unchanged.
- `tests/test_run.py`: the per-epoch hashes are of exactly the batches and masks training drew,
  and of the diffusion draws replayed independently on the epoch's generator, and the summary's
  of their chain; the starting weights are hashed before the first update; at one seed all four
  variants hash the same streams and shared weights, Ext 1's encoder the same in ext1 and ext1+2
  and Ext 2's in ext2 and ext1+2, and another seed hashes differently; hashing leaves the history
  unchanged; a paired run is refused with no GPU picked and on the wrong GPU, from Python and
  from the command line, writing and sending nothing, and starts on the picked one, recording it.
- `tests/test_score.py`: the scores record the GPU and send it to wandb (null for older scores),
  with the sampler's and holdout's settings and every variable's MAE; a paired scoring is refused
  before it scores, from Python and from the command line, and runs on the picked GPU; a `model.pt`
  that is not the final weights its `summary.json` records is refused before any draw, writing
  nothing, and a run from before the summary recorded them is scored unchecked.
- `tests/test_results.py`: the store's layout, configs, per-variable MAE, unscored holdouts,
  missing planned runs (a seed with no run at all among them), robustness rates and a holdout of
  another name; each way runs can be unpaired refused on its own (diffusion draws, a sampler,
  holdout or TF32 setting other than the protocol's in scoring or in training, a config from
  before TF32 was recorded counting as off, a second commit in a regime among them); validation
  settings, output folders and each regime's commit allowed to differ; a pairing block wandb
  flattened read the same; and real runs through `diffusion.run`, `diffusion.score` and
  `attach_to_wandb` stored, with one relabeled to another seed caught by its data-order hash.


## The run manifest (M7-1)

The finished sweep has two records. `results/sweep.json`, the results store above, holds each
run's scores from wandb. `results/sweep_manifest.json` holds what the store does not: each run's
config, GPUs, time, weights and gates, read from the sweep's folder. Copy that folder from Drive
([public folder](https://drive.google.com/drive/folders/1drqrzDKaIkcKDWo9oWxELwfxQbr6oOYa?usp=drive_link);
`MyDrive/msml612/sweep` for the team) to `outputs/sweep`, then:

```text
uv run python -m diffusion.manifest --tag sweep     # writes results/sweep_manifest.json
```

It is keyed as the store is, `runs[regime][variant][seed]`, so M7-2 can join the two files. It
writes nothing, and lists every problem, unless all 30 runs are finished, match their cells' configs
and were trained and scored on the paired GPU.

| Field | What it holds |
| --- | --- |
| `config` | the run's `config.yaml` in full |
| `gpu` | the GPU it trained on and each scoring's |
| `seconds` | training, validation and each scoring; epochs lost with a crashed session are not counted |
| `weights` | `model.pt`'s path and SHA-256 (the weights are in the Drive folder, not in Git or wandb) |
| `gates` | each extension's final gate (PROJECT_PLAN §3.5); base has none |
| `rerun` | the command that trains and scores the cell again |

**Rerunning a cell.** On the paired GPU, run the cell's `rerun` with `<another folder>` replaced by
a new folder. It checks out the sweep's commit, trains the cell, and scores it as the sweep did,
including the 50% and 90% scorings of base's random-regime cells. Then compare the two folders,
which exits non-zero if any number differs:

```text
uv run python -m diffusion.sweep --regime random --variants base --seeds 42 --out outputs/sweep --compare <another folder>
```

**What the sweep cost**, measured on the A100 with TF32 on:

| Part | Passes | Hours |
| --- | --- | --- |
| Training, 30 runs of 200 epochs | | 15.2 |
| Validation | | 7.1 |
| Test scoring at 10%, both holdouts | 60 | 38.9 |
| Base's scoring at 50% and 90% | 10 | 6.3 |
| **Total** | | **67.5** |

Tests (`tests/test_manifest.py`): an entry worked out by hand, each refusal, a rerun's extra scoring
steps run through `diffusion.score`'s real command line, and one real sweep run when its folder is here.


## Ext 1's attribution checks (M6-3)

PROJECT_PLAN §4.1 fixed two checks on Ext 1 before any result. They run in M8-4 only if M7-2 finds
that Ext 1's block-aware contrast with base separates from zero. Going from base to Ext 1 adds the
mask information, but it also adds 106,305 weights and a learned vector for each (hour, feature)
in the denoiser input. On top of that, `BlockEvalMasker` and the `mix` strategy put every block on
the same 16 fixed 3-hour slots, which the encoder's hour embedding can learn. The two checks are
built here so that a triggered M8-4 only costs compute.

**Ext 1-blind** (`ext1blind`) is Ext 1 with `model.mask_embedding_blind: true`. Its encoder is given
an all-ones mask in place of the conditioning mask, on the training, validation and sampler paths
alike. Its `mask_emb` is therefore the same for every mask. It keeps every weight (the hour and
feature embeddings included) and loses only the mask information. Upstream's side information
still carries the conditioning mask, as it does in every variant.

| Variant | `--variant` | Toggle flags | Toggles on | Run name |
| --- | --- | --- | --- | --- |
| `ext1blind` | `--variant ext1blind` | `--use_mask_embedding --mask_embedding_blind` | `use_mask_embedding`, `mask_embedding_blind` | `ext1blind_<regime>_seed<seed>` |

- The toggle is read once, by `models.build_model`, which passes `blind` to `MissingnessEncoder`.
  It is valid only with `use_mask_embedding`: on its own it is refused by `build_model`,
  `variant_name`, `diffusion.run`'s command line and `run()`, before anything runs (`run()` refuses
  it before `overwrite` deletes an earlier run's files).
- `blind` adds no weight and draws nothing from the RNG, so at any run seed Ext 1-blind starts
  from exactly Ext 1's weights and its encoder hashes the same. That is the pairing
  `diffusion.results` checks.
- It also has exactly Ext 1's dropout layers, so at a seed the two draw identical dropout masks:
  Ext 1 and Ext 1-blind are paired in every stream, dropout included, which base and Ext 1 are not
  ([Random streams](training.md#random-streams-seed-pairing)). Their paired Δ carries no dropout noise.
- A config saved before M6-3 has no `mask_embedding_blind` key, and reads as not blind.
- With the toggle off, Ext 1 is unchanged. Ext 1 at seed 42 on the fake patients gives bit-identical
  losses, gradient norms, weights, samples and MAE at `6b8a298` (before M6-3) and on this branch.
  A test pins them, as M6-1's test pins base.
- `ext1blind` is in `VARIANTS`, which lists every variant a run can be, not the sweep. The M7 sweep
  does not train it: M8-4 trains it in the block-aware regime at seeds 42–44, only if triggered.

**The off-grid block holdout** (`diffusion.score --holdout offgrid`, scored as `offgrid/0.1`)
is `eval.OffGridBlockEvalMasker`. It has `BlockEvalMasker`'s per-patient count (the 10% that
`EvalMasker` takes) and its 3-hour windows, but the windows are shifted
`protocol.offgrid_block_offset_hours` (1) later:

- There are 15 windows, at hours 1–3, 4–6, …, 43–45, so none starts on a multiple of 3. Hours 0,
  46 and 47 are never hidden.
- It is seeded and frozen like `BlockEvalMasker`, from a seed of its own
  (`protocol.offgrid_block_eval_masker_seed`, 9090), with one generator per patient from
  `(seed, record_id)`.
- The walk is `block_targets(..., offset=1)`. At the default offset of 0, `block_targets` is the
  grid, draw for draw, so `BlockEvalMasker`'s targets and its golden fingerprint are unchanged.
- On Set A every patient fits: each keeps at least 61% of their observed values inside hours
  1–45, against the 10% hidden. 93% lose at least one whole window (94% on the grid).
- It is for scoring only. M8-4 scores M7's block-aware base and Ext 1 runs at seeds 42–44 on it,
  with no retraining. No baseline is scored on it: the check is Ext 1 against base, paired.
- It cannot hide hours 0, 46 or 47 (a window over hour 0 would start on the grid), and hour 0 is
  base's hardest hour: on the gate runs' random holdout its MAE is about 0.40, against about 0.20
  for a typical hour (seeds 42–44; hours 46 and 47 are about average). The block holdout puts 1.5%
  of its test targets at hour 0 and 3.5% at hours 46–47. So the off-grid Δ is compared with the
  block holdout's Δ over the same hours, 1–45 (`OffGridBlockEvalMasker.hours`), as well as with its
  Δ over all 48. A gain that holds on the grid over hours 1–45 and vanishes off it is specific to
  the grid; one that is smaller over hours 1–45 than over all 48 sits partly at the record's edges.
- `diffusion.score.span_mae(run_dir, dataset, holdout, hours)` gives a holdout's MAE over some hours
  alone, from the median imputation `diffusion.score` saved beside the run
  (`median_test_block_0.1.npy`), so it costs no scoring pass. It refuses a scoring that did not use
  the frozen holdout and sampler, and a `model.pt` that is no longer the weights scored.

M8-4 runs both checks through M6-2's driver, in the sweep's folder under the sweep's tag
([Running the paired sweep](#running-the-paired-sweep-m6-2)). The first line below trains Ext
1-blind in the block-aware regime at seeds 42–44 and scores it on the block holdout; the second
scores M7's block-aware base and Ext 1 runs at those seeds off the grid, training nothing (6
passes, each checked against its run's final weights, resumable and added to wandb); and the Python
gives the block holdout's MAE over hours 1–45 for one run:

```text
uv run python -m diffusion.sweep --tag sweep --out <sweep folder> --regime block-aware --variants ext1blind --seeds 42 43 44 --holdouts block
uv run python -m diffusion.sweep --tag sweep --out <sweep folder> --regime block-aware --variants base ext1 --seeds 42 43 44 --holdouts offgrid
```

```python
from data.physionet import load_dataset
from diffusion.run import DATASET_PATH
from diffusion.score import span_mae
from eval import OffGridBlockEvalMasker

span_mae("<sweep folder>/ext1_block-aware_seed42", load_dataset(DATASET_PATH), "block", OffGridBlockEvalMasker.from_config().hours)
```

What a triggered M8-4 needs besides compute, because of how `diffusion.results` pairs runs:

- **The same commit as M7's block-aware runs.** The store refuses a regime whose runs come from
  different commits, so Ext 1-blind is trained from the commit M7's runs were (check it out), or
  the whole block-aware regime is refused. In the sweep's folder, `diffusion.sweep` refuses any other
  commit itself (`sweep.json`).
- **A tag the store collects with them.** The store reads runs by wandb tag: give Ext 1-blind the
  sweep's tag (the driver refuses another in the sweep's folder), or add M8-4's tag to M7's
  block-aware runs at seeds 42–44. Ext 1-blind is scored on the block holdout only, so the store
  lists its `random/0.1` as unscored: expected, not a refusal.
- **M7's block-aware run folders at seeds 42–44, kept.** Off-grid scoring needs their `model.pt`, and
  `span_mae` their `median_test_block_0.1.npy`; the store holds neither.
- **The sweep's folder itself, shared.** Ext 1-blind trains into it beside M7's block-aware runs,
  so the driver checks its pairing against Ext 1's and base's as each cell ends, and the off-grid
  pass reads their weights from it. In a folder of its own, Ext 1-blind would be checked against
  nothing until the store is written. The folder is on the Google Drive of whoever ran M7: share
  it with whoever runs M8-4 as an editor, who adds it to their own Drive as a shortcut in My Drive
  so that Colab's `drive.mount` shows it, and passes that path as `--out`.

The short run (M6-3) trained Ext 1-blind at seed 42 for 1 epoch on Set A through `diffusion.run`
(MPS), then scored it through `diffusion.score` on the val split's block and off-grid holdouts,
with 2 draws instead of the frozen 100 (a scratch config). Training took 175 steps, all finite,
with no spikes. The loss fell from 0.68 in the first tenth to 0.32 in the last. Both holdouts hid
the same 12,886 values on the 400 val patients, as they should: the block holdout's MAE was 0.795
and the off-grid holdout's 0.799. Each pass took about 4.7 minutes. One epoch is a plumbing check,
not a result: the MAE is far above forward fill's 0.437.

Tests:

- `tests/test_ext1_blind.py`: the variant's toggles, name, run name and flags; blind without
  Ext 1 refused, by `run()` before it deletes anything; an older saved config not blind; on each
  of the training, validation and sampler paths, `mask_emb` identical for five different
  conditioning masks and equal to Ext 1's for an all-ones mask, while Ext 1's changes, and the same
  on the training path with dropout on; the global RNG state, so the dropout masks, equal to
  Ext 1's after every training step (and not base's); mask_emb reaching the denoiser once per call;
  starting weights and weight hashes equal to Ext 1's at seeds 42 and 43; the same first two losses
  as Ext 1 and different ones after the gate opens; Ext 1 with the toggle off pinned to the
  fingerprint from `6b8a298`; and a tiny run through `diffusion.run --variant ext1blind`, scored
  through `diffusion.score` on the block and off-grid holdouts.
- `tests/test_offgrid_block_eval_masker.py`: the frozen keys; `block_targets` at offset 0 equal
  to the grid, draw for draw; a hand-checked toy; per-patient counts equal to `BlockEvalMasker`'s;
  no target at hours 0, 46 or 47, and every window hidden whole or not at all apart from one
  trimmed window, with every window starting off a multiple of 3; the targets straddling the
  grid's slots; identical targets across run seeds, patient order and subsets; a golden
  fingerprint; an offset of 0 (the grid) refused; `hours` the span its windows cover; and Set A.
- `tests/test_score.py`: `--holdout offgrid` scores the off-grid targets under their own file
  names and settings, and only at 10%; `span_mae` over all hours equal to the scoring's MAE, over
  hours 1–45 equal to a hand computation (each box missing by its hour), the off-grid holdout's
  over its own hours equal to all of it, and a scoring with another holdout or sampler, or
  weights changed since, refused.
- `tests/test_variants.py`: `ext1blind` is in `VARIANTS`, trains through its flags and
  `--variant`, and runs forward, backward and sampling on Set A like the other four.
