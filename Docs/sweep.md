# The paired sweep

## Running the paired sweep

`diffusion/sweep.py` is the driver that trains and scores the paired sweep (PROJECT_PLAN §3.3). A cell
is a regime, a variant and a seed. The config's `sweep` block names each regime's variants
([Training regimes](training.md#training-regimes)), and the seeds are `protocol.run_seeds`:

```yaml
sweep:
  regimes:
    random: [base, ext1, ext2, ext1+2]     # 20 cells at seeds 42-46: the headline sweep
    block-aware: [base, ext1]              # 10 cells
  holdouts: [random, block]                # every run's test scorings, at 10%
```

The block says which runs to launch, not what one trains, so `diffusion.run` leaves it out of every
run's saved and wandb config: adding a variant to it changes no run already trained. Cells run regime
by regime (random first), then seed by seed, then variant by variant, so a sweep cut short leaves whole
seeds behind it, and the block-aware runs come after the 20 headline ones (PROJECT_PLAN §8). `--regime`,
`--variants` and `--seeds` run some of the cells; `--variants` alone runs each variant only in the
regimes that plan it, and with `--regime` it takes any variant. For each cell, in `<out>/<run name>`,
the driver:

1. trains it with `run(..., paired=True, resume=True)`, tagged with `--tag`. A run a lost session
   stopped goes on from its last checkpoint ([Resuming a run](training.md#launching-a-run)); a finished
   one is kept once its saved config is checked to be the cell's and, in a paired sweep, the GPU it
   trained on the paired one;
2. checks its pairing hashes against those of the regime's other variants at its seed already in
   `<out>`, with the store's own check (`diffusion.results.unpaired`), and stops at the first cell that
   unpairs, not when the store is written after the last;
3. scores its final weights on test under both holdouts with `score(..., paired=True)`, unless `<out>`
   already holds a scoring of those weights done the frozen way (the protocol's sampler, holdout and
   TF32 setting, on the paired GPU) with its median imputation beside it, and adds every scoring to the
   run's wandb summary, where the store reads it.

So the same command, run again in a new session, finishes what the last one started, redoing at most 10
epochs or the scoring pass a session was lost in. `<out>/sweep.json` records the tag and git commit the
folder was started with, and another is refused: the store refuses a regime trained from two commits, so
a `git pull` between sessions is caught before it costs a run. A paired sweep also refuses code with
changes the commit does not hold (tracked files edited, deleted or staged; untracked data and outputs are
fine), and refuses to start on any GPU but `protocol.paired_gpu`. `--unpaired` lifts both, for a check on
another machine, whose runs the store refuses.

On Colab's G4 runtime, after the setup in [Environment](../README.md#environment), put `<out>` on Google
Drive, since a session's own disk goes with it. A later session checks out the commit the folder was
started from (`sweep.json`) before it goes on. Drive uploads files in the background, so flush it before
ending a session on purpose (a session that is lost cannot, and the driver redoes what it lost):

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
| the dry run | `--tag dry-run --epochs 20 --seeds 42 43 --out <Drive>/dry-run` | 12 | about 16.4 |
| its rerun check | `--tag rerun --epochs 20 --regime random --variants base --seeds 42 --out <Drive>/rerun` | 1 | about 1.4 |
| the sweep | `--tag sweep --out <Drive>/sweep` | 30 | about 67.5 |

The hours are the timing test's ([The timing test](gpu_timing.md#the-timing-test)); the sweep's 67.5 h
includes base's ten 50% and 90% scoring passes, which run after the driver (`diffusion.score <run folder>
--fraction 0.5 --paired` scores one), and the finished sweep measured 67.5 h too
([The run manifest](#the-run-manifest)). Then `uv run python -m diffusion.results --tag dry-run --seeds 42
43` collects and checks the runs (below), and `--compare` checks the rerun:

```text
uv run python -m diffusion.sweep --regime random --variants base --seeds 42 --out <Drive>/dry-run --compare <Drive>/rerun
```

It trains nothing. For each cell finished in both folders it checks that the two runs left the same
numbers: every training step, every epoch's row but its seconds, the summary but its wandb run, the final
weights, and each scoring's MAE, RMSE, per-variable MAE and target count. It exits non-zero if any
differ, or if no cell is in both.

## Paired sweep checks

What shows the sweep's runs are paired and keeps their numbers: pairing hashes, the paired GPU, and the
results store. The driver calls `run()` and `score()` with `paired=True` (`--paired` on either command
line), and `diffusion.score.attach_to_wandb` after every `score()`, since the store reads wandb.

**Pairing hashes.** Every run hashes what its random streams gave it, as training draws it, so a seed's
variants are shown to be paired rather than assumed to be (PROJECT_PLAN §3.3):

| Hash | Of | Where |
| --- | --- | --- |
| `data_order_sha256` | the epoch's batches in order (values and observation mask) | each `curve.json` row |
| `train_mask_sha256` | the epoch's train masks (`TrainMasker`'s conditioning masks) | each `curve.json` row |
| `diffusion_sha256` | the diffusion generator's state after each step's timesteps and noise | each `curve.json` row |
| `pairing.data_order`, `pairing.train_mask`, `pairing.diffusion` | one SHA-256 over the run's per-epoch hashes, in order | `summary.json`, wandb summary |
| `pairing.init_shared` | the starting weights of the parts every variant shares | `summary.json`, wandb summary |
| `pairing.init_mask_encoder`, `pairing.init_time_encoder` | each encoder's starting weights, in the variants that have it | `summary.json`, wandb summary |

`train()` has two hooks for these and hands both copies, so a hook cannot change training: `on_start`
gets the weights once, right after the model is built from the run seed, and `on_batch` gets each
step's batch, mask and train mask, and the diffusion generator's state once the model has drawn that
step's timesteps and noise. The generator is re-seeded every epoch, so equal states at every step mean
equal draws; an extension that drew once more from it would change every hash after. Dropout is not
hashed: it is unpaired between some variants by design
([Random streams](training.md#random-streams-seed-pairing)). A run resumed from a checkpoint keeps its
pairing: it loads the checkpoint after `on_start` has hashed the weights as built, and rebuilds each
stream's chain from the per-epoch hashes in its `curve.json`.

**The paired GPU.** `protocol.paired_gpu` names the one GPU model every paired run trains and is scored
on, as `torch.cuda.get_device_name()` names it: `NVIDIA A100-SXM4-80GB`, picked by the timing test
([The timing test](gpu_timing.md#the-timing-test)). `run(..., paired=True)` and `score(..., paired=True)`
refuse to start on any other GPU, before writing or sending anything. Every run records the GPU it
trained on (`gpu` in `summary.json` and in its wandb config and summary; null off CUDA), and every
scoring the GPU it was scored on. Runs without `paired` (health checks, debugging) still go anywhere.

**The results store.** `diffusion/results.py` collects the runs from wandb, so runs from different Colab
sessions need no shared folder:

```text
uv run python -m diffusion.results --tag dry-run --seeds 42 43    # results/dry-run.json
uv run python -m diffusion.results --tag sweep                    # results/sweep.json
```

It reads every finished run with the tag and writes `results/<tag>.json`: `runs[regime][variant][seed]`
holds each run's wandb path, commit, training GPU, and the MAE, RMSE, scoring GPU and per-variable MAE of
every holdout scored (`random/0.1`, `block/0.1`, base's `random/0.5` and `random/0.9`, and any other
holdout `diffusion.score` knows); `configs[regime]` the config the regime's runs share, toggles aside;
`gpu` the paired GPU; `unscored` the runs still missing a 10% holdout, so the store can be written while
the sweep runs; and `missing` the planned cells with no finished run yet, so the headline table never
drops a cell unnoticed. `--seeds` checks fewer seeds, `42 43` for the dry run. The per-variable MAE is
there for Ext 2's high-autocorrelation variables (HR, SysABP; PROJECT_PLAN §4.2) and the per-variable
analysis, so no run folder has to outlive its Colab session. It writes nothing, and lists every reason,
unless:

- within each regime and seed, every variant's data order, train masks, diffusion draws and shared
  starting weights hash the same, and each encoder's starting weights hash the same in every variant
  that has it;
- every run of a regime has the same config but for the toggles (validation settings aside: they do not
  touch training), and comes from the same git commit, so each regime runs from one pinned commit;
- every run trained, and every holdout was scored, on `protocol.paired_gpu`;
- every holdout was scored with the frozen sampler and holdout of `configs/config.yaml` and with its
  `protocol.tf32`, which every run trained with too;
- no cell has two runs. A rerun gets the same name on wandb, so tag a rerun apart (`rerun`) when
  checking that a cell reproduces.

## The run manifest

The finished sweep has two records. `results/sweep.json`, the results store above, holds each run's
scores from wandb. `results/sweep_manifest.json` holds what the store does not: each run's config, GPUs,
time, weights and gates, read from the sweep's folder. Copy that folder from Drive
([public folder](https://drive.google.com/drive/folders/1drqrzDKaIkcKDWo9oWxELwfxQbr6oOYa?usp=drive_link))
to `outputs/sweep`, then:

```text
uv run python -m diffusion.manifest --tag sweep     # writes results/sweep_manifest.json
```

It is keyed as the store is, `runs[regime][variant][seed]`, so the headline table joins the two files.
It writes nothing, and lists every problem, unless all 30 runs are finished, match their cells' configs
and were trained and scored on the paired GPU.

| Field | What it holds |
| --- | --- |
| `config` | the run's `config.yaml` in full |
| `gpu` | the GPU it trained on and each scoring's |
| `seconds` | training, validation and each scoring; epochs lost with a crashed session are not counted |
| `weights` | `model.pt`'s path and SHA-256 (the weights are in the Drive folder, not in Git or wandb) |
| `gates` | each extension's final gate (PROJECT_PLAN §3.5); base has none |
| `rerun` | the command that trains and scores the cell again |

**Rerunning a cell.** On the paired GPU, run the cell's `rerun` with `<another folder>` replaced by a new
folder. It checks out the sweep's commit, trains the cell, and scores it as the sweep did, including the
50% and 90% scorings of base's random-regime cells. Then compare the two folders, which exits non-zero if
any number differs:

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

## Ext 1's attribution checks

PROJECT_PLAN §4.1 fixed two checks on Ext 1 before any result, to run only if Ext 1's block-aware
contrast with base separated from zero. It did not, so neither ran; both were built and tested ahead of
need. Going from base to Ext 1 adds the mask information, but also 106,305 weights and a learned vector
for each (hour, feature) in the denoiser input, and `BlockEvalMasker` and the `mix` strategy put every
block on the same 16 fixed 3-hour slots, which the encoder's hour embedding can learn.

**Ext 1-blind** (`ext1blind`) is Ext 1 with `model.mask_embedding_blind: true`. Its encoder is given an
all-ones mask in place of the conditioning mask, on the training, validation and sampler paths alike, so
its `mask_emb` is the same for every mask. It keeps every weight and loses only the mask information.

| Variant | `--variant` | Toggle flags | Toggles on | Run name |
| --- | --- | --- | --- | --- |
| `ext1blind` | `--variant ext1blind` | `--use_mask_embedding --mask_embedding_blind` | `use_mask_embedding`, `mask_embedding_blind` | `ext1blind_<regime>_seed<seed>` |

- The toggle is valid only with `use_mask_embedding`; on its own it is refused before anything runs.
- `blind` adds no weight and draws nothing from the RNG, so at any run seed Ext 1-blind starts from
  exactly Ext 1's weights, and it has Ext 1's dropout layers: the two are paired in every stream, dropout
  included, which base and Ext 1 are not.
- With the toggle off, Ext 1 is unchanged: a test pins Ext 1's numbers from before the toggle existed.

**The off-grid block holdout** (`diffusion.score --holdout offgrid`, scored as `offgrid/0.1`) is
`eval.OffGridBlockEvalMasker`: `BlockEvalMasker`'s per-patient count and 3-hour windows, shifted
`protocol.offgrid_block_offset_hours` (1) later, from a frozen seed of its own (9090).

- There are 15 windows, at hours 1–3, 4–6, …, 43–45, so none starts on a multiple of 3. Hours 0, 46 and 47
  are never hidden. On Set A every patient fits: each keeps at least 61% of its observed values inside
  hours 1–45, against the 10% hidden, and 93% lose at least one whole window (94% on the grid).
- Hour 0 is base's hardest hour (MAE about 0.40 on the gate runs' random holdout, against about 0.20 for a
  typical hour), so the off-grid Δ is compared with the block holdout's Δ over the same hours, 1–45
  (`diffusion.score.span_mae`, read from the saved median imputation, no new scoring pass), as well as
  over all 48.

Both would run through the sweep's driver, in the sweep's folder, under the sweep's tag and commit:

```text
uv run python -m diffusion.sweep --tag sweep --out <sweep folder> --regime block-aware --variants ext1blind --seeds 42 43 44 --holdouts block
uv run python -m diffusion.sweep --tag sweep --out <sweep folder> --regime block-aware --variants base ext1 --seeds 42 43 44 --holdouts offgrid
```
