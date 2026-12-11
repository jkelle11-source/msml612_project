# Choosing the GPU

These sections were moved out of the [README](../README.md) on Dec 8 (M10-1), to keep it short. The README's [documentation index](../README.md#documentation) lists each one by name with a summary, so a citation such as "README, The timing test" still finds it. The text is as it was, apart from its links.

## The timing test (M6-2)

On each GPU everyone who runs a paired run can get, after the setup above:

```text
!uv run python -m diffusion.timing           # results/timing/<GPU>.json, e.g. tesla_t4.json
!uv run python -m diffusion.timing --tf32    # an L4 or A100 only: the same with TF32 on
```

`diffusion/timing.py` trains base and Ext 1+2 for 2 epochs at seed 42 through `diffusion.run`, as
a sweep run trains (deterministic kernels, pairing hashes, validation), with wandb off, into
`outputs/timing/`. It reads each run's second epoch and its validation pass from `curve.json`,
then times the first 2 of the test split's 50 batches of a frozen scoring pass (100 draws, batch
16) on that run's weights. The second epoch and the second batch are the clean ones: the first
epoch also builds the model, and the first batch warms the GPU up. The validation pass counts
because a 200-epoch run makes 20 of them. Nothing is scored or sent to wandb.

Base and Ext 1+2 are the sweep's cheapest and dearest variants. Ext 2's encoder adds about
nothing to base, and Ext 1's is most of what Ext 1+2 adds, so the estimates cost ext2's runs at
base's timings and ext1's (and ext1blind's) at Ext 1+2's (a slight overestimate). The cells costed
are the config's `sweep.regimes`, the driver's ([Running the paired sweep](sweep.md#running-the-paired-sweep-m6-2)).
The record holds the GPU's exact name, the TF32 setting, the timings, and two estimates, with the
counts they assume:

- the Week-7 sweep: 30 runs of 200 epochs with 20 validation passes each, every run scored under
  both holdouts, and base's 50% and 90% passes at 5 seeds: 70 scoring passes in all;
- the dry run: the same 12 cells at 20 epochs and 2 seeds, scored as the sweep is, since the
  results store refuses any scoring but the frozen one, so its 24 passes cost a sweep pass each.

To pick:

- Compare the candidates' sweep hours, with TF32 off and, on an L4 or A100, on.
- Note how often Colab gave you each GPU, and its compute units per hour (Colab's Resources
  panel). Colab Pro's compute units are a monthly allowance per account, so compare the sweep's
  total units (hours × units per hour) with what the accounts running it have left, not only
  the rate.
- Keep the T4 unless another is clearly faster, reliably free and affordable in units.
- Write the pick into `protocol.paired_gpu` exactly as its record's `gpu` says (`Tesla T4`,
  `NVIDIA L4`, `NVIDIA A100-SXM4-80GB`), not as Colab's runtime menu names it. The guard
  compares the string, so the 40 GB and 80 GB A100s are two GPUs to it. Set `protocol.tf32` to
  the setting the pick was chosen with.
- Fill in the table below, commit the records in `results/timing/`, and write the pick into
  PROJECT_PLAN §3.3, all before the dry run.

The records in `results/timing/`, timed on Colab Pro in November 2026 (the sweep's hours split
into the scoring part and the rest):

| GPU (its record's `gpu`) | Colab runtime | TF32 | Sweep h | of which scoring h | Dry run h |
| --- | --- | --- | --- | --- | --- |
| `Tesla T4` | T4 | none | 321.9 | 222.7 | 80.4 |
| `NVIDIA L4` | L4 | off | 136.5 | 87.7 | 32.0 |
| `NVIDIA L4` | L4 | on | 116.9 | 71.2 | 26.3 |
| `NVIDIA A100-SXM4-40GB` | A100 | off | 88.5 | 49.7 | 18.6 |
| `NVIDIA A100-SXM4-40GB` | A100 | on | 65.9 | 44.1 | 16.0 |
| `NVIDIA A100-SXM4-80GB` | G4 | off | 88.0 | 49.7 | 18.6 |
| **`NVIDIA A100-SXM4-80GB`** | **G4** | **on** | **67.5** | **45.3** | **16.4** |

Compute units: the hourly rates were not read from the Resources panel. Each runtime's
session, both timing runs plus setup, cost about 3 units for the T4 and L4 together, 5 for the
A100 runtime, and 2.5 for G4. The A100 and G4 runtimes were each free on the first try.

**The pick: Colab's G4 runtime, `NVIDIA A100-SXM4-80GB`, with TF32 on**
(`protocol.paired_gpu: "NVIDIA A100-SXM4-80GB"`, `protocol.tf32: true`).

- The A100s are the fastest. The 40 GB and 80 GB cards are the same chip and ran the sweep in the
  same time (88.5 h and 88.0 h with TF32 off): the extra memory does nothing for this model.
  G4's session cost half the A100 runtime's units for the same timed work (about 12 minutes of
  timing each).
- TF32 takes another 20.5 h off (88.0 h to 67.5 h). It roughly halves training (28.7 h to
  15.2 h) but takes only about a tenth off scoring (49.7 h to 45.3 h). Scoring is two-thirds of
  the sweep on this GPU, and a bigger GPU barely speeds it up: the scorer runs each patient's 100
  draws one after another at batch 16, calls too small to fill an A100.
- Runs stay paired with TF32 on: every run computes the same way on the same GPU with
  deterministic kernels, and M6-2's rerun check (a rerun cell reproduces its numbers) runs with
  TF32 on. The cost
  is precision: TF32 rounds the inputs of convolutions and matrix multiplies to a 10-bit
  mantissa, as PyTorch already does by default for convolutions on these GPUs. Every Δ is taken
  against the sweep's own base, trained the same way.
- The T4 would take 322 h, more than the plan's estimate of about 270 h, which came from scoring
  timed at batch 64.

Tests:

- `tests/test_timing.py`: both estimates against a hand count; a timing run trains 2 epochs of
  each variant, draws exactly 2 batches of each one's scoring pass, writes no scores, and
  records its timings from the runs' `curve.json`; with `--tf32` the runs and the scoring
  batches compute in TF32; a record is named for its GPU and TF32 setting.
- `tests/test_train.py` and `tests/test_score.py`: training and scoring compute float32 as
  `protocol.tf32` says (a config without it: float32), and a scoring records it.
