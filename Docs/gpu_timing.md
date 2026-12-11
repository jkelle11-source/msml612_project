# Choosing the GPU

## The timing test

On each candidate GPU, in a Colab cell:

```text
!uv run python -m diffusion.timing           # results/timing/<GPU>.json, e.g. tesla_t4.json
!uv run python -m diffusion.timing --tf32    # an L4 or A100 only: the same with TF32 on
```

`diffusion/timing.py` trains base and Ext 1+2 for 2 epochs at seed 42 as a sweep run trains (deterministic
kernels, pairing hashes, validation), with wandb off, then times the first 2 of the test split's 50 batches
of a frozen scoring pass (100 draws, batch 16). It keeps the second epoch and the second batch: the first
epoch also builds the model, and the first batch warms the GPU up. Nothing is scored or sent to wandb.

Base and Ext 1+2 are the cheapest and dearest variants. Ext 2's encoder adds almost nothing to base and
Ext 1's is most of what Ext 1+2 adds, so the estimates cost Ext 2's runs at base's timings and Ext 1's at
Ext 1+2's (a slight overestimate). Each record holds the GPU's exact name, the TF32 setting, the timings
and two estimates: the sweep (30 runs of 200 epochs with 20 validation passes each, every run scored under
both holdouts, plus base's 50% and 90% passes: 70 scoring passes in all) and the dry run (the same 12 cells
at 20 epochs and 2 seeds, scored as the sweep is).

The records in `results/timing/`, timed on Colab Pro in November 2026 (the sweep's hours split into the
scoring part and the rest):

| GPU (its record's `gpu`) | Colab runtime | TF32 | Sweep h | of which scoring h | Dry run h |
| --- | --- | --- | --- | --- | --- |
| `Tesla T4` | T4 | none | 321.9 | 222.7 | 80.4 |
| `NVIDIA L4` | L4 | off | 136.5 | 87.7 | 32.0 |
| `NVIDIA L4` | L4 | on | 116.9 | 71.2 | 26.3 |
| `NVIDIA A100-SXM4-40GB` | A100 | off | 88.5 | 49.7 | 18.6 |
| `NVIDIA A100-SXM4-40GB` | A100 | on | 65.9 | 44.1 | 16.0 |
| `NVIDIA A100-SXM4-80GB` | G4 | off | 88.0 | 49.7 | 18.6 |
| **`NVIDIA A100-SXM4-80GB`** | **G4** | **on** | **67.5** | **45.3** | **16.4** |

**The pick: Colab's G4 runtime, `NVIDIA A100-SXM4-80GB`, with TF32 on** (`protocol.paired_gpu` and
`protocol.tf32` in `configs/config.yaml`).

- The A100s are the fastest. The 40 GB and 80 GB cards are the same chip and ran the sweep in the same time
  (88.5 h and 88.0 h with TF32 off), but G4's session cost half the A100 runtime's compute units for the
  same work. The guard compares the GPU's name, so the two are different GPUs to it.
- TF32 takes another 20.5 h off (88.0 h to 67.5 h). It roughly halves training (28.7 h to 15.2 h) but takes
  only about a tenth off scoring (49.7 h to 45.3 h): the scorer runs each patient's 100 draws one after
  another at batch 16, calls too small to fill an A100.
- Runs stay paired with TF32 on: every run computes the same way on the same GPU with deterministic
  kernels, and the dry run's rerun check reproduced its cell with TF32 on. TF32 rounds the inputs of
  convolutions and matrix multiplies to a 10-bit mantissa, as PyTorch already does for convolutions on
  these GPUs by default, and every Δ is against base trained the same way.
- The T4 would take 322 h, more than the plan's estimate of about 270 h, which came from scoring timed at
  batch 64.
