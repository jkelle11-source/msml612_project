# Notebooks

## The live demo

[`M10-3_Live_Demo.ipynb`](M10-3_Live_Demo.ipynb) is the presentation's live demo: the sweep's Ext 1+2
fills a 3-hour block hidden across every variable of one test patient, with 50 draws and M9-3's 90%
conformal band, against forward fill and the true values. The README's
[live demo section](../README.md#the-live-demo-m10-3) says how to run it and what its committed outputs show.

## The GPU runs

[`runs/`](runs/) holds the Colab and RunPod notebooks that launched the project's GPU runs, kept as they
ran, outputs included. They record how each run was launched; they are not steps to follow. Each one
clones the repository and runs its code with `uv run`, and every command they ran is in the README's
[Reproducing the results](../README.md#reproducing-the-results) and the documentation it links to.

| Notebook | Where it ran | What it ran | Where its results are |
| --- | --- | --- | --- |
| [`M3-1_Run_Comparison`](runs/M3-1_Run_Comparison.ipynb) | Colab, T4 | Two 2-epoch runs of base at seed 42, compared bit for bit: with deterministic kernels, CUDA reruns match | [`Docs/M3_debug_log.md`](../Docs/M3_debug_log.md), Oct 21 |
| [`M3_2_WandB_Check`](runs/M3_2_WandB_Check.ipynb) | Colab, T4 | The same 3-epoch run untracked and tracked in wandb: tracking leaves the history and weights unchanged | [`Docs/M3_debug_log.md`](../Docs/M3_debug_log.md), Oct 22 |
| [`M6-2_T4_Timing`](runs/M6-2_T4_Timing.ipynb), [`M6-2_L4_Timing`](runs/M6-2_L4_Timing.ipynb), [`M6-2_A100_Timing`](runs/M6-2_A100_Timing.ipynb), [`M6-2_G4_Timing`](runs/M6-2_G4_Timing.ipynb) | Colab: T4, L4, A100 40 GB, A100 80 GB (G4) | The GPU timing test, `diffusion.timing`, with TF32 off and on (the T4 has no TF32) | [`results/timing/`](../results/timing/); [The timing test](../Docs/gpu_timing.md#the-timing-test-m6-2) |
| [`M6-2_Dry_Run`](runs/M6-2_Dry_Run.ipynb) | Colab, A100 80 GB | The dry run: the sweep's driver at 20 epochs, seeds 42 and 43 | [`results/dry-run.json`](../results/dry-run.json); [Running the paired sweep](../Docs/sweep.md#running-the-paired-sweep-m6-2) |
| [`M6-2_Rerun_Check`](runs/M6-2_Rerun_Check.ipynb) | Colab | The dry run's rerun check: base at seed 42 trained again and compared with `diffusion.sweep --compare` (saved without outputs) | [Running the paired sweep](../Docs/sweep.md#running-the-paired-sweep-m6-2) |
| [`M7-1_Full_Sweep_1`](runs/M7-1_Full_Sweep_1.ipynb) to [`_5`](runs/M7-1_Full_Sweep_5.ipynb) | Colab, A100 80 GB | The paired sweep's 30 runs: five sessions of one command, each going on where the last stopped | [`results/sweep.json`](../results/sweep.json), [`results/sweep_manifest.json`](../results/sweep_manifest.json); [Running the paired sweep](../Docs/sweep.md#running-the-paired-sweep-m6-2) |
| [`M8-1_Ablation_1`](runs/M8-1_Ablation_1.ipynb) | RunPod | The ablation's notebook, which each pod copied (saved without outputs) | [The ablation](../Docs/results.md#the-ablation-m8-1) |
| [`M8-1_Ablation_d_model`](runs/M8-1_Ablation_d_model.ipynb), [`_encoder_layers`](runs/M8-1_Ablation_encoder_layers.ipynb), [`_steps`](runs/M8-1_Ablation_steps.ipynb) | RunPod, A100 80 GB | Each pod's study, as it ran; the `steps` pod ran the rerun check first | [`results/ablation.json`](../results/ablation.json), [`results/ablation.md`](../results/ablation.md); [The ablation](../Docs/results.md#the-ablation-m8-1) |
