# Missingness-Aware Diffusion Imputation for Clinical Time Series

A reproduction of **CSDI**, conditional score-based diffusion for probabilistic time-series imputation
(Tashiro et al., NeurIPS 2021), on the **PhysioNet/CinC Challenge 2012** ICU dataset (Set A), and three
extensions of it:

- **Ext 1**, a learned encoder of the missingness mask: dual-axis attention, across time and across
  variables, over which values the model can see, added to the denoiser's input;
- **Ext 2**, a Time2Vec encoding of each value's time since its variable was last observed, also added to
  the denoiser's input;
- **Ext 3**, studentized, patient-level conformal intervals around the model's posterior draws.

The base model is the CSDI authors' own code, vendored and cited
([Reused CSDI implementation](#reused-csdi-implementation)); our work is the extensions, the protocol and
the evaluation. Every variant trains on the same five seeds (42–46) and is compared with base seed by seed,
on two frozen holdouts: 10% of the observed values hidden at random, and as many hidden in 3-hour blocks
across every variable.

**Course:** MSML612, Deep Learning, University of Maryland. **Team:** Jacob Keller, Sankhasubhra Ghosal and
Joshua Olumese.

- **Final report:** [`Docs/final_report.pdf`](Docs/final_report.pdf), from
  [`Docs/final_report.tex`](Docs/final_report.tex)
- **Project plan:** [`Docs/PROJECT_PLAN.md`](Docs/PROJECT_PLAN.md), which the code cites as "PROJECT_PLAN §x"
- **Milestones and issues:** on GitHub, as
  [milestones](https://github.com/jkelle11-source/msml612_project/milestones?state=closed) and
  [issues](https://github.com/jkelle11-source/msml612_project/issues?q=is%3Aissue)

---

## Results at a glance

Test MAE at 10%, in standardized units (lower is better), as mean ± SE over seeds. The rows are from
[`results/final.md`](results/final.md), the table the report cites, which also has the block-aware
training regime, every paired contrast with its 95% CI, and inference times. Our variants' rows are the
random training regime.

| Model | Random holdout | Block holdout | Seeds |
| --- | --- | --- | --- |
| Mean imputation | 0.7053 | 0.7338 | — |
| Forward fill | 0.4487 | 0.4786 | — |
| BRITS (ours) | 0.2667 ± 0.0010 | 0.4692 ± 0.0023 | 5 |
| CSDI (paper; Tashiro 2021, Table 3) | 0.217 ± 0.001 | — | — |
| **CSDI base (ours)** | 0.2197 ± 0.0012 | 0.3691 ± 0.0006 | 5 |
| **+ Ext 1** | 0.2195 ± 0.0010 | 0.3706 ± 0.0008 | 5 |
| **+ Ext 2** | 0.2228 ± 0.0028 | 0.3704 ± 0.0015 | 5 |
| **+ Ext 1+2** | 0.2186 ± 0.0005 | 0.3685 ± 0.0007 | 5 |
| **+ Ext 1+2 at d_model 128** (best config) | 0.2134 ± 0.0009 | not scored | 3 |

- **The reproduction holds.** Base CSDI scores 0.2197 ± 0.0012 against the paper's 0.217 ± 0.001, and the
  reproduction gate, 0.222 ± 0.004 over seeds 42–44, is within its 0.24 bar.
- **No extension separates from base as a gain.** Paired by seed on the random holdout: Ext 1
  −0.0002 ± 0.0018, Ext 2 +0.0031 ± 0.0019, Ext 1+2 −0.0011 ± 0.0013, each with a 95% CI that includes 0
  ([`results/headline.md`](results/headline.md)).
- **The best config is wider.** The ablation moves Ext 1+2 to d_model 128: a paired Δ of −0.0048 ± 0.0010
  against d_model 64 (95% CI −0.0091 to −0.0005), for 1.43 times the inference time. Base was never
  trained at d_model 128, so the gain says nothing about the extensions
  ([`results/ablation.md`](results/ablation.md)).
- **Ext 3's conformal intervals:** patient coverage is 89.9–90.1% on every run, against a 90% target
  ([`results/conformal.md`](results/conformal.md)).

---

## Quick start

You need [uv](https://docs.astral.sh/uv/), which fetches Python 3.13 if it is missing. From the repository
root, set up the locked environment and rebuild the final results table from the committed records:

```text
uv sync --locked
uv run python -m diffusion.final_table      # rewrites results/final.json and results/final.md
git status --short results/                 # prints nothing: the rebuild matches what is committed
```

For the tests and every command that reads data, download Set A from PhysioNet (6.6 MB, open access) and
build the dataset, `data/processed/physionet_set_a.npz`, in a few seconds:

```text
curl -L "https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz?download" | tar -xz -C data/raw
uv run python -m data.physionet
uv run --group plots pytest -q              # 995 tests, about 6.5 min on an Apple M4 Pro
```

A test skips itself when something it needs is missing: Set A or the built dataset; a GPU, CUDA or Apple's
MPS, for the device checks; the sweep's run folders in `outputs/sweep` (public on Google Drive: see
[Reproducing the results](#reproducing-the-results)); or matplotlib, which `--group plots` adds, for the six
that draw figures. With all four, all 995 pass. [Reproducing the results](#reproducing-the-results) also
rebuilds every table and figure and says how to retrain each model.

---

## Reproducing the results

Every number the report cites comes from a record committed in [`results/`](results/). There are three
ways to reproduce one, from seconds on a laptop to hours on the paired GPU. Each needs the environment
([Environment](#environment)) and, apart from the plain table rebuilds, the dataset ([Dataset](#dataset)).

**1. Rebuild a table from the committed records** (seconds, any machine). Each command rewrites its
files from records already in `results/`. On Dec 8 every one gave back its committed numbers, and all but
the gate's record its committed file byte for byte (²). The conformal record and the fan plots, rebuilt
on Dec 9, came back byte for byte too (the block holdout's fan plots, added Dec 10, as well), and the figure commands redraw the committed figures.

| Command | Writes | What it reports |
| --- | --- | --- |
| `uv run python -m eval.baselines` | `results/baselines.json` | Mean imputation 0.7053 and forward fill 0.4487 MAE @10% |
| `uv run python -m diffusion.gate outputs/base_random_seed4{2,3,4}` ¹ | `results/gate.json` | The reproduction gate: base CSDI 0.222 ± 0.004 ² |
| `uv run python -m diffusion.headline` ¹ | `results/headline.json`, `.md` | The paired table: base 0.2197 ± 0.0012, Ext 1 0.2195 ± 0.0010, Ext 2 0.2228 ± 0.0028, Ext 1+2 0.2186 ± 0.0005 |
| `uv run python -m diffusion.ablation_table --ablation outputs/ablation --sweep-dir outputs/sweep` ¹ | `results/ablation.json`, `.md` | The ablation; Ext 1+2 at d_model 128: 0.2134 ± 0.0009 |
| `uv run python -m diffusion.latency table` | `results/latency.md` | Inference time: 2.27 s per patient at 100 draws on the A100 |
| `uv run --group plots python -m diffusion.latency_plot` | `results/latency.png`, `.pdf` | M8-2's figure: test MAE against inference time per patient |
| `uv run python -m diffusion.per_variable` ¹ | `results/per_variable.json`, `.md` | Per-variable MAE; Ext 2's autocorrelation hypothesis, ρ = +0.22 (p = 0.52) |
| `uv run --group plots python -m diffusion.per_variable_plot` | `results/per_variable_deltas.*`, `results/per_variable_autocorrelation.*` (`.png`, `.pdf`) | M9-2's figures: each variable's paired Δ, and Ext 2's Δ against autocorrelation |
| `uv run --group plots python -m diffusion.trajectories_plot` | `results/trajectories/trajectories.png`, `.pdf` | M7-3's figure: five test patients' HR, sodium and GCS, imputed |
| `uv run python -m diffusion.final_table` | `results/final.json`, `.md` | The final results table |
| `uv run python -m diffusion.manifest --tag sweep` ¹ | `results/sweep_manifest.json` | Every sweep run's weights hash, GPU and commit |
| `uv run python -m diffusion.conformal outputs/sweep/ext1+2_random_seed4{2,3,4,5,6} outputs/ablation/d_model_128/ext1+2_random_seed4{2,3,4}` ¹ ³ | `results/conformal.json`, `.md` | M9-3's conformal intervals: patient coverage 89.9–90.1%; width 1.380 (random) and 2.273 (block) at d_model 64; coverage by missingness quartile |
| `uv run --group plots python -m diffusion.fan_plot` ¹ ³ | `results/fan_plots/` | M10-1's fan plots: 20 draws and the 90% conformal band, qhat 2.311 from the other 794 test patients; inside it, HR 21 of 22, Na 5 of 5 and GCS 14 of 16 held-out values |
| `uv run --group plots python -m diffusion.fan_plot --holdout block` ¹ ³ | `results/fan_plots/fan_plots_block.*` (`.png`, `.pdf`, `.json`) | The block holdout's fan plots (M10-3): the same five patients and its own band, qhat 2.562 from the other 794 test patients, the cutoff the live demo's conformal band uses; inside it, HR 22 of 22, Na 1 of 1 and GCS 11 of 11 held-out values |
| `uv run --group plots python -m diffusion.fan_plot --report` ¹ ³ | `results/fan_plots/fan_plots_report.*` (`.png`, `.pdf`, `.json`) | The final report's Figure 5: three of the five patients (137542, 139841, 140743) at print size, the same band; 25 of their 28 held-out values inside |
| `uv run --group plots python -m diffusion.headline_plot` | `results/headline_forest.png`, `.pdf` | The final report's Figure 2: the six contrasts of its Table 2, each paired Δ with ± SE and 95% CI, from `results/headline.json` |

¹ Reads run folders in `outputs/`, which are not in Git; they are public on Google Drive (Getting the run
folders, below). `diffusion.headline` and `diffusion.per_variable` run without them given `--skip-post-hoc`,
which leaves out their post-hoc read without the known bad values.
² The gate's numbers rebuild exactly. Its `config_departures` block now also lists the 8 config keys added
after M4-1 (`protocol.paired_gpu`, `protocol.tf32`, `train.regime`, ...), which the gate runs' saved
configs predate.
³ Also reads M9-3's posterior files in those run folders. `diffusion.posterior` draws them on a GPU,
about 15 min per run and holdout at d_model 64 and 22 min at d_model 128 on the A100
([Conformal intervals](Docs/results.md#conformal-intervals-m9-3)).

**Getting the run folders.** The trained weights and every file the ¹ and ³ commands read are public on
Google Drive; no sign-in is needed. Download each item into `outputs/` (git-ignored), then restore it from
the repository root:

| Download | Size | Restore | Needed by |
| --- | --- | --- | --- |
| [The sweep's 30 run folders](https://drive.google.com/drive/folders/1drqrzDKaIkcKDWo9oWxELwfxQbr6oOYa?usp=drive_link) | 0.7 GB | Drive zips the folder: `unzip 'outputs/sweep-*.zip' -d outputs`, so each run sits in `outputs/sweep/<run>/` | the live demo, `diffusion.headline`, `diffusion.per_variable`, `diffusion.manifest`, `diffusion.ablation_table` |
| [`ablation_pack.tgz`](https://drive.google.com/file/d/18XqUdVWQ8KpIkZwBQZq6B99buSOP8Ab3/view?usp=sharing) | 321 MB | `tar xzf outputs/ablation_pack.tgz -C outputs` | `diffusion.ablation_table`, `diffusion.conformal` |
| [`m9-3_posterior_files.tar`](https://drive.google.com/file/d/1NJUyxtpgpdkXsWWqD4SzUiBOUpVqpnCf/view?usp=sharing) | 710 MB | `tar xf outputs/m9-3_posterior_files.tar`, after the two above: it adds the posterior files to their run folders | `diffusion.conformal`, `diffusion.fan_plot` |
| [`gate_runs.tar`](https://drive.google.com/file/d/1EoEDLtJXqgkp2mdiuVttL5nPEAdpb0oH/view?usp=sharing) | 31 MB | `tar xf outputs/gate_runs.tar` | `diffusion.gate` |

**2. Retrain one cell** (about 2 h on an A100: 25–36 min of training, 14 min of validation passes and a
39-minute scoring pass per holdout). The command trains seed 42 of a variant and scores its final weights
on both frozen holdouts, writing `outputs/repro/<variant>_<regime>_seed42/scores_test_<holdout>_0.1.json`:

```text
uv run python -m diffusion.sweep --tag repro --regime random --variants ext1+2 --seeds 42 --out outputs/repro
```

| Variant | `--regime`, `--variants` | Seed 42's test MAE @10%, random / block | Its 5-seed mean ± SE, random / block |
| --- | --- | --- | --- |
| Base CSDI | `random`, `base` | 0.2235 / 0.3711 | 0.2197 ± 0.0012 / 0.3691 ± 0.0006 |
| + Ext 1 | `random`, `ext1` | 0.2162 / 0.3686 | 0.2195 ± 0.0010 / 0.3706 ± 0.0008 |
| + Ext 2 | `random`, `ext2` | 0.2330 / 0.3758 | 0.2228 ± 0.0028 / 0.3704 ± 0.0015 |
| + Ext 1+2 | `random`, `ext1+2` | 0.2178 / 0.3685 | 0.2186 ± 0.0005 / 0.3685 ± 0.0007 |
| Base CSDI, block-aware | `block-aware`, `base` | 0.2204 / 0.3657 | 0.2224 ± 0.0013 / 0.3671 ± 0.0008 |
| + Ext 1, block-aware | `block-aware`, `ext1` | 0.2231 / 0.3682 | 0.2220 ± 0.0005 / 0.3678 ± 0.0004 |

Ext 1+2 at d_model 128, the best config (0.2117 at seed 42 on the random holdout; 0.2134 ± 0.0009 over
seeds 42–44), is retrained by its study, which trains d_model 128 and 256 together. With `--seeds 42`
it trains seed 42 alone, about 3.5 h on the A100 (all three seeds took 10.5 h), and writes d_model
128's score to `outputs/repro-ablation/d_model_128/ext1+2_random_seed42/scores_test_random_0.1.json`:

```text
uv run python -m diffusion.ablation --study d_model --tag repro --seeds 42 --out outputs/repro-ablation
```

**Tolerance.** On an `NVIDIA A100-SXM4-80GB` with TF32 on, the paired GPU, a cell reproduces its number
to the last digit. M8-1's rerun check did exactly this from a fresh clone on RunPod: it retrained the
sweep's Ext 1+2 at seed 42 and got the same final weights, training history and imputations, byte for
byte ([The ablation](Docs/results.md#the-ablation-m8-1)). On any other GPU, or the CPU, add `--unpaired` to either
command (each refuses to start anywhere else). Float rounding then differs from the first optimizer
step, so expect a number about as far from the table's as one seed is from another (SD 0.001–0.006),
not the same one. Set `WANDB_MODE=disabled` to run without a wandb account. A paired run also refuses
code with uncommitted changes, so it always runs a commit that can be named.

**3. Retrain a whole variant**: the same command with `--seeds 42 43 44 45 46`, about 10 h on the A100.
Each run folder then holds its seed's scores, and their mean ± SE is the table's right-hand column. To
check the runs number for number, put the sweep's run folders ([public on Google Drive](https://drive.google.com/drive/folders/1drqrzDKaIkcKDWo9oWxELwfxQbr6oOYa?usp=drive_link)) in
`outputs/sweep` and compare each retrained cell with the sweep's run of it:

```text
uv run python -m diffusion.sweep --compare outputs/sweep --out outputs/repro --regime random --variants ext1+2
```

On the paired GPU every cell should print "the same numbers"; on any other, every cell differs a
little. The tables in step 1 do not read these runs. They read `results/sweep.json`, the results store
`diffusion.results --tag sweep` collected from wandb for the sweep's 30 paired runs
([Paired sweep checks](Docs/sweep.md#paired-sweep-checks-m6-2)), and the store takes only paired runs logged to
wandb, so an `--unpaired` run never reaches it.

---

## Live demo

The presentation's live demo ([`notebooks/M10-3_Live_Demo.ipynb`](notebooks/M10-3_Live_Demo.ipynb)): the sweep's Ext 1+2 (seed 42, random regime) fills a 3-hour block hidden across every variable of test patient 137542, with 50 draws, against forward fill and the true values, and its seventh cell draws M9-3's 90% conformal band, mu ± qhat (sigma + eps), around the same 50 draws. It checks `model.pt` against its SHA-256 in `results/sweep_manifest.json` before loading it, and refuses a start hour outside 0–45. On Colab, set `DRIVE_DATASET` and `DRIVE_RUN` in the first cell and Run All; elsewhere, copy `ext1+2_random_seed42` from the [sweep's public folder](https://drive.google.com/drive/folders/1drqrzDKaIkcKDWo9oWxELwfxQbr6oOYa?usp=drive_link) into `outputs/sweep/` and open it with `uv run --group plots --with jupyter jupyter lab notebooks/M10-3_Live_Demo.ipynb`.

The committed outputs are a run of hours 12–14 on an M4 Pro's MPS (11.5 s of sampling): the hidden sodium of 133 mmol/L gets a median of 135.7 from the model and 142 from forward fill. The demo hides a block of the block holdout's shape, so the band takes that holdout's qhat, 2.562, calibrated on 794 test patients without 137542 (`results/fan_plots/fan_plots_block.json`). At hours 12–14 the band holds 26 of the 27 hidden values, one more than the draws' 5–95% band, the HR of 78 at hour 14; sodium's 133 is inside (129.4 to 142.5), and so is forward fill's 142. At hours never recorded, the band is the model's guess, with nothing to check it against. The GPUs tried (a Colab T4 and two M4 Macs) give the same numbers; on a CPU, each draw gets other noise (sodium's median 135.3, about 26 s of sampling). A [recording](https://drive.google.com/file/d/1eYSTChmd0GoQk4oWgZFUwNZz_CktZWfJ/view) of an earlier Colab T4 run (6.6 s of sampling), made before the conformal band was added, was the backup for when the demo could not run live.

---

## Repository layout

Each top-level source folder is a Python package, run from the repository root as
`uv run python -m <package>.<module>`.

```text
configs/
  config.yaml         the frozen protocol (seeds, holdouts, evaluation sampler) and the model and
                      training settings, under upstream CSDI's key names
data/
  physionet.py        Set A parsed into the dataset every step reads: values and mask (patients ×
                      48 hours × 35 variables), time since last observation, train-split z-scoring
  raw/, processed/    the download and the built dataset (git-ignored)
models/
  csdi/               the vendored CSDI implementation (MIT license; every changed line marked ADAPTED)
  build.py            the one place a model is built from the config
  missingness.py      Ext 1: the MissingnessEncoder
  time_encoding.py    Ext 2: time since last observation, and the ContinuousTimeEncoding
  brits.py            BRITS, the learned baseline
diffusion/
  train.py            the training loop on the reused diffusion process
  streams.py, data.py a run's random streams; the training data feed
  run.py, score.py    one training run; scoring its final weights with the frozen sampler
  sweep.py            the paired sweep's driver: trains and scores every cell, and resumes
  results.py          the sweep's checked results store; manifest.py, its run manifest
  gate.py             the reproduction gate; overfit.py, ext2_health.py and health.py, the extensions'
                      checks and the health runs; timing.py, the GPU timing test
  headline.py, ablation.py, ablation_table.py, latency.py, per_variable.py, trajectories.py,
  final_table.py      the studies and their tables
  posterior.py, conformal.py, fan_plot.py
                      Ext 3: the posterior's mean and spread, conformal intervals, fan plots
  *_plot.py           the figures (they need the plots dependency group)
eval/
  masking.py          the frozen holdouts (random, block, off-grid block) and the training masker
  metrics.py          masked MAE and RMSE in standardized units
  sampling.py         EvalSampler, the frozen evaluation sampler
  baselines.py        mean imputation and forward fill
  conformal.py        conformal scores, their quantile and the patient-level split
results/              every record, table and figure the report cites (below)
tests/                the pytest suite: 995 tests
notebooks/            the live demo; runs/ holds the notebooks that launched the GPU runs
                      (index: notebooks/README.md)
Docs/                 the final report, the project plan and the documentation (indexed below)
```

Git-ignored: the raw and processed data, `outputs/` (the run folders; public on Google Drive, see
[Reproducing the results](#reproducing-the-results)), `wandb/` and model checkpoints.

What `results/` holds. Apart from the hand-written files in the last row and the architecture diagram drawn
for the report, every file is written by a command: [Reproducing the results](#reproducing-the-results)
gives those behind the report's tables and figures, and the [documentation](#documentation) the rest.

| What | Files |
| --- | --- |
| The report's tables, each beside its `.json` record | `final.md`, `headline.md`, `ablation.md`, `latency.md`, `per_variable.md`, `conformal.md` |
| Figures | `headline_forest.*`, `latency.*`, `per_variable_deltas.*`, `per_variable_autocorrelation.*`, `trajectories/`, `fan_plots/`, and the architecture diagram, `architecture.pdf` |
| The records the tables read | `sweep.json` (the sweep's checked results store), `sweep_manifest.json` (each run's weights hash, GPU and commit), `baselines.json`, `learned_baseline.json`, `gate.json` |
| Checks along the way | `ext1_overfit.json`, `ext2_health.json`, `health_seed42.json`, `dry-run.json`, `timing/` |
| Hand-written | `conformal_gate.md` (the conformal gate's decision), `latency_interpretation.md`, `per_variable_interpretation.md`, `trajectories/observations.md` |

---

## Documentation

The long-form documentation is in [`Docs/`](Docs/). Code comments and the generated tables cite its
sections by name, as in "README, The ablation": each name below links to that section, with a summary.

**[`Docs/method.md`](Docs/method.md): the reused CSDI model and our two extensions**

- **[Background: CSDI's training objective](Docs/method.md#background-csdis-training-objective)**: CSDI's
  objective in plain language, and how our protocol and extensions map onto it.
- **[Denoiser input-hook contract](Docs/method.md#denoiser-input-hook-contract)**: how Ext 1's and Ext 2's
  embeddings enter the reused denoiser: two hooks, `mask_emb` and `time_enc`, each a `(B, T, D, channels)`
  tensor added to the denoiser's input stream like a positional encoding, never to the attention logits.
  With both `None` the model is the reproduced base CSDI.
- **[Reused CSDI implementation](Docs/method.md#reused-csdi-implementation)**: what is reused unchanged,
  and each adaptation ([summary below](#reused-csdi-implementation)).
- **[Extension 1: MissingnessEncoder](Docs/method.md#extension-1-missingnessencoder-m4-2)**: Ext 1's
  dual-axis attention encoder of the conditioning mask, its output gated from 0 so it starts as base
  (PROJECT_PLAN §4.1), its toggle (`--use_mask_embedding`), and its overfit sanity check
  (`diffusion.overfit`).
- **[Extension 2: ContinuousTimeEncoding](Docs/method.md#extension-2-continuoustimeencoding-m5-2)**: Ext 2's
  Time2Vec encoding of each value's time since its feature was last recorded, computed from the
  conditioning mask and gated from 0 (PROJECT_PLAN §4.2), its toggle (`--use_time_encoding`), and its
  mechanical health check (`diffusion.ext2_health`).
- **[The four variants](Docs/method.md#the-four-variants-m6-1)**: base, ext1, ext2 and ext1+2: how
  `--variant` sets the two extension toggles, and how the variants of one seed start from the same shared
  weights.

**[`Docs/training.md`](Docs/training.md): training, scoring and the reproduction gate**

- **[Random streams (seed pairing)](Docs/training.md#random-streams-seed-pairing)**: how a run's random
  numbers are split into named streams (data order, training mask, diffusion timesteps and noise, initial
  weights), each seeded from the run seed, so every variant at a seed shares them and each
  variant-vs-base difference is paired (PROJECT_PLAN §3.3). Dropout is the one stream that is not always
  paired.
- **[Training](Docs/training.md#training)**: the training loop on the reused diffusion process (200 epochs,
  final weights kept), with its sections
  [Training regimes](Docs/training.md#training-regimes-m6-2) (random and block-aware),
  [Launching a run](Docs/training.md#launching-a-run-m3-1) (launching and resuming a run, `diffusion.run`),
  [Experiment tracking](Docs/training.md#experiment-tracking-m3-2) (in wandb),
  [Scoring a run](Docs/training.md#scoring-a-run-m4-1) (its final weights, with the frozen 100-draw
  sampler, `diffusion.score`) and
  [The reproduction gate](Docs/training.md#the-reproduction-gate-m4-1) (`diffusion.gate`): base CSDI
  reached 0.222 ± 0.004 MAE @10% over seeds 42–44, within the 0.24 bar.
- **[Health runs](Docs/training.md#health-runs-m5-3)**: single-seed health runs of base, Ext 1 and Ext 2
  (finite, learning, no collapse or explosion), recorded from wandb by `diffusion.health` in
  `results/health_seed42.json`.

**[`Docs/sweep.md`](Docs/sweep.md): the paired sweep**

- **[Running the paired sweep](Docs/sweep.md#running-the-paired-sweep-m6-2)**: the driver that trains and
  scores the paired sweep's 30 cells (`diffusion.sweep`): which cells run, how a lost session resumes, the
  paired-GPU and commit guards, and running it on Colab.
- **[Paired sweep checks](Docs/sweep.md#paired-sweep-checks-m6-2)**: how the sweep's results store
  (`diffusion.results`) checks every run before it counts: pairing hashes, GPU, TF32, the frozen sampler
  and holdout, and the rerun check that a cell reproduces.
- **[The run manifest](Docs/sweep.md#the-run-manifest-m7-1)**: `results/sweep_manifest.json`: every sweep
  run's weights hash, GPU, commit and gates, written by `diffusion.manifest` from the sweep's folder.
- **[Ext 1's attribution checks](Docs/sweep.md#ext-1s-attribution-checks-m6-3)**: Ext 1-blind and the
  off-grid block holdout, built ahead of need for PROJECT_PLAN §4.1's control and grid check. Neither ran:
  Ext 1's block contrast did not separate (M7-2).

**[`Docs/results.md`](Docs/results.md): how each table and figure is made**

- **[The headline table](Docs/results.md#the-headline-table-m7-2)**: the paired 5-seed table
  (`diffusion.headline`, [`results/headline.md`](results/headline.md)): each variant's mean ± SE, its
  paired Δ vs base ± SE with the 95% CI, both holdouts and both training regimes, each extension's gate,
  and the post-hoc read without the 12 test patients with known bad values. No extension separates as a
  gain.
- **[The ablation](Docs/results.md#the-ablation-m8-1)**: the one-factor studies on Ext 1+2 at seeds 42–44,
  run on RunPod's A100: d_model 64/128/256, diffusion steps T 50/100/200 and mask-encoder layers 1/2/3, the
  last also on Ext 1 in the block-aware regime (`diffusion.ablation`, `diffusion.ablation_table`,
  [`results/ablation.md`](results/ablation.md)). Its "Caveat: the T table" is about the two pH entries
  that blow up T's reads over all test patients.
- **[Inference latency](Docs/results.md#inference-latency-m8-2)**: seconds per patient for each variant,
  d_model and T, and the MAE-vs-inference-time figure (`diffusion.latency`, `diffusion.latency_plot`,
  [`results/latency.md`](results/latency.md)). The extensions add 0.3% to inference time; d_model 128 takes
  1.43 times as long for 0.0048 lower MAE.
- **[Reconstructed trajectories](Docs/results.md#reconstructed-trajectories-m7-3)**: five test patients by
  HR, serum sodium and GCS, imputed by Ext 1+2 against mean imputation and forward fill
  (`diffusion.trajectories`, [`results/trajectories/`](results/trajectories/)).
- **[Per-variable analysis](Docs/results.md#per-variable-analysis-m9-2)**: per-variable MAE for all 35
  variables, the top and bottom five, and the test of Ext 2's high-autocorrelation hypothesis, which is not
  supported (ρ = +0.22, p = 0.52) (`diffusion.per_variable`,
  [`results/per_variable.md`](results/per_variable.md)).
- **[The final results table](Docs/results.md#the-final-results-table-m9-1)**: the table the report cites
  (`diffusion.final_table`, [`results/final.md`](results/final.md)): the headline table with each variant's
  best config from the ablation (only Ext 1+2 moves, to d_model 128: 0.2134 ± 0.0009) and its inference
  time.
- **[The conformal gate](Docs/results.md#the-conformal-gate-m8-3)**: the go/no-go for the conformal stretch
  (PROJECT_PLAN §4.3), decided Nov 26: go ([`results/conformal_gate.md`](results/conformal_gate.md)).
- **[Conformal intervals](Docs/results.md#conformal-intervals-m9-3)**: 90% intervals around Ext 1+2's
  posterior, calibrated by patient on 1,000 splits of the test patients (`diffusion.posterior`,
  `diffusion.conformal`, [`results/conformal.md`](results/conformal.md)). Patient coverage is 89.9–90.1% on
  every run. At d_model 64, against the plain score, studentizing narrows the interval 22% (random) and 12%
  (block) at the same coverage. The width target, narrower than 2 × RMSE, is not met on the random holdout;
  on block it is met over all patients only through the 12 test patients with a known bad value, so it is
  not asserted.
- **[Uncertainty fan plots](Docs/results.md#uncertainty-fan-plots-m10-1)**: the five trajectory patients by
  HR, serum sodium and GCS, with 20 posterior draws from Ext 1+2 and M9-3's 90% conformal band, calibrated
  without the five plotted patients (`diffusion.fan_plot`, [`results/fan_plots/`](results/fan_plots/)). Its
  qhat is 2.311, from the other 794 scored test patients; 40 of the 43 plotted held-out values fall inside
  the band, and all five patients are covered. The block holdout's version (`--holdout block`,
  `fan_plots_block.*`) has a qhat of 2.562, from the same 794, with all 34 plotted held-out values inside;
  the live demo's conformal band uses that qhat.

**[`Docs/baselines.md`](Docs/baselines.md): the baselines**

- **[Baselines](Docs/baselines.md#baselines)**: mean imputation and forward fill (`eval.baselines`) and
  BRITS, the learned baseline (`models.brits`), each scored on both frozen holdouts
  (`results/baselines.json`, `results/learned_baseline.json`), with its section
  [Learned baseline: BRITS](Docs/baselines.md#learned-baseline-brits-m3-3).

**[`Docs/gpu_timing.md`](Docs/gpu_timing.md): choosing the GPU**

- **[The timing test](Docs/gpu_timing.md#the-timing-test-m6-2)**: how the paired GPU was picked: training
  and scoring of base and Ext 1+2 timed on Colab's T4, L4 and both A100 runtimes, with TF32 off and on
  (`diffusion.timing`, `results/timing/`). The sweep takes 322 h on the T4 and 66–89 h on an A100; G4's
  80 GB A100 with TF32 was picked.

**Also in `Docs/`**

- [`PROJECT_PLAN.md`](Docs/PROJECT_PLAN.md): the plan: the decisions locked in, the frozen protocol, the
  extensions' specifications, the timeline, the report's structure and the risk register.
- [`M3_debug_log.md`](Docs/M3_debug_log.md): the base reproduction's engineering log, Oct 17–28: timings,
  determinism checks on CPU, MPS and CUDA, and the reproduction gate's three runs.
- [`final_report.pdf`](Docs/final_report.pdf), from [`final_report.tex`](Docs/final_report.tex): the final
  report.

---

## Environment

The environment is managed with [uv](https://docs.astral.sh/uv/): dependencies are declared
in `pyproject.toml`, pinned in `uv.lock`, and reproduced from scratch with `uv sync --locked`
(M1-1). The project targets **Python 3.13** (`.python-version`), the version Google Colab
ships. Runtime dependencies are `torch`, `einops`, `wandb`, `numpy`, `pandas` and `pyyaml`,
with `pytest` in the dev group.

**Training runs on Google Colab's NVIDIA GPUs.** On Linux, `torch` is pinned to the PyTorch
`cu130` index (CUDA 13.0, matching Colab's driver), so the lock resolves `torch 2.14.1+cu130`
there. macOS and Windows resolve the plain PyPI wheel (CPU/MPS), so local tests still run with
no extra config.

**Every run in a paired comparison trains and is scored on one GPU model: Colab's G4 runtime,
an `NVIDIA A100-SXM4-80GB`, with TF32 on** (PROJECT_PLAN §3.3), picked by M6-2's timing test
([The timing test](Docs/gpu_timing.md#the-timing-test-m6-2)). The rule was settled at the M5-3 review. It covers the M6 dry
run, the Week-7 sweep, and the Week-8 ablation and attribution checks: every variant, regime and
seed. Deterministic kernels ([Training](Docs/training.md#training)) make reruns bit-identical only on one kind of
GPU. On another, float rounding differs from the first optimizer step: base at seed 42, with the
same code and learning rate, gave the same loss on a T4 and on an M4 Pro at step 0, and losses
0.002 apart by step 10. So a seed whose base ran on one GPU and whose Ext 1 ran on another is not
paired. When the chosen GPU is not free, wait for one; never take another GPU. That includes
Colab's A100 runtime: its 40 GB card is the same chip, but nothing has checked that it rounds the
same, so the guard treats it as another GPU.

Until the test, the T4 was the default: it is on every Colab tier, the plan's budget was timed on
it, and it has no TF32. It is also Colab's slowest GPU: the test puts the Week-7 sweep at 322 h
on it, against 67.5 h on the pick. An A100, L4 or H100 runs the denoiser's convolutions in TF32
unless told not to (PyTorch's default: `torch.backends.cudnn.conv.fp32_precision` is `"tf32"` in
torch 2.14.1). `protocol.tf32` tells it, the same for every run, in training and scoring; the
pick turns it on ([The timing test](Docs/gpu_timing.md#the-timing-test-m6-2) says why). Josh, without student Colab
Pro, can get only the T4, so M8-4's runs need an account with Colab Pro.

Check the GPU before launching:

```text
!nvidia-smi --query-gpu=name --format=csv,noheader
```

It should print `NVIDIA A100-SXM4-80GB`, the name the guard compares, not the runtime menu's
"G4". wandb records each run's GPU in
its metadata, and `diffusion.health` copies it into its record. Since M6-2 every run and every
scoring also records its GPU itself, and a paired run refuses to start on any GPU but
`protocol.paired_gpu` ([Paired sweep checks](Docs/sweep.md#paired-sweep-checks-m6-2)). Health checks and debugging can run on any machine, but their
timings compare only with runs on the same machine
([Health runs](Docs/training.md#health-runs-m5-3)).

Colab notebook cells run Colab's own Python, not this environment, so launch project code
with `uv run` from a shell cell:

```text
!git clone https://github.com/jkelle11-source/msml612_project.git
%cd msml612_project
!uv sync --locked
!uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The last line should print `2.14.1+cu130 13.0 True`. Run the tests anywhere with
`uv run pytest`; the tests that need the raw Set A files skip themselves when the data has
not been downloaded.

---

## Dataset

**Source and license.** [PhysioNet/CinC Challenge 2012, v1.0.0](https://physionet.org/content/challenge-2012/1.0.0/)
(Silva, Moody, Mark and Celi), under the
[Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). The five
patients' values in `results/trajectories/` are derived from it. Cite the challenge paper (Silva,
Moody, Scott, Celi and Mark, *Predicting In-Hospital Mortality of ICU Patients: The
PhysioNet/Computing in Cardiology Challenge 2012*, Computing in Cardiology, 2012) and PhysioNet's
standard citation (Pollard et al., *PhysioNet as a global platform for biomedical research*, Nature
Health 1(8), 792–795, 2026, [doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z)).

The raw Set A files and the processed dataset are git-ignored, so each machine builds its own
copy (M1-1). Download PhysioNet/CinC Challenge 2012 Set A and extract it so the record files
sit at `data/raw/set-a/<RecordID>.txt`, then run from the repo root:

```text
uv run python -m data.physionet
```

This writes `data/processed/physionet_set_a.npz` (about 10 MB) in a few seconds. Load it with
`data.physionet.load_dataset`, which returns a dictionary of ten arrays: `values`, `mask`,
`delta_obs`, `record_ids`, `features`, `train_idx`, `val_idx`, `test_idx`, `mean` and `std`.
`values` is z-scored with training-split statistics and is 0 where `mask` is 0. The split is
70/10/20 by patient, fixed by `data.split_seed` in [`configs/config.yaml`](configs/config.yaml).
`delta_obs` is computed from the full observation mask; `data.physionet.compute_tslo`
recomputes it for any other mask. `delta_obs` never reaches the model, because it still
counts the held-out targets as observed: Extension 2's δ is recomputed from the conditioning
mask (see the [input-hook contract](Docs/method.md#denoiser-input-hook-contract)).

**Known bad values, kept as recorded.** Raw Set A contains data-entry errors, and
`data.physionet` keeps them, as upstream CSDI's loader does, so our numbers rest on the same
data as the published 0.217 (decided at the M2-3 review):

- pH: 10 of 23,437 values lie outside 6.5–8.0. They are 733, 734 and 735 (a dropped decimal
  point); 94, 95, 96 and 100 (apparently SaO2 logged under pH); 187, which is record 141680's
  PaO2 (at hour 8 its pH and PaO2 are recorded in each other's place); and 1 and 3.
- Temp: 73 of 71,213 values lie below 25 °C, most of them −17.8.
- K: one value of 22.9; the next highest is 15.6.
- PaO2: 2 of 22,397 values lie below 20 mmHg: a 0, and the 7.47 that is record 141680's pH. The
  next lowest is 20. Both are in test patients.

What this does to our numbers:

- **pH and Temp count for less than they should in pooled MAE.** The bad values widen the
  training-split scaling: pH's std is 1.395 instead of 0.077 without them, and Temp's 1.675
  instead of 0.843. Every pH error therefore shrinks about 18× in standardized units and every
  Temp error about 2×. Upstream's published numbers come from the same uncleaned data. Upstream
  scales with all patients, where pH's std is 8.385.
- **pH's and Temp's per-variable MAE (M9-2) can't be trusted,** in raw or standardized units.
  One bad value, scored or carried into a scored value, can dominate it, and every model sees the
  two features compressed. Forward fill's pH MAE on the 10% test holdout, for example, is 1.20
  standardized units, almost all of it one carried-forward pH of 735.
- **RMSE is inflated wherever a bad value is scored or carried forward** (see the footnote under
  [Baselines](Docs/baselines.md#baselines)). MAE is the headline metric.
- **A visible bad pH can spread into other variables' guesses** in a model that predicts across
  features at the same hour. BRITS misses PaCO2 and PaO2 values next to a pH of 735 or 187 by up
  to 6,796 standardized units (the ‡ footnote under
  [Learned baseline: BRITS](Docs/baselines.md#learned-baseline-brits-m3-3)). CSDI's feature attention does not
  (M4-1), but its temporal attention can carry a visible bad pH into the same patient's held-out
  pH values: seed 42 misses a pH of 7.33 by 153 standardized units three hours after a visible
  735 (see [The reproduction gate](Docs/training.md#the-reproduction-gate-m4-1)).

---

## Frozen protocol constants

All locked protocol values live in [`configs/config.yaml`](configs/config.yaml). The
load-bearing one is the **`EvalMasker` seed** (`protocol.eval_masker_seed`), which pins
the fixed 10% evaluation-target holdout identically across every model and every seed for
the entire project (PROJECT_PLAN §3.1, §4.1). **It must never change** — doing so silently
invalidates every comparison. `eval.EvalMasker` (M1-3) reads it from this config.

**Every seed at a glance** (M10-1). Each is fixed before any run and recorded with what it seeded: a
run's seed, config and pairing hashes in its `summary.json`, `config.yaml` and wandb config; a scoring's
holdout and sampler seeds in its `scores_*.json`; a study's seeds in its results record.

| Seed | Value | Seeds | Where |
| --- | --- | --- | --- |
| `data.split_seed` | 612 | The 70/10/20 patient split | `configs/config.yaml` |
| `protocol.eval_masker_seed` | 2012 | The random holdout (10%, and 50%/90% for robustness): the frozen project seed | `configs/config.yaml` |
| `protocol.block_eval_masker_seed` | 8080 | The block holdout | `configs/config.yaml` |
| `protocol.offgrid_block_eval_masker_seed` | 9090 | The off-grid block holdout | `configs/config.yaml` |
| `protocol.eval_sampling_seed` | 2021 | Every evaluation pass's sampler noise, re-seeded each pass | `configs/config.yaml` |
| `protocol.run_seeds` | 42–46 | Each run's streams: initial weights, data order, training mask, diffusion timesteps and noise, and the global RNG (dropout), each its own seed from `(run seed, stream, epoch)` | `configs/config.yaml`, `diffusion/streams.py` ([Random streams](Docs/training.md#random-streams-seed-pairing)) |
| `SPLIT_SEED` | 7070 | M9-3's 1,000 calibration/test splits of the test patients | `diffusion/conformal.py` |
| `PERMUTATION_SEED` | 9 | M9-2's permutation p-values (100,000 shuffles each), among them the p = 0.52 of Ext 2's autocorrelation test | `diffusion/per_variable.py` |
| `MODEL_SEED`, `--order-seed` | 42, 0 | M8-2's latency test: the untrained weights it times, and the order its settings run in each round | `diffusion/latency.py` |

BRITS (M3-3) trains at the same run seeds, 42–46, and M6-2's timing test at seed 42.

The same seed also pins two more holdouts at CSDI's robustness rates (PROJECT_PLAN §6):
`protocol.robustness_fractions` (`[0.50, 0.90]`) holds out 50% and 90% of observed values
instead of 10%. The headline rate stays `protocol.eval_holdout_fraction` (10%). The baselines
are scored at all three (see [Baselines](Docs/baselines.md#baselines)).

The block-missingness holdout, `eval.BlockEvalMasker` (M2-4; PROJECT_PLAN §3.1, §4.1), has two
frozen keys of its own. **Neither may change**, for the same reason as `eval_masker_seed`:

- `protocol.block_eval_masker_seed` (8080) seeds it the way `eval_masker_seed` seeds
  `EvalMasker`, with one generator per patient from `(seed, record_id)`.
- `protocol.block_window_hours` (3) is the length of each hidden window. The 48 hours are tiled
  into 16 fixed 3-hour slots.

It has no fraction of its own: it reads `protocol.eval_holdout_fraction`, so every patient loses
exactly as many values as under `EvalMasker`. The difference is where they are hidden. The slots
are visited in a random order and each is hidden whole, across all 35 features, until the next
one would overshoot the count; that one is trimmed to a random subset of its observed values.
On Set A, 94% of patients lose at least one complete window. The slot walk is
`eval.masking.block_targets(mask, count, generator, window)`, which M6-2's block-aware training
(`TrainMasker`'s `mix`) reuses with its own generator. `EvalMasker`'s holdout is unchanged by
it. Tests: `tests/test_block_eval_masker.py`, including a golden fingerprint of the holdout.

The off-grid block holdout, `eval.OffGridBlockEvalMasker` (M6-3; PROJECT_PLAN §4.1's grid
check), has two more frozen keys: `protocol.offgrid_block_eval_masker_seed` (9090) and
`protocol.offgrid_block_offset_hours` (1). It is the block holdout with its windows shifted off
the 16-slot grid (see [Ext 1's attribution checks](Docs/sweep.md#ext-1s-attribution-checks-m6-3)).

The evaluation sampler is frozen the same way: `eval.EvalSampler` reads
`protocol.eval_sampling_seed`, `protocol.eval_n_samples` and `protocol.eval_batch_size`
(see [Random streams](Docs/training.md#random-streams-seed-pairing)).

`protocol.paired_gpu` (M6-2) names the one GPU model every paired run trains and is scored on
(PROJECT_PLAN §3.3): `NVIDIA A100-SXM4-80GB`, Colab's G4 runtime, picked by M6-2's timing test
([The timing test](Docs/gpu_timing.md#the-timing-test-m6-2)). A paired run refuses to start on any other GPU (see
[Paired sweep checks](Docs/sweep.md#paired-sweep-checks-m6-2)).

`protocol.tf32` (M6-2) says whether CUDA computes float32 convolutions and matrix multiplies in
TF32. It is `true`, as the timing test chose: on the paired GPU it takes nearly a quarter off the
Week-7 sweep (88.0 h to 67.5 h). Training and scoring both apply it, so it is the same for every
run. On a T4, MPS or the CPU, which have no TF32, it changes nothing.

The model and training settings live in the same file, under upstream's key names (M2-1):
`diffusion` (the reused noise schedule and denoiser size), the side-information keys in
`model`, and `train` (Adam, weight decay, learning rate and its schedule, epochs, batch size,
gradient clipping). Their defaults are upstream's published PhysioNet values, the
configuration the gate is measured against (PROJECT_PLAN §3.4). Unlike the protocol
constants they may be tuned, but every departure from upstream is documented (M4-1).
`train.clip_grad_norm` is `null`, meaning no clipping, as upstream. Two of upstream's keys are
deliberately absent: the head count comes from `model.n_heads` alone, and `target_strategy` is
always `"external"`, set by `models.build_model`, because upstream's `"random"` draws its masks
from the global RNGs.

Departures from upstream so far:

- **No learning-rate drop before epoch 1** (M3-2 review). A drop comes at
  `max(1, int(fraction × train.epochs))` for each `train.lr_milestones` fraction; upstream's
  `int(0.75 × epochs)` and `int(0.9 × epochs)` are both 0 for a 1-epoch run, so `MultiStepLR`
  applies both drops before the first step and the run trains at 1% of the learning rate. Only
  1-epoch runs change: from 2 epochs on the milestones are upstream's, and a 200-epoch run, the
  gate and the sweep included, still drops at epochs 150 and 180.

---

## Reused CSDI implementation

The base CSDI model in [`models/csdi/`](models/csdi/) is **not our work**. It is the authors' official implementation, vendored into this repository (M1-2):

| | |
| --- | --- |
| Repository | <https://github.com/ermongroup/CSDI> |
| Pinned commit | [`7f24a436f08d98853a6b43d4f7f04e5a65ecdf27`](https://github.com/ermongroup/CSDI/commit/7f24a436f08d98853a6b43d4f7f04e5a65ecdf27) (2024-03-15, upstream `main`) |
| Paper | Tashiro, Song, Song, Ermon (2021). *CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation.* NeurIPS. [arXiv:2107.03502](https://arxiv.org/abs/2107.03502) |
| License | MIT, Copyright (c) 2021 Yusuke Tashiro. Kept at [`models/csdi/LICENSE`](models/csdi/LICENSE) |

Every line we changed is marked `ADAPTED` in the source, with the issue that changed it. The full section lists what is reused unchanged and each adaptation.

Full section: [Docs/method.md, Reused CSDI implementation](Docs/method.md#reused-csdi-implementation).

---

## References

Primary references are listed in [`Docs/PROJECT_PLAN.md`](Docs/PROJECT_PLAN.md) §9
(CSDI, Time2Vec, BRITS, GRU-D, DDPM, conformal prediction, and the dataset).
