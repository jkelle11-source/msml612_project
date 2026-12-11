# Results: how each table and figure is made

These sections were moved out of the [README](../README.md) on Dec 8 (M10-1), to keep it short, and the conformal gate's section followed on Dec 10. The README's [documentation index](../README.md#documentation) lists each one by name with a summary, so a citation such as "README, The headline table" still finds it. The text is as it was, apart from its links.

## The headline table (M7-2)

```text
uv run python -m diffusion.headline                   # writes results/headline.json and results/headline.md
uv run python -m diffusion.headline --skip-post-hoc   # if outputs/sweep is not here: no post-hoc read
```

It reads the results store (`results/sweep.json`), the manifest (`results/sweep_manifest.json`, for
the gates) and the baselines' records (`results/baselines.json`, `results/learned_baseline.json`). It
writes every number to `results/headline.json` and the tables, with one verdict per contrast, to
[`results/headline.md`](../results/headline.md). Both files are generated, so don't edit them by hand;
the tests fail if either stops matching its inputs. The cited rows (BRITS, V-RIN and CSDI from CSDI's
Table 3, and the CFMI reimplementation) are in `diffusion.headline.CITED`.

**The rules** (PROJECT_PLAN §3.3, §3.5):

- **Paired.** Each Δ is the per-seed difference of two variants trained in the same regime at the same
  seed. Its SE is the SD of the five differences over √5, not a combination of the two means' SEs. A
  contrast is refused if one variant lacks a seed, and none mixes the random and block-aware regimes.
- **The verdict is the ±1 SE error bar**, as the plan wrote it ("SE-separated"; settled at M7-2). A Δ
  whose Δ ± SE crosses 0 is "no significant effect". One whose bar clears 0 is SE-separated, as a gain
  (lower MAE) or a harm. That bar is a weak test: at 5 seeds, a contrast with no true effect clears
  it 37% of the time (P(|t| > 1) at 4 degrees of freedom). The 16 contrasts are not corrected for
  multiple comparisons, and they share runs, so they are not independent.
- **The 95% CI** goes beside each verdict: Δ ± 2.776 SE, Student's t at 4 degrees of freedom. Each
  verdict says whether the CI excludes 0, and if it doesn't, the largest gain the CI allows. The CI
  changes no verdict.
- **Gates** go beside each extension's Δ vs. base: mean |gate| ± SE over seeds, then each seed's
  signed value. The sign means nothing, and no threshold reads a gate as used or ignored.

**Mean ± SE**, test MAE at 10% in standardized units, seeds 42–46 (baselines and cited rows in
`results/headline.md`):

| Model | Random 10% | Block 10% |
| --- | --- | --- |
| Forward fill | 0.4487 | 0.4786 |
| BRITS (ours) | 0.2667 ± 0.0010 | 0.4692 ± 0.0023 |
| CSDI (paper) | 0.217 ± 0.001 | — |
| CSDI base (ours), random regime | 0.2197 ± 0.0012 | 0.3691 ± 0.0006 |
| + Ext 1, random regime | 0.2195 ± 0.0010 | 0.3706 ± 0.0008 |
| + Ext 2, random regime | 0.2228 ± 0.0028 | 0.3704 ± 0.0015 |
| + Ext 1+2, random regime | 0.2186 ± 0.0005 | 0.3685 ± 0.0007 |
| CSDI base (ours), block-aware regime | 0.2224 ± 0.0013 | 0.3671 ± 0.0008 |
| + Ext 1, block-aware regime | 0.2220 ± 0.0005 | 0.3678 ± 0.0004 |

Our ± covers training randomness only. The test split is fixed, so every run scores the same 800
patients. CSDI's standard errors also cover which patients were tested, because each of its five
trials tested a different fifth of them (its Appendix E.2.1).

**The contrasts vs. base the plan names** (negative Δ is a gain). The confirmatory ones are §3.5's
two main effects and Ext 1's block contrast (bold); `results/headline.md` has all 16, the interaction
included. **Without the 12 (post-hoc)** is the same Δ ± SE (95% CI) leaving out the 12 test patients
whose record holds a known bad value. It was chosen after the results were seen, so it changes no
verdict, and a CI there that excludes 0 is not a claim.

| Contrast | Regime, holdout | Δ ± SE | 95% CI | Without the 12 (post-hoc) | Verdict |
| --- | --- | --- | --- | --- | --- |
| **Ext 1 − base** | random, random | −0.0002 ± 0.0018 | −0.0053 to +0.0049 | −0.0008 ± 0.0009 (−0.0032 to +0.0016) | no significant effect |
| **Ext 2 − base** | random, random | +0.0031 ± 0.0019 | −0.0021 to +0.0083 | +0.0005 ± 0.0008 (−0.0017 to +0.0027) | SE-separated harm; CI includes 0 |
| Ext 1+2 − base | random, random | −0.0011 ± 0.0013 | −0.0047 to +0.0024 | −0.0011 ± 0.0003 (−0.0021 to −0.0001) | no significant effect |
| **Ext 1 − base** (block contrast) | block-aware, block | +0.0007 ± 0.0009 | −0.0018 to +0.0031 | +0.0007 ± 0.0008 (−0.0016 to +0.0030) | no significant effect |
| Ext 1 − base (carry-over check) | random, block | +0.0015 ± 0.0012 | −0.0019 to +0.0049 | +0.0004 ± 0.0004 (−0.0008 to +0.0016) | SE-separated harm; CI includes 0 |
| Ext 2 − base, HR (§4.2) | random, random | +0.0008 ± 0.0005 | −0.0005 to +0.0021 | +0.0008 ± 0.0004 (−0.0004 to +0.0020) | SE-separated harm; CI includes 0 |
| Ext 2 − base, SysABP (§4.2) | random, random | +0.0001 ± 0.0005 | −0.0014 to +0.0016 | 0.0000 ± 0.0005 (−0.0013 to +0.0013) | no significant effect |

**M8-4 does not run.** Ext 1's block contrast (block-aware regime, block holdout) is +0.0007 ± 0.0009,
with a 95% CI of −0.0018 to +0.0031. That is no significant effect, and §4.1 says a null needs no control.

**Hand spot-check** (DoD) of that contrast, from `results/sweep.json`'s block-holdout MAEs at six decimals:

| Seed | Base | Ext 1 | Ext 1 − base |
| --- | --- | --- | --- |
| 42 | 0.365710 | 0.368236 | +0.002526 |
| 43 | 0.365290 | 0.368275 | +0.002985 |
| 44 | 0.368031 | 0.367964 | −0.000067 |
| 45 | 0.369532 | 0.368313 | −0.001219 |
| 46 | 0.366966 | 0.366032 | −0.000934 |

- **Mean:** 0.003291 / 5 = +0.000658.
- **Spread:** the deviations from it are +0.001868, +0.002327, −0.000725, −0.001877 and −0.001592.
  Their squares sum to 1.5488 × 10⁻⁵, so the variance is that over 4, 3.872 × 10⁻⁶, and the SD is 0.001968.
- **SE:** 0.001968 / √5 = 0.000880.
- **CI:** +0.000658 ± 2.776 × 0.000880 = −0.0018 to +0.0031, as `results/headline.json` has it.

**What the table says:**

1. **No extension gains anywhere, and the CIs rule out the gains the plan hoped for.** §6 targeted
   −0.01 to −0.02. The largest gain any confirmatory CI allows is 0.0053 (Ext 1, random regime), and
   0.0018 for Ext 1 in its own regime, the block contrast. Ext 1+2 stays §3.5's best variant: the
   lowest mean test MAE, not separated from base.
2. **The four contrasts vs. base that separate are all harms, and the known bad values account for
   most of them.** They are Ext 2 on the random holdout, Ext 1 and Ext 2 on the random regime's block
   holdout, and Ext 2 on HR. Ext 2's +0.0031 is mostly seed 42 (+0.0095). There, Ext 2's pH MAE is 0.737 against base's 0.308, because
   it carries a visible pH of 735 further into the pH values around it (PROJECT_PLAN §8). The post-hoc
   read leaves out the 12 test patients whose record holds a known bad value (431 of 26,027 targets).
   Without them, Ext 2's Δ is +0.0005 ± 0.0008, and the random regime's block-holdout harms shrink to
   +0.0004 ± 0.0004 (Ext 1) and 0.0000 ± 0.0004 (Ext 2). Ext 2's HR harm (+0.0008 ± 0.0005) is not
   pH: it is the same without the 12 (+0.0008 ± 0.0004). It is 1.7 SE, and the CI includes 0.
3. **The exploratory interaction separates, but only through those 12 patients.** The term
   (Ext 1+2 − Ext 2) − (Ext 1 − base) is −0.0041 ± 0.0014 on the random holdout and −0.0034 ± 0.0006
   on the block holdout, and both CIs exclude 0. Without the 12 patients it falls to −0.0007 ± 0.0010
   and −0.0006 ± 0.0006. How far a run carries the bad pH varies from run to run, not with any
   extension: on the random holdout, pH MAE ranges from 0.03 to 0.74 across the 20 runs. The term picks
   up that Ext 1+2's runs happened to carry it less. It is not a property of the two ideas combined,
   and we don't assert it (§3.5).
4. **The post-hoc read changes no verdict.** It was chosen on Nov 25, after the results were in.
   One CI there excludes 0: Ext 1+2 − base on the random holdout, −0.0011 ± 0.0003, 95% CI −0.0021
   to −0.0001, negative at all five seeds. That is a post-hoc observation, not a gain we claim. From
   M8 on, the same cut is planned before the results and reported beside every paired Δ (PROJECT_PLAN
   §3.5), so there it is a planned secondary read, not a post-hoc one.
5. **Gates.** Training moved Ext 1's gate to 0.14–0.30 in size at every seed: mean |gate| 0.203 ±
   0.025 in the random regime and 0.172 ± 0.009 in the block-aware regime, with signs that differ
   across seeds. Ext 2's gate went to 0.04–0.06, negative at every seed, mean |gate| 0.050 ± 0.003. The
   Δs, not the gates, say whether either helped, and neither did.

Tests (`tests/test_headline.py`):

- Hand-worked examples: a paired Δ, SE and CI; an interaction term; a gate summary.
- Pairing: by seed even when the variants rank their seeds differently, and a seed one variant lacks
  is refused. No contrast crosses regimes.
- The t values against a numerical integration of Student's t, and the ±1 SE rule deciding where the
  CI would not. Every verdict's wording, and M8-4's trigger.
- Refusals: an incomplete store, a manifest of other runs, baselines on another holdout, and a median
  that is not the scored one.
- The post-hoc read on a tiny dataset, pooled and per variable, recomputed by scoring the kept patients
  on their own; each table row shows its own contrast's post-hoc Δ, and a read missing a contrast is refused.
- The committed record and markdown against their inputs; the post-hoc read too when `outputs/sweep`
  is here.

Run against 22 deliberately broken versions of `diffusion/headline.py`, the unit tests caught all 22
without the committed-record tests.

**The report's forest plot** (M10-2). The final report draws its Table 2 as Figure 2 from this record:

```text
uv run --group plots python -m diffusion.headline_plot   # results/headline_forest.png and .pdf
```

One row per contrast of Table 2: the three main effects, Ext 1's block contrast (block-aware regime,
block holdout) and Ext 2 on HR and on SysABP. Each is the paired Δ with a thick bar for ± SE and a thin
one for the 95% CI, filled when Δ ± SE clears 0, beside a dashed line at the targeted gain of 0.01.
`tests/test_headline_plot.py` checks that each row is the record's contrast for its name, regime and
holdout, that the committed record gives Table 2's numbers, and that only separated contrasts are
filled; 7 deliberately broken versions of the module each fail a test.


## The ablation (M8-1)

`diffusion/ablation.py` trains and scores M8-1's three one-factor studies (PROJECT_PLAN §5): not a
grid, each moves one setting away from the sweep's at seeds 42–44, every other setting the sweep's.
`d_model` and T are studied on the best variant, Ext 1+2 (M7-2: "lowest mean test MAE, not separated
from base", §3.5), in the random regime:

| Study (`--study`) | Setting | Values | Variants (regime) | Scored on | Runs trained |
| --- | --- | --- | --- | --- | --- |
| `d_model` | `diffusion.channels`, `n_heads` fixed at 8 (§3.6) | 64 / 128 / 256 | Ext 1+2 (random) | random | 6 |
| `steps` | `diffusion.num_steps` (T), each a full retrain | 50 / 100 / 200 | Ext 1+2 (random) | random | 6 |
| `encoder_layers` | `model.mask_encoder_layers` | 1 / 2 / 3 | Ext 1+2 (random), Ext 1 (block-aware) | random, block | 12 |

One factor at a time, so T is swept at the sweep's `d_model` (64) alone, and `d_model` at its T
(50): the plan's reduced design, stated as §5 asks, not a `d_model` × T grid.

The encoder-layers study trains each variant with the encoder in its own regime: Ext 1+2 in the
random regime, the only one it is trained in, and Ext 1 block-aware, its primary regime (§3.1, §4.1),
since a random-trained Ext 1's block score would only check how it carries over to blocks (settled at
the review of the driver, #64). Each run is compared with the sweep's run of its own cell, so Ext 1's
depth is read on the block holdout against the sweep's block-aware Ext 1, as M7-2 reads Ext 1's block
contrast, with the random holdout beside it.

T moves `diffusion.num_steps` alone: the schedule keeps upstream's β range (quad, 1e-4 to 0.5), so a
longer chain puts more of its steps near pure noise. The share of steps where the data's signal,
√ᾱ_t, is under 0.05 is 16% at T = 50 (8 of 50), 32% at T = 100 and 46% at T = 200, and training draws
its timesteps uniformly, so at T = 200 almost half of training happens there (tested, from the model's
own schedule). The study therefore measures T with upstream's schedule, not a finer discretization of
one noise curve: a T result mixes finer steps with a shift of training toward pure noise, and the
report says so (PROJECT_PLAN §8, Limitations; settled at the review of #64).

The sweep's own value of each setting (64, 50, 2) is not trained again: the sweep's runs at seeds
42–44 are those cells, so each study trains its other two values. Each value trains into
`<out>/<study>_<value>` (e.g. `<out>/d_model_128`) through the sweep's driver, `sweep.sweep`, so
everything [Running the paired sweep](sweep.md#running-the-paired-sweep-m6-2) says holds: a lost session's run
goes on from its checkpoint, every run trains and is scored on `protocol.paired_gpu` from committed
code, and each folder's `sweep.json` holds its tag and commit. Every value's run of a cell has the
cell's name (`ext1+2_random_seed42`), so on wandb each is also tagged with its study and value
(`d_model_128`). Ablation runs validate every 50 epochs (`ablation.VALIDATE_EVERY`), not the sweep's
10: every stream is reseeded at each epoch's start, so validation leaves training unchanged (tested),
and at T = 200 the sweep's 20 passes would take about an hour a run. A lost session redoes at most 50
epochs, about 9 minutes of training.

A value's run is paired with the sweep's run of its cell at that seed (the ablation's table checks
their pairing hashes), and its study unpairs only what it changes. T changes no starting weight and
no random number drawn, dropout's included: its timesteps come from the same draws, spread over 0 to
T − 1, with the same noise. The encoder's depth changes that encoder's starting weights and, since a
deeper encoder has more dropout layers, every dropout mask, as Ext 1 does against base (§3.3).
`d_model` changes every starting weight and every dropout mask, and leaves the batches, the train
masks and the diffusion draws paired.

The ablation's runs come from a later commit than the sweep's (20a470d), since the encoder's depth
key changed `models/build.py`. Before they are compared with the sweep's runs, a **rerun check**
trains one sweep cell again from the ablation's commit, into a folder of its own, and checks it
reproduces the sweep's numbers exactly (`--compare`). If it does not, the sweep's value is trained
again in each study rather than reused.

On Colab's G4 runtime, as the sweep's notebooks (`notebooks/runs/M7-1_Full_Sweep_*.ipynb`) do it, with
the sweep's folder added to My Drive as a shortcut (`SWEEP`; read only, nothing is written to it) and
a copy of the dataset on Drive (`DATASET`), the one the sweep trained on, whose SHA-256 the first
cell checks:

```text
from google.colab import drive, userdata
import hashlib, os, pathlib, subprocess
drive.mount("/content/drive")
os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")
COMMIT = "aec24a145f5d8a566d6d1e7b5b26775c262ff95c"   # #64's merge: every ablation session, on every account, trains from it
OUT = pathlib.Path("/content/drive/MyDrive/msml612/ablation")
SWEEP = pathlib.Path("/content/drive/MyDrive/<the sweep's folder>")
DATASET = pathlib.Path("/content/drive/MyDrive/msml612/physionet_set_a.npz")
assert hashlib.sha256(DATASET.read_bytes()).hexdigest() == \
    "ce6ec696eee3440a08ff6cd81b311b2a4050487c396dfed66e93edc7d7458070", "not the dataset the sweep trained on"
!nvidia-smi --query-gpu=name --format=csv,noheader
```

```text
!git clone -q https://github.com/jkelle11-source/msml612_project.git
%cd /content/msml612_project
!git checkout -q {COMMIT}
!uv sync --locked
# 1. the rerun check (about 2 h): the same numbers as the sweep's run, or the reuse is off
!uv run python -m diffusion.sweep --tag rerun-check --regime random --variants ext1+2 --seeds 42 --out {OUT}/rerun-check --dataset {DATASET}
check = subprocess.run(["uv", "run", "python", "-m", "diffusion.sweep", "--compare", str(SWEEP), "--regime", "random",
                        "--variants", "ext1+2", "--seeds", "42", "--out", f"{OUT}/rerun-check"], capture_output=True, text=True)
print(check.stdout + check.stderr)
check.check_returncode()    # stops the cell if it does not reproduce (a failing ! command would not)
# 2. the studies, d_model first (M8-2's MAE-vs-latency plot needs it); each command, run again, goes on
!uv run python -m diffusion.ablation --study d_model --tag ablation --out {OUT} --dataset {DATASET}
!uv run python -m diffusion.ablation --study encoder_layers --tag ablation --out {OUT} --dataset {DATASET}
!uv run python -m diffusion.ablation --study steps --tag ablation --out {OUT} --dataset {DATASET}
drive.flush_and_unmount()   # before ending the session yourself
```

The compare runs through `subprocess` rather than `!` because a `!` command that fails lets the next
line run: the studies would start, and the failure would scroll out of sight under a day of training
logs. `--compare` exits with an error when a cell does not reproduce, so `check_returncode()` stops the
cell there, and the studies wait for a decision on retraining the sweep's values.

Every session checks out the one `COMMIT`, #64's merge into `main` (aec24a1), not `main`'s newest:
each study folder's `sweep.json` refuses another commit, and the table refuses studies from two, so a
merge into `main` between sessions (the table's own PR, say) would otherwise split the ablation. Two sessions on two accounts
can run two studies at once, from the same `COMMIT`: the studies share no folder.

Estimated cost on the G4 A100 with TF32, from the sweep's own runs at seeds 42–44
(`results/sweep_manifest.json`): Ext 1+2 trains in 36 minutes in the random regime and Ext 1 in 34
block-aware, 20 validation passes take 14 minutes, and a scoring pass takes 39 minutes a holdout. An
ablation run validates 4 times, not 20; its validation and scoring draws take T denoising steps each,
so they scale with T, and training does not; depths 1 and 3 are costed at depth 2's times. How
`d_model` scales was not timed on the A100. On an Apple M4 Pro, a training step costs 1.4 times one at
`d_model` 64 at 128 and 2.8 times at 256, and a sampler step 1.3 and 2.4 times, so the `d_model` row
assumes those ratios and is rough: the first `d_model` run's epoch and scoring times say.

| | Runs | Hours |
| --- | --- | --- |
| Rerun check (both holdouts, validated every 10) | 1 | 2.1 |
| `d_model` 128 / 256 | 6 | about 15 (8 at 64's speed) |
| `steps` 100 / 200 | 6 | 16 |
| `encoder_layers` 1 / 3 | 12 | 23 |
| **Total** | **25** | **about 57** |

At 8–9 compute units an hour, about 450–510 units.

**How it ran (Nov 30 to Dec 1).** Colab's A100 runtime was unavailable when the ablation was due, so
it ran on RunPod, on the same GPU (`NVIDIA A100-SXM4-80GB`, TF32 on) and from the same `COMMIT`, with
no change to the code: `notebooks/runs/M8-1_Ablation_1.ipynb` is the RunPod version of the cells above.
Three pods, one per study, ran at once and shared one network volume at `/workspace`, which held the
dataset (its SHA-256 checked), the sweep's `ext1+2_random_seed42` for the rerun check, and `OUT`. Each
pod ran its study as a detached job logging to `/workspace/logs`, and
`notebooks/runs/M8-1_Ablation_<study>.ipynb` is each pod's notebook as it ran. The `steps` pod ran the
rerun check first, and it reproduced the sweep's run exactly: the same final weights, training history
and medians on both holdouts, byte for byte. So the sweep's runs stand as each study's third value.

A RunPod container sees the host's 128 CPUs but may use about 15 of them, so torch started 128 threads
and an epoch took 40 s, not Colab's 11. Each job was stopped within its first half hour and restarted
with `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` at 6, which the notebook now sets,
and epochs took 11–13 s. The thread count changes speed, not numbers: the rerun check trained its
first 10 epochs before the cap and the rest after it, resuming from its checkpoint, and still
reproduced the sweep's run byte for byte.

Measured after the cap: `d_model` 10.5 h (the rough 15 above), `steps` 16.0 h with the rerun check,
and `encoder_layers` 21.4 h, so about 48 GPU hours, 22 h from start to finish, at $2.20 an hour a pod.
The runs came back to the Mac as one archive of the volume's study folders and logs, without each
run's `checkpoint.pt` (used only to resume). `results/ablation.json` and `results/ablation.md` were
written there, from `outputs/ablation` and `outputs/sweep`.

**Caveat: the T table.** Two test patients' records hold impossible observed pH readings: 734 and
735 in record 140525 (likely 7.34 and 7.35 with the decimal point lost), and 187 in record 141680,
about 520 and 130 in the model's standardized units. Each record also has one held-out pH entry with a
normal true value (7.33 and 7.46), which the model imputes from context that includes the impossible
readings. Those 2 of the 26,027 scored entries (0.008%) blow up the test MAE of T = 100 at seed 42
(they add 0.19 to its 0.41) and of T = 200 at every seed (they add 1.6, about 12,400 and 57 to its
1.92, 12,396 and 57.07). The likely reason, not proven: the model never saw inputs like these in
training, so its noise prediction for those entries is wrong, and each sampling step multiplies the
current guess by 1/√(1 − β_t), which a wrong prediction fails to cancel. Over the whole chain those
factors multiply to 173 at T = 50 but 7 × 10⁸ at T = 200, since β rises to 0.5 and a longer chain
spends more of its steps at large β. T = 50 imputes impossible values there too (pH 9 to 62), but the
two entries add only 0.0001 to 0.0025 to its MAE. The table's verdicts stay on all patients, as fixed
before any run (PROJECT_PLAN §3.5). Its planned read without the 12 bad-value patients, both records
among them, shows neither T value failing: against T = 50, T = 100 is +0.0118 ± 0.0080 (95% CI
−0.0228 to +0.0464) and T = 200 is +0.0365 ± 0.0095 (95% CI −0.0046 to +0.0776). More steps is
mildly worse by the ±1 SE bar, and neither 95% CI excludes 0.

**The table.** `diffusion/ablation_table.py` sets each value against the sweep's, seed by seed, and
writes `results/ablation.json` (every number, and each ablation run's manifest entry: config, rerun
command, GPU, seconds, weights, gates) and `results/ablation.md` (a table per study). It reads the run
folders, not wandb, since the read without the bad-value patients needs each run's saved median. It
trains and samples nothing, so a Colab CPU runtime is enough: the first cell above (Drive, the
dataset), then a clone of `main`, which holds the table, and `uv sync --locked`:

```text
!uv run python -m diffusion.ablation_table --ablation {OUT} --sweep-dir {SWEEP} --dataset {DATASET}
!uv run python -m diffusion.ablation_table --ablation {OUT} --sweep-dir {SWEEP} --dataset {DATASET} --studies d_model   # one study, done first
```

`--ablation` takes two folders if two accounts ran the studies; the rerun check is read from
`<first folder>/rerun-check`. Each run is set against the sweep's run of its own cell (regime,
variant and seed), so in the encoder-layers study Ext 1+2's depths are read against the sweep's
random-regime Ext 1+2 and Ext 1's against its block-aware Ext 1, and each table row names its
regime. For each study, cell and holdout it gives each value's test MAE at 10% (mean ± SE over seeds
42–44), and for each value but the sweep's the paired Δ against the sweep's value ± SE, its 95% CI
(t at 2 df, ±4.303 SE) and its verdict by M7-2's ±1 SE bar (`headline.verdict`): "no significant
effect" when the bar crosses 0, never dropped. At 3 seeds a contrast with no true effect clears ±1 SE
42% of the time, and nothing corrects for the 12 contrasts. Beside each Δ is the same Δ without the
test patients whose record holds a known bad value, planned before any M8 run (PROJECT_PLAN §3.5), so
a secondary result here: unlike M7-2's post-hoc column, it is labelled SE-separated where it clears
±1 SE, and it changes no verdict. The T table also says how many of each chain's steps sit near pure
noise (8 of 50, 32 of 100, 91 of 200), counted from the reused model's own schedule
(`ablation_table.near_pure_noise`), so the caveat above travels with the numbers. It writes nothing,
and lists every problem, unless:

- every run finished with a consistent folder (`manifest.entry`: final weights, curve, toggles,
  regime, the GPU it trained and was scored on), and each of its study's holdouts was scored the
  frozen way with its median beside it (`sweep.final_scoring`), a median giving exactly its MAE;
- the sweep's runs in `--sweep-dir` are the ones `results/sweep_manifest.json` records (the same
  final weights, the folder started from its commit), so each study's third value is M7-2's runs;
- the ablation's folders share one tag and commit, and the rerun check was trained from that commit
  and reproduces the sweep's `ext1+2_random_seed42` exactly (`sweep.reproduces`): only then do the
  sweep's runs, from its own commit, stand for each study's third value;
- each run's config is the sweep run's at its regime, variant and seed but for the study's setting
  (a sweep config with no encoder-depth key is depth 2), validation aside;
- each run's pairing hashes are the sweep run's but for those its study changes on purpose
  (`ablation_table.MOVES`): every starting weight for `d_model`, Ext 1's encoder's for its depth, and
  none for T. The diffusion hash is of the stream's generator state after each step, and a timestep
  drawn from range(T) takes the generator as far whatever T is, so a T run makes the sweep run's very
  draws (tested: T 10 and 12 hash the same).

Tests (`tests/test_ablation.py`, and additions to `tests/test_build_model.py` and `tests/test_run.py`):

- Each study trains its two values besides the sweep's, and a config whose setting is none of the
  study's values is refused; the `d_model` values are `model.d_model_sweep`.
- Each value trains the plan's cells at seeds 42–44 (Ext 1+2 random, and for the encoder's depth Ext 1
  block-aware too) and scores the plan's holdouts.
- A value's config differs from the sweep's in that one setting and how often it validates, with
  `n_heads` 8 throughout.
- T leaves every starting weight as it was, and the encoder's depth all but that encoder's own. T
  keeps upstream's schedule, and the share of its steps near pure noise is the one stated above,
  counted from the model's own schedule.
- Training a study writes each value's runs into a folder of its own, each trained in its regime and
  validated on that regime's holdout, with the value and the validation interval in each saved
  config, an encoder of that depth in each `model.pt`, both scorings, and its study and value among
  its wandb tags. The command line passes its config, dataset and folder on, and trains nothing off
  the paired GPU.
- The encoder's depth comes from `model.mask_encoder_layers`, and a config saved before it builds
  exactly what it trained with.
- How often a run validates leaves its training history, final weights and pairing hashes unchanged.

Tests of the table (`tests/test_ablation_table.py`), on real tiny runs (the sweep's Ext 1+2 in the
random regime and Ext 1 block-aware, the encoder-layers study and the rerun check, at seeds 42–44):

- Each Δ is the value's scored MAE minus the sweep's run of its own cell, seed by seed, with its
  mean, SE and verdict; the encoder's depth on Ext 1+2 random and Ext 1 block-aware.
- The read without the bad-value patients, recomputed with numpy from the saved medians, and
  labelled SE-separated or "no significant effect" in the table.
- The sweep's runs from a commit of their own, with configs saved before the depth key; a T study
  scored on the random holdout alone, against those configs, whose table counts the steps near pure
  noise; those counts are the reused model's, 8 of 50, 32 of 100 and 91 of 200.
- Each study changes exactly the pairing hashes `MOVES` names, in both regimes: trained at two widths
  and two Ts too.
- Refused: an unpaired run, another learning rate, a depth run trained in the other regime, another
  GPU, a run not finished, a value not trained, a scoring done another way, a median that was not
  scored, a sweep folder holding other weights than its manifest (random or block-aware) or started
  from another commit, a study folder without its `sweep.json` or from another commit, and a rerun
  check missing, from another commit, or not reproducing; and no refusal blames the rerun check for
  another's problem.
- The command line writes the record and its tables, each row naming its regime.

Thirteen deliberately broken versions of `diffusion/ablation_table.py` each failed a test before the
review of #65, and the breaks it added (each cell read in the random regime, the manifest read in the
random regime, the second read's label dropped or inverted, the steps near pure noise not counted)
each fail one too.


## Inference latency (M8-2)

How long each setting takes to impute a patient, against its test MAE: the runtime result PROJECT_PLAN
§7 leads with. `diffusion/latency.py` times one batch of the frozen scoring pass (`EvalSampler`: 16
test patients, 100 draws of T denoising steps each, deterministic kernels, `protocol.tf32`) for 8
settings: the four variants at the sweep's setting (d_model 64, T 50), and Ext 1+2 at d_model 128 and
256 and at T 100 and 200, M8-1's studies. Encoder depth is left out: the encoders run once per batch,
not once per step, and depths 1 and 3 scored in the same time.

```text
uv run python -m diffusion.latency measure       # on the GPU, about 1.5 h on an A100: results/latency.json
uv run python -m diffusion.latency table         # results/latency.md, joined with the MAE records
uv run --group plots python -m diffusion.latency_plot    # results/latency.png and .pdf
```

**The protocol.** All 8 settings are timed in one session on one machine: the same GPU model ran the
same pass at different speeds on two machines (d_model 64: 2,343 s on Colab's G4, about 1,815 s on
RunPod), so recorded pass times from different sessions are not compared. The device is synchronized
before each clock reading, so the clock stops when the GPU has finished, not when the work was queued.
One untrained warm-up round comes first, its seconds kept apart, then 10 timed rounds, each running
every setting once in an order shuffled per round (`--order-seed`), so a slow drift falls on every
setting alike. Each setting's median batch is reported, with its interquartile range, as seconds per
patient (the batch's seconds over its 16 patients). torch's CPU threads are capped (`--max-threads`,
16): on RunPod set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 6, as M8-1 did.
The record is written after every round, `complete` false until the last.

**Untrained weights.** Each model is built from its config at seed 42 and never trained. How long a
pass takes depends on the model's shape, the operations it runs and their sizes, not on its weights'
values, so no run folder is needed. The table checks it: it sets each measured time beside the
ablation's recorded scoring passes of the trained models on RunPod's A100, which should agree to within
a few percent when measured on the same kind of machine.

**MAE.** Test MAE at 10% on the random holdout, mean ± SE over seeds 42–44 for every point (the
ablation's seeds, so Ext 1+2 at d_model 64 has one value, the sweep's runs at those seeds): the
variants from `results/sweep.json`, d_model from `results/ablation.json`. The T points use the MAE
without the 12 test patients with a known bad value, all three, since two impossible pH readings blow up
T 100's and T 200's MAE over all patients ([Caveat: the T table](#the-ablation-m8-1)). The figure's two
panels share the time axis, from 0, and have one MAE axis each.

**The result** ([`results/latency_interpretation.md`](../results/latency_interpretation.md)): on RunPod's
A100, a patient takes about 2.3 s at 100 draws. The extensions add 0.3% to that (43% to training).
d_model 128 lowers Ext 1+2's MAE by 0.0048 (95% CI excludes 0) for 1.43 times the time; 256 costs 2.44
times and does no better; T 100 and 200 cost 2 and 4 times and do worse.

Tests (`tests/test_latency.py`): each setting's config changes only its variant, d_model and T; every
round runs every setting once in a seeded order; the clock is read only once the device has finished; a
summary worked out by hand; too many CPU threads refused before anything runs; a quick CPU run (one draw,
two patients) written after each round, with Ext 1's and Ext 2's encoders adding their 106,305 and 1,121
weights and twice the steps taking about twice the time; each row's MAE and read against the records
(base recomputed with numpy, Ext 1+2 at d_model 64 the same from the sweep's and the ablation's records);
the cross-check and × base; an unfinished record refused; the table and the figure; and measuring
refused off the GPU and over an existing record. Fourteen deliberately broken versions each fail a test.


## Reconstructed trajectories (M7-3)

Five test patients by HR, serum sodium and GCS, imputed by Ext 1+2 (PROJECT_PLAN §3.5: the lowest
mean test MAE, not separated from base) against mean imputation and forward fill, on the frozen 10%
random holdout. The figure is
[`results/trajectories/trajectories.png`](../results/trajectories/trajectories.png) (and `.pdf`). The
written read, for the final report, is
[`results/trajectories/observations.md`](../results/trajectories/observations.md).

The sweep's weights are not in Git or wandb. Copy the variant's five run folders from Drive
([public folder](https://drive.google.com/drive/folders/1drqrzDKaIkcKDWo9oWxELwfxQbr6oOYa?usp=drive_link);
`MyDrive/msml612/sweep` for the team) to `outputs/sweep`, keeping their names, then run the steps:

```text
uv run python -m diffusion.trajectories                       # results/trajectories/trajectories.npz and .json
uv run --group plots python -m diffusion.trajectories_plot    # results/trajectories/trajectories.png and .pdf
uv run python -m diffusion.trajectories --draw-check          # results/trajectories/draw_check.json
```

- **`diffusion.trajectories`** checks every seed's `model.pt` against its SHA-256 in
  `results/sweep_manifest.json`, and refuses to go on if one is missing or differs.
  - **Patients:** chosen by a fixed rule: among the test patients with at least one held-out value
    and at least two visible values in each variable (137 of 800), five evenly spaced in the test
    split's order.
  - **Draws:** 100 draws for those five from one seed's weights (`--seed 42`), with the frozen sampling
    seed. Each seed's protocol median (`median_test_random_0.1.npy`) is kept beside them.
  - **Test-split MAE:** per variable in clinical units over all 800 patients, for each seed, the two
    baselines, and linear interpolation between the visible values. Interpolation is not a protocol
    baseline and is not plotted: it is the simplest guess that reads both sides of a gap.
  - **Curves:** every curve keeps the visible values and takes the model's draws only in between. The
    sampler's output at a visible value is never scored and is not an imputation: there, it is off by
    hundreds to thousands of units.
  - **Variant:** `--variant` (default `ext1+2`, §3.5's pick) names the variant.
- **`diffusion.trajectories --draw-check`** writes `results/trajectories/draw_check.json` and leaves
  the five patients' data alone. It draws for all 137 eligible patients and records how many held-out
  values the 5–95% band covers, and how far the draws move over 1 to 12 hours against how far the
  charted values really move. It took about 31 minutes on an M4 Pro.
- **`diffusion.trajectories_plot`** needs only numpy and matplotlib, which the optional `plots`
  dependency group installs (`uv run --group plots ...`). Visible values are filled dots and held-out
  values open rings. The diffusion median is solid blue, with its 5–95% band and three single draws.
  Forward fill is orange steps, and mean imputation dashed aqua. Each method has a line style of its
  own as well as a colour.

Tests (`tests/test_trajectories.py`): weights that differ from the manifest's, or are missing,
refused; the patient rule, linear interpolation, band coverage, lag changes and draw correlation
worked out by hand; z-scores undone; and, on fake patients charted every hour, tiny ext1+2 runs at
two seeds through every step. They recompute each curve, panel score, test score and band count
independently, and check that the draws come from the chosen seed's weights with the frozen noise.
The figure test checks which data each curve and marker draws, and is skipped where matplotlib is
missing (`uv run --group plots pytest` includes it).


## Per-variable analysis (M9-2)

Each of the 35 variables' test MAE at 10% (random holdout, random regime, seeds 42–46), for the best
variant (Ext 1+2, "lowest mean test MAE, not separated from base") against base, and Ext 2's effect, alone
and beside Ext 1. The table is [`results/per_variable.md`](../results/per_variable.md) (generated, with
`results/per_variable.json`). The written read, for the report and slides, is
[`results/per_variable_interpretation.md`](../results/per_variable_interpretation.md). The figures are
`results/per_variable_deltas.png` and `results/per_variable_autocorrelation.png` (and `.pdf`).

```text
uv run python -m diffusion.per_variable                       # results/per_variable.json and .md
uv run --group plots python -m diffusion.per_variable_plot    # the two figures
```

It reads each run's per-variable MAE from `results/sweep.json`, so it needs no weights. The paired Δ,
its SE, its 95% CI and the ±1 SE verdict are `diffusion.headline`'s.

- **Ranking:** the top and bottom 5 are ranked by relative Δ, the Δ over the reference variant's MAE
  for that variable. Each comes with its SE and its number of held-out values; fewer than 30 is
  flagged ‡.
- **Untrusted variables:** pH, Temp, PaCO2 and PaO2 are flagged † everywhere ([Dataset](../README.md#dataset)) and
  left out of the hypothesis test.
- **Chance:** the record counts how many variables separate against the about 13 of 35 that would by
  chance, and nothing corrects for the 35 comparisons. Whether the separated ones split unevenly
  between gains and harms is tested by flipping the sign of whole seeds' Δs, over all 32 patterns
  (exploratory, chosen after the rankings were seen). Every variable's Δ comes from the same 5 pairs of
  runs, so the variables are not independent, and a binomial test over them would overstate the
  evidence. Flipping every seed swaps gains and harms, so 5 seeds cannot give p below 2/32 = 0.0625.
- **Autocorrelation:** the correlation of a variable's standardized values one hour apart, over the
  training split's pairs of consecutive hours both observed, with the known bad values left out. It is
  given only where there are at least 1,000 such pairs: the vitals and blood gases. A correlation over
  successive values at any gap would rank the slow labs highest (BUN, Creatinine ≈ 0.97), because their
  variance is mostly between patients. The hourly correlation still counts some of that (a patient whose
  HR sits high all stay gives high pairs), so a within-patient version, with each patient's mean over its
  observed values removed first, is kept beside it as a robustness check (HR 0.89 pooled, 0.67 within).
- **The hypothesis** (PROJECT_PLAN §4.2) is checked on HR and SysABP, and by Spearman's ρ between
  autocorrelation and Ext 2's relative Δ over the 11 trusted variables that have one, with a
  permutation p-value, for both versions of the autocorrelation.
- **Post-hoc column:** with `--sweep-dir` holding every random-regime run's
  `median_test_random_0.1.npy`, each Δ is shown again without the 12 test patients whose record holds a
  known bad value. `--skip-post-hoc` leaves that column out.

What it found:

- **Ext 1+2 − base:** 12 variables separate as gains and 3 as harms, against about 13 of 35 by chance.
  The split leans toward gains, but not beyond what 5 seeds can show: the seed sign-flip test gives
  p = 0.0625, the smallest 5 seeds can give (exploratory). Its 95% CI excludes 0 on 4 variables, all
  gains (PaO2†, SysABP, NISysABP, Creatinine), against about 2 by chance.
- **The top and bottom 5** are mostly sparse labs with few held-out values, the noisiest MAEs; half of
  the ten do not separate.
- **Ext 2 does not help more where autocorrelation is high.** It harms HR by 0.3%, does nothing to
  SysABP, and ρ = +0.22 (p = 0.52), the wrong direction; the same with each patient's mean removed.
- **84% of Ext 2's pooled harm is pH†**, and all of pH†'s comes from two held-out entries in records
  with a visible impossible pH, 3 and 30 hours away: the same two the gate check found and that blow up
  the ablation's T = 100 and 200 reads. Without the 12 patients (post-hoc), Ext 2's pH Δ falls from
  +0.1526 to +0.0010, and no other variable's Δ, for either contrast, moves by more than 0.0064.

Tests (`tests/test_per_variable.py`): ranks, Spearman's ρ (two-sided) and the seed sign-flip test by
hand; autocorrelation only one hour apart and only with enough pairs, the within-patient version
removing each patient's level, and Set A's values for HR, SysABP, pH, Temp and the labs (pH's and
Temp's only with the bad values left out); Set A's held-out counts; on a fake store, every variable's
contrasts, the rankings, the tally and its CI count, the flags, the hypothesis's variables and both ρs
(the untrusted left out, with the pair threshold lowered so they have an autocorrelation to leave out),
the density check's input and the markdown's bold; the committed record against the committed store; the
post-hoc cut leaving out exactly the patients with a bad value, refusing a missing median or another
scoring's, and giving no Δ (not NaN) where every held-out value was left out; and the figures, where
matplotlib is installed.


## The final results table (M9-1)

The table the report and slides cite: [`results/final.md`](../results/final.md) (generated, with
`results/final.json`). It is M7-2's headline table with each variant's best config from the ablation
and each variant's inference time from M8-2, under a one-paragraph summary of every verdict.

```text
uv run python -m diffusion.final_table      # results/final.json and results/final.md
```

It reads `results/headline.json`, `results/ablation.json` and `results/latency.json`, so it needs no run
folders, but it checks them first. The headline record must be the one `diffusion.headline` rebuilds
from `results/sweep.json`. Each ablation study's sweep value must be the sweep's own runs, with the same
read without the bad-value patients as the headline's. The latency record must be complete and timed on
the sweep's GPU, with TF32 as the protocol sets it and the scoring's 100 draws at batch 16.
`final.json` records the SHA-256 of all four files.

- **The summary** leads with the verdict: no extension separates from base as a gain, and of the 10
  contrasts against base, 4 are SE-separated, all harms, none with a 95% CI that excludes 0. It gives
  each confirmatory and primary Δ with the largest gain its CI allows, what the post-hoc read without
  the 12 bad-value patients keeps, the exploratory interaction with its own post-hoc read (6 of 6
  contrasts separated over all patients, 1 without the 12, so it is not asserted), the gates, and the
  best config with its inference time.
- **The paired table stays at the sweep's config** (d_model 64, T 50, 2 encoder layers). That is the only
  config all four variants were trained at, so every Δ and verdict is M7-2's.
- **Best config** (settled at the M9-1 review, PROJECT_PLAN §3.5). A study's value replaces the sweep's
  only if it is better with a 95% CI that excludes 0 on every holdout it was scored on. That bar is
  stricter than the ±1 SE verdict rule because it picks one value out of several at 3 seeds, where a
  value with no true effect looks better by 1 SE about one time in five. Of the values that pass, the
  cheapest stays unless a costlier one is better than it by the same bar, paired over the same seeds.
  Two settings that each pass alone were never trained together, so they are refused rather than
  combined. A variant the ablation didn't train keeps the sweep's config. The table lists every contrast
  the rule read, each with its planned read without the 12 beside it, and notes that T's reads over all
  patients are blown up by the two pH entries ([Caveat: the T table](#the-ablation-m8-1)).
- **The result:** only Ext 1+2 moves, to d_model 128 (−0.0048 ± 0.0010 against 64, 95% CI −0.0091 to
  −0.0005). d_model 256 passes too, but 256 − 128 is +0.0010 ± 0.0009, so the cheaper 128 stays. The row
  comes from the ablation's runs at seeds 42–44 and is paired only with Ext 1+2 at 64 on the same seeds.
  It was scored on the random holdout alone, so its block column reads "not scored". **Base was never
  trained at d_model 128, so this gain comes from the wider model and says nothing about the
  extensions.**
- **Without the bad-value patients:** post-hoc for the sweep's contrasts (M7-2), planned for the
  ablation's (M8-1), as PROJECT_PLAN §3.5 says.
- **Inference time** (M8-2's seconds per patient at 100 draws): the extensions add at most 0.3% to
  base's 2.266 s, and the best config, at 3.241 s, takes 1.43 times as long as Ext 1+2 at d_model 64.

Tests (`tests/test_final_table.py`): the committed record and table against their sources; Ext 1+2
moving to d_model 128 and no other cell moving (Ext 1 block-aware's depths are worse than 2 on some
holdout and pass on none); a costlier value replacing the cheapest only when it beats it on every
holdout; a value better by 1 SE but with a CI that includes 0 staying put; a value better on one
holdout but not the other staying put; two moved settings refused; a headline, ablation or latency
record that is not of the store or the runs' scoring refused; the inference rows; and the summary's
counts and caveats, a gain included.


## The conformal gate (M8-3)

PROJECT_PLAN §4.3 attempts the conformal stretch only if the combined model is stable with test MAE
≤ ~0.24 @10% by the end of Week 8. **Decided Nov 26, all three agreeing: go.** Ext 1+2's test MAE @10%
in the sweep is 0.2186 ± 0.0005 over seeds 42–46, every seed under 0.24 (largest 0.2200), and all
five runs trained the full 200 epochs and passed their 500-step health checks.
[`results/conformal_gate.md`](../results/conformal_gate.md) records the evidence and the Week-9 plan for
`M9-3`: K = 50 draws from Ext 1+2's final weights, studentized scores aggregated per patient, a
patient-level calibration/test split, 90% intervals, started after `M8-2`'s plot.


## Conformal intervals (M9-3)

PROJECT_PLAN §4.3's stretch, run after the gate: 90% intervals around Ext 1+2's posterior, post hoc from
each run's final weights, with no retraining. The table is [`results/conformal.md`](../results/conformal.md)
(generated, with `results/conformal.json`). It covers Ext 1+2 at d_model 64 (the sweep's seeds 42–46) and
at d_model 128, the best config (the ablation's seeds 42–44), on both frozen holdouts.

```text
# 1. the posterior, on a GPU: 50 draws per test patient, about 15 min per holdout at d_model 64 and 22 min
#    at d_model 128 (4.7 h for all 16 on the A100); seed 42 keeps its draws (270 MB a holdout)
uv run python -m diffusion.posterior outputs/sweep/ext1+2_random_seed42
uv run python -m diffusion.posterior --no-draws outputs/sweep/ext1+2_random_seed4{3,4,5,6} \
    outputs/ablation/d_model_128/ext1+2_random_seed4{2,3,4}
# 2. the intervals, about 30 s on any machine: results/conformal.json and results/conformal.md
uv run python -m diffusion.conformal outputs/sweep/ext1+2_random_seed4{2,3,4,5,6} \
    outputs/ablation/d_model_128/ext1+2_random_seed4{2,3,4}
```

- **The posterior** (`diffusion.posterior`). Each test patient's 50 draws come from the run's final
  `model.pt` by the frozen sampler (seed 2021, batch 16), given only the holdout's visible values. It saves
  each position's mean mu and spread sigma (SD, ddof 1), in standardized units, as
  `posterior_test_<holdout>_0.1.npz`, with a record of the weights' SHA-256 and the MAE of the 50-draw
  median. That MAE is 0.0008–0.0016 above the run's 100-draw score on the random holdout and 0.0034–0.0043
  above on block (d_model 64 alone: the ablation scored its d_model 128 runs on random only), every time
  above: a median of fewer draws is noisier.
- **The score** (`eval.conformal`). Each held-out value scores s = |x - mu| / (sigma + eps), with eps = 1e-6
  only guarding a zero spread. A patient's score is the 90% rule, the ⌈0.9 m⌉-th smallest of its m
  held-out scores, so a patient is covered when at least 90% of its held-out values are inside. The max
  (every value inside) is reported beside it.
- **The split is by patient.** The 799 test patients with a held-out value (one of the 800 has none, a rule
  read off the masks) are split 400 calibrating and 399 test, 1,000 times from `SPLIT_SEED` 7070. qhat is
  the ⌈401 × 0.9⌉ = 361st smallest calibrating patient's score, and the interval is mu ± qhat (sigma + eps).
  The test patients were assigned to the test split at random, so they are exchangeable, and over random
  splits patient coverage averages 361/401 = 90.02%.
- **The interval carries eps, unlike §4.3's mu ± qhat sigma**, so a value is inside exactly when its score
  is at most qhat. With qhat sigma alone, a value scoring just under qhat could fall outside.
- **Reported:** patient coverage (the guarantee); position coverage, the share of held-out values inside
  (a secondary check, not the guarantee); the mean width; coverage by missingness quartile, with the cuts
  fixed on the masks (78.2%, 80.2% and 82.3% missing); 2 × the RMSE of mu, §6's width target, over all
  test patients and without the 12 whose record holds a known bad value (§3.5's second read, as in M7-2);
  and a reference with the plain score |x - mu|, the same recipe and splits with every value the same
  width, which shows what the posterior's spread buys (added Dec 8, after a 32-patient preview and before
  these results).

Mean ± SE over seeds of each run's mean over its 1,000 splits, standardized units:

| Ext 1+2 | Patient coverage | Position coverage | Width | Plain width | 2 × RMSE, all / without bad values |
| --- | --- | --- | --- | --- | --- |
| d_model 64, random | 89.9% | 95.6% | 1.380 ± 0.008 | 1.774 ± 0.016 | 1.059 ± 0.045 / 0.941 ± 0.012 |
| d_model 64, block | 90.0% | 96.1% | 2.273 ± 0.007 | 2.584 ± 0.007 | 6.587 ± 0.006 / 1.235 ± 0.019 |
| d_model 128, random | 89.9% | 95.5% | 1.334 ± 0.015 | 1.775 ± 0.014 | 1.212 ± 0.140 / 0.914 ± 0.005 |
| d_model 128, block | 90.0% | 96.1% | 2.256 ± 0.016 | 2.554 ± 0.024 | 6.625 ± 0.028 / 1.228 ± 0.021 |

- **Coverage (target ≥ 90%, patient level): met, within Monte Carlo error.** Every run's mean is
  89.90–90.07%, within 2 times the Monte Carlo error of 1,000 splits (about 0.065 points) of the 90.02%
  the method gives. All eight random-holdout means sit just below it because every run uses the same
  1,000 splits of the same patients, so their errors move together. One split's coverage varies more,
  86.0–93.5% at the widest between the 5th and 95th percentiles, from only 399 test patients. Covering
  every held-out value (the max), calibrated on its own, gives 89.8–90.0%.
- **Width (target: narrower than 2 × RMSE): not met on the random holdout**, 1.380 against 1.059 (0.941
  without the bad values). **On block it is met over all patients, 2.273 against 6.587, but only through
  the 12 bad-value patients**, whose few wild values make the RMSE five times what it is without them
  (1.235, which the width exceeds 1.8 times). As with M9-1's interaction, a result that rests on those 12
  is not asserted. One random-holdout run meets it on paper the same way: d_model 128 seed 43, whose RMSE
  the bad values raise by more than half (2 × RMSE 1.457, 0.924 without). The target uses the RMSE of mu,
  the interval's centre. Against the RMSE the headline reports, the 100-draw median's, every verdict is the
  same, and that run no longer meets it on paper (1.360 against 2 × RMSE 1.049). For scale, a
  constant-width interval holding 90% of normally distributed errors is 3.29 RMSE wide, 1.6 times the
  target.
- **Adaptive by uncertainty: yes.** The width follows sigma, and at the same coverage it is 22% narrower
  than the plain reference on random and 12% on block (25% and 12% at d_model 128). Studentizing also
  evens out coverage across the missingness quartiles (d_model 64, studentized / plain):

  | Holdout | Q1 (least missing) | Q2 | Q3 | Q4 (most missing) |
  | --- | --- | --- | --- | --- |
  | random | 88.7% / 93.8% | 92.1% / 91.1% | 93.6% / 94.0% | 85.4% / 81.1% |
  | block | 88.0% / 94.7% | 91.1% / 89.2% | 90.4% / 90.9% | 90.5% / 85.5% |

  On block every quartile is 88.0–91.1%; on random the most-missing quartile is still at 85.4%. Each
  quartile holds about 200 patients, so each of these coverages carries about ±2 points of error from
  which patients fell in it (SE √(c (1 − c) / 200)). Neither the 1,000 splits nor the seeds shrink that,
  since they all reuse the same patients. Overall coverage has no such error: over random splits it
  averages 361/401 whatever the patients. So on random the most-missing quartile is about 2 SE under 90%
  (and Q3 about 2 SE over), every block quartile is within 1 SE of it, and the plain score's most-missing
  quartile, 81.1%, is about 3 SE under.
- **d_model 128 against 64:** about the same width, 1.334 against 1.380 on random and 2.256 against 2.273
  on block.

Tests (`tests/test_conformal.py`, `tests/test_posterior.py`, 48 in all): the score, its eps and its float64
precision; the 90% rule and the max against a brute force; qhat against numpy's inverted-CDF quantile, and
infinite when too few patients calibrate; a six-patient example of coverage and width worked by hand;
coverage averaging k/(n+1) on exchangeable patients; the missingness quartiles by hand, and in a run each
quartile's coverage and the cuts against an independent per-split count, for both scores; the summary's
percentiles as split values, an infinite cutoff kept infinite; the splits seeded, disjoint by patient and
covering every scored patient (the patient-level split check); each run scored on its own holdout's
targets without the empty patient; the read without the bad-value patients; posterior files from other
weights, another holdout, or another sampler or draw count refused; the report; and the posterior pass
(the mean and sample SD of the draws, checked against an independent pass with the real sampler; only the
holdout's visible values given to the model; identical files when drawn twice; an unfinished run or other
weights refused; a holdout already drawn skipped). Deliberately broken versions each fail a test.


## Uncertainty fan plots (M10-1)

The figure is [`results/fan_plots/fan_plots.png`](../results/fan_plots/fan_plots.png) (and `.pdf`), with
its record [`fan_plots.json`](../results/fan_plots/fan_plots.json). It shows the same five test patients and
three variables as [Reconstructed trajectories](#reconstructed-trajectories-m7-3) (HR, serum sodium and
GCS), so the two figures can be read side by side, from Ext 1+2 at d_model 64, seed 42: the run whose 50
posterior draws M9-3's sampling pass kept (`draws_test_random_0.1.npy`). Each panel, in clinical units,
shows the visible values (filled dots), the held-out values (open rings), 20 of the draws, the posterior
mean, and [M9-3's 90% conformal band](#conformal-intervals-m9-3), mu ± qhat (sigma + eps) at every hidden hour, pinched to the value at
every visible one.

The band's qhat is M9-3's patient-level cutoff (the 90% rule, `eval.conformal`), calibrated on every
scored test patient except the five plotted. So each plotted patient is a new patient to its own band,
as the guarantee asks. The record gives qhat, how many patients calibrated it, how many of the plotted
held-out values fall inside, and whether each patient is covered as the guarantee counts it (at least 90%
of its held-out values over all 35 variables, not just the three shown).

On the run plotted, qhat is 2.311, calibrated on the other 794 scored test patients. Of the plotted
held-out values, 21 of HR's 22, all 5 of sodium's and 14 of GCS's 16 fall inside the band, and all five
patients are covered. The three outside are patient 137542's HR of 78 at hour 14 (band 56.8 to 76.1) and
patient 140743's GCS of 10 at hours 12 and 32 (bands topping out at 9.6).

The band is drawn at every hour the model was not shown a value, including hours where the variable was
never recorded. Only recorded values hidden by the holdout are scored, and the guarantee covers only
those. A never-recorded hour has no true value to check, and its gap is real missingness, which need
not behave like the holdout's random hiding (PROJECT_PLAN §8, Limitations). So the band there shows the
model's spread, with no coverage claim.

```text
uv run --group plots python -m diffusion.fan_plot     # results/fan_plots/fan_plots.png, .pdf and .json
uv run --group plots python -m diffusion.fan_plot --report   # fan_plots_report.*: the final report's Figure 5
```

It needs the run folder `outputs/sweep/ext1+2_random_seed42` with M9-3's posterior files and draws in it
(`diffusion.posterior`), checked as `diffusion.conformal` checks them, and the draws checked against the
posterior mean they were averaged into. `--holdout block` draws the block holdout's version
(`fan_plots_block.*`, added with M10-3): qhat 2.562 from the other 794, and all 34 plotted held-out
values inside (HR 22 of 22, Na 1 of 1, GCS 11 of 11). The live demo
(`notebooks/M10-3_Live_Demo.ipynb`) takes that qhat for its conformal band, since its hidden block has
the block holdout's shape.
`--report` (M10-2) draws three of the five patients (137542, 139841, 140743) at the final report's print
size, with the same band, still calibrated without all five, so each panel is the full figure's. Its
record, `fan_plots_report.json`, counts 25 of their 28 held-out values inside (HR 11 of 12, Na 3 of 3,
GCS 11 of 13); the three outside are the three listed above. `tests/test_fan_plot.py` checks that a
subset keeps each patient's band and recounts its record, and that the report's version is drawn at
its print size.
