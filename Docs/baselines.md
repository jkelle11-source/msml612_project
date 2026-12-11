# Baselines

## Baselines

Mean imputation and forward fill (`eval/baselines.py`) are the floor every model we train must beat
(PROJECT_PLAN §6). Both are scored like any model, on the frozen holdouts' held-out values
(`EvalMasker`'s random holdout and `BlockEvalMasker`'s block holdout), in standardized units. Import them
from `eval.baselines`: the `eval` package leaves that module unimported, so `python -m eval.baselines`
runs it only once.

- `mean_imputation(values)` guesses each variable's training-split mean, which is 0 in standardized
  units, everywhere. It never looks at the patient.
- `forward_fill(values, cond_mask)` carries each variable's last visible value forward. It reads only
  boxes where `cond_mask == 1`, so held-out values can't leak in. The hours before a variable's first
  visible value take that first value (backward fill); filling them with the training mean instead
  scores worse (MAE 0.460 on val and 0.470 on test at 10%). A variable the patient never shows gets 0.

MAE and RMSE in standardized units; val has 400 patients and test 800:

| Holdout | Split | Mean imp. MAE | Mean imp. RMSE | Forward fill MAE | Forward fill RMSE |
| --- | --- | --- | --- | --- | --- |
| Random 10% (headline) | val | 0.6956 | 0.9537 | 0.4366 | 0.7409 |
| Random 10% (headline) | test | 0.7053 | 0.9906 | 0.4487 | 3.3251 * |
| Random 50% | val | 0.7003 | 0.9651 | 0.4844 | 0.8197 |
| Random 50% | test | 0.7132 | 2.2870 * | 0.4881 | 2.6419 * |
| Random 90% | val | 0.7000 | 0.9641 | 0.5923 | 0.9084 |
| Random 90% | test | 0.7108 | 2.1178 * | 0.5908 | 2.0913 * |
| Block 10% | val | 0.6895 | 0.9530 | 0.4749 | 0.8105 |
| Block 10% | test | 0.7338 † | 3.3892 † | 0.4786 † | 3.3191 † |

\* Inflated by the [known bad values](../README.md#dataset). On the random holdout at 10% none of them is
scored, but a pH of 735 is visible in one test patient and forward fill carries it into a scored pH
value. That one error is 521.5 standardized units; without it, forward fill's test RMSE would be 0.7798
instead of 3.3251 and its MAE 0.4287 instead of 0.4487. At 50% and 90% some bad values are scored
themselves (11 and 14 on test, 3 and 4 on val), which inflates both baselines' test RMSE.

† Inflated by the known bad values, MAE as well as RMSE. On the block holdout four of them are test
targets themselves: a pH of 733, a pH of 1, a Temp of 0 and a PaO2 of 7.47. The pH of 733 dominates: it
is about 520 standardized units from any plausible pH, so every model misses it by about that much, which
adds about 0.02 to every model's block test MAE. Differences between models barely change, but block
test RMSE is mostly that one value. Without it, mean imputation's test MAE and RMSE would be 0.7139 and
1.0477, and forward fill's 0.4587 and 0.7910. No bad value is a block val target.

Forward fill's 10% validation MAE, 0.437, is the bar a CSDI run's tracked validation MAE is compared
with; its block validation MAE, 0.475, is the bar for runs validated on the block holdout (the block-aware
regime). Forward fill does worse on blocks because a whole 3-hour window of every feature is hidden at
once, so the value it carries in is older. The 50% and 90% rows are CSDI's robustness rates, each its own
frozen holdout, and the block rows hide the same number of values per patient as the random 10% rows
([Frozen protocol constants](../README.md#frozen-protocol-constants)).

The same numbers are recorded, unrounded, in [`results/baselines.json`](../results/baselines.json), keyed
`random` → `fractions` → `"0.1"` / `"0.5"` / `"0.9"` → `val` / `test`, and `block` → `fractions` → `"0.1"`
→ `val` / `test`, each holdout's frozen seed beside its fractions. To regenerate the file, run from the
repo root:

```text
uv run python -m eval.baselines
```

`tests/test_baselines.py` fails when the recorded file no longer matches a fresh run. Add
`--wandb online` to also log each baseline as a wandb run (job type `baseline`), with its scores as the
summary under `<holdout>/<fraction>/<split>/<metric>` (e.g. `random/0.1/test/mae`), plus `val/mae` and
`val/rmse` for the random 10% val split, the key CSDI runs track.

`score_holdout` and `baseline_results` take an optional `guessers` dict, `name → guess(values,
cond_mask)`, defaulting to the two baselines. Any model scored through them gets exactly this layout and
these holdouts; the learned baseline below is.

### Learned baseline: BRITS

[`models/brits.py`](../models/brits.py) implements BRITS (Cao et al. 2018) in plain PyTorch, matching the
original code ([caow13/BRITS](https://github.com/caow13/BRITS)) where it differs from the paper, because
CSDI's published BRITS numbers come from that code. There are three differences:

- the original code has no sigmoid on the mixing weight β, where the paper's eq. 8 has one;
- the imputation loss is summed over the 48 hours and weighted 0.3, its README's recommended
  `impute_weight`;
- the decay layers are initialized in ±1/√outputs.

The one place we follow the paper instead is the time gaps. The original's `input_process.py` gives each
hour the paper's gap for the hour after it, and gives the backward direction the forward direction's
gaps, because it reverses the masks twice: a known bug,
[caow13/BRITS#12](https://github.com/caow13/BRITS/issues/12). We use the paper's eq. 2 in both directions.
It changes little: retrained with the original's gaps, bug included, seed 42 scores 0.2708 instead of
0.2670 on the random 10% test targets, 0.4182 instead of 0.4326 at 50%, and 0.4676 instead of 0.4744 on
the block holdout. The original also trains a mortality classifier alongside, which needs PhysioNet's
outcome labels; ours is imputation only.

**How it works.** Each direction reads a patient's 48 hours with an LSTM and, at every hour, guesses
every variable before reading it: from its memory, decayed by how long ago each variable was last seen,
and from the other variables at that hour (a feature regression that never sees the variable itself),
mixed by learned weights. The two directions' guesses are averaged, with a consistency loss between them.

**What it sees.** Training patients: their full mask. The loss is on visible values only, and each is
guessed before it's read, so copying is impossible. Val and test patients: only `values` where the
holdout's `cond_mask` is 1; held-out boxes are zeroed before the model runs. The time gaps it decays by
are computed from that same mask. The dataset's `delta_obs` is never used, because it comes from the full
mask and would tell the model when the held-out values were measured.

**Training.**

- **Settings:** hidden size 64, Adam at 1e-3 and consistency weight 0.1, as in the original code. Batch
  64 is from its README's example; its code's default is 32. It trains on the CPU, which is about twice
  as fast as MPS for its small sequential steps.
- **Which weights are kept:** after every epoch the val split's random 10% targets are scored, and the
  weights with the lowest val MAE are kept. Training stops after 20 epochs without improvement, with the
  original's 1000 epochs as the cap. The test split never chooses anything. BRITS is the one model picked
  this way; CSDI runs keep their final weights (PROJECT_PLAN §3.1).
- **Why not the original's rule** (the last weights after 1000 epochs): it overfits on our split. On seed
  42, val MAE is lowest at epoch 321 (0.2715) and climbs to 0.2905 by epoch 999. Test MAE at random 10%
  rises from 0.2670 to 0.2984, above the published 0.284, and block test MAE from 0.4744 to 0.5013, worse
  than forward fill's 0.4786. The original trains on every patient, with the held-out values removed,
  and scores those same patients; we train on the training split and score unseen test patients, as
  CSDI does.
- **What that means for the table below:** the val rows are the numbers the weights were picked on, so
  they flatter BRITS a little; the test rows don't. The block rows use weights picked on the random
  holdout.
- **The 50% and 90% rows:** the original code removes the held-out values from its training inputs too,
  so run at 50% or 90% it trains at that rate. Ours trains once, on all of each training patient's
  values, and that one model is scored at all three rates.
- **Seeds:** 42–46, one model each, reproducible bit for bit.

To train, score and record all five, run from the repo root:

```text
uv run python -m models.brits --seeds 42 43 44 45 46
```

On an Apple M-series CPU a seed takes 5–10 minutes (best epochs 147–321). Each seed is a wandb run,
`brits_seed<seed>` (job type `baseline`), with `brits/loss` and `brits/val_mae` per epoch and its scores
as the summary. The record is [`results/learned_baseline.json`](../results/learned_baseline.json): the
settings, each seed's best epoch and scores, and their mean ± SE (SE is the sample standard deviation
over the 5 seeds over √5). It is kept apart from `baselines.json` because that file is regenerated in
seconds, and BRITS takes about an hour to train.

BRITS's MAE and RMSE, mean ± SE over seeds 42–46, standardized units, with forward fill's MAE from the
table above and BRITS as published (cited from CSDI's paper, PROJECT_PLAN §6):

| Holdout | Split | BRITS MAE | BRITS RMSE | Forward fill MAE | Published BRITS MAE |
| --- | --- | --- | --- | --- | --- |
| Random 10% (headline) | val | 0.2705 ± 0.0008 | 0.5465 ± 0.0013 | 0.4366 | |
| Random 10% (headline) | test | **0.2667 ± 0.0010** | 0.6855 ± 0.0419 | 0.4487 | 0.284 |
| Random 50% | val | 0.3790 ± 0.0006 | 0.6669 ± 0.0017 | 0.4844 | |
| Random 50% | test | 0.4206 ± 0.0037 ‡ | 15.2511 ± 1.1929 * ‡ | 0.4881 | 0.368 |
| Random 90% | val | 0.5386 ± 0.0018 | 0.8149 ± 0.0016 | 0.5923 | |
| Random 90% | test | 0.5382 ± 0.0020 | 2.0481 ± 0.0007 * | 0.5908 | 0.517 |
| Block 10% | val | 0.3942 ± 0.0009 | 0.6635 ± 0.0015 | 0.4749 | |
| Block 10% | test | 0.4692 ± 0.0023 † ‡ | 9.3472 ± 0.4342 † ‡ | 0.4786 | — |

Our ± is smaller than the published one for a reason that has nothing to do with the model: CSDI's five
runs each used a different fifth of the patients as test data, so their SE includes which patients were
tested. Ours uses one fixed test split, so it only reflects training randomness.

\* and † as under the table above: bad values scored themselves.

‡ **A visible bad pH spreads into other variables' guesses.** Forward fill only carries a value along its
own variable. BRITS's feature regression predicts each variable from the others at the same hour, and it
has learned the Henderson–Hasselbalch link between pH, PaCO2 and HCO3: in seed 42's model the PaCO2 row
weights pH by −8.5 forwards and −9.4 backwards, and the next largest weight is HCO3's, +0.8. The pH weight
is that large because the bad values widen pH's scaling ([Dataset](../README.md#dataset)): a normal swing
of 0.1 in pH is only 0.07 standardized units. So a visible pH hundreds of standardized units out drags a
scored PaCO2 value at that hour with it, and PaO2 too:

- Random 50% test: record 140525 shows a pH of 735 (521 standardized units) at hour 22, where its PaCO2 of
  45 is held out. Seed 42 misses that PaCO2 by 6,796 standardized units, almost all of the RMSE. Leaving
  out the test patients who show a bad value, seed 42's MAE would be 0.3767 instead of 0.4326 (close to
  the published 0.368), and its RMSE 1.63 instead of 18.85. What's left of the RMSE is the bad pH values
  scored themselves (\*).
- Block test: record 141680 shows a pH of 187 (129 standardized units; really its PaO2, see
  [Dataset](../README.md#dataset)) at hour 8, where its PaCO2 of 29 is in a held-out window. Seed 42 misses
  it by 1,595. Without the patients who show a bad value, seed 42's block test MAE would be 0.4125 instead
  of 0.4744, and its RMSE 3.32 instead of 10.42, the rest being the pH of 733 scored itself (†).
- Random 10% test: the same pH of 735 sits next to record 140525's held-out PaO2 of 54 at hour 22. Seed
  42 guesses 5,204 mmHg, a miss of 60 standardized units and 27% of its squared error on these targets.
  MAE hardly moves: without the patients who show a bad value, seed 42's test MAE would be 0.2635 instead
  of 0.2670.

The paper's sigmoid on β wouldn't prevent this: β only mixes the feature regression's guess with the
history guess, so a sigmoid that keeps it between 0 and 1 still lets a huge feature-regression guess
through. Retrained with only the sigmoid added, seed 42 misses the two PaCO2 values above by 5,080 and
1,254 instead of 6,796 and 1,595, and the PaO2 at 10% by 109 instead of 60.

Any model that predicts across features at the same hour can be exposed the same way, so PaCO2 and PaO2
join pH and Temp in the list of per-variable MAEs to flag. CSDI's feature attention turned out not to be
([The reproduction gate](training.md#the-reproduction-gate)); it carries a bad pH along pH instead.
