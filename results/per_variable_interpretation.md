# Per-variable analysis: interpretation (M9-2)

For the final report and slides (M10-2). The numbers are in [`per_variable.md`](per_variable.md), generated
by `diffusion.per_variable` from the sweep's results store; the figures are
[`per_variable_deltas.png`](per_variable_deltas.png) and
[`per_variable_autocorrelation.png`](per_variable_autocorrelation.png). Everything is test MAE at 10% on the
random holdout, random regime, paired over seeds 42–46, in standardized units unless said otherwise.
"Separated" means Δ ± SE clears 0, the project's verdict rule (PROJECT_PLAN §3.3). The best variant is
Ext 1+2, the lowest mean test MAE but **not separated from base** (Δ −0.0011 ± 0.0013), so every
per-variable gain below is a description of where a non-significant pooled difference sits, not a claim.

**Caution.** pH, Temp, PaCO2 and PaO2 (marked †) have per-variable MAEs that can't be trusted: known bad
values in the raw data widen pH's and Temp's scaling, and a visible bad pH can be carried into held-out
values (README, Dataset). They are flagged in every list and left out of the hypothesis test.

## 1. Most variables don't move, and those that do are about what chance gives

Of 35 variables, Ext 1+2 − base separates for 15: 12 as gains and 3 as harms. With no true effect, about
13 of 35 would separate at 4 df, so the count is what chance gives. Chance would also split them evenly,
and 12 to 3 leans toward gains, but not beyond what 5 seeds can show. Every variable's Δ comes from the
same 5 pairs of runs, so the variables move together seed by seed (at seed 42 Ext 1+2 beats base by
0.0057 pooled, at seed 43 it loses by 0.0017) and are not 15 independent coin flips. Flipping the sign of
whole seeds' Δs, the test that keeps that shared noise, gives p = 0.0625, the smallest 5 seeds can give
(exploratory, chosen after the rankings were seen). Δ is negative for 21 of 35. Read together, Ext 1+2 is
slightly better than base on more variables than not, by amounts too small to establish one by one. That
matches the pooled Δ (−0.0011 ± 0.0013), which no single variable carries. The pooled Δ is exactly each
variable's Δ weighted by its share of the 26,027 held-out values: the largest gains in it are PaO2†'s
(−0.0003), then NISysABP's, SysABP's, SaO2's, NIDiasABP's and K's (−0.0001 to −0.0002 each), and its
largest single term is PaCO2†'s harm (+0.0004, a third the size of the pooled Δ). The two largest
terms are both variables whose MAE we distrust. Four variables have a 95% CI that excludes 0, all gains:
PaO2† (−3.4%), SysABP (−1.2%), NISysABP (−2.7%) and Creatinine (−6.6%). With 35 comparisons and no
correction, about two would by chance. Without the 12 test patients whose record holds a known bad value
(post-hoc), the picture is the same: 12 gains and 3 harms, and no variable's Δ moves by more than 0.002
apart from pH†'s, which goes from −0.0020 ± 0.0686 to +0.0004 ± 0.0012.

## 2. Top and bottom 5 (Ext 1+2 − base, by Δ relative to base's MAE)

| Rank | Most improved | Relative Δ ± SE | Held out | Least improved | Relative Δ ± SE | Held out |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Bilirubin | **−9.0% ± 5.1%** | 82 | PaCO2† | **+5.2% ± 2.6%** | 455 |
| 2 | AST | −8.3% ± 16.3% | 66 | Albumin | +4.5% ± 4.6% | 45 |
| 3 | SaO2 | **−7.9% ± 7.1%** | 172 | Cholesterol‡ | +2.5% ± 15.0% | 8 |
| 4 | Creatinine | **−6.6% ± 2.1%** | 274 | WBC | **+2.1% ± 1.2%** | 239 |
| 5 | ALT | −6.1% ± 12.9% | 73 | TroponinI‡ | +1.3% ± 2.2% | 7 |

**Bold**: Δ ± SE clears 0 (SE-separated); the other five are "no significant effect". ‡ fewer than 30
held-out values.

Both lists are dominated by **sparsely charted labs with few held-out values**. Their MAE rests on a few
dozen values, so it swings most from seed to seed (AST's SE is twice its Δ) and the extremes of any
ranking land there. Relative Δ was chosen so that variables with large standardized MAEs would not top
the list just for being hard to impute, but no ranking removes this. Among the labs, the gains with many
held-out values are Creatinine and BUN (274 and 289 held out; −6.6% ± 2.1% and −5.5% ± 2.3%), both
SE-separated, and only Creatinine's 95% CI excludes 0 (BUN's runs from −0.016 to +0.001). Whether how
densely a variable is charted predicts its Δ was checked, after the rankings were seen: it does not, for
any contrast (Spearman ρ −0.23 to +0.14 against the share of hours charted, 31 variables, every
p ≥ 0.2). At the bottom, the two separated harms are PaCO2† (455 held out), a variable whose MAE we
already distrust, and WBC (239 held out, +2.1% ± 1.2%, its 95% CI including 0).

## 3. Ext 2 does not help more where autocorrelation is high

The plan's hypothesis (§4.2): Ext 2 encodes how long ago each variable was last seen, so its gains
should concentrate on variables whose recent value predicts the next, high-autocorrelation vitals such as
HR and SysABP (standing in for SpO2). The evidence goes against it:

- **The named variables.** Ext 2 − base is +0.3% ± 0.2% on HR (separated, a harm; M7-2's headline
  test, +0.0008 ± 0.0005) and +0.1% ± 0.3% on SysABP (no effect).
- **Across variables.** Autocorrelation was measured as the correlation of values one hour apart in the
  training split (HR 0.89, SysABP 0.71, GCS 0.93), for the 11 trusted variables charted often enough
  to measure it. Spearman's ρ between it and Ext 2's relative Δ is **+0.22 (p = 0.52)**: in the wrong
  direction, since the hypothesis predicts a negative ρ, and indistinguishable from none. The two most
  autocorrelated trusted variables, GCS (+2.1%) and HR (+0.3%), are two of Ext 2's separated harms. With Ext 1
  present (Ext 1+2 − Ext 1), ρ = +0.06 (p = 0.86). That autocorrelation also counts differences between
  patients (a patient whose HR sits high all stay gives high pairs). Removing each patient's own mean first
  lowers it (HR 0.67, SysABP 0.41, GCS 0.73) but leaves the answer the same: ρ = +0.22 (p = 0.52), and
  −0.05 (p = 0.90) with Ext 1 present.
- **Across all 35.** Ext 2 − base separates for 2 variables as gains and 10 as harms. Of its pooled
  harm, +0.0031, pH† alone contributes +0.0026 (84%), and all of pH†'s Δ comes from two held-out
  entries, each in a record that shows the model an impossible pH (from the sweep's saved medians):
  record 140525's 7.33 at hour 25, three hours after a visible 735 and six after a 734 (+0.0857 of
  the +0.1526), and record 141680's 7.46 at hour 38 (+0.0660), whose only bad pH is a 187 at hour 8
  (that hour's PaO2, recorded in pH's place; README, Dataset), 30 hours earlier, with eight normal pH
  readings charted in between. Ext 2 misses both far more than base at seeds 42, 44 and 45 (at seed 42
  by 192 and 126 standardized units, against base's 87 and 40). So the second is carried along pH
  across 30 hours, not from the hour before. These are the same two entries the gate check found
  (README, The reproduction gate) and that blow up the ablation's T = 100 and T = 200 reads (README,
  The ablation, "Caveat: the T table"). Without the 12 test patients whose record holds a bad value
  (post-hoc, `per_variable.md`'s last columns), Ext 2's pH Δ falls from +0.1526 ± 0.0797 to
  +0.0010 ± 0.0021, and its pooled Δ to +0.0005 ± 0.0008 (M7-2). Every other variable's Δ moves by at
  most 0.0064 (K, the one record with a K of 22.9 among them, which becomes a small separated gain),
  and the separated count barely changes (3 gains and 9 harms). Ext 2's 2-to-10 split is no more than
  5 seeds' shared noise gives either (seed sign-flip p = 0.125). So Ext 2 is close to neutral outside
  pH, and helps nowhere in particular.

Why it might not help: on the hourly grid the base model already sees the conditioning mask, from which
the time since a variable was last seen follows, and its temporal attention can learn that staleness
itself. The dense vitals, where the hypothesis expected the gain, are the variables whose last value is
rarely more than an hour or two old, so the staleness Ext 2 adds carries least there. Ext 2's gate
stayed small (mean |gate| 0.05 against Ext 1's 0.20; M7-2), consistent with training finding little use
for its encoding. That is an explanation, not something this analysis tests.

## For the slides

- One line: **"Per variable, the best model is a hair better than base on 21 of 35 variables, and its
  95% CI excludes 0 on four (PaO2†, SysABP, NISysABP, Creatinine), about twice the two that 35
  uncorrected comparisons give by chance; Ext 2's time encoding does not help where we expected it to
  (high-autocorrelation vitals: ρ = +0.22, p = 0.52), and its pooled harm is mostly pH, a variable whose
  MAE we can't trust."**
- Figure: `per_variable_deltas.png` (every variable, Ext 1+2 − base beside Ext 2 − base).
- Say that the top and bottom improvers are mostly sparse labs with few held-out values, the noisiest
  MAEs, before reading anything into them.
