# Milestone 9 — Final Eval, Stretch Conformal & Presentation

> **GitHub Milestone**
> **Title:** `M9 — Final Eval, Stretch & Presentation`
> **Timeframe:** Week 9 · Nov 26 – Dec 1 *(Thanksgiving-light / buffer week, §5)*
> **Depends on:** `M8`
> **Description:**
> The consolidation week, timed light because of Thanksgiving (Nov 26). Sankha produces the **final best-config results table** per variant. Josh runs the **per-variable analysis** (all 35 variables: top-5/bottom-5 improvers, testing whether Ext-2 gains concentrate on high-autocorrelation variables). Jake, **if the conformal gate passed**, implements the **studentized patient-level conformal** intervals (§4.3); otherwise he produces uncertainty fan plots. All three build and rehearse the **Presentation (due Tue Dec 2)** and assign speaking parts. Keep the load genuinely light — this is the planned buffer, and it protects the final report week from spillover.

## Assignment summary
- **Sankha** — Final best-config eval per variant → final results table
- **Josh** — Per-variable MAE (all 35): top-5 / bottom-5 improvers; test whether Ext-2 gains concentrate on high-autocorrelation variables
- **Jake** — *(if gate passed)* Studentized patient-level conformal (§4.3): coverage, width, coverage-by-missingness-rate; *else* uncertainty fan plots
- **All three** — Build and rehearse the **Presentation**; assign speaking parts

## Coordination notes
- **This is the buffer week (§5).** Thanksgiving falls Nov 26; keep scope tight and use the slack to absorb any Week-7/8 spillover rather than adding new work.
- **Conformal must not repeat CSDI's sin** (§4.3). If attempted: split calibration/test **by patient**, aggregate the nonconformity score at the **patient** level, and use **studentized** scores (`s = |x_true − μ̂| / (σ̂ + ε)`) with adaptive intervals from the K=50 posterior draws. Report coverage (target ≥ 90%), mean width, and **coverage stratified by patient missingness rate**. Position-level coverage is a secondary check, not the guarantee.
- **The presentation leads with the guaranteed wins** (§7): benchmark reproduction and the MAE-vs-latency curve first, then each extension in its best honest regime, with the significance bar stated up front so nulls read as rigor, each with its 95% CI and its extension's gate (§3.5).

---

## Issues

### `M9-1` — Final best-config results table
- **Assignee:** @SankhaS
- **Labels:** `eval`, `stats`, `analysis`, `mvp`
- **Blocked by:** `M7-2`, `M8-1`, `M8-2`, `M8-4`
- **Blocks:** `M10-2`

**Context.** Consolidate the headline sweep, the ablation, and the runtime study into the single final results table the report and slides cite. Sankha owns it on the eval/stats track. This is where the confirmatory main effects and the exploratory interaction get their final, frozen numbers.

**Deliverables**
- Final table: all four variants (mean ± SE @10%, paired Δ ± SE with its 95% CI), best-config selection justified, baselines included, block/random stratification retained, and Ext 1's block-aware-regime contrast (§3.1) reported beside it, with its attribution checks from `M8-4` (Ext 1 vs. Ext 1-blind, and the off-grid Δ) beside that when they ran, or the note that they were not triggered.
- A one-paragraph results summary stating which effects are SE-separated and which are null, each null with the largest gain its 95% CI allows, and each extension's gate (§3.5).
- Beside each paired Δ, the same Δ without the test patients whose record holds a known bad value (added Nov 25, §3.5). It is post-hoc for the sweep's contrasts (M7-2's `results/headline.json`, labelled so) and planned for M8's. Verdicts stay on all patients.

**Settled at the review of #72** (Dec 2, §3.5). A study's value becomes a variant's best config only if it is better than the sweep's value with a 95% CI that excludes 0 on every holdout it was scored on; of the values that pass, the cheapest stays unless a costlier one is better than it by the same bar. The paired table stays at the sweep's config, and the best config is a row of its own: Ext 1+2 at d_model 128, whose gain says nothing about the extensions, since base was never trained at 128. The table also carries `M8-2`'s inference times.

**Definition of Done**
- [ ] Final numbers frozen and consistent with the raw results store.
- [ ] Best config per variant justified from the ablation.
- [ ] Effect verdicts (separated vs. null) stated explicitly; each null with its 95% CI, and each Δ with its without-bad-values read beside it.

---

### `M9-2` — Per-variable analysis (all 35 variables)
- **Assignee:** @JoshOlu
- **Labels:** `architecture`, `analysis`
- **Blocked by:** `M7-3`
- **Blocks:** `M10-2`

**Context.** The mechanistic story behind the aggregate numbers (§5, §7): per-variable MAE across all 35 variables, ranking the top-5/bottom-5 improvers, and testing the hypothesis that Ext-2 gains concentrate on **high-autocorrelation variables** (HR, and SysABP standing in for SpO2, §4.2) where recency matters most. Josh owns it, building on the Week-7 qualitative work.

**Caution: pH, Temp, PaCO2 and PaO2** (README, Dataset; §8; found in `M2-3` and `M3-3`). Their per-variable MAE can't be trusted, in raw or standardized units. The raw data's known bad values widen pH's and Temp's scaling, so every model sees them compressed, and a single bad value that is scored, or carried into a scored value, can dominate a feature's MAE. PaCO2 and PaO2 are exposed through pH: a model that predicts across features at the same hour can carry a visible bad pH into their guesses (BRITS misses a PaCO2 by 6,796 standardized units next to a pH of 735, `M3-3`), and `M4-1`'s gate check says whether CSDI does too. Flag all four wherever they appear in the per-variable table and the top-5/bottom-5 lists.

**Deliverables**
- Per-variable MAE (all 35) for base vs. best variant, with top-5/bottom-5 improvers identified.
- An explicit check of whether Ext-2 improvements concentrate on high-autocorrelation variables.
- A short written interpretation for the report/slides.

**Definition of Done**
- [x] Per-variable MAE computed for all 35 variables.
- [x] Top/bottom improvers listed; the high-autocorrelation hypothesis addressed with evidence.
- [x] Interpretation committed for reuse in `M10-2`.

---

### `M9-3` — Studentized patient-level conformal *(or uncertainty fan plots)*
- **Assignee:** @jkelle11-source
- **Labels:** `diffusion`, `conformal`, `stretch`, `analysis`
- **Blocked by:** `M8-3`
- **Blocks:** `M10-1`

**Context.** The stretch, gated by `M8-3`. If go: a post-hoc, no-retraining conformal wrapper done *correctly* — patient-level exchangeability and studentized scores that use the posterior spread CSDI discards (§4.3). If no-go: uncertainty fan plots instead, which are valuable regardless. Jake owns it (inference/calibration track).

**Deliverables**
- **If gate passed:** studentized patient-level split-conformal at 1−α = 0.90 — empirical coverage (target ≥ 90%), mean interval width, and coverage stratified by patient missingness rate; K=50 posterior draws.
- **If not:** uncertainty fan plots (posterior draws + observed) for a representative patient set.

**Definition of Done**
- [x] Chosen path (conformal or fan plots) completed and its outputs committed.
- [x] If conformal: coverage/width/stratified-coverage reported; patient-level split verified; position-level coverage reported only as a secondary check.
- [x] Outputs ready for the final report's uncertainty section.

---

### `M9-4` — ▶ DELIVERABLE: Presentation (due Tue Dec 2)
- **Assignee:** @jkelle11-source, @JoshOlu, @SankhaS
- **Labels:** `writing`, `presentation`, `deliverable`
- **Blocked by:** `M9-1`
- **Blocks:** `M10-3`

**Context.** The graded presentation. Lead with the guaranteed high-performance wins — benchmark reproduction and the MAE-vs-latency curve — then each extension in its best honest regime, with the significance bar stated up front (§7). Shared work with assigned speaking parts.

**Deliverables**
- Slide deck covering: problem/motivation, method (CSDI + the two extensions), reproduction + gate, headline paired-Δ results, ablation + runtime plot, uncertainty (conformal or fan plots), honest nulls (each with its 95% CI and its extension's gate, §3.5) and limitations, the value-independent holdouts among them (§8).
- Assigned speaking parts and at least one full rehearsal.

**Definition of Done**
- [ ] Presentation delivered/submitted by **Tue Dec 2**.
- [ ] Deck leads with reproduction + runtime per the §7 strategy.
- [ ] Speaking parts assigned; rehearsed at least once.
