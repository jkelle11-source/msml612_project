# Milestone 10 — Final Report & Code Cleanup

> **GitHub Milestone**
> **Title:** `M10 — Final Report & Code Cleanup`
> **Timeframe:** Week 10 · Dec 2 – Dec 9
> **Depends on:** `M9`
> **Description:**
> Land the plane: a reproducible repo and the **Final Report (due Wed Dec 10)**. Jake makes the code genuinely reproducible — a README with one-command reproduction per variant (command → reported-result table), fixed/logged seeds, docstrings on every class/function, and the uncertainty fan plots (20 draws + 90% conformal band if it was completed). Josh + Sankha write the **Final Report** following the §8 structure. This is a shared, back-loaded week by design (§5); the reproducibility work and the writing proceed in parallel and meet at the results/figures the report cites.

## Assignment summary
- **Jake** — README with one-command reproduction per variant (command → reported-result table); fixed/logged seeds; docstrings on every class/function; uncertainty fan plots (20 draws + 90% conformal band if completed)
- **Josh + Sankha** — Write the **Final Report** (structure in §8)
- **All three** — Final review pass across report + repo

## Coordination notes
- **Reproducibility is a graded line** (§7, "clean reproducible code," 20 pts). The README's command→result table is the artifact that proves it: a grader runs one command per variant and sees the reported number. Fixed/logged seeds and docstrings are part of the same score.
- **The report structure is the course's outline (§8; settled at the M10-2 review, Dec 9)**, in the ACM template (`sigconf`), at most 8 pages — Abstract (the reproduction and the runtime results stated up front, §7), Problem Statement, Related Work, Architecture and Its Significance (Ext 1 honest framing, Ext 2 TSLO + true Time2Vec + why no attention bias, Ext 3 if done), Evaluation Results (normalization, dual-mask, paired 5-seed, headline paired-Δ ± SE with 95% CIs and the extensions' gates, main effects vs. exploratory interaction, nulls as findings, ablation, per-variable, runtime, coverage), Limitations and Future Scope.
- **Nulls stay stated as findings** (§3.5, §7). The Evaluation Results frame flat contrasts as rigor, and Limitations and Future Scope names the real ones: patient-level exchangeability, grid vs. native-timestamp TSLO, reduced scale vs. published, single dataset, synthetic block missingness (one window shape on a fixed grid of 3-hour slots, which the block-aware regime also trains on), and holdouts that never depend on the values: every scored value is a recorded value hidden at random, so informative missingness (MAR, MNAR) is untested, and testing it is future work on a simulated mechanism (§8).
- Cite the reused CSDI implementation and all references (§9) — this is its own graded line (10 pts).

---

## Issues

### `M10-1` — Reproducible repo: README, seeds, docstrings, fan plots
- **Assignee:** @jkelle11-source
- **Labels:** `infra`, `reproducibility`, `analysis`, `mvp`
- **Blocked by:** `M9-3`
- **Blocks:** `M10-2`

**Context.** Make the repo something a grader can *run*, not just read. Jake owns it as the infra/engine owner: one documented command per variant that reproduces its reported number, seeds fixed and logged everywhere, docstrings on every class/function, and the final uncertainty fan plots. This is the "clean reproducible code" score made concrete (§7).

**Deliverables**
- README with a **command → reported-result** table: one command per variant reproducing its headline number.
- Fixed and logged seeds throughout (data order, train mask, init); the `EvalMasker` seed documented as the frozen project seed.
- Docstrings on every class/function (single canonical class names, code matching the math — §7).
- Uncertainty fan plots (20 draws + 90% conformal band if `M9-3` completed conformal).

**Definition of Done**
- [x] Each documented command reproduces its reported result within the stated tolerance.
- [x] Seeds fixed/logged; a fresh clone reproduces a variant end-to-end.
- [x] All classes/functions have docstrings; class names are canonical.
- [x] Fan plots committed and referenced by the report.

---

### `M10-2` — ▶ DELIVERABLE: Final Report (due Wed Dec 10)
- **Assignee:** @JoshOlu, @SankhaS
- **Labels:** `writing`, `deliverable`
- **Blocked by:** `M9-1`, `M9-2`, `M10-1`
- **Blocks:** —

**Context.** The graded final report, following the fixed §8 structure. Josh + Sankha write it (Jake in support via the repo/reproducibility artifacts and figures), with all three doing a final review. The report's spine is the honest-performance story: reproduction + runtime as guaranteed wins, extension effects (including nulls) reported rigorously on top (§7).

**Deliverables**
- Final report following §8, the course's outline (ACM `sigconf`, at most 8 pages; `Docs/final_report.tex`): Abstract (the reproduction and the runtime results up front, §7), Problem Statement, Related Work, Architecture and Its Significance (Ext 1/2/3), Evaluation Results (normalization, dual-mask, paired 5-seed, headline paired-Δ ± SE with 95% CIs and the extensions' gates, ablation, per-variable, runtime, coverage), Limitations and Future Scope (including the value-independent holdouts).
- All figures/tables sourced from the frozen results (`M9-1`, `M9-2`, `M8-2`, `M9-3`).
- Full reference list (§9) and the reused-CSDI citation.

**Definition of Done**
- [ ] Final report submitted by **Wed Dec 10**.
- [ ] Structure matches §8; every results claim traces to a committed number/figure.
- [ ] Nulls stated as findings, each with its 95% CI and its extension's gate; limitations section complete, including the value-independent holdouts.
- [ ] References complete; reused CSDI implementation cited.
- [ ] Reviewed by all three before submission.

---

### `M10-3` — Demo Script for Presentation (Dec 10)
- **Assignee:** @SankhaS
- **Labels:** `deliverable`, `presentation`
- **Blocked by:** `M9-4`
- **Blocks:** —

**Context.** The deck has a live-demo slide (slide 8 of the final deck: load Ext 1+2, hide a 3-hour block, sample 50 completions, compare against forward fill and the true values; the decks, `Presentation_Final.pptx` among them, left the repo on Dec 9), but no script for it exists in the repo. This issue builds that script as a short notebook, rehearses it, and records a backup video, so the demo cannot fail on stage. It is not a paired run, so it can use any GPU (or the presenter's Mac), and it reuses code we already have: `diffusion.trajectories.load_weights`, `eval.sampling.EvalSampler`, `eval.baselines.forward_fill`, and the plot style of `diffusion.trajectories_plot`.

**Design (one notebook, about 60 lines)**
1. **Load the model.** The sweep's Ext 1+2 at seed 42, random regime: run folder `ext1+2_random_seed42` (its `config.yaml` and `model.pt`, from Drive or `outputs/sweep/`). Check `model.pt`'s SHA-256 against `results/sweep_manifest.json` (`runs.random["ext1+2"]["42"].weights.sha256`, starting `4ae9c993`) before loading it with `load_weights(run_dir, device)`.
2. **Show the patient.** Test patient 137542 (one of M7-3's five, `results/trajectories/`) as a 48 h × 35 heatmap of measured vs. never measured, like slide 7's grids.
3. **Live step.** Hide a 3-hour block across all variables (`cond = mask.copy(); cond[:, h:h+3, :] = 0`), with the start hour taken from the audience, then sample 50 draws.
4. **Plot HR and sodium** in clinical units (`invert_scaler` with the dataset's `mean` and `std`): visible values as dots, the hidden true values as open rings, the median of the draws with its 5–95% band, and forward fill (computed from the same `cond`) as a dashed line.
5. **The talking point.** Sodium is charted only at hours 0, 12, 16, 19, 26, 30, 35, 39, 41 and 43, so it is hidden only when the block covers one of those hours. A block at hours 12–14 hides the 133 mmol/L reading at hour 12. Forward fill carries hour 0's 142, which is 9 off. On Jake's M4 Pro, the model's median was 135.3–135.7 (about 2.5 off). That matches M7-3's random-holdout figure (135.2, 2.2 off), but it is not the same run. Use 12–14 as the default if the audience's hours hide no sodium.

**Gotchas**
- **Timing.** `CSDI_base.impute` runs the draws one after another, so one patient with K = 50 means 2,500 sequential denoiser calls at batch 1. M8-2's per-patient time (≈2.3 s at 100 draws) is for a batch of 16 and does not carry over to a single patient. Measured on Jake's M4 Pro, 50 draws for patient 137542 (blocked hours 12–14):
  - MPS, sequential (`EvalSampler(2021, 50, 16)`): 14.6 s, including the first call's warm-up.
  - MPS, the patient copied 50 times with K = 1 (`EvalSampler(2021, 1, 50)` on `np.repeat(x, 50, 0)` for values, mask and cond): 7.5 s. Each copy gets its own noise, so the draws are equally valid.
  - CPU: 26 s sequential and 95 s copied, so don't use the copied version on a CPU.
  
  Copy the patient on a GPU, and time the demo on the machine that will present it. Colab's A100 runtime was unavailable on Nov 30, and any GPU will do.
- **Visible positions.** At visible positions the sampler's output is junk, never scored and off by hundreds of units. Take the visible values from the data and plot the model only where values were hidden, as `diffusion.trajectories` does (`np.where(visible, truth, draws)`).
- **A random-trained model on a block.** Ext 1+2 was trained on random masks. On the block holdout it averages 0.369 MAE against forward fill's 0.479, so it usually wins, but not on every patient or every block. Rehearse the hours you plan to use.
- **Reproducibility.** Keep the sampler's seed fixed (2021, `protocol.eval_sampling_seed`). The same block on the same device then gives the rehearsal's picture again.

**Deliverables**
- `notebooks/M10-3_Live_Demo.ipynb`: steps 1–4, with the block's start hour as one variable at the top and a timing printout.
- A backup screen recording of one full run (blocked hours 12–14), uploaded where the room can play it.
- Slide 8 of the final deck (`Presentation_Final.pptx`) titled "Live Demo — imputing one ICU patient", with a small QR code or link to the backup video.

**Definition of Done**
- [ ] The notebook runs top to bottom on a fresh runtime, checks the weights' SHA-256 before loading, and prints how long sampling took.
- [ ] Rehearsed on the presenting machine: the hours 12–14 block reproduces the sodium talking point, and the time from run to plot is noted here.
- [ ] Backup video recorded, and its QR code or link is on slide 8.
