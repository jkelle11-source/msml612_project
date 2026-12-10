# Project Plan: Missingness-Aware Diffusion Imputation for Clinical Time Series
### Extension of CSDI with a Learned Missingness Embedding & TSLO-Based Continuous-Time Encoding

**Course:** MSML612: Deep Learning — University of Maryland
**Duration:** ~10 weeks (Sep 30 – Dec 10, 2026) 
**Nominal effort:** ~3 hrs/student/week, front- and back-loaded around deliverables
**Dataset:** PhysioNet/CinC Challenge 2012

---

## 0. Decisions Locked In (read first)

These are settled and everything downstream assumes them:

1. **Reuse, don't reimplement, base CSDI.** We fork and adapt a published CSDI implementation (cited prominently) rather than re-deriving it from scratch. The rubric explicitly permits this. **Reuse covers the whole base model, not just the denoiser** (scope settled at the M1-2 review): the noise schedule (quad, β 1e-4 → 0.5, 50 steps), forward noising, masked noise-prediction loss, reverse sampler and attention head count (8) are upstream's published PhysioNet configuration, kept as-is so the reproduction gate (§3.4) is measured against the setup that produced 0.217. The one base component we replace is the masking (§3.1).
2. **Extension 2 uses TSLO (time-since-last-observation), not raw timestamps or a pairwise attention bias.** The time signal is *per-feature elapsed time since that feature was last actually measured*. This is genuinely irregular even on the 48-step grid, keeps our base comparable to the published benchmark, and makes Ext 2 non-trivial by construction.
3. **Paired-seed protocol.** All variants are trained on the *same* 5 seeds (42–46) — common random numbers — so every variant-vs-base comparison is a *paired* difference. The SE of the paired difference is what we test, not the SE of two independent means.
4. **Honesty-aware performance framing.** We lead with *benchmark reproduction* and *runtime analysis* as our guaranteed "high-performance" story, and report extension effects (including nulls) rigorously on top. See §7.

---

## 1. Overview & Contribution Narrative

We implement CSDI (Conditional Score-based Diffusion for Imputation) for multivariate clinical time-series imputation, reproduce its published benchmark, and extend it along two axes that address real limitations of the architecture — then, as a stretch goal, wrap it in calibrated uncertainty intervals.

- **Extension 1 — Learned Missingness Pattern Embedding.** CSDI already consumes the observation mask as a conditioning channel; we test whether a **learned, structural embedding** of the mask — one that attends across *both* time and features — adds signal beyond the raw mask channel, particularly under **block (cross-feature, contiguous) missingness**.
- **Extension 2 — TSLO-Based Continuous-Time Encoding.** CSDI's temporal positional encoding is index-based, implicitly assuming uniform spacing and uniform recency. We replace it with a Time2Vec-style encoding of **per-feature time-since-last-observation**, so the network weights a conditioning value by how stale it actually is.
- **Extension 3 (Stretch) — Conformal Prediction Intervals.** A post-hoc, patient-level, *studentized* split-conformal wrapper that turns the diffusion posterior into intervals with finite-sample coverage — using the sample spread CSDI normally discards.

**Why this is a defensible contribution (and where it is not):** each extension is toggleable and evaluated against our *own reproduced base* under a frozen protocol. We do not claim to beat published CSDI; we claim (a) faithful reproduction of the benchmark, (b) a rigorous, paired, multi-seed test of whether each extension helps, in the regime where it *should* help, and (c) a clinically meaningful uncertainty capability CSDI's evaluation omits.

**Why PhysioNet 2012.** ~4,000 ICU stays (Set A), 35 vitals/labs over 48 hours, ~80% missing, per-observation timestamps native to the archive (the raw signal Extension 2 needs), and an established CSDI benchmark to target. Freely available.

---

## 2. Milestone Calendar

| Date | Milestone | What must be true |
|---|---|---|
| **Wed Oct 8** | **Proposal due** | Scope, extensions, baselines, protocol, timeline written. Repackages §§1–8 of this plan. Environment + data pipeline underway. |
| **Wed Oct 29** | **Interim Report due** | Data pipeline + baselines done; **base CSDI reproduced and gate passed (≥3 seeds)**; Extension 1 implemented with preliminary mechanical-health results; full experimental protocol documented. |
| **Tue Dec 2** | **Presentation due** | Headline 5-seed table complete; ablation + runtime analysis done; slides built and rehearsed. |
| **Wed Dec 10** | **Final Report due** | Everything, plus stretch conformal (if gate passed), per-variable analysis, uncertainty plots, limitations. |

US Thanksgiving falls **Thu Nov 26**; the week of Nov 23–27 is treated as a light/buffer week (§5).

---

## 3. Frozen Experimental Protocol

These rules are non-negotiable and apply to **every** run — base and all extensions. They are what make the "Δ vs. base" numbers trustworthy; without them a 0.01–0.02 gain is unpublishable noise.

### 3.1 Two masks, not one (this is the subtle one)
CSDI's self-supervision requires *randomizing* which observed values are conditioning vs. target each iteration; the *evaluation* target set must be fixed. Freezing the training mask would depress our base MAE and poison the gate. We therefore implement **two** kinds of object, frozen evaluation holdouts and a fresh training split:

- **`EvalMasker`** — seeded **once**, holds out a fixed 10% of observed values as evaluation targets, identical across every model and every seed. This is the "frozen masking strategy."
- **`BlockEvalMasker`** — a second frozen holdout beside `EvalMasker`, for the block-missingness regime (§4.1). It is seeded the same way (its own frozen seed, one generator per patient) and hides exactly as many values per patient as `EvalMasker` does, `floor(0.10 · n_observed)`, but as contiguous **3-hour windows across all 35 features**: the 48 hours are tiled into 16 fixed 3-hour slots, the slots are drawn in random order, and every observed value in each slot is hidden until the next slot would overshoot the count; that slot is trimmed to a random subset of its observed values so the count is exact. The two holdouts therefore differ only in *where* values are hidden, not how many, so block and random results compare at one rate. Neither changes the other: `EvalMasker`'s targets stay exactly as frozen.
- **`TrainMasker`** — draws a *fresh* conditioning/target split each iteration; its stream is reproducible from the run seed but is **not** pinned to a single pattern. Its `random` strategy trains every variant; its `mix` strategy trains the block-aware regime below.

**Two training regimes.** The headline sweep trains all four variants with `TrainMasker`'s `random` strategy, upstream's published setup and the one the gate is measured against. Random training alone does not prepare a model for block missingness. It hides a whole 3-hour stretch of every feature only when most of the record is hidden: on our training split, the samples that contain such a gap keep a median 9% of their values visible, and no sample that keeps 60% or more contains one, whereas `BlockEvalMasker` leaves 90% visible around its gaps. So **base and Ext 1 are also trained in a block-aware regime**, at the same seeds 42–46 (10 more runs), with `TrainMasker`'s `mix` strategy. For each sample a fair coin, drawn from `TrainMasker`'s own generator, picks either the `random` split or block targets: `round(r · n_observed)` values with `r ~ U(0, 1)` as in `random`, hidden as 3-hour all-feature slots drawn and trimmed as in `BlockEvalMasker`. This is upstream's own answer to structured missingness (its `mix` strategy mixes random targets with a structured pattern), applied with our block shape. Each regime is paired only within itself; the two are never compared with each other. Because the block-aware regime trains on the same window shape the holdout uses, it is matched to our synthetic pattern, and the report says so (§8, Limitations).

**Scoring under both holdouts.** Every run trains upstream's fixed 200 epochs, learning-rate drops at epochs 150 and 180 included, and its final weights are scored on the test split under both holdouts, which costs one extra evaluation pass per run. There is no early stopping or checkpoint selection, as in upstream: on seed 42 (M3-1), val MAE sat flat from epoch 100 to 150 and then fell from 0.258 to 0.249 after the drop at epoch 150, so stopping on a plateau would end runs before the drops, and every run stays the configuration the gate is measured on (§3.4). Validation MAE is tracked every few epochs for the training curves, on the holdout the run is trained for: `EvalMasker`'s in the random regime, `BlockEvalMasker`'s in the block-aware regime. Ext 1's block-missingness contrast (§4.1) is read from the block-aware regime; the random regime's block scores are reported alongside, as a check of how well random-trained models carry over to blocks. BRITS, the learned baseline (M3-3), is the one exception to final weights: it keeps the epoch with the lowest val MAE on `EvalMasker`'s targets and stops after 20 epochs without a new low. Trained the original code's way, a fixed 1000 epochs keeping the last weights, it overfits on our split. On seed 42 its val MAE is lowest at epoch 321 (0.272) and reaches 0.291 by epoch 999, its test MAE @10% rises from 0.267 to 0.298, and its block test MAE, 0.501, is worse than forward fill's 0.479. The original trains on every patient, with the held-out values removed, and scores those same patients; we train on the training split and score unseen test patients, as CSDI does. Its block scores come from weights picked on the random holdout, so they are the same carry-over check.

**How these map onto the reused code.** The maskers are the only part of base CSDI we do not reuse (§0). Upstream draws its training split inside the model (`get_randmask`) from the global NumPy/torch RNGs, so anything else that consumes random numbers — an extension's extra parameter initialisation, for example — would shift the mask stream and break the pairing in §3.3. `TrainMasker` therefore replaces it and draws from its **own** generator; it keeps upstream's `random` strategy (a per-sample target ratio drawn uniformly from [0, 1]), so the only thing that changes is where the random numbers come from. Adding `mix` leaves the `random` stream exactly as it was. `EvalMasker`'s conditioning mask is passed to the reused model as upstream's `gt_mask`, and so is `BlockEvalMasker`'s.

Unit test: `EvalMasker` and `BlockEvalMasker` targets are byte-identical across seeds; `BlockEvalMasker` hides exactly `EvalMasker`'s per-patient count, and every target outside the one trimmed slot lies in a 3-hour slot whose observed values are all hidden; `TrainMasker` targets differ across iterations; `TrainMasker`'s `random` output is byte-identical before and after `mix` is added, and `mix`'s block samples have the same slot structure as `BlockEvalMasker`'s; eval targets never enter any conditioning input (no leakage).

### 3.2 Normalization (load-bearing for every comparison)
Per-variable **z-scoring** using **training-split statistics only**, applied to val/test. All MAE/RMSE are reported in **standardized units**, so the published 0.217 is a valid comparison. We additionally report raw-unit per-variable MAE for clinical readability. Conformal residuals stay in standardized units so a single global quantile is coherent across variables.

### 3.3 Paired 5-seed evaluation
- Seeds **42–46** (field-standard set).
- **Common random numbers:** the same 5 seeds across all four variants, so each variant shares data order, train-mask stream, and init RNG with the others at the matching seed. Init is paired by build order: the parts every variant shares are built first, and each extension's module is then built from the same init-RNG state, the one right after the shared parts, so a seed's shared weights match in every variant and each encoder starts from the same weights in every variant that has it (Ext 1 and Ext 1+2; Ext 2 and Ext 1+2). The diffusion timestep and noise draws are paired as well, each stream drawn from its own generator rather than the global RNG (as `TrainMasker` is, §3.1); **dropout is the one stream that is not always paired**, because a variant with extra dropout layers consumes more of the global RNG. Ext 1's encoder has dropout layers, so it is not paired between base and Ext 1 (or Ext 2 and Ext 1+2); Ext 2's encoder has none, and the global RNG is re-seeded at every epoch, so base and Ext 2 (and Ext 1 and Ext 1+2) draw identical dropout masks (checked in M5-2). Ext 1-blind (§4.1) has exactly Ext 1's layers, so Ext 1 and Ext 1-blind draw identical dropout masks and are paired in every stream (checked in M6-3). Comparisons are **paired differences**; we report the mean paired Δ and the **SE of the paired Δ**, which is typically far smaller than the SE of either mean. The block-aware regime (§3.1) uses the same seeds and the same rules: its base and Ext 1 are paired with each other, never with the random regime's runs.
- **Frozen evaluation noise:** the reverse sampler's noise comes from one frozen seed (`eval_sampling_seed`), re-seeded at the start of every evaluation pass and run at a fixed batch size and patient order, so a checkpoint's score depends on its weights alone and every variant, seed and epoch is scored with identical noise.
- **One GPU model for every paired run, chosen once before the Week-6 dry run by M6-2's timing test: Colab's G4 runtime, an NVIDIA A100-SXM4-80GB, with TF32 on** (rule settled at the M5-3 review, GPU picked at M6-2). Deterministic kernels make a rerun bit-identical only on the same kind of GPU. On another, float rounding differs from the first optimizer step: base at seed 42, same code and learning rate, gave the same loss on a T4 and an Apple M4 Pro at step 0 and losses 0.002 apart by step 10. A seed whose base and extension ran on different GPUs is therefore not paired. Every run that enters a paired Δ, in the Week-6 dry run, the Week-7 sweep and the Week-8 ablation and attribution checks, trains and is scored on the one GPU chosen, and a run never falls back to whichever GPU is free, not even Colab's 40 GB A100, the same chip but another GPU to the guard. The T4 was the default until the test: it is on every Colab tier and has no TF32, but it is Colab's slowest GPU. M6-2 timed training and scoring of base and Ext 1+2 (`diffusion.timing`, records in `results/timing/`) on the T4, the L4 and both of Colab Pro's A100 runtimes, the last three with TF32 off and on. The Week-7 sweep takes 322 h on the T4 (not the 270 h §8 had estimated), 117–137 h on the L4, and 66–89 h on either A100: the 40 GB and 80 GB cards are equally fast. A spec sheet could not have settled this: scoring is most of the sweep, and the scorer runs each patient's 100 draws one after another at batch 16, calls too small to fill a big GPU, so TF32 halves training but takes only about a tenth off scoring. G4's 80 GB A100 cost half the compute units of the 40 GB A100 runtime for the same timed work, and TF32 takes its sweep from 88.0 h to 67.5 h, so `protocol.tf32` is on: every run, in training and scoring, computes convolutions and matrix multiplies in TF32, the same on the one GPU, so runs stay paired. Changing the GPU after the dry run means changing it for every run. Each run's record names its GPU (README, Environment). Josh, without student Colab Pro, can get only the T4, so M8-4's runs need a Colab Pro account. The gate runs (M4-1, on the M4 Pro) stay the gate; the sweep retrains base on the chosen GPU, and every Δ is taken against that base.
- Every headline number is mean ± SE over the 5 seeds. A contrast whose paired-Δ error bar overlaps zero is reported as **"no significant effect,"** never hidden or spun.

### 3.4 Reproduction gate (hard, before any extension delta is trusted)
Our reproduced base CSDI must reach **≤ ~0.24 MAE @ 10% masked** (within ~10% of the paper's 0.217), averaged over **≥3 seeds**, before any extension result counts. Independent reimplementations land ~5% above the paper and say so in print, so the 0.22–0.24 band — not exactly 0.217 — is the target. Until the gate passes, extension runs are *debugging* runs. If the gate is not passed by the interim (Oct 29), architecture work freezes and the baseline is debugged.

### 3.5 Effect claims
- **Main effects** (Ext 1 vs. base; Ext 2 vs. base) are **confirmatory**, reported per-effect with paired SE.
- The **interaction** (Ext 1+2 vs. each alone) is **exploratory** — with four means inside a ~0.02–0.03 window, 5 seeds may not resolve it, and we will not assert an interaction the error bars can't support.
- **A null says what it rules out, and how far the extension's gate moved** (added Nov 20, during the sweep; it adds reporting and changes no verdict rule). Each paired Δ in the headline and final tables carries its 95% CI beside its ± SE (t with n − 1 degrees of freedom: ±2.78 SE at 5 seeds, ±4.30 SE at 3), so a contrast labelled "no significant effect" also states the largest gain its CI still allows. Each extension's output gate starts at 0, so the extension starts as base (§4.1, §4.2); it is read from every run's final `model.pt` (`mask_encoder.gate`, `time_encoder.gate`) and reported beside the extension's Δ as the mean of its size, |gate|, ± SE over seeds, with each seed's signed value. Its sign means nothing: what the model adds is the gate times the encoder's output, and the encoder can learn either sign of output, so −g on one adds what +g adds on the other. The sweep's Ext 1 gates ended 0.14–0.30 in size, negative at some seeds and positive at others, which a signed mean averages to about 0 (−0.02 ± 0.10 in the random regime) though no seed's gate stayed near 0 (changed Nov 21, when `M7-1`'s manifest read them). The gate's size is described as it is, with no threshold reading it as "used" or "ignored" (changed Nov 22, at the `M7-1` review): mean |gate| is 0.17–0.20 for Ext 1 and 0.04–0.05 for Ext 2, so training scaled Ext 1's encoder up much further, and Ext 2's gate moved only a little from 0. Whether an extension helped is read from its paired Δ and 95% CI, never from its gate.
- **"Best variant" when no gain separates from zero** (added Nov 23, at the `M7-3` review). Wherever a later step needs one variant (M7-3's trajectories, M8's `d_model` and `T` studies, M9-2's per-variable comparison), it uses the variant with the lowest mean test MAE @10% in the random regime over seeds 42–46. On the sweep that is Ext 1+2 (0.2186, against base's 0.2197; paired Δ −0.0011 ± 0.0013, 95% CI −0.0047 to +0.0024). Its Δ does not separate from zero, so it is always labelled **"lowest mean test MAE, not separated from base"**: the choice says which model we characterize further, and claims no gain over base.
- **The error bar is ±1 SE** (settled Nov 25, at `M7-2`, as §3.3 and §6 wrote it: "error bar", "SE-separated"). A paired Δ whose Δ ± SE clears 0 is SE-separated, as a gain or a harm, and every other Δ is "no significant effect". The 95% CI beside it changes no verdict. The bar is weak: at 5 seeds a contrast with no true effect clears it 37% of the time, and the headline's 16 contrasts are not corrected for multiplicity. So each SE-separated verdict also says whether its 95% CI excludes 0.
- **A post-hoc read without the known bad values** (added Nov 25, at `M7-2`, after the results were seen; it changes no verdict). Every M7-2 contrast is repeated without the 12 test patients whose record holds a known bad value (§8), the same cut the gate's record makes, and shown beside its Δ. It shows that the separated harms and the exploratory interaction come mostly from those patients (README, The headline table).
- **From M8 on, both reads are planned** (fixed Nov 25, before any M8 run had started). Every paired Δ in M8's studies (`M8-1`) and in M9-1's final table is reported over all test patients and, beside it, without the test patients whose record holds a known bad value (`diffusion.headline.bad_value_patients`). The verdict stays on all patients, by the ±1 SE rule above. The second read is a planned secondary result, so where it separates, it is reported as such, not as a post-hoc observation. M9-1's sweep contrasts are M7-2's, so their second read stays post-hoc and is labelled so.
- **Best config per variant** (settled Dec 2, at the `M9-1` review, after the ablation's results were seen; it changes no verdict, and picks the same config as the rule first proposed). A study's value replaces the sweep's for a variant only if it is better than the sweep's value with a 95% CI that excludes 0 on every holdout it was scored on, over all test patients. The bar is stricter than the ±1 SE verdict rule because it picks one value out of several at 3 seeds, where a value with no true effect looks better by 1 SE about one time in five. Of the values that pass, the cheapest stays unless a costlier one is better than it by the same bar, paired over the same seeds. A variant no study trained keeps the sweep's config, and two settings that each pass alone were never trained together, so they are not combined. On the ablation only Ext 1+2 moves, to d_model 128: −0.0048 ± 0.0010 against 64 at seeds 42–44 (95% CI −0.0091 to −0.0005); 256 passes too, but 256 − 128 is +0.0010 ± 0.0009. Base was never trained at 128, so the gain comes from the wider model and says nothing about the extensions (`results/final.md`).

### 3.6 Head/`d_model` divisibility
Fix **`n_heads = 8`** — upstream CSDI's setting, so the gate run matches the published configuration — across the `d_model ∈ {64, 128, 256}` sweep (head_dim = 8/16/32, all valid). State the rule so the ablation doesn't silently break.

---

## 4. Novel Contributions: Technical Specification

### 4.1 Extension 1 — Learned Missingness Pattern Embedding

**CSDI consumes the missingness mask as a raw channel; we test whether a learned structural embedding of the mask adds signal beyond that.** 

**Architecture.** The binary mask $M \in \{0,1\}^{T \times D}$ passes through a small **dual-axis** encoder $\phi_\psi$ — temporal *and* feature attention, mirroring the main denoiser — because block missingness is a *cross-feature* structure a temporal-only encoder cannot represent. Like the denoiser, it keeps **one token per (hour, feature)**: feature attention needs features to attend over, and the output, `(B, T, D, d_model)`, gives every conditioning value its own embedding. A learned feature embedding tells the features apart, and a learned hour embedding gives temporal attention an order, without which it could not tell contiguous hours from scattered ones. The output is scaled by a learned **gate that starts at 0** (ReZero-style, settled at the M4-2 review), so Ext 1 starts out computing exactly what base does and the encoder's output enters only as far as training finds it useful. Untrained, the encoder's output is larger than the denoiser input it is added to (RMS 1.0 against 0.62 per value), and without the gate it would disrupt the start of training for a reason unrelated to the idea.

```python
class MissingnessEncoder(nn.Module):
    """Dual-axis embedding of the conditioning mask (temporal + feature attention)."""
    def __init__(self, n_features, n_timesteps, d_model, n_heads=2, n_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)               # one token per (hour, feature)
        self.feature_emb = nn.Embedding(n_features, d_model)  # which feature a token is
        self.time_emb = nn.Embedding(n_timesteps, d_model)    # which hour it is
        self.temporal = nn.ModuleList([      # dim_feedforward=64, as in the denoiser's layers
            nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=64, batch_first=True)
            for _ in range(n_layers)])
        self.feature = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=64, batch_first=True)
            for _ in range(n_layers)])
        self.gate = nn.Parameter(torch.zeros(()))            # starts at 0: Ext 1 starts as base

    def forward(self, mask):                 # mask: (B, T, D) float
        B, T, D = mask.shape
        x = (self.input_proj(mask.unsqueeze(-1))       # (B, T, D, d_model)
             + self.feature_emb.weight                  # (D, d_model)
             + self.time_emb.weight[:, None])           # (T, 1, d_model)
        for t_layer, f_layer in zip(self.temporal, self.feature):
            x = t_layer(x.transpose(1, 2).reshape(B * D, T, -1))          # attend over time
            x = x.reshape(B, D, T, -1).transpose(1, 2)
            x = f_layer(x.reshape(B * T, D, -1)).reshape(B, T, D, -1)     # attend over features
        return self.gate * x                 # (B, T, D, d_model), added to denoiser input
```

- **Toggle:** `--use_mask_embedding`. Trained end-to-end (not pretrained).
- **Primary evaluation regime:** **block/structured missingness** — Ext 1's headline test, scored on `BlockEvalMasker`'s frozen holdout (§3.1): contiguous 3-hour windows hidden across all 35 features. That synthetic holdout *is* the block-missingness stress test: PhysioNet's own missingness cannot be controlled, so the block structure is imposed on held-out values. The contrast is base vs. Ext 1 in the block-aware training regime (§3.1), so the encoder has been trained on the structure it is scored on. If the embedding helps anywhere, it is here.
- **Control, run only if the block contrast separates** (fixed at the M4-2 review, before any result). Going from base to Ext 1 adds the mask information, but also 106,305 weights (+26%) and a learned per-(hour, feature) vector in the denoiser input, so a gain alone cannot be credited to the mask's structure. If Ext 1's block-aware paired Δ vs. base separates from zero, **Ext 1-blind** is trained in the same regime at seeds 42–44 and scored on `BlockEvalMasker`: the same model with the encoder given an all-ones mask in place of the conditioning mask, so it keeps every weight and loses only the mask information. The claim that the embedding adds signal *beyond* the raw mask channel rests on Ext 1 vs. Ext 1-blind (paired Δ ± SE); if that Δ overlaps zero, the report says the encoder helps but the gain cannot be attributed to mask structure. A null Ext 1 contrast needs no control: there is no gain to attribute.
- **Grid check, same trigger.** `BlockEvalMasker` and the `mix` strategy place blocks on the same 16 fixed 3-hour slots, and an encoder with a learned hour embedding can learn where those slots are. If the block contrast separates, base's and Ext 1's block-aware runs at seeds 42–44 are also scored, without retraining, on a block holdout with the same per-patient count whose windows sit off that grid (shifted 1 hour, M6-3). That holdout cannot hide hour 0 or hours 46–47, since a window over hour 0 would start on the grid, and hour 0 is base's hardest hour (MAE about 0.40 on the gate runs' random holdout, against about 0.20 for a typical hour). So the off-grid Δ is compared with the block holdout's Δ over the same hours, 1–45, read from each run's saved block scoring without another pass, and the block Δ over all hours is reported beside them. A gain that holds on the grid over hours 1–45 but vanishes off it is reported as specific to our grid, not to block missingness.
- **Named risk:** Ext 1 shows ≈0 gain because the base already sees the mask. Mitigated by the dual-axis encoder (richer than the raw channel) and the block-missingness primary regime, trained block-aware (§3.1), and by the gate, so that a disrupted start cannot be what makes it null; if still null, that is a legitimate, reportable finding, not a failure.

### 4.2 Extension 2 — TSLO-Based Continuous-Time Encoding

**The core idea.** For each feature $d$ at each step $t$, compute $\delta_{t,d}$ = hours since feature $d$ was last actually observed (GRU-D-style). On the 48-step hourly grid the *global* step index is uniform, but $\delta$ is **not** — it jumps whenever a feature goes unmeasured. This is the information Ext 2 seeks to exploit.

**Encoding.** $\delta$ is embedded with a **true Time2Vec** encoding — one linear dimension plus $d_k-1$ sinusoidal dimensions, *concatenated:*

$$\text{T2V}(\delta)_k = \begin{cases}\omega_0\delta + \phi_0 & k=0\\ \sin(\omega_k\delta + \phi_k) & 1 \le k \le d_k-1\end{cases}$$

Each (hour, feature) is encoded and projected to `d_model` on its own, so the value at that position is told its own staleness rather than a summary of every feature's. The projection is shared across features; the denoiser's feature embedding tells them apart.

$\delta$ is computed inside the model from the conditioning mask (M5-1), never read from the dataset's `delta_obs`, which still counts held-out targets as observed (§3.1). It goes in as **raw hours** (0 to 48), and the output is scaled by a learned **gate that starts at 0**, as Ext 1's is (§4.1; both settled in M5-2). Raw hours keep the waves informative from the start: with the layers' starting frequencies (at most 1 per hour), $\delta / 48$ would leave each wave nearly flat over its range. But untrained, the linear dimension grows with $\delta$, and the encoder's output is larger than the denoiser input it is added to by an amount that depends on the init seed (RMS 1.26 at $d_k = 16$, from 0.42 to 3.18 over five seeds, against 0.67 per value, on 64 training patients). Without the gate, the paired Ext 2 − base difference at each seed would partly measure how hard that seed's starting $\omega_0$ disrupts the start of training. With it, Ext 2 starts out computing exactly what base does.

```python
class ContinuousTimeEncoding(nn.Module):
    """True Time2Vec of per-feature TSLO; projected to d_model at each (hour, feature), added like a PE."""
    def __init__(self, d_k, d_model):
        super().__init__()
        self.w0 = nn.Linear(1, 1)             # linear component (k=0)
        self.w  = nn.Linear(1, d_k - 1)       # periodic components (k>=1)
        self.proj = nn.Linear(d_k, d_model)   # shared by every (hour, feature)
        self.gate = nn.Parameter(torch.zeros(()))   # starts at 0: Ext 2 starts as base

    def forward(self, delta):                 # delta: (B, T, D) TSLO in hours
        d = delta.unsqueeze(-1)               # (B, T, D, 1)
        t2v = torch.cat([self.w0(d), torch.sin(self.w(d))], dim=-1)  # (B,T,D,d_k)
        return self.gate * self.proj(t2v)                            # (B, T, D, d_model)
```

- **Toggle:** `--use_time_encoding`. The encoding is **added to the denoiser input** like a positional encoding — it does **not** touch the attention logits.
- **Size:** $d_k = 16$ (`model.time_encoding_dk`): 15 waves whose starting frequencies span the 0–48 h range, for 1,121 weights at `d_model` 64 (Ext 1 adds 106,305). Not tuned; no ablation row sweeps it.
- **Primary evaluation regime:** high-autocorrelation variables, where recency matters most: heart rate and, standing in for SpO2 (not one of our 35 features; SaO2, a sparse lab, is), systolic arterial pressure (SysABP), the densest vital after HR apart from urine output (settled in M5-2). **Outcome (`M9-2`): not supported.** Ext 2 − base is +0.0008 ± 0.0005 on HR (an SE-separated harm, M7-2) and +0.0001 ± 0.0005 on SysABP (no significant effect). Over the 11 trusted variables charted often enough to measure an hourly autocorrelation, Spearman's ρ between it and Ext 2's relative Δ is +0.22 (p = 0.52), the opposite sign to the hypothesis and indistinguishable from none, and the same with each patient's mean removed (`results/per_variable.md`).

### 4.3 Extension 3 (Stretch) — Studentized, Patient-Level Conformal Intervals

Post-hoc, no retraining. Two key decisions ensure its validity:

1. **Patient-level exchangeability.** Split calibration/test **by patient**. The nonconformity score is aggregated at the **patient** level. Position-level coverage is reported afterward as a secondary empirical check, not as the guarantee.
2. **Studentized scores (use the spread CSDI discards).** With $K=50$ posterior draws, compute per-position mean $\hat\mu$ **and std $\hat\sigma$**, and score $s = |x_{\text{true}} - \hat\mu| / (\hat\sigma + \varepsilon)$. Intervals are **adaptive**: $[\hat\mu - \hat q\,\hat\sigma,\ \hat\mu + \hat q\,\hat\sigma]$. 

Report at $1-\alpha = 0.90$: empirical coverage (target ≥ 90%), mean interval width, and coverage stratified by patient missingness rate.

**Outcome (`M9-3`):** run on Ext 1+2 at d_model 64 (seeds 42–46) and 128 (seeds 42–44), both holdouts, calibrating on 1,000 patient-level splits of the 799 scored test patients (400 calibrating). A patient's score is the ⌈0.9m⌉-th smallest of its m held-out scores, and the interval carries the score's guard, $\hat\mu \pm \hat q\,(\hat\sigma + \varepsilon)$ with $\varepsilon = 10^{-6}$, so a value is inside exactly when its score is at most $\hat q$. Patient coverage is 89.9–90.1% on every run, within Monte Carlo error of the 361/401 = 90.02% the method gives; position coverage, the secondary check, is 95.5–96.3% per run. Against the plain score $|x - \hat\mu|$ at the same coverage, studentizing narrows the interval at d_model 64 by 22% (random) and 12% (block) (25% and 12% at d_model 128), and brings the most-missing quartile's coverage from 81.1% to 85.4% (random) and from 85.5% to 90.5% (block), each about ±2 points from the quartile's 200 or so patients. The width target (§6) is not met on random; on block it is met over all patients only through the 12 with a known bad value, so it is not asserted (`README.md`, Conformal intervals; `results/conformal.md`).

**Gate:** attempt only if the combined model (Ext 1+2) is stable with test MAE ≤ ~0.24 @10% by **end of Week 8 (Nov 25)**. Otherwise cut cleanly — it does not weaken the core project — and redirect that time to per-variable analysis and uncertainty fan plots. **Passed (`M8-3`, decided Nov 26 by all three): go.** Ext 1+2's test MAE @10% is 0.2186 ± 0.0005 over seeds 42–46, every seed under 0.24 (largest 0.2200), every run healthy over its full 200 epochs; `results/conformal_gate.md` holds the evidence and `M9-3`'s Week-9 plan.

---

## 5. Timeline (10 weeks, anchored to the four due dates)

Nominal cadence ~3 hrs/student/week. 

### Phase 1 — Foundations & Proposal (Weeks 1–2)

**Week 1 · Sep 30 – Oct 7 — Setup, data, proposal drafting**
- **All (day 1):** Register on PhysioNet (all three), pull Set A from the legacy archive in parallel; read CSDI §§3–4 together; B reads Time2Vec. Agree repo layout (`data/ models/ diffusion/ eval/`), fix and log the **`EvalMasker` seed**.
- **A:** Data loader → `(N, 48, D)`; **compute and store per-feature TSLO $\delta$**; per-variable **z-score** (train stats). uv env (py≥3.10, torch≥2.1, einops, wandb) — deps in `pyproject.toml`, pinned in `uv.lock`, reproduced via `uv sync`.
- **B:** Fork and stand up the reused CSDI repo; get it running on a toy batch; **cite the source in the README now**.
- **C:** `EvalMasker` + `TrainMasker` (§3.1) with the leakage/immutability unit tests; MAE/RMSE (masked, standardized).
- **All (writing):** Draft the **Proposal** from §§1–8.
- **▶ DELIVERABLE — Proposal due Wed Oct 8.**

**Week 2 · Oct 8 – Oct 14 — Diffusion process, objective, baselines start**
- **A:** Training loop on the **reused** diffusion process (`TrainMasker → reused forward noising → denoiser → masked loss → clip → step`), with `TrainMasker` replacing upstream's internal masking; numerically check the reused quad schedule's forward-noising variance. No schedule or `q_sample` of our own (§0). Then `BlockEvalMasker`, the frozen block-missingness holdout (§3.1), which must land before Week 4's Ext 1 overfit check uses it.
- **B:** Adapt the reused model to our tensor shapes and conditioning; thread the `mask_emb`/`time_enc` hooks (both default `None`) through its loss and sampler paths to the denoiser.
- **C:** Mean + forward-fill baselines recorded; shape/NaN check of the reused reverse sampler, driven through `EvalMasker`.

### Phase 2 — Base Reproduction & Extension 1 (Weeks 3–4)

**Week 3 · Oct 15 – Oct 21 — Base CSDI reproduction**
- **A + B:** Get the adapted base CSDI training and converging below forward-fill; log grad norms; no explosion/collapse in first 500 steps.
- **C:** BRITS baseline (or simplified bi-GRU fallback, noted); wandb tracking live (loss/step, val MAE-RMSE per validation pass, grad norms, config).

**Week 4 · Oct 22 – Oct 28 — Gate + Extension 1 + interim drafting**
- **A + B (baseline hardening, ~6 hrs across the two):** Drive base CSDI to the **reproduction gate** (§3.4): ≤ ~0.24 @10%, ≥3 seeds. This is the fiddly dual-axis core everything is measured against; it ends on the gate, not on "converging."
- **C:** Implement `MissingnessEncoder` (§4.1), wire via `mask_emb`; confirm nonzero gradients reach it; overfit sanity check (10-patient subset trained and scored on `BlockEvalMasker`'s targets, MAE < 0.1 in 50 epochs of 20 steps each, since 10 patients are one batch; base run the same way for scale).
- **All (writing):** Draft **Interim Report** — baselines, protocol, gate status, Ext 1 preliminary (mechanical-health, single-seed; *not* an effect claim).
- **▶ DELIVERABLE — Interim Report due Wed Oct 29.** Must include a **passed gate**; if the gate is not passed, the interim says so honestly and Week 5 becomes baseline debugging (§3.4).

### Phase 3 — Extension 2 & Combined Model (Weeks 5–6)

**Week 5 · Oct 29 – Nov 4 — Extension 1 complete, Extension 2 start**
- **A:** Implement `ContinuousTimeEncoding` on TSLO (§4.2); add via `time_enc`; validate on high-autocorrelation variables. Gate here is **mechanical** (gradients flow, loss drops, no NaNs) — *not* effect detection (that waits for 5 seeds).
- **B:** Feed TSLO $\delta$ through the pipeline at train and inference; confirm $\delta$ stays aligned to observations after masking (a misalignment silently corrupts Ext 2).
- **C:** Preliminary single-seed runs of base / Ext1 / Ext2 for health only.

**Week 6 · Nov 5 – Nov 11 — Combined model, ready for the seed sweep**
- **A:** Combined Ext 1+2; confirm both hooks compose and the model runs with all four toggle combinations.
- **B + C:** Stand up the **paired-seed harness** (§3.3): one driver runs all four variants at each of seeds 42–46 sharing data order and RNG, plus base and Ext 1 in the block-aware regime (`TrainMasker`'s `mix` strategy, §3.1). Dry-run at 20 epochs to confirm pairing and logging.
- **Ext 1 track:** build §4.1's two attribution checks ahead of need, the Ext 1-blind toggle and the off-grid block holdout, so that if Week 7 triggers them, Week 8 spends only compute.

### Phase 4 — Evaluation, Ablation, Runtime (Weeks 7–8)

**Week 7 · Nov 12 – Nov 18 — Full paired 5-seed training**
- **A:** Full training (upstream's fixed 200 epochs, final weights scored, §3.1) for all four variants × seeds 42–46 (20 runs), plus base and Ext 1 in the block-aware regime × seeds 42–46 (10 runs): 30 in total. Then base's final weights in the random regime are scored at 50% and 90% too, the robustness columns of §6's sweep-base CSDI row (10 passes); this comes last and is the first cut, to seeds 42–44 as in the gate, if compute runs short.
- **B:** Populate the **headline table** — mean ± SE and **paired Δ vs. base with its SE** and 95% CI, each extension's gate beside its Δ (§3.5); stratify by missingness type, scoring every run under both frozen holdouts (random `EvalMasker`, block `BlockEvalMasker`, §3.1). Main effects confirmatory, interaction exploratory.
- **C:** Qualitative trajectories (5 patients × 3 variables: HR, serum sodium, GCS); temporal coherence vs. mean/forward-fill.

**Week 8 · Nov 19 – Nov 25 — Ablation + runtime**
Three **one-factor sensitivity studies** on the **best** variant, plus mask-encoder size only where it's defined:

| Study | Values | Variants | Seeds | Runs |
|---|---|---|---|---|
| Headline | — | all 4 | 5 | 20 |
| Block-aware regime (§3.1) | — | base, Ext 1 | 5 | 10 |
| `d_model` | 64 / 128 / 256 | best only | 3 | 9 |
| Diffusion steps `T` (each a full retrain) | 50 / 100 / 200 | best only | 3 | 9* |
| Mask-encoder layers | 1 / 2 / 3 | the **two** with an encoder | 3 | 18 |
| Ext 1 attribution checks, only if triggered (§4.1) | — | Ext 1-blind | 3 | 3† |

\*If compute is tight, sweep `T` at a single `d_model` and state it. Total ≈ 35–40 runs, not 180. †Block-aware, plus 6 off-grid scoring passes of Week 7's block-aware runs (no retraining). Cells whose paired-Δ error bars overlap are reported **null**, not dropped.

Settled at the `M8-1` review (Nov 25, before any ablation run): the mask-encoder-layers study trains each of the two variants in its own regime, Ext 1+2 random (the only regime it is trained in) and Ext 1 block-aware (its primary regime, §3.1, §4.1), each scored on both holdouts and compared with the sweep's run of its own cell; and the `T` study moves only the number of steps, so the schedule keeps upstream's β range (quad, 1e-4 to 0.5) and a longer chain spends more of its steps near pure noise (§8, Limitations).
- **A:** Inference-latency profile per variant × `d_model`; **MAE-vs-inference-time plot** (the runtime contribution — see §7). It comes before the conformal stretch: if Week 8 runs late, the plot is finished first.
- **Ext 1 track, only if Week 7's block-aware Ext 1 contrast separated:** §4.1's control (Ext 1-blind, block-aware, seeds 42–44) and grid check (off-grid scoring of the block-aware base and Ext 1 runs, seeds 42–44), about 8.5 h of compute on the sweep's GPU (§8) in parallel with the ablation; otherwise recorded as not triggered.
- ⚠️ **Conformal gate check** at end of week (§4.3).

### Phase 5 — Stretch, Presentation, Final Report (Weeks 9–10)

**Week 9 · Nov 26 – Dec 1 — (Thanksgiving-light) Final eval, stretch, slides**
- **A:** Final best-config eval per variant → final results table.
- **B:** Per-variable MAE (all 35): top-5 / bottom-5 improvers; hypothesize Ext-2 gains concentrate on high-autocorrelation variables.
- **C (if gate passed):** Studentized patient-level conformal (§4.3): coverage, width, coverage-by-missingness-rate. Else: uncertainty fan plots.
- **All:** Build and rehearse the **presentation**; assign speaking parts.
- **▶ DELIVERABLE — Presentation due Tue Dec 2.**

**Week 10 · Dec 2 – Dec 9 — Final report & code cleanup**
- **A:** README with one-command reproduction per variant (command→reported-result table); fixed/logged seeds; docstrings on every class/function; uncertainty fan plots (20 draws + 90% conformal band if completed).
- **B + C:** Write the **Final Report** (structure in §8).
- **▶ DELIVERABLE — Final Report due Wed Dec 10.**

---

## 6. Baselines & Targets (corrected scale)

CSDI is benchmarked at three masked-value rates, not one number. Headline rate is **10%** (matches our blackout protocol); 50/90% are robustness. Baseline-of-baselines numbers (BRITS, V-RIN) are **cited, not re-derived**, so they carry no SE of ours. The table is the random holdout; every model we run ourselves (mean, forward-fill, our BRITS, all CSDI variants) is also scored on the block holdout at the same 10% rate (§3.1), which has no published counterpart. Mean and forward-fill are measured on our test split (M2-3), and our BRITS on the same split over seeds 42–46 (M3-3; its 50% number is inflated by a bad pH spreading into PaCO2, §8); our reproduced CSDI's 10% number is the gate's, base CSDI over seeds 42–44 on the same split (M4-1), and the sweep-base row is base CSDI retrained on the sweep's GPU over seeds 42–46, with all three rates from those same runs (M7-1); the README has their validation numbers and RMSE, and forward-fill's 10% validation MAE, 0.437, is the Week-3 "below forward-fill" bar.

| Model | MAE @10% | MAE @50% | MAE @90% | Source |
|---|---|---|---|---|
| Mean imputation | 0.705 | 0.713 | 0.711 | our run (floor) |
| Forward fill | 0.449 | 0.488 | 0.591 | our run |
| BRITS | 0.284 | 0.368 | 0.517 | Tashiro 2021, Table 3 |
| BRITS (ours) | 0.267 ± 0.001 | 0.421 ± 0.004 | 0.538 ± 0.002 | our run, seeds 42–46 (M3-3) |
| V-RIN | 0.271 | 0.365 | 0.606 | Tashiro 2021, Table 3 |
| CSDI (paper) | 0.217 | 0.301 | 0.481 | Tashiro 2021 |
| CSDI (independent reimpl.) | 0.228 | 0.319 | 0.530 | CFMI 2025 |
| **CSDI (ours, reproduced)** | 0.222 ± 0.004 | — | — | our run, seeds 42–44 (M4-1) — **the gate, passed** |
| **CSDI (ours, sweep base)** | 0.2197 ± 0.0012 | 0.3097 ± 0.0010 | 0.4800 ± 0.0017 | our run, seeds 42–46, A100 + TF32 (M7-1) |
| **+ Ext 1 (mask emb.)** | 0.2195 ± 0.0010 | — | — | our run, 5 paired seeds (M7-2) |
| **+ Ext 2 (TSLO enc.)** | 0.2228 ± 0.0028 | — | — | our run, 5 paired seeds (M7-2) |
| **+ Ext 1 & 2 (ours)** | 0.2186 ± 0.0005 | — | — | our run, 5 paired seeds (M7-2) |
| **+ Ext 1 & 2 at d_model 128 (best config)** | 0.2134 ± 0.0009 | — | — | our run, seeds 42–44 (M8-1, M9-1); not paired with the rows above |

The extension rows are the random training regime. Their paired Δs vs. base, block-holdout scores and the block-aware regime are in `results/headline.md` (README, The headline table). No extension separates as a gain: the paired Δs are −0.0002 ± 0.0018 (Ext 1), +0.0031 ± 0.0019 (Ext 2, an SE-separated harm whose 95% CI includes 0) and −0.0011 ± 0.0013 (Ext 1 & 2). The d_model 128 row is Ext 1 & 2's best config (§3.5; `results/final.md`, M9-1's final table): 0.0048 ± 0.0010 better than Ext 1 & 2 at d_model 64 on the same seeds, for 1.43 times the inference time (M8-2). Base was never trained at 128, so the gain comes from the wider model and says nothing about the extensions.

**Performance targets** (headline 10%, all "ours" rows mean ± SE; an extension "counts" only if the **paired Δ** error bar separates from zero):

| Model | Target MAE @10% | Δ vs. our base |
|---|---|---|
| CSDI (ours, reproduced) | 0.22–0.24 | — (the gate) |
| + Ext 1 only | 0.21–0.23 | −0.01 to −0.02, SE-separated |
| + Ext 2 only | 0.21–0.23 | −0.01 to −0.02, SE-separated |
| **Full (Ext 1 + 2)** | **0.20–0.22** | **best, SE-separated** |

Outcome (M7-2): no extension reached its Δ target. Every confirmatory 95% CI rules out a gain of 0.01: the largest gain any allows is 0.0053 (Ext 1, random regime), and 0.0018 for Ext 1's block contrast.

| Stretch | Target |
|---|---|
| Conformal coverage @ 90% | empirical ≥ 90% (patient-level) |
| Mean interval width | narrower than 2× full-model RMSE, adaptive by uncertainty |

Outcome (M9-3): coverage met, within Monte Carlo error (89.9–90.1% on every run, against the 90.02% the method gives). Width not met on the random holdout: 1.380 ± 0.008 against 2 × RMSE 1.059 ± 0.045 (Ext 1+2, d_model 64, standardized units). On block it is met over all patients, 2.273 against 6.587, but only because the 12 patients with a known bad value make the RMSE five times what it is without them (2 × RMSE 1.235), so, like M9-1's interaction, it is not asserted. The width does adapt to the posterior's spread: 22% narrower than the plain-score reference on random and 12% on block, at the same coverage.

Two honest notes for the report: (1) expected extension gains (~0.01–0.02) are the same magnitude as CSDI's documented masking sensitivity — which is *why* masking is frozen and seeds are paired; (2) independent reimplementations land ~5% above the paper and say so, so our base near 0.22–0.24 is the documented norm, not a failure.

---

## 7. Rubric Alignment & the Honesty/Performance Strategy

| Rubric line (pts) | How this plan scores it |
|---|---|
| Data prep/curation (10) | Parsing, TSLO, z-scoring, dual-mask + tests. Covered. |
| Difficulty of NN design (25) | Dual-axis denoiser + two architectural extensions. Effort redirected from reproduction to extensions via reuse. |
| Clean reproducible code (20) | CLI toggles, unit tests, fixed/logged seeds, command→result README, single canonical class names, code matching the math. |
| **High performance (25)** | **See strategy below.** |
| Presentation (10) | Proposal + interim + rehearsed slides now exist as tasks; report structure in §8. |
| References (10) | CSDI, Time2Vec, BRITS, DDPM, conformal, V-RIN, SADI, CFMI, "Beyond Random Missingness." Solid. |

**The high-performance strategy (deliberate, not spin).** This rubric line pays for *performance*, and rigorously reporting a null does not obviously earn it. We resolve the tension by guaranteeing at least one true positive performance story and framing the rest as method quality:
1. **Lead with benchmark reproduction** — hitting ~0.22 @10% *is* a strong, gradeable result on its own.
2. **Make the runtime/compute-quality plot prominent** — "running time" is explicitly named in this rubric line; the MAE-vs-latency curve is a contribution most teams won't have. It leads the presentation, and its results lead the report's abstract beside the reproduction, and it is finished before the conformal stretch starts.
3. **Evaluate each extension in its best honest regime as a *primary* result** — block missingness for Ext 1, high-autocorrelation variables for Ext 2 — giving each its best legitimate shot at an SE-separated gain.
4. **State the significance bar up front**, so a flat pooled result reads as rigor, not failure. Each null carries its 95% CI and its extension's gate (§3.5), so it says what gain it rules out and how far the extension's gate moved.

Go in eyes-open: if every extension comes back null, the benchmark match + runtime analysis must carry the 25 points — and they can.

---

## 8. Deliverables, Report Structure, Risks

### Deliverables
Proposal (Oct 8) · Interim Report (Oct 29) · Presentation (Dec 2) · Final Report (Dec 10) · Modular PyTorch repo (four CLI-toggled variants, tests, reproducible scripts, cited CSDI source) · Baseline suite · Reproduced+gated CSDI · Ext 1 · Ext 2 · Full model · Restructured ablation + runtime plot · Conformal module (stretch).

### Final Report structure
The course's outline (settled at the `M10-2` review, Dec 9, replacing the seven parts this section listed before): the ACM template (`acmart`, `sigconf`), at most 8 pages, in `Docs/final_report.tex`, which compiles from the repository (`tectonic final_report.tex` in `Docs/`).
1. Abstract — the problem, both extensions and the paired design, with the results up front: the reproduction, each extension's null and the largest gain its CI allows, their inference cost, the best config, and the conformal coverage (§7).
2. Problem Statement — imputation in clinical TS; limits of deterministic methods; why diffusion; the task (two frozen holdouts, standardized MAE); the research questions.
3. Related Work — CSDI, BRITS, V-RIN, Time2Vec, conformal; our contribution distinguished from each.
4. Architecture and Its Significance — CSDI background, reused and cited; Ext 1 (honest framing, dual-axis encoder); Ext 2 (TSLO + true Time2Vec, why no attention bias); the gates that start at 0; Ext 3 (studentized patient-level conformal, if done); why the design makes each paired difference attributable.
5. Evaluation Results — dataset, **normalization**, dual-mask protocol (random and block holdouts, two training regimes), **paired 5-seed** design, baselines, headline table (paired Δ ± SE with 95% CIs, and the extensions' gates; §3.5), main effects vs. exploratory interaction, nulls stated as findings, ablation, per-variable, runtime, coverage.
6. Limitations and Future Scope — limitations: patient-level exchangeability; grid vs. native-timestamp choice for TSLO; reduced scale vs. published; single dataset; the ablation's `T` study keeps upstream's β range (quad, 1e-4 to 0.5), so the share of steps where the data's signal is under 5% grows from 16% at T = 50 to 46% at T = 200, and since training draws its timesteps uniformly, a `T` result mixes finer steps with a shift of training toward pure noise rather than measuring a finer discretization of one noise curve (README, The ablation); the holdouts never depend on the values: every scored value is a recorded value hidden by a coin flip (random holdout) or a randomly placed slot (block holdout), so both are missing completely at random by construction, and informative missingness, where whether a value is missing depends on other recorded values (MAR) or on the value itself (MNAR, e.g. a lab not ordered because it would have been normal), is untested; real gaps have no ground truth to score, so testing it needs a simulated mechanism, whose results would hold only for that mechanism; block missingness is synthetic (one window shape, on a fixed grid of 16 three-hour slots, imposed on held-out values), and the block-aware regime trains on that same shape and grid, which Ext 1's learned hour embedding can pick up (§4.1, grid check); known data-entry errors kept in the raw data to match upstream (10 pH values such as 733–735, 73 Temp values such as −17.8, one K of 22.9, two PaO2 values of 0 and 7.47, the second a pH swapped with that hour's PaO2 of 187), which widen pH's and Temp's scaling so the two count for less than they should in pooled standardized MAE, make their per-variable MAE unreliable, and inflate RMSE wherever a bad value is scored or carried forward (README, Dataset); in any model that predicts across features at the same hour, a visible bad pH also spreads into that hour's PaCO2 and PaO2 guesses (BRITS misses a PaCO2 by 6,796 standardized units next to a pH of 735; README, Learned baseline); CSDI's attention does not spread it across features, but carries it along pH in time by a seed-dependent amount (on the gate runs, seed 42 misses a held-out pH of 7.33 by 153 standardized units three hours after a visible 735, which is 64% of its squared error; README, The reproduction gate). Future scope: per-feature TSLO attention bias; native-timestamp irregular grid; evaluation under informative missingness, on a simulated MAR or MNAR holdout.

### Risk register
| Risk | Likelihood | Mitigation |
|---|---|---|
| Base CSDI misses the gate (>~0.24 @10%) | Medium | Reuse + adapt; 2 students in Week 4; ≥3-seed gate; freeze extensions until passed. **Passed in Week 4 (M4-1): 0.222 ± 0.004 over seeds 42–44.** |
| **Ext 1 ≈0 gain (base already sees mask)** | Medium | Dual-axis encoder; block-missingness as primary regime (frozen `BlockEvalMasker` holdout), with base and Ext 1 trained block-aware so the encoder sees the structure it is scored on (§3.1); output gated from 0, so a disrupted start cannot cause the null (§4.1); null is a reportable finding. **Happened (M7-2): Ext 1's block contrast is +0.0007 ± 0.0009 (95% CI −0.0018 to +0.0031), and its random-regime Δ −0.0002 ± 0.0018; both reported as "no significant effect".** |
| **Ext 1 gain comes from size or our grid, not mask structure** | Medium | Fixed before any result (M4-2 review): if the block contrast separates, Ext 1-blind (same weights, no mask information) and an off-grid block holdout test it (§4.1); a gain they explain is reported as such. **Not triggered (M7-2): the block contrast did not separate, so M8-4's checks do not run.** |
| Sweep compute (30 runs) exceeds GPU time | High | Timed by M6-2's timing test (`results/timing/`) on the paired GPU, Colab's G4 runtime (NVIDIA A100-SXM4-80GB) with TF32 on (§3.3): a 200-epoch run trains in about 25 min (base) to 36 min (Ext 1+2), plus about 14 min for its 20 validation passes, and a 100-draw scoring pass over the 800 test patients at the frozen batch of 16 takes about 39 min. So the Week-7 sweep is about 67.5 h (322 h on a T4): 15 h of training, 7 h of validation and 45 h of test scoring, which is about 39 h for the 60 passes under the two holdouts and about 6.5 h for base's 10 passes at 50%/90%. The finished sweep measured 67.5 h (`results/sweep_manifest.json`): 15.2 h of training, 7.1 h of validation, 38.9 h of scoring at 10% and 6.3 h at 50%/90%. The dry run, estimated at 16.4 h, took 16.5 h (Nov 17, its 12 cells back to back), so the estimates hold. Compute units: G4 costs 8–9 units an hour (Colab's Resources panel, read at the dry run), so the sweep needs about 540–610 units, and §4.1's control and grid check, if they run, about 70 more. The timing session cost 2.5 units and the dry run with its rerun check (about 18 h) about 145–160; Jake had 190 at the pick (Nov 15) and will buy more if needed. Every paired run goes on that one GPU model, and a laptop does not stand in (on an Apple M4 with an 8-core GPU, M5-3's first Ext 1 run took 2.6 times as long per validation pass as base on the M4 Pro; rerun on the M4 Pro, it took as long as base). Block-aware runs go after the 20 headline runs; if time runs out, drop them to 3 seeds and label the block contrast exploratory, stated as such. Base's 50%/90% scoring (those 10 passes) goes last and is cut first, to seeds 42–44. If Ext 1's block contrast separates, §4.1's control and grid check run in Week 8 on a session of their own on the sweep's GPU (§3.3), in parallel with the ablation: Ext 1-blind at seeds 42–44 (costed at Ext 1+2's timings, as the timing test costs Ext 1: about 1.5 h a run with its validation and block scoring pass, so about 4.5 h) and 6 off-grid scoring passes (about 4 h). |
| Extension gain within seed noise | Medium-High | **Paired** 5 seeds; report SE of the paired Δ; overlapping bars → null, not spun. **Happened (M7-2): no extension separates as a gain. The four contrasts vs. base that separate are harms with 95% CIs that include 0, and a post-hoc read puts most of them on the 12 test patients with known bad values.** |
| **Interaction not resolvable at 5 seeds** | Medium | Scope confirmatory claims to main effects; interaction exploratory. |
| Masking choice confounds the delta | Medium | Frozen holdouts (`EvalMasker`, `BlockEvalMasker`); `TrainMasker` randomized (§3.1). |
| Ablation labor under-budgeted | Medium | Restructured to ~35–40 runs; drop to 3 seeds/cell if tight and state it; runtime hours are a real line item. |
| Deliverable milestones missed | Medium | Proposal/interim/slides are explicit tasks with owners and dates in §5. |
| Conformal not reached | Medium | Explicit stretch; gated at end of Week 8; cut cleanly. **Gate passed (`M8-3`, Nov 26): go; `M9-3` starts after `M8-2`'s plot, aiming at the presentation and, in any case, the final report.** |
| PhysioNet DUA wall | Low | Legacy archive Set A (open CSVs); if a DUA appears it's sign-and-download, not CITI. Register day 1, all three. |
| TSLO misaligned after masking | Medium | Week-5 alignment check; unit test $\delta$ against observations. **Tested in M5-1:** $\delta$ is recomputed from the conditioning mask inside the model, so a held-out target counts as unobserved on the training, validation and sampler paths. |

---

## 9. Key References
- Tashiro et al. (2021). *CSDI.* NeurIPS. arXiv:2107.03502
- Kazemi et al. (2019). *Time2Vec.* arXiv:1907.05321
- Cao et al. (2018). *BRITS.* NeurIPS.
- Che et al. (2018). *GRU-D (Recurrent NN for multivariate TS with missing values).* Sci. Rep. — TSLO / decay motivation.
- Ho et al. (2020). *DDPM.* NeurIPS.
- Angelopoulos & Bates (2021). *A Gentle Introduction to Conformal Prediction.* arXiv:2107.07511
- CFMI (2025). arXiv:2506.09258 — independent CSDI reimplementation.
- *Beyond Random Missingness* (2025). arXiv:2405.17508 — masking sensitivity.
- SADI (2024). PMC11391213 — 5-seed (42–46) convention.
- Silva, Moody, Mark & Celi (2012). *Predicting Mortality of ICU Patients: The PhysioNet/Computing in Cardiology Challenge 2012* (v1.0.0). PhysioNet, Open Data Commons Attribution License v1.0. https://physionet.org/content/challenge-2012/1.0.0/
- Silva, Moody, Scott, Celi & Mark (2012). *Predicting In-Hospital Mortality of Patients in ICU: The PhysioNet/Computing in Cardiology Challenge 2012.* Computing in Cardiology.
- Pollard et al. (2026). *PhysioNet as a global platform for biomedical research.* Nature Health 1(8), 792–795. doi:10.1038/s44360-026-00096-z — PhysioNet's standard citation.
- CSDI reference implementation (fork + cite in README).
