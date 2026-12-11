# Method: the reused CSDI model and our two extensions

The first section is the team's shared note on CSDI's objective, written at the M1-4 kickoff. The others were moved out of the [README](../README.md) on Dec 8 (M10-1), to keep it short. The README's [documentation index](../README.md#documentation) lists each one by name with a summary, so a citation such as "README, The four variants" still finds it. The text is as it was, apart from its links.

## Background: CSDI's training objective

A summary of CSDI §§3–4: Tashiro, Song, Song, Ermon (2021), *CSDI: Conditional Score-based
Diffusion Models for Probabilistic Time Series Imputation*, NeurIPS — arXiv:2107.03502.

CSDI casts imputation as **conditional generation**: it learns the distribution of the
missing (target) values *conditioned on* the observed values, rather than regressing a
single point estimate. It does this with a DDPM-style diffusion process applied **only to
the target values**, while the observed values are kept noise-free and fed in as
conditioning. Training is **self-supervised**: each iteration randomly partitions the
*observed* entries into a conditioning subset and an imputation-target subset, adds
Gaussian noise to the targets at a randomly sampled diffusion step `t`, and trains a
denoiser `ε_θ` to predict that added noise, conditioned on the observed values, the
observation mask, and `t`. The loss is the standard denoising (noise-prediction) MSE,
evaluated **only at the target positions** — so CSDI never trains on, or leaks, the values
it must impute. The denoiser itself is a transformer with **two-dimensional attention**
(one axis over time, one over features), letting it exploit correlations across both
timesteps and variables. At inference, the learned reverse process starts from Gaussian
noise at the missing positions and denoises step by step, conditioned on the observed
values, to **sample** an imputation; running the reverse process multiple times yields a
*posterior* of plausible imputations whose spread is a usable uncertainty signal (the
spread Extension 3's conformal wrapper reuses).

### How this maps onto our project

- **Two-mask protocol (PROJECT_PLAN §3.1):** CSDI's self-supervised conditioning/target split is exactly
  our `TrainMasker` (fresh split each iteration). Our `EvalMasker` adds a *separate*, frozen
  10% target holdout for scoring, which CSDI's own setup does not pin.
- **The extensions hook the denoiser *input*, not the objective:** Ext 1 (`mask_emb`) and
  Ext 2 (`time_enc`) are added to the denoiser input; the noise-prediction objective above
  is unchanged, which is what keeps base / Ext1 / Ext2 / Ext1+2 directly comparable.
- **Two-dimensional attention** is the structure Ext 1's dual-axis `MissingnessEncoder`
  deliberately mirrors (temporal + feature), because block missingness is cross-feature.

## Denoiser input-hook contract

Frozen at the M1-4 kickoff so the data, architecture, and evaluation tracks can proceed in
parallel without waiting on each other. The reused CSDI denoiser's `forward` **must** accept
two optional hooks, both defaulting to `None`:

| Hook | Produced by | Shape | How it enters the denoiser |
| --- | --- | --- | --- |
| `mask_emb` | `MissingnessEncoder` (Ext 1, `--use_mask_embedding`) | `(B, T, D, d_model)` | **added to the denoiser input** |
| `time_enc` | `ContinuousTimeEncoding` (Ext 2, `--use_time_encoding`) | `(B, T, D, d_model)` | **added to the denoiser input** |

```python
# models/csdi/diff_models.py (M2-2)
def forward(self, x, cond_info, diffusion_step, *, mask_emb=None, time_enc=None):
    # When a hook is None the denoiser behaves exactly as the reproduced base CSDI,
    # so base / Ext1 / Ext2 / Ext1+2 are the four toggle combinations of one model.
    ...
```

Rules:

- Both hooks default to `None`; with both `None` the model **is** the reproduced base CSDI.
- Each hook is **added to the denoiser input** like a positional encoding — it does **not**
  modify the attention logits (PROJECT_PLAN §4.2).
- Each hook gives every (hour, feature) its own `d_model` vector, so the value at that hour
  and feature gets its own embedding. Both extensions encode per-value quantities (which
  values are hidden, how stale each feature is), and a vector shared by every feature at an
  hour could not say which feature it describes.

**Who computes the hooks** (settled in M2-1). The extensions belong to the model, not to the
training loop:

- `models.build_model(config, device)` is the one place the model is built. It reads the
  extension toggles (`model.use_mask_embedding`, `model.use_time_encoding`) once and builds
  each enabled extension's module into the model, after the parts every variant shares and
  each from the init-RNG state right after them (see
  [Random streams](training.md#random-streams-seed-pairing)). Both extensions exist since M5-2, so every
  toggle combination builds; until then, an extension's toggle raised `NotImplementedError`
  instead of silently training the base model.
- The model computes `mask_emb` and `time_enc` itself, on both its training-loss path and its
  sampler path, and hands them to the denoiser.
- Every variant is therefore trained and scored through the same calls, and neither passes a
  hook: `loss = model(batch, generator=streams.diffusion)` in the training loop, and
  `eval.EvalSampler` (which calls `model.evaluate`) at evaluation. A batch carries upstream's
  four keys and nothing else: `observed_data`, `observed_mask`, `gt_mask` (the conditioning
  mask) and `timepoints`.
- **Both hooks are computed from the conditioning mask** (`gt_mask`, which `CSDI_base` calls
  `cond_mask`), never from `observed_mask` or the dataset's `delta_obs`. Those two still
  include the held-out targets, so an extension that read them would know where the targets
  are, which is the leak PROJECT_PLAN §3.1 rules out. For Extension 2 this means TSLO δ is
  recomputed from the conditioning mask for every batch, not read from `delta_obs` (M5-1):
  `CSDI_base.get_time_enc` runs `models.time_encoding.tslo`, which is
  `data.physionet.compute_tslo`'s rule in torch, on `cond_mask`, on the batch's device. A
  held-out target therefore counts as unobserved: δ keeps counting from the last value the
  model can see.

**Where the hooks travel** (M2-2). The frozen calls above stay as they are; the hooks run
inside the model, from the two places `CSDI_base` calls the denoiser:

```text
training    model(batch, generator=...)              # frozen, M2-1
              -> calc_loss(..., mask_emb=None, time_enc=None)        # one denoiser call
              -> diffmodel(x, side_info, t, mask_emb=..., time_enc=...)
validation  model(batch, is_train=0, generator=...)
              -> calc_loss_valid(..., mask_emb, time_enc)            # calc_loss at every step
evaluation  model.evaluate(batch, n_samples, generator=...)   # frozen, via EvalSampler
              -> impute(..., mask_emb=None, time_enc=None)           # every reverse step
              -> diffmodel(x, side_info, t, mask_emb=..., time_enc=...)
```

An extension adds its module in `build_model`, computes its hook from `cond_mask` inside
`forward` and `evaluate`, and hands it to `calc_loss` or `impute`. Extension 1 does this
since M4-2 (see [Extension 1](#extension-1-missingnessencoder-m4-2)), and Extension 2 since
M5-2 (see [Extension 2](#extension-2-continuoustimeencoding-m5-2)): M5-1 put its path in
place, `forward` and `evaluate` computing δ from `cond_mask` and handing it to
`self.time_encoder`, and M5-2 builds that encoder. Each hook is computed once per call and the
same tensor is used at every reverse step, since it depends on the conditioning mask and not on
the diffusion step.

Shapes, since the axes swap on the way in:

- Our data is `(B, T, D)`. `CSDI_base.process_data` turns it into `(B, D, T)`, and the
  denoiser's stream is `(B, channels, D, T)`.
- A hook is `(B, T, D, channels)`, in our axis order: one vector per hour and feature.
  `channels` is upstream's name for `d_model` (`diffusion.channels` in the config, 64).
- The denoiser reorders it to `(B, channels, D, T)` and adds it right after its first
  projection, so each vector lands on its own hour and feature. A hook of any other shape
  raises `ValueError`, which catches one built `(B, D, T, channels)` by mistake, or a single
  vector per hour.


## Reused CSDI implementation

The base CSDI model in [`models/csdi/`](../models/csdi/) is **not our work**. It is the authors'
official implementation, vendored into this repository (M1-2):

| | |
| --- | --- |
| Repository | <https://github.com/ermongroup/CSDI> |
| Pinned commit | [`7f24a436f08d98853a6b43d4f7f04e5a65ecdf27`](https://github.com/ermongroup/CSDI/commit/7f24a436f08d98853a6b43d4f7f04e5a65ecdf27) (2024-03-15, upstream `main`) |
| Paper | Tashiro, Song, Song, Ermon (2021). *CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation.* NeurIPS. [arXiv:2107.03502](https://arxiv.org/abs/2107.03502) |
| License | MIT, Copyright (c) 2021 Yusuke Tashiro. Kept at [`models/csdi/LICENSE`](../models/csdi/LICENSE) |

**Reused unchanged** (copied from the pinned commit):

- `models/csdi/diff_models.py`: the denoiser `diff_CSDI`, its residual blocks with temporal
  and feature attention, and the diffusion-step embedding.
- `models/csdi/main_model.py`: `CSDI_base` and `CSDI_Physio`, covering the noise schedule,
  side information (time embedding, feature embedding, conditioning mask), the masked
  noise-prediction loss, and the reverse sampler.

**Adapted so far.** Every changed line is marked `ADAPTED` in the source, with the issue
that changed it.

M1-2, two import lines; no model logic is changed:

- `main_model.py` imports `diff_models` relatively, because upstream is a flat script
  directory and ours is a package.
- `diff_models.py` imports `linear_attention_transformer` only when `is_linear=True`. The
  PhysioNet configuration never sets it, so the package is not one of our dependencies.

M2-1, two opt-in additions to `main_model.py`. With upstream's own settings
(`target_strategy: random`, no generator) the model behaves exactly as before:

- `CSDI_base.forward` accepts a new `target_strategy: "external"`. Training then conditions
  on the mask the caller puts in `batch["gt_mask"]` (from `eval.TrainMasker`), the way
  evaluation already does, and upstream's `get_randmask` is never called.
- `forward`, `calc_loss`, `calc_loss_valid`, `evaluate` and `impute` take an optional
  `generator`, a CPU `torch.Generator`. The diffusion timestep and every noise draw, in
  training and in the reverse sampler, come from it instead of the global RNG, through one
  added module-level helper, `randn_like` (see [Random streams](training.md#random-streams-seed-pairing)).

**Not taken from upstream:** its data loading, training and evaluation scripts, and configs
(`dataset_*.py`, `exe_*.py`, `utils.py`, `config/`). Ours are in `data/`, `eval/` and
`configs/`.

M2-2, the input hooks from the contract above. With both `None` (the only value the frozen
calls pass) the model computes exactly what it did before:

- `diff_CSDI.forward` takes keyword-only `mask_emb` and `time_enc` and adds each to its
  input stream after the first projection, each vector at its own hour and feature.
- `calc_loss`, `calc_loss_valid` and `impute` take the same two arguments and pass them to
  every denoiser call they make. `forward` and `evaluate` are unchanged.

M4-2, Extension 1's slot in `main_model.py`. With `mask_encoder` left `None` (the default,
and what `build_model` leaves when `model.use_mask_embedding` is off) the model computes
exactly what it did before:

- `CSDI_base.__init__` sets `self.mask_encoder = None`, after everything upstream builds.
- `CSDI_base.get_mask_emb(cond_mask)` returns `None` without an encoder, and otherwise the
  encoder's `mask_emb` from the conditioning mask, reordered to our `(B, T, D)`.
- `forward` and `evaluate` call it once and pass `mask_emb` to `calc_loss`/`calc_loss_valid`
  and `impute`.

M5-1, Extension 2's slot, built the same way. With `time_encoder` left `None` (the default,
and what `build_model` leaves when `model.use_time_encoding` is off) the model computes exactly
what it did before, and computes no δ:

- `main_model.py` imports `tslo` from `models.time_encoding`.
- `CSDI_base.__init__` sets `self.time_encoder = None`, after `mask_encoder`.
- `CSDI_base.get_time_enc(cond_mask)` returns `None` without an encoder, and otherwise the
  encoder's `time_enc` from δ, which `tslo` computes from the conditioning mask reordered to
  our `(B, T, D)`.
- `forward` and `evaluate` call it once and pass `time_enc` to `calc_loss`/`calc_loss_valid`
  and `impute`.

M10-1, docstrings only; no code is changed:

- Every upstream class and function has a docstring. The classes and module-level functions
  open with the credit line "Upstream CSDI (Tashiro et al. 2021)", followed by "reused as
  published" or, where the code holds `ADAPTED` lines, "reused with the adaptations below" and
  what they are. The docstrings add lines but change none of upstream's, so they carry no
  `ADAPTED` marker.

**Replaced** (M2-1): upstream's internal train masking. `get_randmask` draws from the global
NumPy/torch RNGs, which would break seed pairing, so `models.build_model` sets
`target_strategy: "external"` and the training loop (see [Training](training.md#training)) supplies
`eval.TrainMasker`'s conditioning mask. The schedule, loss and sampler stay upstream's; we write
none of our own (PROJECT_PLAN §0, decision 1).

Any later change to the vendored files gets the same `ADAPTED` marker and a line in this
section.

`tests/test_csdi_smoke.py` trains the vendored model for a few steps on a synthetic batch
of our shape, `(B, 48, 35)` at about 80% missing, and checks that the loss, gradients and
sampled imputations are finite. Run it with `uv run pytest tests/test_csdi_smoke.py`.
`tests/test_csdi_training_path.py` covers the two M2-1 additions on the training path: the
loss is scored on exactly `TrainMasker`'s targets, the denoiser sees only conditioning
values, and the timestep and noise come from the generator passed in.
`tests/test_eval_sampler.py` covers the sampler side. `tests/test_denoiser_hooks.py` covers
M2-2: with no hooks the loss and samples equal the frozen calls' exactly; a nonzero hook
changes the training loss, the validation loss and the samples; every denoiser call on those
paths receives the hooks; each vector of a hook lands at its own hour and feature; a wrongly
shaped hook is refused; and a real Set A batch trains through both hooks with gradients reaching them. `tests/test_forward_noising.py` checks the
reused schedule numerically (M2-1): the model's ᾱ_t equals the quad schedule worked out by hand
from `configs/config.yaml`, and the values it noises at every step have the closed-form mean
√ᾱ_t · x₀ and variance 1 − ᾱ_t. Mind upstream's names when reading `CSDI_base`: `alpha` is the
cumulative ᾱ_t and `alpha_hat` the per-step 1 − β_t, the reverse of the DDPM paper's.

`tests/test_time_encoding.py` covers M5-1. `tslo` matches `compute_tslo`, keeps the mask's
device and dtype, and leaves the mask alone. With a stand-in encoder in the slot, on the
training, validation and sampler paths: the encoder is given `compute_tslo` of the
conditioning mask, once per call; changing `observed_mask` leaves δ unchanged; a held-out
target counts as unobserved where `delta_obs` reads 0; every denoiser call receives the
resulting `time_enc`; `EvalSampler` hands the model δ of `EvalMasker`'s and
`BlockEvalMasker`'s conditioning masks; sampling with δ present is finite; and the base model
never computes δ.


## Extension 1: MissingnessEncoder (M4-2)

```text
uv run python -m diffusion.run --seed 42 --use_mask_embedding   # or model.use_mask_embedding: true
uv run python -m diffusion.overfit --device cpu             # the overfit sanity check
```

[`models/missingness.py`](../models/missingness.py) is PROJECT_PLAN §4.1's dual-axis encoder,
`MissingnessEncoder(n_features, n_timesteps, d_model, n_heads=2, n_layers=2)`. Every (hour,
feature) is one token: its conditioning-mask bit projected to `d_model`, plus a learned feature
embedding and a learned hour embedding. Each of the two layer pairs attends over the 48 hours
within every feature, then over the 35 features within every hour, so the cross-feature
structure of block missingness is visible to it. Its output, `(B, T, D, d_model)`, scaled by a
learned gate that starts at 0, is the `mask_emb` hook, added to the denoiser input (see
[Denoiser input-hook contract](#denoiser-input-hook-contract)).

- **Toggle:** `model.use_mask_embedding`. `models.build_model` builds the encoder into the
  model at the denoiser's width (`d_model = diffusion.channels`), after the shared parts, so a
  run seed's shared weights start identical in base and Ext 1. The training loop and
  `EvalSampler` are unchanged; the model computes `mask_emb` itself, once per call, on its
  training, validation and sampler paths. Off, there is no encoder and the model is the base.
- **Conditioning mask only.** The encoder reads `gt_mask` (`cond_mask`), never
  `observed_mask`, which still marks the held-out targets (PROJECT_PLAN §3.1).
- **Starts as base, trained end-to-end** with the rest of the model (M4-2 review). The output is
  multiplied by a learned scalar `gate` that starts at 0, so at the start Ext 1 computes exactly
  what base does, and the encoder's output enters only as far as training finds it useful.
  Without it, the untrained encoder's output (RMS 1.0 per value on a real batch) outweighs the
  denoiser input it is added to (RMS 0.62) from the first step; on the overfit check below,
  that version started worse than base (first-epoch loss 0.672 against 0.634; gated, 0.639). Upstream
  zero-initialises the denoiser's last layer, so step 1 trains only that layer; step 2 moves the
  gate, whose gradient does not depend on its own value; from step 3, every encoder weight trains.
- **Size and cost.** 106,305 more weights than base's 414,065 (+26%, at `channels: 64`). A
  training step at batch 16 takes about 24% longer (244 against 197 ms, Apple M4 Pro, MPS);
  scoring does not, since `mask_emb` is computed once per sampler call, not per reverse step.
- Its dropout layers (PyTorch's default 0.1) draw from the global RNG, so as with any extra
  dropout, dropout is not paired between base and Ext 1 (see
  [Random streams](training.md#random-streams-seed-pairing)).

**Overfit sanity check: PASS.** `diffusion/overfit.py` trains Ext 1 on the first 10 train
patients with `BlockEvalMasker`'s split as the conditioning mask, so the loss is taken on the
very targets it then scores with the frozen sampler (2021, 100 draws, median). Recorded in
[`results/ext1_overfit.json`](../results/ext1_overfit.json): seed 42, CPU (Apple M4 Pro, torch
2.14.1), 50 epochs, **block MAE 0.0733** (RMSE 0.1114) on 353 targets, against a bar of 0.1 and
0.6895 for guessing zero; loss 0.639 in the first epoch, 0.105 in the last; encoder gradient
norm 0.098 on the last step, and the gate at −0.149 from its start at 0 (its sign means
nothing: the layers behind it can flip theirs). It shows the model with the encoder can fit,
nothing about how Ext 1 imputes values it has not seen; whether Ext 1 helps waits for the
paired 5-seed sweep (PROJECT_PLAN §4.1).

Base, put through the same protocol and recorded beside it as `base_reference`, reaches 0.1109
(FAIL), though it passed the reproduction gate on unseen patients (M4-1). The gap is not
evidence for Ext 1. With each patient's conditioning mask fixed, the encoder's output acts as a
fingerprint of patient and cell that a model can memorise answers against, and Ext 1 has 26%
more weights to memorise with; neither carries over to unseen patients. What it does show is
that the bar sits where the protocol, not only the model, decides PASS or FAIL.

One departure from the issue's "50 epochs": 10 patients are one batch, so an epoch of the
training loop is one optimizer step, and 50 steps leave a diffusion model far from fitting.
Each epoch here is 20 steps on that batch (1,000 in all), with the config's lr, weight decay
and learning-rate drops at 0.75 and 0.9 of the epochs. The protocol was settled on the encoder
before it had a gate (exploratory runs, not recorded: about 0.55 after 50 steps, 0.10–0.19
after 1,000 without the drops); that encoder reached 0.0751 on Josh's machine and 0.0738 on
this one, and the gated encoder was run on the same protocol unchanged. Results reproduce bit
for bit on one machine; another CPU's float rounding drifts over 1,000 steps, which is why the
record names the machine and torch version.

**Hand-off to the combined model (M5-3).** What `M6-1` needs to compose Ext 1 with Ext 2 into
the four variants:

- **Finalized.** `models/missingness.py` is unchanged since M4-2. M5-2's change to
  `models.build_model` (each encoder built from the init-RNG state right after the shared parts)
  leaves Ext 1's starting weights where M4-2 had them, and Ext 1 at `c41b890` retrains bit for
  bit identically to Ext 1 at `dd787a5` over 500 steps. Its 200-epoch health run is healthy, with
  its gate opened to −0.159 ([Health runs](training.md#health-runs-m5-3)).
- **Flags.** `--use_mask_embedding` on `diffusion.run`, or `model.use_mask_embedding: true`
  (default `false`), is Ext 1's only switch, independent of `--use_time_encoding`. With both on,
  the variant is `ext1+2` and a run is named `ext1+2_<regime>_seed<seed>`. Ext 1 has no config
  key of its own: `d_model` is `diffusion.channels` (64; the `d_model` sweep resizes both
  encoders with it), `n_features` and `n_timesteps` come from `data` (35 and 48), and its 2 heads
  are `MissingnessEncoder`'s default. Its depth is `model.mask_encoder_layers` (M8-1): 2 layer
  pairs, the class's default, which every run before M8-1 was built with; a config saved before
  M8-1 has no such key and builds 2. M8-1's encoder-layers study varies it
  ([The ablation](results.md#the-ablation-m8-1)).
- **Shapes.** `CSDI_base.get_mask_emb` gives the encoder the conditioning mask, permuted from
  upstream's `(B, K, L)` to our `(B, T, D)` = `(B, 48, 35)`. It returns `mask_emb`,
  `(B, T, D, d_model)` = `(B, 48, 35, 64)`, already scaled by its gate (`mask_encoder.gate` in
  `model.pt`). The denoiser checks that shape and adds `mask_emb`, permuted to
  `(B, channels, K, L)`, to its projected input; `time_enc` has the same shape and is added the
  same way after it. The two are separate additions from the same conditioning mask, and neither
  encoder reads the other's output. Each is computed once per model call: once per training
  step, and once per sampler call, reused at every reverse step.
- **Composes with Ext 2** (tests): every toggle combination builds (`tests/test_build_model.py`);
  both flags together train through `diffusion.run` and save both encoders (`tests/test_run.py`);
  the two hooks add together in the denoiser (`tests/test_denoiser_hooks.py`); at a run seed the
  mask encoder starts from the same weights in Ext 1 and Ext 1+2, and the shared weights from
  base's; and Ext 1 changes a working Ext 2 exactly as it changes base: with its gate at 0,
  Ext 1+2 computes exactly Ext 2, and with it open, something else, on the training, validation
  and sampler paths (`tests/test_time_encoding.py`). As between base and Ext 1, dropout is not
  paired between Ext 2 and Ext 1+2: Ext 1's dropout draws from the global RNG
  ([Random streams](training.md#random-streams-seed-pairing)).

Tests:

- `tests/test_missingness_encoder.py`: the output's shape; the layers matching the same layers
  run one feature's hours and one hour's features at a time (the transposes); one mask value
  reaching other hours of its feature and other features at its hour; on both the training and
  the sampler path, the encoder given the conditioning mask in our axis order, and `mask_emb`
  (and on the sampler path, the samples) unchanged when `observed_mask` changes and changed
  when the conditioning mask does; the same `mask_emb` reaching every denoiser call on the
  training, validation and sampler paths, computed once per call; off building no encoder; on
  building it at the denoiser's width; shared weights identical to base; with the encoder
  removed, base's loss and samples exactly; the gate starting at 0, so Ext 1's loss and samples
  are base's exactly; the gate training first and the weights behind it after; nonzero
  gradients on every encoder weight; the unchanged training loop training it.
- `tests/test_overfit.py`: the check on the fake patients: the right patients and targets, the
  record, gradients reaching the encoder and its gate opening, the base reference run the same
  way without an encoder, the holdout following the config it is given, and the same seed
  giving the same record.


## Extension 2: ContinuousTimeEncoding (M5-2)

```text
uv run python -m diffusion.run --seed 42 --use_time_encoding   # or model.use_time_encoding: true
uv run python -m diffusion.ext2_health                         # the mechanical health check
```

[`models/time_encoding.py`](../models/time_encoding.py) is PROJECT_PLAN §4.2's true Time2Vec of
TSLO δ, `ContinuousTimeEncoding(d_k, d_model)`. At every (hour, feature), δ (the hours since that
feature was last visible to the model) becomes one linear feature, `w0(δ)`, and `d_k − 1` sine
features, `sin(w(δ))`, concatenated (not summed: a sum of linear terms is still one linear term)
and projected to `d_model` by one projection shared by every (hour, feature). Its output,
`(B, T, D, d_model)`, scaled by a learned gate that starts at 0, is the `time_enc` hook, added to
the denoiser input (see [Denoiser input-hook contract](#denoiser-input-hook-contract)).

- **Toggle:** `model.use_time_encoding`. `models.build_model` builds the encoder at the
  denoiser's width (`d_model = diffusion.channels`) with `d_k = model.time_encoding_dk` (16),
  after the shared parts and from the init-RNG state right after them, so at a run seed it
  starts from the same weights in Ext 2 and Ext 1+2 (see
  [Random streams](training.md#random-streams-seed-pairing)). The training loop and `EvalSampler` are
  unchanged: the model computes δ with `tslo(cond_mask)`, and the encoding, once per call on its
  training, validation and sampler paths (M5-1). Off, there is no encoder and no δ is computed.
- **δ from the conditioning mask only** (M5-1), so a held-out target counts as unobserved; never
  the dataset's `delta_obs`, which still counts the held-out targets as observed.
- **Raw hours, gate from 0** (both settled in M5-2). Raw hours keep the waves informative from
  the start: on δ / 48, with the layers' starting frequencies (at most 1 per hour), each wave is
  nearly flat over its range. Untrained, though, the encoder's output (RMS 1.26 per value at
  `d_k` 16, from 0.42 to 3.18 across five init seeds, on 64 training patients) outweighs the
  denoiser input it is added to (0.67) by an amount that depends on the seed, mostly through the
  linear feature, which grows with δ. The gate makes Ext 2 start out computing exactly what base
  does. As with Ext 1, step 1 trains only upstream's zero-initialised last layer, step 2 moves the
  gate, and from step 3 every encoder weight trains.
- **Size and cost.** 1,121 more weights than base's 414,065 (+0.3%, at `channels: 64`). On the
  health check below, a training epoch at batch 16 took 31 s against base's 30 s (Apple M4 Pro,
  MPS), and a 5-draw validation pass 339 s against 335 s.
- No dropout layers, so dropout stays paired between base and Ext 2 (see
  [Random streams](training.md#random-streams-seed-pairing)).

**Mechanical health check: PASS.** `diffusion/ext2_health.py` trains Ext 2 at seed 42 through
the unchanged `diffusion.run.run` for the fewest epochs that reach 500 steps (3 at batch 16, so
525 steps), untracked, so the run's 500-step health report is complete. It then scores the
validation split's HR and SysABP targets alone, with the run's own masker and frozen 5-draw
sampler; SysABP stands in for SpO2, which is not one of our 35 features (PROJECT_PLAN §4.2).
Recorded in [`results/ext2_health.json`](../results/ext2_health.json) (MPS, Apple M4 Pro, torch
2.14.1):

| | Ext 2 | Base, same short run |
| --- | --- | --- |
| 500-step health | healthy | healthy |
| Loss, first → last tenth of the 500 steps | 0.506 → 0.320 | 0.506 → 0.322 |
| Gate (starts at 0) | −0.044 | — |
| Encoder gradient norm, last step | 0.032 | — |
| Val MAE @ 10% (5 draws) | 0.4731 | 0.4824 |
| HR val MAE | 0.4729 (8.45 bpm) | 0.4684 (8.37 bpm) |
| SysABP val MAE | 0.4670 (11.27 mmHg) | 0.4711 (11.37 mmHg) |

PASS means the run is healthy, the gate has opened and gradients reach the encoder; nothing
more. The two runs start almost identically (first-tenth loss 0.50617 against 0.50614) and share
their three early gradient spikes (steps 5, 14 and 16), which therefore come from the data and
the shared start, not from Ext 2. After 525 steps both sit above forward fill's 0.437 (the gate
run needed 200 epochs to reach 0.246), and Ext 2 is ahead on SysABP and behind on HR. That is one
seed at three epochs, so not an effect: whether Ext 2 helps waits for the paired 5-seed sweep.
The config's two learning-rate drops both fall at epoch 2 of 3. Base is recorded beside it as
`base_reference`, for scale.

Ext 2's full 200-epoch health run is healthy, with its gate opened to −0.053
([Health runs](training.md#health-runs-m5-3)). For composing it with Ext 1 in `M6-1`, see
[Hand-off to the combined model](#extension-1-missingnessencoder-m4-2) in Extension 1's section,
which covers both hooks.

Tests:

- `tests/test_time_encoding.py`, the M5-2 part: lesson 3's hand-worked weights (δ = 1 gives
  `[0.1, 1.5]`, δ = 3 gives `[0.3, 0]`); the layers' shapes (1,121 weights at `d_k` 16,
  `d_model` 64); the features equal to one linear feature then `d_k − 1` waves, concatenated,
  worked out element by element; the linear feature growing past 1 while the waves stay in
  [−1, 1]; the gate a parameter that starts at 0, so the output is exactly 0 although the
  projection has a bias; each value its own vector from shared weights; at gate 0 only the gate
  having a gradient, and every weight once it has moved; off building no encoder, on building it
  at the config's `d_k` and the denoiser's width; at seed 42, every variant's shared weights equal
  to base's, the mask encoder identical in Ext 1 and Ext 1+2 and to M4-2's, and the time encoder
  identical in Ext 2 and Ext 1+2 (`w0` −0.5433); with the gate closed, Ext 2's loss, validation
  loss and samples exactly those of the variant without it, and with it open, different; the gate
  training first; nonzero gradients on every encoder weight after two steps; the unchanged
  training loop training it; and a training step drawing no more from the global RNG than base's.
- `tests/test_build_model.py`: every toggle combination builds, with exactly the encoders its
  toggles ask for.
- `tests/test_run.py`: `--use_time_encoding`, alone and with `--use_mask_embedding`, recorded in
  the saved config, with the encoders' weights saved.
- `tests/test_ext2_health.py`: `epochs_for` at its boundaries; `status` passing only a healthy
  run whose gate has opened and whose encoder has gradients; `variable_mae` on a stand-in model
  that guesses 0; and the whole check on the fake patients: Ext 2 then base through `run()`,
  untracked, with Ext 1 turned off; a run under 500 steps not passed; the recorded gate equal to
  the one in `model.pt`; `"all"` reproducing each run's own val MAE; and a rerun replacing its
  folders and giving the same record.


## The four variants (M6-1)

One model, two independent toggles. A variant is nothing but its toggles: the shared parts are
built and seeded the same way in all four, and each encoder is built from the same init-RNG
state in every variant that has it ([Random streams](training.md#random-streams-seed-pairing)).

| Variant | `--variant` | Toggle flags | `model.use_mask_embedding` | `model.use_time_encoding` | Run name |
| --- | --- | --- | --- | --- | --- |
| `base` | `--variant base` | *(none)* | `false` | `false` | `base_<regime>_seed<seed>` |
| `ext1` | `--variant ext1` | `--use_mask_embedding` | `true` | `false` | `ext1_<regime>_seed<seed>` |
| `ext2` | `--variant ext2` | `--use_time_encoding` | `false` | `true` | `ext2_<regime>_seed<seed>` |
| `ext1+2` | `--variant ext1+2` | `--use_mask_embedding --use_time_encoding` | `true` | `true` | `ext1+2_<regime>_seed<seed>` |

```text
uv run python -m diffusion.run --seed 42 --variant ext1+2      # ext1+2, seed 42
```

`diffusion.run.VARIANTS` is the one definition of a variant: its toggles, every one written on or
off. There are three ways to set a run to a variant, and they give the same run:

- **`--variant <name>`** on `diffusion.run` sets every toggle to the variant's, on or off,
  whatever the config held, so `--variant base` on a saved Ext 1 config trains base. It is
  refused alongside a toggle flag.
- **`with_variant(config, name)`** does the same for a harness that calls `run()` itself: it
  returns a copy of the config with every toggle written, and leaves the caller's alone.
- **The toggle flags**, `VARIANT_FLAGS[name]`, only switch toggles on, so they give the variant
  only on a config whose toggles are all off, as the repo's are.

`variant_name(config)` reads a variant back from its toggles. `VARIANTS` lists every variant a
run can be, not the sweep: the harness (M6-2) names the variants it trains, so M6-3's
`ext1blind`, which goes into `VARIANTS` with its toggle written in every variant, is not swept by
being there.

- **`base` is the gate model, exactly.** With both toggles off the model has neither encoder and
  only upstream's weights. On the Apple M4 Pro (20-core GPU, MPS, torch 2.14.1) that trained the
  gate runs, base at seed 42 on this branch retrains the M4-1 gate run (`bqoimtqw`, trained at
  `9314475`) bit for bit: every one of its 35,000 steps' losses, gradient norms and learning
  rates, and its final weights, all 139 tensors (M6-1 review). Samples from equal weights match
  too, at `9314475` and on this branch (2 draws on 32 val patients, the frozen seed). Nothing since
  the gate has changed what base computes: M4-2, M5-1 and M5-2 only added code that runs when a
  toggle is on. `tests/test_variants.py` holds base to numbers worked out at `9314475`, so a
  later change to base fails the suite.
- **`ext1+2` composes cleanly.** Its two hooks are separate additions to the denoiser input,
  computed from the same conditioning mask, and neither encoder reads the other (see
  [Hand-off to the combined model](#extension-1-missingnessencoder-m4-2)). A 3-epoch run at
  seed 42 on the same M4 Pro, through `diffusion.run` with both on (not logged to wandb):
  healthy over its first 500 steps (loss 0.506 in the first tenth, 0.316 in the last; one
  gradient spike, at step 16, where base's and Ext 2's short runs also spike, besides steps 5
  and 14), finite throughout, and both gates opened from 0 (`mask_encoder.gate` −0.052,
  `time_encoder.gate` −0.035). Its val MAE after 3 epochs, 0.4728 (5 draws), is above forward
  fill's 0.4366, as Ext 2's (0.4731) and base's (0.4824) are after the same short run
  ([Extension 2](#extension-2-continuoustimeencoding-m5-2)): 525 steps is a plumbing check, not a
  result. Josh's run of it on his own M4 Pro gave 0.4723 and gates −0.051 and −0.036; runs
  repeat bit for bit only on one machine, which is why every health run is on this one (M5-3).

Tests:

- `tests/test_variants.py`: `VARIANTS` and `VARIANT_FLAGS` hold exactly the four variants'
  toggles and flags; `with_variant` writes every toggle, from a config with all of them off or
  all on, and leaves the caller's config alone; each variant's toggle flags, and `--variant` on
  a config with every toggle on, train that variant and save exactly its encoders; `--variant`
  with a toggle flag refused before anything runs; every variant, at the gate's width and depth
  on 4 Set A patients, runs forward and backward with finite gradients on every weight and
  samples finite `(K, N, 48, 35)` draws through `EvalSampler`; with both on, one backward pass
  gives nonzero gradients on every weight of both encoders and both gates have opened; and base
  at seed 42 on the fake patients (CPU, width 16, 2 layers, 8 steps) gives, to 1e-4, the losses,
  gradient norms, weights and samples worked out at `9314475`. It runs 2 layers because a
  1-layer model hides a change to the skip connections' 1/√layers.
- Composition itself is covered where each extension landed: `tests/test_build_model.py`,
  `tests/test_time_encoding.py` (pairing, each gate at 0 giving the variant without it on every
  path) and `tests/test_run.py` (both flags through `diffusion.run`).
