# Method: the reused CSDI model and our two extensions

## Background: CSDI's training objective

A summary of CSDI §§3–4: Tashiro, Song, Song, Ermon (2021), *CSDI: Conditional Score-based
Diffusion Models for Probabilistic Time Series Imputation*, NeurIPS, arXiv:2107.03502.

CSDI casts imputation as conditional generation: it learns the distribution of the missing (target)
values conditioned on the observed values, rather than regressing a single point estimate. It does
this with a DDPM-style diffusion process applied only to the target values, while the observed values
are kept noise-free and fed in as conditioning. Training is self-supervised: each iteration randomly
splits the observed entries into a conditioning subset and a target subset, adds Gaussian noise to the
targets at a random diffusion step `t`, and trains a denoiser `ε_θ` to predict that noise, given the
observed values, the observation mask and `t`. The loss is the noise-prediction MSE at the target
positions only, so CSDI never trains on the values it must impute. The denoiser is a transformer with
two-dimensional attention, one axis over time and one over features. At inference the reverse process
starts from Gaussian noise at the missing positions and denoises step by step to sample an
imputation; sampling several times gives a posterior whose spread is an uncertainty signal, the
spread Ext 3's conformal intervals use.

How this maps onto our project:

- CSDI's conditioning/target split is our `TrainMasker`, a fresh split each step. Our `EvalMasker`
  adds a separate, frozen 10% holdout for scoring (PROJECT_PLAN §3.1), which CSDI's own setup does
  not pin.
- The extensions hook the denoiser's input, not the objective: Ext 1 (`mask_emb`) and Ext 2
  (`time_enc`) are added to the denoiser input, and the loss is unchanged, so the four variants
  compare directly.
- Ext 1's dual-axis `MissingnessEncoder` mirrors the two-dimensional attention (time and feature),
  since block missingness is cross-feature.

## Denoiser input-hook contract

The reused denoiser's `forward` accepts two optional hooks, both defaulting to `None`:

| Hook | Produced by | Shape | How it enters the denoiser |
| --- | --- | --- | --- |
| `mask_emb` | `MissingnessEncoder` (Ext 1, `--use_mask_embedding`) | `(B, T, D, d_model)` | added to the denoiser input |
| `time_enc` | `ContinuousTimeEncoding` (Ext 2, `--use_time_encoding`) | `(B, T, D, d_model)` | added to the denoiser input |

```python
# models/csdi/diff_models.py
def forward(self, x, cond_info, diffusion_step, *, mask_emb=None, time_enc=None):
    # When a hook is None the denoiser behaves exactly as the reproduced base CSDI,
    # so base / Ext1 / Ext2 / Ext1+2 are the four toggle combinations of one model.
    ...
```

Rules:

- With both hooks `None` the model is the reproduced base CSDI.
- Each hook is added to the denoiser input like a positional encoding; it never changes the attention
  logits (PROJECT_PLAN §4.2).
- Each hook gives every (hour, feature) its own `d_model` vector. Both extensions encode per-value
  quantities (which values are hidden, how stale each feature is), and a vector shared by every
  feature at an hour could not say which feature it describes.

The extensions belong to the model, not to the training loop:

- `models.build_model(config, device)` is the one place a model is built. It reads the extension
  toggles (`model.use_mask_embedding`, `model.use_time_encoding`) and builds each enabled encoder into
  the model, after the parts every variant shares, each from the init-RNG state right after them
  ([Random streams](training.md#random-streams-seed-pairing)).
- The model computes `mask_emb` and `time_enc` itself, on its training-loss path and its sampler
  path, so every variant is trained and scored through the same calls: `loss = model(batch,
  generator=streams.diffusion)` in the training loop, and `model.evaluate` through `eval.EvalSampler`.
  A batch carries upstream's four keys only: `observed_data`, `observed_mask`, `gt_mask` (the
  conditioning mask) and `timepoints`.
- Both hooks are computed from the conditioning mask (`gt_mask`, which `CSDI_base` calls
  `cond_mask`), never from `observed_mask` or the dataset's `delta_obs`. Those still include the
  held-out targets, so an extension that read them would know where the targets are (the leak
  PROJECT_PLAN §3.1 rules out). For Ext 2, δ is recomputed from the conditioning mask for every
  batch by `models.time_encoding.tslo`, `data.physionet.compute_tslo`'s rule in torch, so a held-out
  target counts as unobserved and δ keeps counting from the last value the model can see.

Where the hooks travel, from the two places `CSDI_base` calls the denoiser:

```text
training    model(batch, generator=...)
              -> calc_loss(..., mask_emb=None, time_enc=None)        # one denoiser call
              -> diffmodel(x, side_info, t, mask_emb=..., time_enc=...)
validation  model(batch, is_train=0, generator=...)
              -> calc_loss_valid(..., mask_emb, time_enc)            # calc_loss at every step
evaluation  model.evaluate(batch, n_samples, generator=...)          # via EvalSampler
              -> impute(..., mask_emb=None, time_enc=None)           # every reverse step
              -> diffmodel(x, side_info, t, mask_emb=..., time_enc=...)
```

Each hook is computed once per call and reused at every reverse step, since it depends on the
conditioning mask, not on the diffusion step.

Shapes, since the axes swap on the way in:

- Our data is `(B, T, D)`. `CSDI_base.process_data` turns it into `(B, D, T)`, and the denoiser's
  stream is `(B, channels, D, T)`.
- A hook is `(B, T, D, channels)`, in our axis order: one vector per hour and feature. `channels` is
  upstream's name for `d_model` (`diffusion.channels`, 64).
- The denoiser reorders it to `(B, channels, D, T)` and adds it right after its first projection, so
  each vector lands on its own hour and feature. A hook of any other shape raises `ValueError`, which
  catches one built `(B, D, T, channels)` by mistake.

## Reused CSDI implementation

The base CSDI model in [`models/csdi/`](../models/csdi/) is not our work. It is the authors' official
implementation, vendored into this repository:

| | |
| --- | --- |
| Repository | <https://github.com/ermongroup/CSDI> |
| Pinned commit | [`7f24a436f08d98853a6b43d4f7f04e5a65ecdf27`](https://github.com/ermongroup/CSDI/commit/7f24a436f08d98853a6b43d4f7f04e5a65ecdf27) (2024-03-15, upstream `main`) |
| Paper | Tashiro, Song, Song, Ermon (2021). *CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation.* NeurIPS. [arXiv:2107.03502](https://arxiv.org/abs/2107.03502) |
| License | MIT, Copyright (c) 2021 Yusuke Tashiro. Kept at [`models/csdi/LICENSE`](../models/csdi/LICENSE) |

Reused unchanged, from the pinned commit:

- `models/csdi/diff_models.py`: the denoiser `diff_CSDI`, its residual blocks with temporal and
  feature attention, and the diffusion-step embedding.
- `models/csdi/main_model.py`: `CSDI_base` and `CSDI_Physio`: the noise schedule, the side
  information (time embedding, feature embedding, conditioning mask), the masked noise-prediction
  loss, and the reverse sampler.

Adapted. Every changed line is marked `ADAPTED` in the source. With upstream's own settings and both
hooks `None`, the model computes exactly what upstream's does.

- Imports: `main_model.py` imports `diff_models` relatively, since ours is a package, and
  `diff_models.py` imports `linear_attention_transformer` only when `is_linear` is set, which the
  PhysioNet configuration never does.
- An external training mask: `CSDI_base.forward` accepts `target_strategy: "external"`, under which
  training conditions on the mask the caller puts in `batch["gt_mask"]` (`eval.TrainMasker`'s), as
  evaluation already does. Upstream's `get_randmask` draws from the global NumPy and torch RNGs,
  which would break seed pairing, so `models.build_model` always sets this strategy.
- Private generators: `forward`, `calc_loss`, `calc_loss_valid`, `evaluate` and `impute` take an
  optional CPU `torch.Generator`, and the diffusion timestep and every noise draw, in training and
  in the reverse sampler, come from it through one added helper, `randn_like`
  ([Random streams](training.md#random-streams-seed-pairing)).
- The input hooks: `diff_CSDI.forward` takes keyword-only `mask_emb` and `time_enc` and adds each to
  its input stream after the first projection; `calc_loss`, `calc_loss_valid` and `impute` pass them
  to every denoiser call.
- The extensions' slots: `CSDI_base.__init__` sets `self.mask_encoder = None` and
  `self.time_encoder = None` after everything upstream builds, and `get_mask_emb` and
  `get_time_enc` return `None` without an encoder, or else the encoder's output from the
  conditioning mask, reordered to our `(B, T, D)`. `forward` and `evaluate` call them once and
  pass the hooks on.
- Docstrings: every upstream class and module-level function has one, opening "Upstream CSDI,
  unchanged" or "Upstream CSDI, adapted". They add lines but change none of upstream's, so they
  carry no `ADAPTED` marker.

Not taken from upstream: its data loading, training and evaluation scripts, and configs
(`dataset_*.py`, `exe_*.py`, `utils.py`, `config/`). Ours are in `data/`, `eval/`, `diffusion/` and
`configs/`. The schedule, loss and sampler stay upstream's; we write none of our own (PROJECT_PLAN
§0). Any later change to the vendored files gets the same `ADAPTED` marker and a line here.

Mind upstream's names when reading `CSDI_base`: `alpha` is the cumulative ᾱ_t and `alpha_hat` the
per-step 1 − β_t, the reverse of the DDPM paper's.

## Extension 1: MissingnessEncoder

```text
uv run python -m diffusion.run --seed 42 --use_mask_embedding   # or model.use_mask_embedding: true
uv run python -m diffusion.overfit --device cpu                 # the overfit sanity check
```

[`models/missingness.py`](../models/missingness.py) is PROJECT_PLAN §4.1's dual-axis encoder,
`MissingnessEncoder(n_features, n_timesteps, d_model, n_heads=2, n_layers=2)`. Every (hour, feature)
is one token: its conditioning-mask bit projected to `d_model`, plus learned feature and hour
embeddings. Each of the two layer pairs attends over the 48 hours within every feature, then over the
35 features within every hour, so the cross-feature structure of block missingness is visible to it.
Its output, `(B, T, D, d_model)`, scaled by a learned gate that starts at 0, is the `mask_emb` hook.

- **Toggle.** `model.use_mask_embedding`. `models.build_model` builds the encoder at the denoiser's
  width (`d_model = diffusion.channels`), after the shared parts, so a run seed's shared weights start
  identical in base and Ext 1. Its depth is `model.mask_encoder_layers` (2 layer pairs; the ablation
  varies it). Off, there is no encoder and the model is base.
- **Conditioning mask only.** The encoder reads `gt_mask`, never `observed_mask`, which still marks
  the held-out targets.
- **Starts as base.** The output is multiplied by a learned scalar `gate` that starts at 0, so at the
  start Ext 1 computes exactly what base does, and the encoder's output enters only as far as
  training finds it useful. Without it, the untrained encoder's output (RMS 1.0 per value on a real
  batch) outweighs the denoiser input it is added to (RMS 0.62) from the first step; on the overfit
  check below, that version started worse than base (first-epoch loss 0.672 against 0.634; gated,
  0.639). Upstream zero-initialises the denoiser's last layer, so step 1 trains only that layer, step 2
  moves the gate, and from step 3 every encoder weight trains.
- **Size and cost.** 106,305 more weights than base's 414,065 (+26%, at `channels: 64`). A training
  step at batch 16 takes about 24% longer (244 against 197 ms, Apple M4 Pro, MPS); scoring does not,
  since `mask_emb` is computed once per sampler call, not per reverse step.
- **Dropout.** Its dropout layers draw from the global RNG, so dropout is not paired between base and
  Ext 1 ([Random streams](training.md#random-streams-seed-pairing)).

**Overfit sanity check: PASS.** `diffusion/overfit.py` trains Ext 1 on the first 10 training patients
with `BlockEvalMasker`'s split as the conditioning mask, so the loss is taken on the very targets it
then scores with the frozen sampler (seed 2021, 100 draws, median). Recorded in
[`results/ext1_overfit.json`](../results/ext1_overfit.json): seed 42, CPU (Apple M4 Pro, torch
2.14.1), 50 epochs, block MAE 0.0733 (RMSE 0.1114) on 353 targets, against a bar of 0.1 and 0.6895
for guessing zero; loss 0.639 in the first epoch and 0.105 in the last; encoder gradient norm 0.098
on the last step, and the gate at −0.149 (its sign means nothing: the layers behind it can flip
theirs). It shows the model with the encoder can fit, nothing about how Ext 1 imputes values it has
not seen.

Base, put through the same check and recorded beside it as `base_reference`, reaches 0.1109 (FAIL),
though it passed the reproduction gate on unseen patients. The gap is not evidence for Ext 1: with
each patient's conditioning mask fixed, the encoder's output acts as a fingerprint that a model can
memorise answers against, and Ext 1 has 26% more weights to memorise with.

Ten patients are one batch, so an epoch of the training loop would be one optimizer step, and 50
steps leave a diffusion model far from fitting. Each epoch of the check is therefore 20 steps on that
batch (1,000 in all), with the config's learning rate, weight decay and drops at 0.75 and 0.9 of the
epochs. Results repeat bit for bit on one machine only, so the record names the machine and torch
version. Ext 1's 200-epoch health run is healthy, with its gate at −0.159
([Health runs](training.md#health-runs)).

## Extension 2: ContinuousTimeEncoding

```text
uv run python -m diffusion.run --seed 42 --use_time_encoding   # or model.use_time_encoding: true
uv run python -m diffusion.ext2_health                         # the mechanical health check
```

[`models/time_encoding.py`](../models/time_encoding.py) is PROJECT_PLAN §4.2's Time2Vec of δ, the
hours since each feature was last visible to the model: `ContinuousTimeEncoding(d_k, d_model)`. At
every (hour, feature), δ becomes one linear feature, `w0(δ)`, and `d_k − 1` sine features,
`sin(w(δ))`, concatenated (not summed: a sum of linear terms is still one linear term) and projected
to `d_model` by one projection shared by every (hour, feature). Its output, `(B, T, D, d_model)`,
scaled by a learned gate that starts at 0, is the `time_enc` hook.

- **Toggle.** `model.use_time_encoding`. `models.build_model` builds the encoder at the denoiser's
  width with `d_k = model.time_encoding_dk` (16), after the shared parts and from the init-RNG state
  right after them, so at a run seed it starts from the same weights in Ext 2 and Ext 1+2. Off, there
  is no encoder and no δ is computed.
- **δ from the conditioning mask only**, so a held-out target counts as unobserved; never the
  dataset's `delta_obs`, which counts the held-out targets as observed.
- **Raw hours, gate from 0.** Raw hours keep the waves informative from the start: on δ / 48, with the
  layers' starting frequencies, each wave is nearly flat over its range. Untrained, though, the
  encoder's output (RMS 1.26 per value at `d_k` 16, from 0.42 to 3.18 across five init seeds)
  outweighs the denoiser input it is added to (0.67), mostly through the linear feature, which grows
  with δ. The gate makes Ext 2 start out computing exactly what base does.
- **Size and cost.** 1,121 more weights than base's 414,065 (+0.3%, at `channels: 64`). On the health
  check below, a training epoch at batch 16 took 31 s against base's 30 s (Apple M4 Pro, MPS), and a
  5-draw validation pass 339 s against 335 s.
- **Dropout.** No dropout layers, so dropout stays paired between base and Ext 2.

**Mechanical health check: PASS.** `diffusion/ext2_health.py` trains Ext 2 at seed 42 for the fewest
epochs that reach 500 steps (3 at batch 16, so 525 steps), so the run's 500-step health report is
complete, then scores the validation split's HR and SysABP targets alone with the run's own frozen
5-draw sampler; SysABP stands in for SpO2, which is not one of our 35 features (PROJECT_PLAN §4.2).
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

PASS means the run is healthy, the gate has opened and gradients reach the encoder; nothing more. The
two runs start almost identically (first-tenth loss 0.50617 against 0.50614) and share their three
early gradient spikes (steps 5, 14 and 16), which therefore come from the data and the shared start,
not from Ext 2. After 525 steps both sit above forward fill's 0.437, and one seed at three epochs is
not an effect. Ext 2's 200-epoch health run is healthy, with its gate at −0.053
([Health runs](training.md#health-runs)).

## The four variants

One model, two independent toggles. A variant is nothing but its toggles: the shared parts are built
and seeded the same way in all four, and each encoder is built from the same init-RNG state in every
variant that has it ([Random streams](training.md#random-streams-seed-pairing)).

| Variant | `--variant` | Toggle flags | `model.use_mask_embedding` | `model.use_time_encoding` | Run name |
| --- | --- | --- | --- | --- | --- |
| `base` | `--variant base` | *(none)* | `false` | `false` | `base_<regime>_seed<seed>` |
| `ext1` | `--variant ext1` | `--use_mask_embedding` | `true` | `false` | `ext1_<regime>_seed<seed>` |
| `ext2` | `--variant ext2` | `--use_time_encoding` | `false` | `true` | `ext2_<regime>_seed<seed>` |
| `ext1+2` | `--variant ext1+2` | `--use_mask_embedding --use_time_encoding` | `true` | `true` | `ext1+2_<regime>_seed<seed>` |

```text
uv run python -m diffusion.run --seed 42 --variant ext1+2      # ext1+2, seed 42
```

`diffusion.run.VARIANTS` is the one definition of a variant: its toggles, every one written on or off.
`--variant <name>` sets every toggle to the variant's whatever the config held (and is refused beside a
toggle flag); `with_variant(config, name)` does the same for code that calls `run()` itself; the toggle
flags only switch toggles on, so they give the variant only on a config with every toggle off, as the
repo's is. `variant_name(config)` reads a variant back. `VARIANTS` also holds `ext1blind`, the control
for Ext 1's attribution checks ([Ext 1's attribution checks](sweep.md#ext-1s-attribution-checks)),
which the sweep does not train.

- **`base` is the gate model, exactly.** With both toggles off the model has neither encoder and only
  upstream's weights. On the Apple M4 Pro that trained the gate runs, base at seed 42 retrains the
  gate run (`bqoimtqw`, trained at `9314475`) bit for bit: every one of its 35,000 steps' losses,
  gradient norms and learning rates, and its final weights, all 139 tensors. The extensions only add
  code that runs when a toggle is on, and `tests/test_variants.py` holds base to numbers worked out at
  `9314475`, so a later change to base fails the suite.
- **`ext1+2` composes cleanly.** Its two hooks are separate additions to the denoiser input from the
  same conditioning mask, and neither encoder reads the other. A 3-epoch run at seed 42 on the same
  M4 Pro, untracked, is healthy over its first 500 steps (loss 0.506 in the first tenth, 0.316 in the
  last; one gradient spike, at step 16, where base's and Ext 2's short runs also spike), finite
  throughout, with both gates opened from 0 (`mask_encoder.gate` −0.052, `time_encoder.gate`
  −0.035). Its val MAE after 3 epochs, 0.4728 (5 draws), is above forward fill's 0.4366, as Ext 2's
  (0.4731) and base's (0.4824) are after the same short run: 525 steps is a plumbing check, not a
  result. A second M4 Pro gave 0.4723 and gates −0.051 and −0.036; runs repeat bit for bit only on one
  machine, which is why every health run is on one machine. As between base and Ext 1, dropout is not
  paired between Ext 2 and Ext 1+2, since Ext 1's dropout draws from the global RNG.
