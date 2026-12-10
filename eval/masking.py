"""The frozen evaluation holdouts and the training masker (M1-3, PROJECT_PLAN §3.1): ``EvalMasker``
(random), ``BlockEvalMasker`` (block, M2-4), ``OffGridBlockEvalMasker`` (block off the slot grid, M6-3),
and ``TrainMasker``, a fresh conditioning/target split every step. ``block_targets`` is the slot walk
``BlockEvalMasker`` and ``TrainMasker``'s ``mix`` share."""

from pathlib import Path

import numpy as np
import torch
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"

class EvalMasker:
    """Fixed evaluation holdout (PROJECT_PLAN §3.1).

    For each patient, hides ``floor(fraction * n_observed)`` of their observed values as
    evaluation targets. Each patient gets its own generator seeded from
    ``(seed, record_id)``, so a patient's targets depend only on the frozen seed and their
    record id -- never on run seeds, patient order, batching, or which split is passed in.
    The pick is made over the patient's flattened ``(T, D)`` grid, so that layout is part of
    the frozen protocol too: ``grid`` is ``(T, D)`` and any other mask shape is rejected.
    """

    def __init__(self, seed, fraction, grid=(48, 35)):
        """Keep the holdout's settings: its frozen ``seed``, the ``fraction`` of each patient's
        recorded values to hide, and the ``grid`` (hours, features).
        """
        self.seed = seed
        self.fraction = fraction
        self.grid = tuple(grid)

    @classmethod
    def from_config(cls, path=CONFIG_PATH):
        """The project's frozen random holdout, from ``configs/config.yaml`` (``eval_masker_seed``,
        10%).
        """
        config = yaml.safe_load(Path(path).read_text())
        protocol, data = config["protocol"], config["data"]
        grid = (data["n_timesteps"], data["n_features"])
        return cls(protocol["eval_masker_seed"], protocol["eval_holdout_fraction"], grid)

    def __call__(self, mask, record_ids):
        """Split ``mask`` (N, T, D) into ``(cond_mask, target_mask)``, same shape and dtype.

        ``target_mask`` marks the held-out values to score; ``cond_mask`` is everything
        else that was observed, and is all the model may see.
        """
        if mask.ndim != 3 or mask.shape[1:] != self.grid:
            raise ValueError(f"mask must be (N, {self.grid[0]}, {self.grid[1]}), got {mask.shape}")
        if len(mask) != len(record_ids):
            raise ValueError(f"{len(mask)} patients in mask but {len(record_ids)} record ids")
        flat_mask = mask.reshape(len(mask), -1)
        # Written into a buffer of our own: reshaping an array laid out like ``mask`` can
        # return a copy (e.g. Fortran order), and writes to a copy would be silently lost.
        flat_target = np.zeros(flat_mask.shape, dtype=mask.dtype)
        for i, record_id in enumerate(record_ids):
            observed = np.flatnonzero(flat_mask[i])
            k = int(len(observed) * self.fraction)
            rng = np.random.default_rng([self.seed, int(record_id)])
            flat_target[i, rng.choice(observed, k, replace=False)] = 1
        target = flat_target.reshape(mask.shape)
        return mask - target, target

def block_targets(mask, count, generator, window, offset=0):
    """Pick ``count`` of one patient's observed values as targets, in whole time slots (§3.1).

    ``mask`` is one patient's ``(T, D)`` observation mask. Its ``T`` hours are tiled into
    ``T // window`` fixed slots of ``window`` hours across all ``D`` features, and the slots
    are visited in an order drawn from ``generator``. Every observed value in each slot is
    hidden until the next slot would overshoot ``count``; that slot is trimmed to a random
    subset of its observed values, so exactly ``count`` are hidden, and the walk stops. A slot
    with nothing observed hides nothing. Returns a fresh ``(T, D)`` array with ``mask``'s dtype.

    ``offset`` (M6-3) shifts the slots ``offset`` hours later, off that grid: they start at
    hours ``offset + s * window``, there is one slot fewer, and the hours before the first slot
    and after the last are never hidden. 0, the default, is the grid itself.

    All randomness comes from ``generator`` (a ``np.random.Generator``): one permutation of the
    slots, then at most one ``choice`` in the trimmed slot. That draw order is part of the
    frozen block holdout. Shared by ``BlockEvalMasker`` (``count = floor(fraction *
    n_observed)``), ``OffGridBlockEvalMasker`` and, from M6-2, ``TrainMasker``'s ``mix`` strategy.
    """
    T, D = mask.shape
    slots, remainder = T // window, T % window
    if remainder:
        raise ValueError(f"window {window} must divide the {T} hours of the grid")
    if not 0 <= offset < window:
        raise ValueError(f"offset {offset} must be at least 0 and less than the window, {window}")
    if offset:
        slots -= 1                              # the last slot would run past the grid
    first, last = offset * D, (offset + slots * window) * D     # the slots' span, flattened
    flat_mask = mask.reshape(-1)
    n_observed = np.count_nonzero(flat_mask[first:last])
    if count > n_observed:
        raise ValueError(f"count ({count}) greater than {n_observed} observed values"
                         + (f" in hours {offset}-{offset + slots * window - 1}" if offset else ""))
    shuffled_slots = generator.permutation(slots)
    target = np.zeros(T * D, dtype=mask.dtype)
    left = count
    for s in shuffled_slots:
        if left == 0:
            break
        start, end = first + s * (window * D), first + (s + 1) * (window * D)
        observed = np.flatnonzero(flat_mask[start:end]) + start
        if len(observed) <= left:
            target[observed] = 1
            left -= len(observed)
        else:
            chosen = generator.choice(observed, left, replace=False)
            target[chosen] = 1
            break
    return target.reshape(mask.shape)

class BlockEvalMasker:
    """Fixed block-missingness evaluation holdout (PROJECT_PLAN §3.1, §4.1).

    For each patient, hides exactly ``floor(fraction * n_observed)`` of their observed values
    as evaluation targets, the same count as ``EvalMasker``, but in whole ``window``-hour slots
    across all features, apart from one trimmed slot (see ``block_targets``). Each patient gets
    its own generator seeded from ``(seed, record_id)``, so a patient's targets depend only on
    the frozen seed and their record id -- never on run seeds, patient order, batching, or
    which split is passed in. The slots are cut from the patient's ``(T, D)`` grid, so that
    layout is part of the frozen protocol too: ``grid`` is ``(T, D)`` and any other mask shape
    is rejected.
    """

    offset = 0                                  # on the grid (OffGridBlockEvalMasker shifts it)

    def __init__(self, seed, fraction, window, grid=(48, 35)):
        """Keep the holdout's settings: its frozen ``seed``, the ``fraction`` to hide (as
        ``EvalMasker``'s count), the ``window`` in hours and the ``grid``.
        """
        self.seed = seed
        self.fraction = fraction
        self.window = window
        self.grid = tuple(grid)

    @classmethod
    def from_config(cls, path=CONFIG_PATH):
        """The project's frozen block holdout, from ``configs/config.yaml``
        (``block_eval_masker_seed``, 3-hour windows).
        """
        config = yaml.safe_load(Path(path).read_text())
        protocol, data = config["protocol"], config["data"]
        grid = (data["n_timesteps"], data["n_features"])
        return cls(protocol["block_eval_masker_seed"], protocol["eval_holdout_fraction"],
                   protocol["block_window_hours"], grid)

    def __call__(self, mask, record_ids):
        """Split ``mask`` (N, T, D) into ``(cond_mask, target_mask)``, same shape and dtype.

        ``target_mask`` marks the held-out values to score; ``cond_mask`` is everything
        else that was observed, and is all the model may see.
        """
        if mask.ndim != 3 or mask.shape[1:] != self.grid:
            raise ValueError(f"mask must be (N, {self.grid[0]}, {self.grid[1]}), got {mask.shape}")
        if len(mask) != len(record_ids):
            raise ValueError(f"{len(mask)} patients in mask but {len(record_ids)} record ids")
        target = np.zeros(mask.shape, dtype=mask.dtype)
        for i, record_id in enumerate(record_ids):
            obs_count = np.count_nonzero(mask[i])
            count = int(obs_count * self.fraction)
            rng = np.random.default_rng([self.seed, int(record_id)])
            target[i] = block_targets(mask[i], count, rng, self.window, self.offset)
        return mask - target, target

class OffGridBlockEvalMasker(BlockEvalMasker):
    """``BlockEvalMasker`` with its windows moved off the grid (PROJECT_PLAN §4.1's grid check, M6-3).

    The same per-patient count (``floor(fraction * n_observed)``) and ``window``-hour windows, but
    the slots start ``offset`` hours later (``block_targets``): with the frozen 3 hours and an
    offset of 1, 15 windows at hours 1-3, 4-6, ..., 43-45, so none starts on a multiple of 3, the
    16-slot grid that ``BlockEvalMasker`` and the ``mix`` strategy hide on and Ext 1's hour embedding
    can learn. Hours 0, 46 and 47 are never hidden. Seeded and frozen like ``BlockEvalMasker``, from
    a seed of its own, one generator per patient from ``(seed, record_id)``. Scoring only: no
    training regime hides off the grid.

    Because hours 0, 46 and 47 are never hidden, and hour 0 is base's hardest hour to impute,
    §4.1's grid check sets its Δ beside the block holdout's over the same hours, ``hours``
    (``diffusion.score.span_mae``), not only beside the block holdout's Δ over all 48.
    """

    def __init__(self, seed, fraction, window, offset, grid=(48, 35)):
        """``BlockEvalMasker``'s settings plus the ``offset`` in hours (strictly between 0 and the
        window).
        """
        if not 0 < offset < window:
            raise ValueError(f"an off-grid offset must be more than 0 and less than the window, {window}, "
                             f"not {offset}: at 0 the windows are the grid's")
        super().__init__(seed, fraction, window, grid)
        self.offset = offset

    @property
    def hours(self):
        """The hours its windows cover, the only ones it can hide: ``range(1, 46)`` in the frozen protocol."""
        return range(self.offset, self.offset + (self.grid[0] // self.window - 1) * self.window)

    @classmethod
    def from_config(cls, path=CONFIG_PATH):
        """The frozen off-grid block holdout, from ``configs/config.yaml`` (its own seed, offset 1
        hour).
        """
        config = yaml.safe_load(Path(path).read_text())
        protocol, data = config["protocol"], config["data"]
        grid = (data["n_timesteps"], data["n_features"])
        return cls(protocol["offgrid_block_eval_masker_seed"], protocol["eval_holdout_fraction"],
                   protocol["block_window_hours"], protocol["offgrid_block_offset_hours"], grid)

class TrainMasker:
    """Fresh conditioning/target split every training step (PROJECT_PLAN §3.1).

    ``random`` (CSDI's "random"): for each patient, draws a ratio ``r ~ U(0, 1)`` and hides
    ``round(r * n_observed)`` of their observed values as targets, picked uniformly.

    ``mix`` (M6-2, the block-aware regime): draws the ``random`` split, then a fair coin per
    patient keeps it (heads) or hides the same ``round(r * n_observed)`` values in whole
    ``window``-hour slots across all features instead (tails), apart from one trimmed slot: the
    slot walk of ``block_targets``, on the grid ``BlockEvalMasker`` hides on.

    Uses a private CPU generator seeded from the run seed, so the mask stream is reproducible,
    is the same on CPU and GPU, and is not shifted by any other random draws (e.g. Ext 1's extra
    layers) -- which keeps paired seeds paired. Each call draws, in this order: ``B`` ratios and
    ``B x T*D`` scores (all that ``random`` draws, so its stream is the one from before ``mix``);
    then, for ``mix`` only, ``B`` coins and one integer per tails patient in batch order, which
    seeds that patient's NumPy generator for ``block_targets``. The order is part of the protocol.
    Only ever removes values from ``mask``: pass ``EvalMasker``'s ``cond_mask`` for val/test.
    """

    STRATEGIES = ("random", "mix")

    def __init__(self, seed, strategy="random", window=None):
        """A training masker drawing from its own generator, seeded with ``seed``.

        ``strategy`` is ``random`` (upstream's) or ``mix`` (random or block targets by a fair coin,
        M6-2), which needs the block ``window`` in hours.
        """
        if strategy not in self.STRATEGIES:
            raise ValueError(f"strategy must be one of {self.STRATEGIES}, not {strategy!r}")
        if strategy == "mix" and window is None:
            raise ValueError("the mix strategy needs the block window in hours (protocol.block_window_hours)")
        self.generator = torch.Generator().manual_seed(seed)
        self.strategy = strategy
        self.window = window

    def __call__(self, mask):
        """Split ``mask`` (B, T, D) tensor into ``(cond_mask, target_mask)`` on ``mask.device``."""
        observed = mask.cpu().reshape(len(mask), -1)
        ratio = torch.rand(len(mask), 1, generator=self.generator)
        n_hide = (observed.sum(1, keepdim=True) * ratio).round()
        scores = torch.rand(observed.shape, generator=self.generator) * observed
        rank = scores.argsort(1, descending=True).argsort(1)    # 0 = highest score
        target = ((rank < n_hide) & (observed == 1)).to(mask.dtype)
        if self.strategy == "mix":
            tails = torch.rand(len(mask), generator=self.generator) < 0.5
            for i in tails.nonzero().flatten().tolist():
                seed = int(torch.randint(2**62, (1,), generator=self.generator))
                patient = observed[i].reshape(mask.shape[1:]).numpy()
                blocks = block_targets(patient, int(n_hide[i]), np.random.default_rng(seed), self.window)
                target[i] = torch.from_numpy(blocks).reshape(-1)
        target = target.reshape(mask.shape).to(mask.device)
        return mask - target, target
