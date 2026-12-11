"""``EvalSampler``: one evaluation pass of the reused CSDI sampler, with frozen noise and batch size
(PROJECT_PLAN §3.3).
"""

from pathlib import Path

import numpy as np
import torch
import yaml

from .masking import CONFIG_PATH

class EvalSampler:
    """One evaluation pass of the reused sampler, with frozen noise.

    A private generator is re-seeded with ``seed`` at the start of every pass, so a checkpoint's samples
    depend on its weights alone and a validation pass cannot shift training's random streams. A patient's
    noise depends on its position in the pass, so ``batch_size`` is frozen too.
    """

    def __init__(self, seed, n_samples, batch_size):
        """Keep the frozen noise ``seed``, the draws per patient and the patients per batch."""
        self.seed = seed
        self.n_samples = n_samples
        self.batch_size = batch_size

    @classmethod
    def from_config(cls, path=CONFIG_PATH):
        """The protocol's sampler, from ``configs/config.yaml``: seed 2021, 100 draws, batches of 16."""
        protocol = yaml.safe_load(Path(path).read_text())["protocol"]
        return cls(protocol["eval_sampling_seed"], protocol["eval_n_samples"], protocol["eval_batch_size"])

    def __call__(self, model, values, mask, cond_mask):
        """Sample imputations for ``values`` (N, T, D); returns a ``(K, N, T, D)`` float32 array.

        ``cond_mask`` is all the model may see (upstream's ``gt_mask``).
        """
        return np.concatenate([samples for _, samples in self.batches(model, values, mask, cond_mask)], axis=1)

    def batches(self, model, values, mask, cond_mask):
        """The same pass as ``__call__``, one batch at a time: yields ``(rows, samples)`` with the same noise."""
        generator = torch.Generator().manual_seed(self.seed)
        was_training = model.training
        model.eval()
        try:
            for start in range(0, len(values), self.batch_size):
                rows = slice(start, start + self.batch_size)
                observed_data = torch.as_tensor(values[rows])
                batch = {
                    "observed_data": observed_data,
                    "observed_mask": torch.as_tensor(mask[rows]),
                    "gt_mask": torch.as_tensor(cond_mask[rows]),
                    "timepoints": torch.arange(observed_data.shape[1]).float().expand(len(observed_data), -1),
                }
                samples = model.evaluate(batch, self.n_samples, generator=generator)[0]     # (B, K, D, T)
                yield rows, samples.permute(1, 0, 3, 2).cpu().numpy()                       # (K, B, T, D)
        finally:
            model.train(was_training)
