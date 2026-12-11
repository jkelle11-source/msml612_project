"""Ext 2 (PROJECT_PLAN §4.2): ``tslo``, each value's hours since its feature was last visible, from the
conditioning mask, and ``ContinuousTimeEncoding``, its gated Time2Vec.
"""

import torch
import torch.nn as nn

def tslo(cond_mask):
    """Hours since each feature was last visible, from the conditioning mask ``(B, T, D)`` (1 = visible).

    Returns ``(B, T, D)`` on the same device and dtype: 0 at a visible value, growing by 1 an hour; before
    the first visible value it reads h + 1 at hour h, so it never exceeds T. The same rule as
    ``data.physionet.compute_tslo``.
    """
    counters = []
    counter = torch.zeros_like(cond_mask[:, 0, :])
    for h in range(cond_mask.shape[1]):
        counter = torch.where(cond_mask[:, h, :] == 1, 0, counter + 1)
        counters.append(counter)
    return torch.stack(counters, dim = 1)

class ContinuousTimeEncoding(nn.Module):
    """Ext 2: a gated Time2Vec of each value's hours since last visible, δ (PROJECT_PLAN §4.2).

    δ becomes ``d_k`` features, one linear (how long) and ``d_k - 1`` sine waves with learned frequency and
    phase (what kind of staleness), concatenated and projected to ``d_model`` by one shared ``proj``. The
    output is scaled by a ``gate`` that starts at 0, so Ext 2 starts as base: on raw hours (0 to 48) the
    untrained output is large, RMS 1.26 at ``d_k`` 16 against 0.67 for the denoiser input.

    δ must come from the conditioning mask (``tslo(cond_mask)``), never from ``observed_mask`` or
    ``delta_obs``, which still count the held-out targets as observed.
    """

    def __init__(self, d_k, d_model):
        """Build the linear and ``d_k - 1`` periodic components, the projection to ``d_model`` and the gate."""
        super().__init__()
        self.w0 = nn.Linear(1, 1)
        self.w = nn.Linear(1, d_k - 1)
        self.proj = nn.Linear(d_k, d_model)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, delta):
        """Encode δ ``(B, T, D)`` in hours: returns ``gate * proj(T2V(delta))``, ``(B, T, D, d_model)``."""
        d = delta.unsqueeze(-1)     # (B, T, D, 1)
        features = torch.cat([self.w0(d), torch.sin(self.w(d))], 
                             dim = -1)  # (B, T, D, d_k)
        return self.gate * self.proj(features)  # (B, T, D, d_model)
