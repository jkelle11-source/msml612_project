"""Extension 1's ``MissingnessEncoder`` (PROJECT_PLAN §4.1)."""

import torch
import torch.nn as nn

class MissingnessEncoder(nn.Module):
    """Ext 1: a dual-axis attention encoder of the conditioning mask (PROJECT_PLAN §4.1).

    One token per (hour, feature): the mask bit, projected to ``d_model``, plus learned feature and hour
    embeddings. Each layer pair attends over time within each feature, then over features within each hour,
    so cross-feature structure such as a block is visible. The output is scaled by a learned ``gate`` that
    starts at 0, so Ext 1 starts as base: untrained, the output (RMS 1.0) would outweigh the denoiser input
    (RMS 0.62).

    Takes the conditioning mask ``(B, T, D)``, never ``observed_mask``, which still marks the held-out
    targets, and returns ``mask_emb`` ``(B, T, D, d_model)``. ``blind`` (Ext 1-blind) replaces the mask with
    ones, keeping every weight but no mask information.
    """

    def __init__(self, n_features, n_timesteps, d_model, n_heads=2, n_layers=2, blind=False):
        """Build the input projection, the feature and hour embeddings, ``n_layers`` pairs of temporal and
        feature attention layers, and the gate at 0.
        """
        super().__init__()
        self.blind = blind
        self.input_proj = nn.Linear(1, d_model)                 # one token per (hour, feature)
        self.feature_emb = nn.Embedding(n_features, d_model)    # which feature a token is
        self.time_emb = nn.Embedding(n_timesteps, d_model)      # which hour it is
        self.temporal = nn.ModuleList([         # dim_feedforward=64, as in the denoiser's layers
            nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=64, batch_first=True)
            for _ in range(n_layers)])
        self.feature = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=64, batch_first=True)
            for _ in range(n_layers)])
        self.gate = nn.Parameter(torch.zeros(()))   # starts closed: Ext 1 starts as base

    def forward(self, mask):
        """Embed the conditioning ``mask`` ``(B, T, D)``: returns ``gate * x``, ``(B, T, D, d_model)``."""
        B, T, D = mask.shape
        if self.blind:
            mask = torch.ones_like(mask)        # Ext 1-blind: no mask information gets in
        x = (self.input_proj(mask.unsqueeze(-1))        # (B, T, D, d_model)
             + self.feature_emb.weight                  # (D, d_model)
             + self.time_emb.weight[:, None])           # (T, 1, d_model)
        for t_layer, f_layer in zip(self.temporal, self.feature):
            x = t_layer(x.transpose(1, 2).reshape(B * D, T, -1))           # attend over time
            x = x.reshape(B, D, T, -1).transpose(1, 2)
            x = f_layer(x.reshape(B * T, D, -1)).reshape(B, T, D, -1)      # attend over features
        return self.gate * x                    # (B, T, D, d_model), added to the denoiser input
