"""Masked metrics in standardized units: MAE and RMSE pooled over the held-out values, per-variable MAE,
and the median of K draws as the point estimate.
"""

import numpy as np

def _hidden(pred, truth, target_mask):
    """Validate inputs; return them as arrays plus the boolean mask of scored boxes."""
    pred, truth, target_mask = np.asarray(pred), np.asarray(truth), np.asarray(target_mask)
    if not (pred.shape == truth.shape == target_mask.shape):
        raise ValueError(f"shape mismatch: pred {pred.shape}, truth {truth.shape}, mask {target_mask.shape}")
    hidden = target_mask == 1
    if not hidden.any():
        raise ValueError("target_mask has no hidden boxes to score")
    return pred, truth, hidden

def median_imputation(samples, axis=0):
    """Point estimate from K sampled imputations: the median over ``axis``.

    For an even K it is the lower middle value, as ``torch.median`` (and so upstream) gives, not the mean of
    the two that ``np.median`` gives.
    """
    return np.quantile(np.asarray(samples), 0.5, axis=axis, method="lower")

def masked_errors(pred, truth, target_mask):
    """Signed errors ``pred - truth`` at the hidden boxes, as a flat float64 array.

    Boxes are picked before subtracting, so anything outside the targets, NaN included, is ignored.
    """
    pred, truth, hidden = _hidden(pred, truth, target_mask)
    return pred[hidden].astype(np.float64) - truth[hidden].astype(np.float64)

def masked_mae(pred, truth, target_mask):
    """MAE pooled over every hidden box of every patient (CSDI's convention)."""
    return float(np.abs(masked_errors(pred, truth, target_mask)).mean())

def masked_rmse(pred, truth, target_mask):
    """RMSE pooled over every hidden box of every patient."""
    return float(np.sqrt((masked_errors(pred, truth, target_mask) ** 2).mean()))

def per_variable_mae(pred, truth, target_mask, std=None):
    """MAE per feature, shape ``(D,)``; NaN for a feature with no hidden boxes.

    Pass the training ``std`` for raw clinical units: the mean cancels in ``pred - truth``.
    """
    pred, truth, hidden = _hidden(pred, truth, target_mask)
    with np.errstate(invalid="ignore", divide="ignore"):
        abs_err = np.where(hidden, np.abs(pred.astype(np.float64) - truth.astype(np.float64)), 0.0)
        axes = tuple(range(pred.ndim - 1))
        mae = abs_err.sum(axis=axes) / hidden.sum(axis=axes)
    return mae if std is None else mae * np.asarray(std, dtype=np.float64)
