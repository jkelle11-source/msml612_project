"""The training data feed: the training patients in the order the run's data-order stream draws, and
upstream CSDI's batch layout (``to_batch``).
"""

import torch
from torch.utils.data import DataLoader, TensorDataset

def train_loader(dataset, batch_size, generator):
    """A shuffled ``DataLoader`` over the training patients' values and masks, in the order
    ``generator`` draws (the run's data-order stream).
    """

    train_idx = dataset["train_idx"]
    train_data = torch.from_numpy(dataset["values"][train_idx])
    train_mask = torch.from_numpy(dataset["mask"][train_idx])

    return DataLoader(TensorDataset(train_data, train_mask),
                      batch_size = batch_size,
                      shuffle = True,
                      generator = generator)

def to_batch(values, mask, cond_mask):
    """Upstream's batch dictionary: values, mask, the conditioning mask as ``gt_mask``, and hour
    indices 0-47 as time points.
    """
    n_patients, n_hours = values.shape[0], values.shape[1]
    return {
        "observed_data": values,
        "observed_mask": mask,
        "gt_mask": cond_mask,
        # hours 0-47, as eval.EvalSampler gives them
        "timepoints": torch.arange(n_hours).float().expand(n_patients, -1)
    }