"""PhysioNet/CinC 2012 Set A, parsed into the dataset every step reads (M1-1).

    uv run python -m data.physionet          # writes data/processed/physionet_set_a.npz

Each record becomes a 48-hour by 35-feature grid with its observation mask and TSLO, the patients are
split 70/10/20 (``data.split_seed``), and the values are z-scored with training-split statistics
(PROJECT_PLAN §3.2). Known data-entry errors are kept as recorded; ``known_bad_values`` flags them
(README, Dataset).
"""

import yaml
import numpy as np
import pandas as pd
from pathlib import Path

FEATURES = ['DiasABP', 'HR', 'Na', 'Lactate', 'NIDiasABP', 'PaO2', 'WBC', 'pH', 'Albumin',
                'ALT', 'Glucose', 'SaO2', 'Temp', 'AST', 'Bilirubin', 'HCO3', 'BUN', 'RespRate',
                'Mg', 'HCT', 'SysABP', 'FiO2', 'K', 'GCS', 'Cholesterol', 'NISysABP', 'TroponinT',
                'MAP', 'TroponinI', 'PaCO2', 'Platelets', 'Urine', 'NIMAP', 'Creatinine', 'ALP']

def parse_record(path):
    """One raw PhysioNet record (a ``Time,Parameter,Value`` CSV) as a ``(48, 35)`` array.

    Hours are the ``HH`` of ``HH:MM`` (0-47; later rows dropped); only the 35 ``FEATURES`` are kept,
    in that order; of several values of one variable in one hour the last is kept; NaN where nothing
    was recorded.
    """
    df = pd.read_csv(path)
    df["Time_Bin"] = df["Time"].str.split(":").str[0].astype(int)
    df_feat_filtered = df[df["Parameter"].isin(FEATURES)]
    df_time_filtered = df_feat_filtered[df_feat_filtered["Time_Bin"] < 48]
    df_dedup = df_time_filtered.drop_duplicates(subset = ["Time_Bin", "Parameter"], keep = "last")
    df_pivot = df_dedup.pivot(index = "Time_Bin", 
                              columns = "Parameter", 
                              values = "Value").reindex(index = range(48), columns = FEATURES)
    return df_pivot.to_numpy()

def parse_raw_data_folder(path):
    """Every record in ``path`` (``<record id>.txt``, in record-id order): the ``(N, 48, 35)`` float32
    values and the ``(N,)`` record ids.
    """
    paths = sorted(Path(path).glob("*.txt"), key = lambda p: int(p.stem))
    frames = []
    record_ids = []
    for p in paths:
        frames.append(parse_record(p))
        record_ids.append(int(p.stem))
    frames_np = np.stack(frames).astype(np.float32)
    record_ids_np = np.asarray(record_ids)
    return frames_np, record_ids_np
    
def compute_tslo(mask):
    """Hours since each feature was last recorded (TSLO), ``(N, T, D)`` float32, from a ``(N, T, D)``
    mask.

    0 at a recorded hour, then counting up by 1 an hour; a feature not yet recorded reads h + 1 at
    hour h, as if recorded the hour before the first, so it never exceeds 48. Stored as the dataset's ``delta_obs``; Ext 2 never reads it, recomputing TSLO from
    the conditioning mask instead (``models.time_encoding.tslo``), so held-out targets count as
    unrecorded.
    """
    tslo = []
    tslo_t = np.zeros((mask.shape[0], mask.shape[2] ))
    for t in range(mask.shape[1]): 
        sheet = mask[:, t, :]
        tslo_t = np.where(sheet == 1, 0, tslo_t + 1)
        tslo.append(tslo_t)
    return np.stack(tslo, axis = 1).astype(np.float32)

def make_split(n, seed):
    """Seeded 70/10/20 split of ``n`` patients: the train, validation and test index arrays."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = round(0.7 * n)
    n_val = round(0.1 * n)
    return order[:n_train], order[n_train: n_train + n_val], order[n_train + n_val:]

def fit_scaler(values, train_idx):
    """Per-feature mean and standard deviation over the training patients' recorded values (NaN
    ignored).
    """
    train_patients = values[train_idx]
    mean, std = np.nanmean(train_patients, axis = (0, 1)), np.nanstd(train_patients, axis = (0, 1))
    return mean, std

def apply_scaler(values, mean, std):
    """Z-score ``values`` with the training-split statistics (PROJECT_PLAN §3.2)."""
    return (values - mean) / std

def invert_scaler(scaled, mean, std):
    """Undo ``apply_scaler``: standardized values back to raw clinical units."""
    return scaled * std + mean

# Raw Set A's known data-entry errors, kept as recorded (README, Dataset): a recorded value outside
# its variable's (low, high) raw-unit range is one of them; None is no bound. On Set A that is
# 10 pH, 73 Temp, 1 K and 2 PaO2 values. M4-1's PaCO2/PaO2 check uses it.
KNOWN_BAD_RANGES = {"pH": (6.5, 8.0), "Temp": (25.0, None), "K": (None, 20.0), "PaO2": (20.0, None)}

def known_bad_values(dataset):
    """Boolean ``(N, T, D)`` mask of the recorded values that are known data-entry errors.

    A recorded value outside its variable's raw-unit range in ``KNOWN_BAD_RANGES`` (README,
    Dataset).
    """
    raw = invert_scaler(dataset["values"], dataset["mean"], dataset["std"])
    bad = np.zeros(raw.shape, dtype = bool)
    for name, (low, high) in KNOWN_BAD_RANGES.items():
        j = list(dataset["features"]).index(name)
        too_low = raw[..., j] < low if low is not None else False
        too_high = raw[..., j] > high if high is not None else False
        bad[..., j] = too_low | too_high
    return bad & (dataset["mask"] == 1)

def build_dataset(raw_dir, split_seed):
    """Parse a raw Set A folder into the dataset dictionary every step reads.

    Values are z-scored with the training split's statistics (``split_seed`` fixes the split) and
    unrecorded cells set to 0; ``mask`` marks what was recorded, ``delta_obs`` is its TSLO.
    """
    values, record_ids = parse_raw_data_folder(raw_dir)
    mask = ~np.isnan(values)
    tslo = compute_tslo(mask)
    train_idx, val_idx, test_idx = make_split(len(values), split_seed)
    mean, std = fit_scaler(values, train_idx)
    scaled = apply_scaler(values, mean, std)
    scaled = np.nan_to_num(scaled, nan = 0.0)
    return {
        "delta_obs": tslo,
        "record_ids": record_ids,
        "features": np.array(FEATURES),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "mean": mean,
        "std": std, 
        "values": scaled,
        "mask": mask.astype(np.float32)
    }

def save_dataset(dataset, path):
    """Save the dataset dictionary as one compressed ``.npz``."""
    np.savez_compressed(path, **dataset)

def load_dataset(path):
    """Load a dataset saved by ``save_dataset`` as a plain dictionary of arrays."""
    return dict(np.load(path))

if __name__ == "__main__":
    config = yaml.safe_load(open("configs/config.yaml"))
    dataset = build_dataset("data/raw/set-a", config["data"]["split_seed"])
    save_dataset(dataset, "data/processed/physionet_set_a.npz")
        
            