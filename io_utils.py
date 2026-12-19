"""Simple .npy volume and CSV metadata loading."""
from pathlib import Path
import numpy as np
import pandas as pd

def load_volume(path):
    x = np.load(Path(path))
    if x.ndim != 4:
        raise ValueError("Expected .npy array shaped (H, W, Z, M)")
    return x.astype(float)

def load_manifest(csv_path):
    """CSV columns required: volume_path,label,patient_id."""
    df = pd.read_csv(csv_path)
    required = {"volume_path", "label", "patient_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df
