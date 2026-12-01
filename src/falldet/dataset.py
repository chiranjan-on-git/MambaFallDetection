from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class WindowDataset(Dataset):
    def __init__(self, X, y):
        self.X=torch.as_tensor(np.asarray(X), dtype=torch.float32)
        self.y=torch.as_tensor(np.asarray(y), dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

def load_splits(data_dir):
    d=Path(data_dir)
    required=[d/f"X_{s}.npy" for s in ("train","val","test")]+[d/f"y_{s}.npy" for s in ("train","val","test")]
    missing=[str(p) for p in required if not p.exists()]
    if missing: raise FileNotFoundError("Processed dataset missing: "+", ".join(missing)+". Run python -m scripts.prepare_dataset --config configs/data.yaml")
    return {s:(np.load(d/f"X_{s}.npy"),np.load(d/f"y_{s}.npy")) for s in ("train","val","test")}
