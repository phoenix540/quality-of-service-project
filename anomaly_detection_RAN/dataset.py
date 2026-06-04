"""
dataset.py – PyTorch Dataset for sliding-window time-series.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class LTEWindowDataset(Dataset):
    """
    Sliding-window dataset for time-series anomaly detection.

    Each item is a window of shape (window_size, n_features) with dtype float32.
    No labels are returned – the model is trained in an unsupervised fashion
    to reconstruct its own input (autoencoder objective).

    Parameters
    ----------
    data        : numpy array of shape (T, n_features), already scaled to [0,1].
    window_size : number of consecutive timesteps per window.
    stride      : step between the start of successive windows.
    """

    def __init__(self, data: np.ndarray, window_size: int, stride: int):
        super().__init__()
        self.windows: np.ndarray = self._extract_windows(data, window_size, stride)

    @staticmethod
    def _extract_windows(data: np.ndarray, window_size: int, stride: int) -> np.ndarray:
        n = len(data)
        windows = []
        for start in range(0, n - window_size + 1, stride):
            windows.append(data[start : start + window_size])
        return np.stack(windows, axis=0)  # (N, window_size, n_features)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.windows[idx], dtype=torch.float32)
