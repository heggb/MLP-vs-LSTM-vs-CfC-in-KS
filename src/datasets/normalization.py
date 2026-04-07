from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, samples: list[np.ndarray], eps: float = 1e-6) -> "Standardizer":
        if not samples:
            raise ValueError("Cannot fit Standardizer on empty samples")

        arr = np.stack(samples, axis=0).astype(np.float32)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < eps, 1.0, std).astype(np.float32)

        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform_np(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse_torch(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, device=x.device, dtype=x.dtype)
        std = torch.as_tensor(self.std, device=x.device, dtype=x.dtype)
        return x * std + mean


def apply_standardization_inplace(dataset, x_std: Standardizer, y_std: Standardizer) -> None:
    dataset.samples_x = [x_std.transform_np(x) for x in dataset.samples_x]
    dataset.samples_y = [y_std.transform_np(y) for y in dataset.samples_y]