from __future__ import annotations

import torch
from torch.utils.data import Dataset


class ArrayDataset(Dataset):
    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        flatten_input: bool = False,
    ) -> None:
        if x.ndim < 2:
            raise ValueError(f"Expected x to have at least 2 dims, got shape={tuple(x.shape)}")
        if y.ndim != 2:
            raise ValueError(f"Expected y to have shape [N, D], got shape={tuple(y.shape)}")
        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"Mismatched number of samples: x has {x.shape[0]}, y has {y.shape[0]}"
            )

        self.x = x.detach().clone().float().contiguous()
        self.y = y.detach().clone().float().contiguous()
        self.flatten_input = flatten_input

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        x = self.x[idx]
        if self.flatten_input:
            x = x.reshape(-1)
        y = self.y[idx]
        return x, y
