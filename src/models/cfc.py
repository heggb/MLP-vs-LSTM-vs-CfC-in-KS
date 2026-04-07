from __future__ import annotations

import torch
import torch.nn as nn
from ncps.torch import CfC


class CfCRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        mode: str = "default",
        mixed_memory: bool = False,
        backbone_units: int | None = None,
        backbone_layers: int | None = None,
        backbone_dropout: float | None = None,
    ) -> None:
        super().__init__()

        self.cfc = CfC(
            input_size=input_dim,
            units=hidden_dim,
            proj_size=None,
            return_sequences=True,
            batch_first=True,
            mixed_memory=mixed_memory,
            mode=mode,
            backbone_units=backbone_units,
            backbone_layers=backbone_layers,
            backbone_dropout=backbone_dropout,
        )

        dropout = float(backbone_dropout or 0.0)

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.cfc(x)           # [B, T, H]
        z = out[:, -1, :]              # [B, H]
        y = self.head(z)               # [B, output_dim]
        return y