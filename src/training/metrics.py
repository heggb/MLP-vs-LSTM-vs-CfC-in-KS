from __future__ import annotations

import torch
from torch import nn


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return nn.functional.mse_loss(pred, target)


def batch_relative_l2_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    diff_norm = torch.linalg.vector_norm(pred - target, ord=2, dim=1)
    target_norm = torch.linalg.vector_norm(target, ord=2, dim=1).clamp_min(eps)
    return (diff_norm / target_norm).mean()


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)