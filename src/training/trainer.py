from __future__ import annotations

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.metrics import batch_relative_l2_error


METRIC_DIRECTIONS = {
    "mse": "min",
    "relative_l2": "min",
}


def _move_batch_to_device(batch, device: torch.device):
    x, y = batch
    return x.to(device), y.to(device)


def _maybe_inverse_transform(tensor: torch.Tensor, inverse_transform) -> torch.Tensor:
    if inverse_transform is None:
        return tensor
    return inverse_transform(tensor)


def _is_better(metric_name: str, current: float, best: float, min_delta: float) -> bool:
    direction = METRIC_DIRECTIONS.get(metric_name)
    if direction is None:
        raise ValueError(f"Unsupported monitor metric: {metric_name}")

    if direction == "min":
        return current < best - min_delta

    raise ValueError(f"Unsupported optimization direction: {direction}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        x, y = _move_batch_to_device(batch, device)
        optimizer.zero_grad()
        pred = model(x)
        loss = nn.functional.mse_loss(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    y_inverse_transform=None,
) -> dict[str, float]:
    model.eval()
    total_mse = 0.0
    total_rel = 0.0
    total_samples = 0

    for batch in loader:
        x, y = _move_batch_to_device(batch, device)
        pred = model(x)

        pred_eval = _maybe_inverse_transform(pred, y_inverse_transform)
        y_eval = _maybe_inverse_transform(y, y_inverse_transform)

        batch_size = x.size(0)
        mse = nn.functional.mse_loss(pred_eval, y_eval)
        rel = batch_relative_l2_error(pred_eval, y_eval)

        total_mse += mse.item() * batch_size
        total_rel += rel.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Evaluation loader is empty")

    return {
        "mse": total_mse / max(total_samples, 1),
        "relative_l2": total_rel / max(total_samples, 1),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float = 0.0,
    patience: int = 10,
    min_delta: float = 1e-5,
    monitor_metric: str = "relative_l2",
    y_inverse_transform=None,
) -> tuple[nn.Module, dict[str, object], float, int]:
    if monitor_metric not in METRIC_DIRECTIONS:
        raise ValueError(
            f"Unsupported monitor metric: {monitor_metric}. "
            f"Supported: {sorted(METRIC_DIRECTIONS)}"
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, object] = {
        "train_loss": [],
        "val_mse": [],
        "val_relative_l2": [],
        "monitor_metric": monitor_metric,
    }
    best_metric_value = float("inf")
    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate_model(model, val_loader, device, y_inverse_transform=y_inverse_transform)

        history["train_loss"].append(train_loss)
        history["val_mse"].append(val_metrics["mse"])
        history["val_relative_l2"].append(val_metrics["relative_l2"])

        current_metric_value = float(val_metrics[monitor_metric])
        if _is_better(monitor_metric, current_metric_value, best_metric_value, min_delta):
            best_metric_value = current_metric_value
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"[Epoch {epoch:03d}] train_loss={train_loss:.6f} "
            f"val_mse={val_metrics['mse']:.6f} val_rel={val_metrics['relative_l2']:.6f} "
            f"monitor={monitor_metric} best={best_metric_value:.6f}"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    history["best_monitor_value"] = best_metric_value
    history["best_epoch"] = best_epoch
    return model, history, best_metric_value, best_epoch


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    warmup_batches: int = 5,
    measure_batches: int = 20,
    repeats: int = 3,
) -> dict[str, float]:
    model.eval()
    cached_batches = []
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= measure_batches:
            break
        x, _ = _move_batch_to_device(batch, device)
        cached_batches.append(x)

    if not cached_batches:
        return {
            "milliseconds_per_sample": float("nan"),
            "milliseconds_per_sample_std": float("nan"),
            "seconds_per_sample": float("nan"),
            "seconds_per_sample_std": float("nan"),
            "batches_measured": 0,
            "repeats": repeats,
        }

    warmup_count = min(warmup_batches, len(cached_batches))
    for warmup_idx in range(warmup_count):
        _ = model(cached_batches[warmup_idx])
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    per_sample_ms = []
    for _ in range(repeats):
        for x in cached_batches:
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = model(x)
                end_event.record()
                torch.cuda.synchronize(device)
                elapsed_ms = start_event.elapsed_time(end_event)
            else:
                start = perf_counter()
                _ = model(x)
                elapsed_ms = (perf_counter() - start) * 1000.0
            per_sample_ms.append(elapsed_ms / x.size(0))

    per_sample_ms = np.asarray(per_sample_ms, dtype=np.float64)
    return {
        "milliseconds_per_sample": float(per_sample_ms.mean()),
        "milliseconds_per_sample_std": float(per_sample_ms.std()),
        "seconds_per_sample": float(per_sample_ms.mean() / 1000.0),
        "seconds_per_sample_std": float(per_sample_ms.std() / 1000.0),
        "batches_measured": len(cached_batches),
        "repeats": repeats,
    }