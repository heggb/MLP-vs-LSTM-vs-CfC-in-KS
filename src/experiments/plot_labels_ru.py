from __future__ import annotations

MODEL_LABELS = {
    "mlp": "MLP",
    "lstm": "LSTM",
    "cfc": "CfC",
    "mlp_large": "MLP",
    "lstm_large": "LSTM",
    "cfc_matched": "CfC",
    "mlp_small": "MLP small",
    "mlp_base": "MLP base",
    "lstm_small": "LSTM small",
    "lstm_base": "LSTM base",
    "cfc_small": "CfC small",
    "cfc_base": "CfC base",
    "cfc_large": "CfC large",
}

TASK_LABELS = {
    "reconstruction": "Восстановление состояния",
    "forecasting": "Прогноз",
}

REGIME_LABELS = {
    "noisy": "шумные",
    "clean": "чистые",
}

def model_label(value: str) -> str:
    return MODEL_LABELS.get(str(value), str(value))

def task_label(value: str) -> str:
    return TASK_LABELS.get(str(value), str(value))

def regime_pair_label(train_value: str, test_value: str) -> str:
    left = REGIME_LABELS.get(str(train_value), str(train_value))
    right = REGIME_LABELS.get(str(test_value), str(test_value))
    return f"{left}→{right}"
