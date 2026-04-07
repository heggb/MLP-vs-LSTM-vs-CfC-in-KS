from __future__ import annotations

from src.models.lstm import LSTMRegressor
from src.models.mlp import MLPRegressor


def build_model(model_cfg: dict, data_cfg: dict):
    model_name = model_cfg["name"].lower()

    n_ref = int(data_cfg["n_ref"])
    n_sensors = int(data_cfg["n_sensors"])
    window = int(data_cfg["window"])

    if model_name == "mlp":
        input_dim = window * n_sensors
        return MLPRegressor(
            input_dim=input_dim,
            hidden_dims=model_cfg["hidden_dims"],
            output_dim=n_ref,
            activation=model_cfg.get("activation", "relu"),
        )

    if model_name == "lstm":
        return LSTMRegressor(
            input_dim=n_sensors,
            hidden_dim=int(model_cfg["hidden_dim"]),
            output_dim=n_ref,
            num_layers=int(model_cfg.get("num_layers", 1)),
            dropout=float(model_cfg.get("dropout", 0.0)),
        )

    if model_name == "cfc":
        try:
            from src.models.cfc import CfCRegressor
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "Для модели CfC нужен пакет `ncps`. "
                "Установи его отдельно или не запускай конфиги cfc."
            ) from e

        return CfCRegressor(
            input_dim=n_sensors,
            hidden_dim=int(model_cfg["hidden_dim"]),
            output_dim=n_ref,
            mode=model_cfg.get("mode", "default"),
            mixed_memory=bool(model_cfg.get("mixed_memory", False)),
            backbone_units=model_cfg.get("backbone_units"),
            backbone_layers=model_cfg.get("backbone_layers"),
            backbone_dropout=model_cfg.get("backbone_dropout"),
        )

    raise ValueError(f"Unsupported model: {model_name}")