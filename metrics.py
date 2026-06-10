"""Метрики оценки точности прогнозов."""

import numpy as np


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true, y_pred):
    return float(np.sqrt(mse(y_true, y_pred)))


def smape(y_true, y_pred):
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom != 0
    return float(100.0 * np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]))


def mase(y_true, y_pred, naive_mae):
    return float(mae(y_true, y_pred) / max(naive_mae, 1e-10))


def compute_all_metrics(y_true, y_pred, naive_mae: float = None):
    """Вычисляет словарь метрик."""
    result = {
        "MAE": mae(y_true, y_pred),
        "MSE": mse(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
    }
    if naive_mae is not None:
        result["MASE"] = mase(y_true, y_pred, naive_mae)
    return result
