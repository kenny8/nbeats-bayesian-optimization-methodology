"""Сохранение предсказаний и метрик в CSV."""

from pathlib import Path
import pandas as pd


def save_predictions(df: pd.DataFrame, path: Path | str):
    """
    Сохраняет факт + прогноз в CSV.
    df должен содержать колонки 'ds', 'y', 'prediction'.
    """
    path = Path(path)
    df.to_csv(path, index=False)
    print(f"Предсказания сохранены: {path}")


def save_metrics(metrics_dict: dict, path: Path | str):
    """
    Сохраняет словарь метрик {name: value} в CSV.
    """
    path = Path(path)
    df = pd.DataFrame([{"metric": k, "value": v} for k, v in metrics_dict.items()])
    df.to_csv(path, index=False)
    print(f"Метрики сохранены: {path}")


def save_training_history(history: dict, path: Path | str):
    """
    Сохраняет историю обучения (train_loss / val_loss по эпохам) в CSV.
    history: {'train_loss': [...], 'val_loss': [...]}
    """
    path = Path(path)
    train = history.get("train_loss", [])
    val = history.get("val_loss", [])

    # Выравниваем длины списков
    max_len = max(len(train), len(val))
    train = train + [None] * (max_len - len(train))
    val = val + [None] * (max_len - len(val))

    df = pd.DataFrame({
        "epoch": range(1, max_len + 1),
        "train_loss": train,
        "val_loss": val,
    })
    df.to_csv(path, index=False)
    print(f"История обучения сохранена: {path}")
