"""Модуль загрузки и базовой очистки временного ряда."""

import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger("nbeats")


def load_data(path: Path | str) -> pd.DataFrame:
    """
    Загружает CSV с рядом, парсит дату, заполняет пропуски.

    Ожидаемые колонки: 'ds' (datetime) и 'y' (значение).
    Возвращает DataFrame ['ds', 'y'].
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл данных не найден: {path}")

    df = pd.read_csv(path)

    if "ds" not in df.columns or "y" not in df.columns:
        raise ValueError("CSV должен содержать колонки 'ds' и 'y'")

    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds").reset_index(drop=True)

    # Проверка пропусков
    missing_before = df["y"].isna().sum()
    if missing_before:
        logger.warning(f"Обнаружено {missing_before} пропусков. Заполняем ffill/bfill.")
        df["y"] = df["y"].ffill().bfill()

    # Проверка дубликатов по ds
    if df["ds"].duplicated().any():
        logger.warning("Обнаружены дубликаты дат. Удаляем.")
        df = df.drop_duplicates(subset=["ds"])

    logger.info(f"Загружено {len(df)} записей ({df['ds'].min().date()} — {df['ds'].max().date()})")

    return df[["ds", "y"]]
