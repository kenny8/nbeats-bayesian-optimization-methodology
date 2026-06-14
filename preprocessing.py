"""Предобработка: масштабирование и хронологическое разбиение."""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from config import TRAIN_RATIO, VAL_RATIO, TEST_RATIO

logger = logging.getLogger("nbeats")


class TimeSeriesScaler:
    """MinMax-скалирование только для столбца 'y'."""

    def __init__(self):
        self.scaler = MinMaxScaler()
        self.fitted = False

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        self.scaler.fit(df[["y"]])
        df["y"] = self.scaler.transform(df[["y"]]).ravel()
        self.fitted = True
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Scaler не обучен. Вызовите fit_transform().")
        df = df.copy()
        df["y"] = self.scaler.transform(df[["y"]]).ravel()
        return df

    def inverse_transform_y(self, values: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Scaler не обучен.")
        return self.scaler.inverse_transform(values.reshape(-1, 1)).ravel()


def split_data(df: pd.DataFrame) -> tuple:
    """
    Хронологическое разбиение: train / val / test (70/5/25).
    Сохраняет порядок времени.
    """
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)

    logger.info(f"Размеры: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df
