"""Обёртка над NBEATSModel из u8darts."""

import pandas as pd
import torch
import logging

from darts.models import NBEATSModel as DartsNBEATS
from darts import TimeSeries

from loss_history import LossHistoryCallback

logger = logging.getLogger("nbeats")

# Трейнер — опционально: early stopping
from pytorch_lightning.callbacks import EarlyStopping


class NBeatsModel:
    """
    Упрощённая обёртка над NBEATSModel.
    Методы: fit(), predict().
    """

    def __init__(self, device: str = "auto"):
        self.model = None
        self._device = device

    def _make_trainer_kwargs(self) -> dict:
        acc = "gpu" if (
            self._device == "cuda" or (self._device == "auto" and torch.cuda.is_available())
        ) else "cpu"

        callbacks = []
        self._loss_callback = LossHistoryCallback()
        callbacks.append(self._loss_callback)
        callbacks.append(EarlyStopping(monitor="val_loss", patience=10, mode="min"))

        return {
            "accelerator": acc,
            "devices": 1,
            "enable_progress_bar": True,
            "log_every_n_steps": 10,
            "callbacks": callbacks,
        }

    def fit(self, train_df: pd.DataFrame, *, val_df: pd.DataFrame = None, **kwargs) -> None:
        series = TimeSeries.from_dataframe(train_df, time_col="ds", value_cols="y")
        val_series = None
        if val_df is not None and not val_df.empty:
            val_series = TimeSeries.from_dataframe(val_df, time_col="ds", value_cols="y")

        icl = kwargs.get("input_chunk_length", 96)
        ocl = kwargs.get("output_chunk_length", 24)
        n_st = kwargs.get("num_stacks", 3)
        n_bl = kwargs.get("num_blocks", 2)
        lw = kwargs.get("layer_widths", 128)
        n_epochs = kwargs.get("n_epochs", 100)
        batch_size = kwargs.get("batch_size", 64)
        lr = kwargs.get("lr", 1e-3)

        logger.info(f"N-BEATS: icl={icl}, ocl={ocl}, stacks={n_st}, blocks={n_bl}, "
                    f"width={lw}, epochs={n_epochs}, lr={lr}")

        self.model = DartsNBEATS(
            input_chunk_length=icl,
            output_chunk_length=ocl,
            num_stacks=n_st,
            num_blocks=n_bl,
            layer_widths=lw,
            n_epochs=n_epochs,
            batch_size=batch_size,
            optimizer_kwargs={"lr": lr},
            pl_trainer_kwargs=self._make_trainer_kwargs(),
        )
        self.model.fit(series, val_series=val_series)
        self.loss_history = self._loss_callback.get_history()

    def predict(self, horizon: int):
        if self.model is None:
            raise RuntimeError("Модель не обучена. Вызовите fit().")
        forecast = self.model.predict(horizon)
        return forecast.values().flatten()
