"""Callback для сохранения train/val loss по эпохам."""

import logging

try:
    from pytorch_lightning.callbacks import Callback

    class LossHistoryCallback(Callback):
        """
        Callback, который собирает усреднённую train_loss и val_loss по каждой эпохе.
        """
        def __init__(self):
            super().__init__()
            self.train_loss = []
            self.val_loss = []
            self._epoch_train_loss = 0.0
            self._train_samples = 0

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            # в новых версиях PL outputs — dict с ключом 'loss'
            if isinstance(outputs, dict):
                loss = outputs.get("loss", 0)
            else:
                loss = outputs
            if hasattr(loss, "item"):
                loss = loss.item()
            elif isinstance(loss, dict):
                loss = 0.0
            try:
                batch_size = batch[0].size(0) if isinstance(batch, (list, tuple)) else len(batch)
            except (AttributeError, TypeError):
                batch_size = 1
            self._epoch_train_loss += loss * batch_size
            self._train_samples += batch_size

        def on_train_epoch_end(self, trainer, pl_module):
            if self._train_samples > 0:
                self.train_loss.append(self._epoch_train_loss / self._train_samples)
            self._epoch_train_loss = 0.0
            self._train_samples = 0

        def on_validation_epoch_end(self, trainer, pl_module):
            metrics = trainer.callback_metrics
            val = metrics.get("val_loss")
            if val is not None:
                try:
                    val = float(val) if not hasattr(val, "item") else val.item()
                    self.val_loss.append(val)
                except (ValueError, TypeError):
                    pass

        def get_history(self):
            return {
                "train_loss": self.train_loss.copy(),
                "val_loss": self.val_loss.copy(),
            }

except ImportError:
    class LossHistoryCallback:  # type: ignore[no-redef]
        def __init__(self):
            self.train_loss = []
            self.val_loss = []

        def get_history(self):
            return {"train_loss": [], "val_loss": []}
