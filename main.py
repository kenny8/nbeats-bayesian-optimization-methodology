"""Главный скрипт: pipeline от загрузки данных до сохранения результатов."""

import json
import logging
import time
import numpy as np
from pathlib import Path

from config import DATA_PATH, RESULTS_DIR, BO_INIT, BO_ITER, RANDOM_SEED
from data_loader import load_data
from preprocessing import split_data, TimeSeriesScaler
from nbeats_model import NBeatsModel
from bayesian_optimizer import BayesianOptimizer
from metrics import compute_all_metrics
from save_results import save_predictions, save_metrics, save_training_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("nbeats")
file_handler = logging.FileHandler("nbeats.log", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
logging.getLogger().addHandler(file_handler)

def naive_mae(y: np.ndarray) -> float:
    """Наивный MAE (lag-1 для дневного ряда без сезонности)."""
    if len(y) <= 1:
        return 1e-10
    return float(np.mean(np.abs(y[1:] - y[:-1])))


def main():
    # === 1. Загрузка и разбиение ===
    df = load_data(DATA_PATH)
    train_df, val_df, test_df = split_data(df)

    # === 2. Масштабирование ===
    scaler = TimeSeriesScaler()
    train_scaled = scaler.fit_transform(train_df)
    val_scaled = scaler.transform(val_df)
    test_scaled = scaler.transform(test_df)

    # === 3. Байесовская оптимизация (короткие эпохи для скорости) ===
    def bo_objective(**params) -> float:
        model = NBeatsModel(device="auto")
        model.fit(train_scaled, val_df=val_scaled, n_epochs=50, **params)
        preds = model.predict(len(val_scaled))
        return float(np.mean(np.abs(val_scaled["y"].values - preds)))

    bo = BayesianOptimizer(n_init=BO_INIT, n_iter=BO_ITER, random_state=RANDOM_SEED)
    best_params, best_mae = bo.optimize(bo_objective)
    logger.info(f"Лучшие параметры BO: {best_params}, MAE = {best_mae:.6f}")

    # === 4. Финальное обучение (полные эпохи) ===
    final_params = best_params.copy()
    final_params["n_epochs"] = 100

    final_model = NBeatsModel(device="auto")
    train_start = time.perf_counter()
    final_model.fit(train_scaled, val_df=val_scaled, **final_params)
    train_time_sec = time.perf_counter() - train_start
    logger.info(f"Обучение завершено за {train_time_sec:.2f} сек")

    # === 5. Прогноз на тест ===
    predict_start = time.perf_counter()
    preds_scaled = final_model.predict(len(test_scaled))
    predict_time_sec = time.perf_counter() - predict_start
    logger.info(f"Прогноз готов за {predict_time_sec:.4f} сек")
    preds = scaler.inverse_transform_y(preds_scaled)

    # === 6. Метрики ===
    test_y = test_df["y"].values
    naive_val = naive_mae(train_df["y"].values)
    metrics = compute_all_metrics(test_y, preds, naive_mae=naive_val)
    metrics["train_time_sec"] = round(train_time_sec, 2)
    metrics["predict_time_sec"] = round(predict_time_sec, 4)
    logger.info(f"Метрики на тесте: {metrics}")

    # === 7. Сохранение результатов ===
    predictions_df = test_df.copy()
    predictions_df["prediction"] = preds
    save_predictions(predictions_df, RESULTS_DIR / "predictions.csv")
    save_metrics(metrics, RESULTS_DIR / "metrics.csv")

    # Сохраняем историю обучения (train/val loss по эпохам)
    if final_model.loss_history:
        save_training_history(final_model.loss_history, RESULTS_DIR / "training_history.csv")

    # Сохраняем лучшие параметры
    with open(RESULTS_DIR / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2, ensure_ascii=False)
    logger.info(f"Результаты сохранены в {RESULTS_DIR}")


if __name__ == "__main__":
    main()
