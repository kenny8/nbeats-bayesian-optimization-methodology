"""Конфигурация проекта методички."""

from pathlib import Path

# === Пути ===
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "group_b.csv"

# === Разбиение выборок ===
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.05
TEST_RATIO  = 0.25

# === Параметры байесовской оптимизации ===
BO_INIT = 8       # случайных инициализаций 8
BO_ITER = 15       # итераций оптимизации 15

# === Прочее ===
RANDOM_SEED = 42
