# N-BEATS Pipeline

> Прогнозирование временных рядов на базе архитектуры **N-BEATS** с байесовской оптимизацией гиперпараметров.

## Ключевые фичи

- Автоматический подбор гиперпараметров через **байесовскую оптимизацию** (`scikit-optimize`).
- Масштабирование (`MinMaxScaler`) и хронологическое разбиение на train/val/test.
- Сбор метрик качества: **MAE, MSE, RMSE, sMAPE, MASE**.
- Автоиспользование **GPU** при наличии CUDA.
- Модульная архитектура: каждый блок — отдельный Python-модуль.

---

## Блок-схема программы

```mermaid
flowchart TD
    A["Загрузка CSV<br/>data_loader.py"] --> B["Препроцессинг<br/>preprocessing.py"]
    B --> C["Масштабирование MinMax"]
    C --> D["Разбиение 70/5/25%<br/>Train / Val / Test"]
    D --> E["Байесовская оптимизация<br/>bayesian_optimizer.py"]
    E --> F["Финальное обучение<br/>N-BEATS (100 эпох)<br/>nbeats_model.py"]
    F --> G["Прогноз на Test"]
    G --> H["Расчёт метрик<br/>metrics.py"]
    H --> I["Сохранение результатов<br/>save_results.py"]
```

---

## Данные

Временной ряд **среднесуточного потребления электроэнергии** (PJM Interconnection).

- **Источник:** [PJM Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption?select=PJME_hourly.csv) (Kaggle)
- **Файл:** `data/group_b.csv`
- **Формат:** `ds` (дата) и `y` (потребление, МВт)
- **Период:** 2002–2018 гг., усреднены до суток

> ⚠️ Перед запуском убедись, что `data/group_b.csv` на месте (или замени путь в `config.py`).

---

## Структура проекта

```
.
├── data/                     # Данные
│   └── group_b.csv
├── results/                  # Результаты (авто-создание)
│   ├── predictions.csv
│   ├── metrics.csv
│   ├── training_history.csv
│   └── best_params.json
├── config.py                 # Настройки
├── data_loader.py            # Загрузка и очистка CSV
├── preprocessing.py          # Масштабирование + сплит
├── nbeats_model.py           # Обёртка над N-BEATS
├── bayesian_optimizer.py     # Байесовская оптимизация
├── metrics.py                # MAE, MSE, RMSE, sMAPE, MASE
├── save_results.py           # Сохранение в CSV
├── loss_history.py           # Callback PyTorch Lightning
├── main.py                   # Главный скрипт
└── requirements.txt          # Зависимости
```

---

## Требования

- **Python** 3.10+
- **CUDA 12.6** — для GPU (опционально, включено по умолчанию)
- **pip**

---

## Установка

### 1. Клонирование

```bash
git clone <url-репозитория>
cd <папка-проекта>
```

### 2. Виртуальное окружение

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Установка зависимостей

```bash
pip install -r requirements.txt
```

> По умолчанию ставится **CUDA-версия PyTorch** (`torch==2.12.0+cu126`). Для CPU раскомментируй `torch>=2.0` и закомментируй строки с `cu126` в `requirements.txt`.

---

## Запуск

```bash
python main.py
```

**Что происходит:**
1. Загрузка и очистка CSV (`data_loader.py`)
2. Масштабирование и сплит 70/5/25 (`preprocessing.py`)
3. Байесовская оптимизация гиперпараметров (50 эпох для скорости)
4. Финальное обучение N-BEATS (100 эпох)
5. Прогноз на test + метрики
6. Сохранение всего в `results/`

---

## Настройка

В `config.py`:

| Параметр | Описание | По умолчанию |
|---|---|---|
| `TRAIN_RATIO` | Доля обучения | 0.70 |
| `VAL_RATIO` | Доля валидации | 0.05 |
| `TEST_RATIO` | Доля теста | 0.25 |
| `BO_INIT` | Случайных точек BO | 8 |
| `BO_ITER` | Итераций BO | 15 |
| `RANDOM_SEED` | Seed для воспроизводимости | 42 |

---

## Результаты

После запуска в `results/`:

- `predictions.csv` — факт vs прогноз
- `metrics.csv` — MAE, MSE, RMSE, sMAPE, MASE
- `training_history.csv` — train/val loss по эпохам
- `best_params.json` — лучшие гиперпараметры от BO
