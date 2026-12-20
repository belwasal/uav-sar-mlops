# SAR Person Detection — MLOps Lifecycle Project

Сквозной учебный MLOps-проект по обнаружению людей на аэрофотоснимках с БПЛА для поисково-спасательных операций (*Search and Rescue*).

* **Пользователь системы:** оператор БПЛА / координатор поисково-спасательного отряда (ПСО).
* **Решаемая задача:** автоматическая детекция людей (`class: person`) на кадрах видимого спектра (`VIS`) с возвратом координат ограничивающих рамок `[x1, y1, x2, y2]` и уверенности модели.
* **Выбранный путь реализации:** **Путь В** (локальная компактная ML-модель с CPU-инференсом через ONNX Runtime, без платных API и облачных серверов).
* **Активный релиз:** `v1_yolo26s_finetuned` (`Recall@FPPI=1.0 = 0.8333`, `Latency = 221.37 мс` на CPU).

---

## Архитектура проекта

```text
sar_person_detection/
├── app/                     # FastAPI-сервис (/health, /version, /predict) и адаптер модели
├── pipeline/                # Модули метрик (FROC, COCO, Bootstrap), TIDE, D-RISE XAI и шаги пайплайна
├── dags/                    # Apache Airflow DAG (prepare -> evaluate -> validate -> publish)
├── scripts/                 # Скрипты подготовки данных (Group Split) и прогона экспериментов в MLflow
├── eval/                    # Версионированный проверочный набор eval_v1.jsonl (14 кейсов) и изображения
├── tests/                   # Автотесты pytest (API, обработка ошибок, Quality Gate)
├── artifacts/               # Отчёты оценки, карты значимости D-RISE, логи Airflow и FastAPI
├── notebooks/               # Разведочный анализ данных (EDA.ipynb)
├── Dockerfile               # Контейнеризация CPU-сервиса на базе python:3.11-slim
├── .github/workflows/ci.yml # Автоматический CI (pytest + Quality Gate)
├── requirements.txt         # Зафиксированные зависимости окружения
├── .env.example             # Шаблон переменных окружения без секретов (с профилем отката)
└── project_passport.md      # Паспорт проекта со всеми версиями, run_id и метриками
```

---

## Требования и установка окружения

* **ОС:** macOS / Linux / Windows (WSL2)
* **Python:** `3.11`
* **Железо:** CPU (обучение, инференс, MLflow и Airflow работают локально без GPU)

### 1. Клонирование и установка основных зависимостей
```bash
git clone <URL_вашего_репозитория>
cd sar_person_detection

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### 2. Получение данных и подготовка выборок
1. Скачайте открытый датасет **WiSARD** (*Wilderness Search and Rescue Dataset*) с Kaggle (`franky0pop/wisard`) в `~/Downloads/wisard.zip`.
2. Выполните выборочную распаковку цветных кадров (`VIS`) в `wizard_raw/` (см. `notebooks/EDA.ipynb`) и запустите строгий Group Split по вылетам (без утечки соседних кадров):
   ```bash
   python scripts/prepare_data.py
   ```
   *(Эталонный проверочный набор `eval/eval_v1.jsonl` и 14 тестовых файлов уже зафиксированы в репозитории).*

---

## Запуск веб-интерфейсов

### 1. FastAPI-сервис (Swagger UI)
```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```
* **Адрес в браузере:** `127.0.0.1:8000/docs` (тестирование загрузки снимков через `POST /predict`, проверка `GET /health` и `GET /version`).
* **Примеры CLI-запросов:**
  ```bash
  curl -s http://127.0.0
  curl -s http://127.0.0
  curl -s -X POST http://127.0.0 -F "file=@eval/images/01.jpg"
  ```
* **Просмотр структурированных логов запросов (`request_id`, задержка, статус, версия):**
  ```bash
  cat artifacts/service_requests.jsonl
  ```

### 2. MLflow UI (эксперименты и Model Registry)
```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
* **Адрес в браузере:** `127.0.0.1:5000` (эксперимент `sar_person_detection_v2`, зарегистрированная модель `sar_person_detector`).

### 3. Apache Airflow (4-шаговый конвейер и веб-UI)
*Примечание: MLflow 3.x требует `sqlalchemy>=2.0`, а Airflow 2.10 использует `sqlalchemy<2.0`. На одном ноутбуке инструменты запускаются последовательно или в отдельном окружении `.venv_airflow`.*

```bash
pip install apache-airflow==2.10.4

unset AIRFLOW_HOME AIRFLOW__CORE__DAGS_FOLDER AIRFLOW__CORE__LOAD_EXAMPLES AIRFLOW__WEBSERVER__SHOW_TRIGGER_FORM_IF_NO_PARAMS PYTHONPATH
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
export AIRFLOW_HOME="\$PWD/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="\$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__WEBSERVER__SHOW_TRIGGER_FORM_IF_NO_PARAMS=True
export PYTHONPATH="\$PWD"

airflow db migrate

# Проверка DAG в CLI (оффлайн-режим)
airflow dags test sar_person_detection_lifecycle 2026-12-06 \
  --conf '{"model_path": "models/yolo26s_finetuned.onnx", "min_recall_fppi1": 0.60}'

# Запуск веб-интерфейса Airflow (адрес: 127.0.0.1:8080, логин admin)
airflow standalone
```
*(Для повторного запуска MLflow UI в том же окружении выполните: `pip install --upgrade "sqlalchemy>=2.0.0"`).*

---

## Запуск обучения, пайплайна, тестов и Docker

### 1. Обучение и сравнение 6 конфигураций в MLflow
```bash
python -m scripts.run_experiments
```

### 2. Запуск 4-шагового Pipeline и Quality Gate без Airflow
```bash
# Сценарий 1: Блокировка слабой модели (rtdetr_l_zeroshot: Recall@FPPI=1.0 = 0.5833 < 0.60, Latency > 800 мс)
python -m pipeline.run_pipeline --model models/rtdetr_l_zeroshot.onnx --min-recall 0.60

# Сценарий 2: Успешный выпуск победителя (yolo26s_finetuned: Recall@FPPI=1.0 = 0.8333 >= 0.60)
python -m pipeline.run_pipeline --model models/yolo26s_finetuned.onnx --min-recall 0.60
```

### 3. Автотесты (`pytest`) и GitHub Actions CI
```bash
PYTHONPATH=. pytest -v tests/test_service.py
```
В GitHub Actions (`.github/workflows/ci.yml`) тесты и проверка Quality Gate запускаются автоматически при каждом `push` и `pull_request` в режиме `USE_MOCK_MODEL=true` без скачивания тяжёлых весов.

### 4. Сборка и запуск Docker-контейнера
```bash
docker build -t sar-person-detector:v1 .
docker run -d --name sar-service -p 8000:8000 sar-person-detector:v1
curl -s http://127.0.0
```

---

## Типичные сбои и ограничения
* **Предел обнаружения сверхмалых целей:** при сжатии 4K-снимка (`3840×2160`) до `800×800` объекты площадью `< 600 px²` сжимаются до нескольких пикселей и могут пропускаться без нарезки кадра на тайлы (SAHI).
* **Airflow на macOS:** при запуске `airflow standalone` возможен системный конфликт `fork()` с OpenMP/ONNX Runtime; для стабильной работы используется переменная `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES` и запуск шагов DAG в изолированных подпроцессах (`subprocess.run`).
