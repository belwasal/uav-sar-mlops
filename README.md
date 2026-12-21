# UAV SAR Person Detection

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![MLflow](https://img.shields.io/badge/MLflow-3.18.0-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Airflow](https://img.shields.io/badge/Apache%20Airflow-2.10.4-017CEE?logo=apacheairflow&logoColor=white)](https://airflow.apache.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

Сервис автоматического поиска людей (`person`) на снимках видимого спектра с БПЛА для поисково-спасательных операций (датасет **WiSARD**). Система принимает кадр через REST API, возвращает координаты ограничивающих рамок (`box: [x1, y1, x2, y2]`) и уверенность модели (`conf`), а при обновлении весов выполняет проверку качества (Quality Gate) перед выпуском.

* **Задача и пользователь:** детекция людей на аэроснимках для координатора / оператора ПСО (быстрый просмотр большого числа кадров с вылета без пропуска людей).
* **Выбранный путь:** Вариант В — локальная ML-модель на CPU (ONNX Runtime, без GPU и платных API).
* **Оценка и выбор модели:** сравнение 6 конфигураций (`YOLO11s`, `YOLO26s`, `RT-DETR-L` в режимах `zeroshot` и `finetuned`) на изолированном наборе `eval_v1.jsonl` (14 кейсов). 
Метрики, версии, `run_id` и разбор ошибок — в [`project_passport.md`](project_passport.md).

---

## Архитектура и пайплайн

```mermaid
flowchart LR
    A[<b>1. prepare</b><br/>SHA-256 lineage] --> B[<b>2. evaluate</b><br/>ONNX CPU + метрики]
    B --> C{<b>3. validate</b><br/>Quality Gate}
    C -- APPROVED --> D[<b>4. publish</b><br/>Релиз + MLflow Registry]
    C -- REJECTED --> E[Блокировка<br/>и лог ошибки]
```

### Структура репозитория

```text
.
├── app/                      # FastAPI-сервис (main.py, config.py, adapter.py)
├── pipeline/                 # Метрики, TIDE, D-RISE XAI, ONNX-детектор, Quality Gate
├── dags/                     # Airflow DAG (sar_detection_dag.py)
├── scripts/                  # Подготовка сплита и прогон экспериментов
├── eval/                     # eval_v1.jsonl (14 кейсов) и images/
├── tests/                    # Автотесты (test_service.py)
├── artifacts/                # Отчёты, логи, xai/, flights_preview/, pipeline_state/
├── .github/workflows/ci.yml  # CI (pytest + Quality Gate)
├── Dockerfile
├── .dockerignore
├── .env.example
├── requirements.txt
├── requirements-airflow.txt
└── project_passport.md
```

| Путь | Назначение |
| --- | --- |
| [`project_passport.md`](project_passport.md) | Паспорт проекта: версии, метрики, `run_id`, разбор ошибок, rollback |
| [`app/`](app/) | FastAPI-сервис ([`main.py`](app/main.py)), конфигурация ([`config.py`](app/config.py)), адаптер инференса ([`adapter.py`](app/adapter.py)) |
| [`pipeline/`](pipeline/) | Метрики ([`metrics.py`](pipeline/metrics.py)), TIDE ([`tide_errors.py`](pipeline/tide_errors.py)), D-RISE XAI ([`xai_drise.py`](pipeline/xai_drise.py)), ONNX-детектор ([`evaluator.py`](pipeline/evaluator.py)), шаги и Quality Gate ([`steps.py`](pipeline/steps.py), [`run_pipeline.py`](pipeline/run_pipeline.py)) |
| [`dags/`](dags/) | Airflow DAG [`sar_detection_dag.py`](dags/sar_detection_dag.py) (`prepare >> evaluate >> validate >> publish`) |
| [`scripts/`](scripts/) | Подготовка сплита ([`prepare_data.py`](scripts/prepare_data.py)) и прогон экспериментов ([`run_experiments.py`](scripts/run_experiments.py)) |
| [`eval/`](eval/) | Эталон [`eval_v1.jsonl`](eval/eval_v1.jsonl) (14 кейсов) и изображения ([`eval/images/`](eval/images/)) |
| [`tests/`](tests/) | Автотесты [`test_service.py`](tests/test_service.py) (API, валидация входов, Quality Gate) |
| [`artifacts/`](artifacts/) | Отчёты ([`models_comparison.json`](artifacts/models_comparison.json), `eval_report_*.json`), логи ([`service_requests.jsonl`](artifacts/service_requests.jsonl), [`airflow_blocked_run.log`](artifacts/airflow_blocked_run.log), [`airflow_success_run.log`](artifacts/airflow_success_run.log)), карты [`xai/`](artifacts/xai/), превью [`flights_preview/`](artifacts/flights_preview/) |
| [`Dockerfile`](Dockerfile) · [`.dockerignore`](.dockerignore) | CPU-образ на базе `python:3.11-slim` |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | CI: `pytest` и проверка Quality Gate (`USE_MOCK_MODEL=true`) |

---

## Prerequisites

* Python 3.11+ (`venv` / `pip`)
* Linux / macOS / Windows (WSL2)
* CPU-only (GPU не требуется)
* Docker *(для сборки и smoke-test контейнера)*

---

## Установка и конфигурация

```bash
git clone https://github.com/belwasal/uav-sar-mlops.git
cd uav-sar-mlops
cp .env.example .env

# 1. Основное окружение (пайплайн, API, MLflow 3.18.0)
python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 2. Окружение для Apache Airflow 2.10.4
python3.11 -m venv .venv-airflow
.venv-airflow/bin/pip install --upgrade pip
.venv-airflow/bin/pip install -r requirements-airflow.txt

```

Основные переменные окружения (шаблон — [`.env.example`](.env.example), рабочий `.env` в [`.gitignore`](.gitignore)):

| Переменная | Описание | По умолчанию |
| --- | --- | --- |
| `APP_ENV` | Окружение | `local` |
| `MAX_IMAGE_SIZE_MB` | Лимит размера загружаемого файла | `10` |
| `LOG_FILE_PATH` | Путь к JSONL-журналу запросов | `artifacts/service_requests.jsonl` |
| `USE_MOCK_MODEL` | Mock-инференс для CI/тестов и запуска без весов `.onnx` | `false` |
| `ACTIVE_MODEL_VERSION` | Версия активной модели | `v1_rtdetr_l_finetuned` |
| `MODEL_PATH` | Путь к весам `.onnx` | `artifacts/published/rtdetr_l_finetuned.onnx` |
| `CONF_THRESHOLD` | Порог уверенности детекции | `0.35` |
| `IOU_THRESHOLD` | Порог IoU (NMS) | `0.45` |
| `MLFLOW_TRACKING_URI` | URI трекинга MLflow | `sqlite:///mlflow.db` |
| `MLFLOW_EXPERIMENT_NAME` | Имя эксперимента | `sar_person_detection` |

---

## Структура репозитория

* **[`project_passport.md`](project_passport.md)** — паспорт проекта: метрики моделей, `run_id`, разбор ошибок и регламент rollback
* **[`app/`](app/)** — FastAPI-сервис (`/predict`, `/health`, `/version`, инференс-адаптер и конфигурация)
* **[`pipeline/`](pipeline/)** — модули оценки: ONNX-инференс, расчёт метрик, TIDE, D-RISE XAI и Quality Gate
* **[`dags/`](dags/)** — оркестрация в Apache Airflow ([`sar_detection_dag.py`](dags/sar_detection_dag.py): `prepare >> evaluate >> validate >> publish`)
* **[`scripts/`](scripts/)** — скрипты group split данных и пакетного прогона экспериментов
* **[`eval/`](eval/)** — эталонный датасет [`eval_v1.jsonl`](eval/eval_v1.jsonl) (14 кейсов) и снимки [`images/`](eval/images/)
* **[`tests/`](tests/)** — автотесты API и Quality Gate ([`test_service.py`](tests/test_service.py))
* **[`artifacts/`](artifacts/)** — результаты прогонов, метрики и эксплуатационные логи:
  * [`models_comparison.json`](artifacts/models_comparison.json) и `eval_report_*.json` — сводные и детальные метрики 6 конфигураций моделей
  * [`service_requests.jsonl`](artifacts/service_requests.jsonl) — журнал запросов к API
  * [`airflow_blocked_run.log`](artifacts/airflow_blocked_run.log) и [`airflow_success_run.log`](artifacts/airflow_success_run.log) — логи блокировки и успешного выпуска в DAG
  * [`xai/`](artifacts/xai/) — карты интерпретации ошибок D-RISE
* **Трекинг экспериментов:** база [`mlflow.db`](mlflow.db) и хранилище артефактов [`mlruns/`](mlruns/)
* **Инфраструктура и CI:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`Dockerfile`](Dockerfile), [`.env.example`](.env.example), [`requirements.txt`](requirements.txt)


## Данные, модели и eval-набор

* **Источник данных:** [WiSARD](https://www.kaggle.com/datasets/franky0pop/wisard) (снимки видимого спектра `_VIS_`). Разделение — **Group Split по вылетам** ([`scripts/prepare_data.py`](scripts/prepare_data.py)).
* **Eval-набор:** [`eval/eval_v1.jsonl`](eval/eval_v1.jsonl) (14 кейсов):
  * `01–08.jpg` — `normal`
  * `09–10.jpg` — `edge_empty_forest`
  * `11–12.jpg` — `edge_small_person`
  * `invalid_text.jpg`, `invalid_empty.jpg` — `invalid`
    
* **Веса моделей** (`*.onnx`) и сырые данные (`data/`, `wisard_raw/`) исключены через [`.gitignore`](.gitignore).

Для проверки работы пайплайна скачайте веса из **GitHub Releases** (`v1.0`) — в релизе лежат пары `zeroshot` и `finetuned`, но для запуска достаточно только `finetuned`:
```bash
mkdir -p models
curl -L -o models/yolo11s_finetuned.onnx https://github.com/belwasal/uav-sar-mlops/releases/download/v1.0/yolo11s_finetuned.onnx
curl -L -o models/yolo26s_finetuned.onnx https://github.com/belwasal/uav-sar-mlops/releases/download/v1.0/yolo26s_finetuned.onnx
curl -L -o models/rtdetr_l_finetuned.onnx https://github.com/belwasal/uav-sar-mlops/releases/download/v1.0/rtdetr_l_finetuned.onnx
```
Для быстрой проверки API и тестов без весов задайте `USE_MOCK_MODEL=true` в `.env`.

---

## MLflow и эксперименты

Проверка результатов экспериментов 6 конфигураций: `YOLO11s`, `YOLO26s`, `RT-DETR-L` в режимах `zeroshot` и `finetuned`.
Метрики, параметры и артефакты уже записаны в хранилище экспериментов; для проверки запускается интерфейс MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

* **UI:** `http://127.0.0.1:5000`
* **Сводка метрик:** [`artifacts/models_comparison.json`](artifacts/models_comparison.json)
* **Карты D-RISE:** [`artifacts/xai/`](artifacts/xai/)

---

## Pipeline и Airflow

### CLI

```bash
# 1. Блокировка слабой модели на validate (Quality Gate)
.venv/bin/python -m pipeline.run_pipeline --model models/rtdetr_l_finetuned.onnx --min-recall 0.60 || true

# 2. Успешный релиз и регистрация в MLflow Model Registry
.venv/bin/python -m pipeline.run_pipeline --model models/yolo11s_finetuned.onnx --min-recall 0.60 || true
.venv/bin/python -m pipeline.run_pipeline --model models/yolo26s_finetuned.onnx --min-recall 0.60 || true
```


### Airflow

* **DAG:** `sar_person_detection_lifecycle` ([`dags/sar_detection_dag.py`](dags/sar_detection_dag.py))
* **Граф:** `prepare >> evaluate >> validate >> publish` (`retries=1`)

Инициализация окружения и проверка DAG:

```bash
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
export MPLBACKEND=Agg
export AIRFLOW_HOME="$(pwd)/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$(pwd)/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__WEBSERVER__SHOW_TRIGGER_FORM_IF_NO_PARAMS=True
export PYTHONPATH="$(pwd)"

.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/airflow dags list
```

Оффлайн-запуск через CLI с сохранением логов:

```bash
# Блокировка слабой модели на validate (Quality Gate)
.venv-airflow/bin/airflow dags test sar_person_detection_lifecycle 2026-12-05 \
  --conf '{"model_path": "models/rtdetr_l_finetuned.onnx", "min_recall_fppi1": 0.60}' \
  > artifacts/airflow_blocked_rtdetr.log 2>&1 || true

# Успешный выпуск кандидатов (YOLO11s и YOLO26s)
.venv-airflow/bin/airflow dags test sar_person_detection_lifecycle 2026-12-05 \
  --conf '{"model_path": "models/yolo11s_finetuned.onnx", "min_recall_fppi1": 0.60}' \
  > artifacts/airflow_success_yolo11s.log 2>&1 || true

.venv-airflow/bin/airflow dags test sar_person_detection_lifecycle 2026-12-05 \
  --conf '{"model_path": "models/yolo26s_finetuned.onnx", "min_recall_fppi1": 0.60}' \
  > artifacts/airflow_success_yolo26s.log 2>&1 || true
```

* **Блокированный прогон:** [`artifacts/airflow_blocked_run.log`](artifacts/airflow_blocked_run.log)
* **Успешный прогон:** [`artifacts/airflow_success_run.log`](artifacts/airflow_success_run.log)
* **Состояние шагов:** [`artifacts/pipeline_state/`](artifacts/pipeline_state/)

Запуск веб-интерфейса:

```bash
PATH="$(pwd)/.venv-airflow/bin:$PATH" airflow standalone
```

* **UI:** `http://localhost:8080` (логин `admin`, пароль выводится в терминал при старте)

---

## FastAPI и Docker

### Локальный запуск

```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

* **Swagger UI:** `http://127.0.0.1:8000/docs`
* **Эндпоинты:** `GET /health`, `GET /version`, `POST /predict` (`multipart/form-data`)

Примеры запросов:
Открыть новое окно терминала. Перейти в директорию с проектом и запустить следующие запросы:
```bash
curl -s http://127.0.0.1:8000/health; echo ""
curl -s http://127.0.0.1:8000/version; echo ""
curl -s -X POST http://127.0.0.1:8000/predict -F "file=@eval/images/01.jpg"; echo ""
curl -s -X POST http://127.0.0.1:8000/predict -F "file=@eval/images/09.jpg"; echo ""
curl -s -X POST http://127.0.0.1:8000/predict -F "file=@eval/images/invalid_text.jpg"; echo ""
```

### Docker
1. Установка Docker (если ещё не установлен)

* **macOS:** установите [Docker Desktop](https://www.docker.com/products/docker-desktop/) или через Homebrew:
  ```bash
  brew install --cask docker
  ```
* **Windows:** установите Docker Desktop for Windows (потребуется WSL 2).
* Linux (Ubuntu/Debian):
```bash
sudo apt-get update && sudo apt-get install -y docker.io
sudo systemctl enable --now docker
```

2. Запуск Docker-демона
Перед сборкой образа убедитесь, что Docker запущен:

На macOS: откройте приложение Docker (open -a Docker) и дождитесь статуса Engine running в верхней панели (если используете альтернативу: colima start или open -a OrbStack).

Проверьте доступность демона:
```bash
docker ps
```
Если выводится `Cannot connect to the Docker daemon` — Docker не запущен.

3. Сборка образа и проверка API
```bash
docker build -t sar-person-detector:v1 .
docker run -d --name sar-test -p 8001:8000 -e USE_MOCK_MODEL=true sar-person-detector:v1
sleep 2
curl -s http://127.0.0.1:8001/health; echo ""
curl -s -X POST http://127.0.0.1:8001/predict -F "file=@eval/images/01.jpg"; echo ""
```

---

## Тесты и CI

```bash
PYTHONPATH=. USE_MOCK_MODEL=true .venv/bin/pytest -v tests/test_service.py
```

Workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) автоматически запускает `pytest` и проверку Quality Gate на каждый `push` и `pull_request` без GPU и скачивания весов.

---

## Логирование и Rollback

### Логирование

- **Файл:** [`artifacts/service_requests.jsonl`](artifacts/service_requests.jsonl)
- **Поля:** `timestamp_utc`, `request_id`, `status`, `http_code`, `model_version`, `input_size_kb`, `latency_ms`
- Бинарные кадры и секреты в логи не попадают.

Посмотреть последние 5 записей лога:

```bash
tail -n 5 artifacts/service_requests.jsonl
```

Пример записи:
```json
{"timestamp_utc": "2026-12-20T22:15:01Z", "request_id": "a1b2c3d4", "status": "ok", "http_code": 200, "model_version": "v1_yolo26s_finetuned", "input_size_kb": 142.5, "latency_ms": 48.2}
```

Откат (Rollback) на резервную модель
Если активная версия v1_yolo26s_finetuned работает нестабильно, переключите сервис на baseline-профиль v1_yolo11s_finetuned из `.env.example`:
1. В файле `.env` закомментируйте блок активной версии и раскомментируйте заготовку для отката:
```txt
# Активная версия (отключена на время отката)
# ACTIVE_MODEL_VERSION=v1_yolo26s_finetuned
# MODEL_PATH=artifacts/published/yolo26s_finetuned.onnx

# Откат на baseline YOLO11s finetuned
ACTIVE_MODEL_VERSION=v1_yolo11s_finetuned
MODEL_PATH=models/yolo11s_finetuned.onnx
CONF_THRESHOLD=0.25
IOU_THRESHOLD=0.45
```
2. Перезапустите сервис:

* Локально (uvicorn): остановите текущий процесс и запустите снова:
```bash
PYTHONPATH="$(pwd)" .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
* В Docker: пересоздайте контейнер с обновлённым `.env`:
```bash
docker stop sar-test && docker rm sar-test
docker run -d --name sar-test -p 8001:8000 --env-file .env sar-person-detector:v1
```
3. Выполните smoke-test:
```bash
curl -s http://127.0.0.1:8000/version; echo ""
curl -s -X POST http://127.0.0.1:8000/predict -F "file=@eval/images/01.jpg"; echo ""
```

---

## Ограничения

* **Веса `.onnx`:** исключены через `.gitignore`; для проверки API и тестов без обучения и скачивания задайте `USE_MOCK_MODEL=true` в `.env`.
* **Airflow на macOS:** для избежания блокировок `fork()` + OpenMP/`onnxruntime` требуется `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`.
* **Качество и latency:** возможны пропуски экстремально мелких целей (`eval/images/11.jpg`, `edge_small_person`); задержка на CPU для 4K-кадров составляет ~300–660 мс.
