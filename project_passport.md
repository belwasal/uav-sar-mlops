# Паспорт проекта: SAR Person Detection

## 1. Общие сведения
* **Задача:** обнаружение людей на аэрофотоснимках с БПЛА в условиях природного ландшафта (лес, снег, открытая местность) для ускорения поисково-спасательных работ.
* **Пользователь:** оператор БПЛА / координатор поисково-спасательной группы (ПСО).
* **Выбранный вариант:** **Путь В** (локальная ML-модель с CPU-инференсом через ONNX Runtime).
* **Активная версия выпуска:** `v1_yolo26s_finetuned` (тег Docker-образа: `sar-person-detector:v1`).

## 2. Версии и воспроизводимость
* **Окружение:** Python `3.11.2`, `ultralytics>=8.3.0`, `onnxruntime>=1.19.0`, `fastapi>=0.115.0`, `mlflow=3.18.0`, `apache-airflow==2.10.4` (зависимости зафиксированы в `requirements.txt` и `requirements-airflow.txt`).
* **Данные обучения:** датасет **[WiSARD](https://www.kaggle.com/datasets/franky0pop/wisard/data)** (`franky0pop/wisard`, спектр `VIS`, 6 108 кадров из 8 полётов). Применён строгий **Group Split по вылетам** (`seed=42`, скрипт [`scripts/prepare_data.py`](scripts/prepare_data.py)), исключающий утечку соседних кадров видеопотока (`train`: 5 полётов, `val`: 2 полёта, `eval`: изолированный полёт `200717_Mission`).
* **Проверочный набор (Eval):** `eval/eval_v1.jsonl` (14 кейсов: 8 `normal`, 2 `edge_empty_forest`, 2 `edge_small_person`, 2 `invalid`).
* **Модель и признаки:** `yolo26s.onnx` (дообученная на сплите WiSARD с заморозкой 10 слоёв `freeze=10`, `imgsz=800`, `lr0=0.001`, `epochs=12`, `batch=8`, `seed=42`) → экспортирована в `artifacts/published/yolo26s_finetuned.onnx` (`SHA-256`: `f8ca4e6fbb4bf543`).

## 3. Оценка качества и разбор ошибок
* **Главная метрика выпуска:** **`Recall@FPPI=1.0`** (полнота обнаружения на FROC-кривой при ограничении не более 1 ложного срабатывания на кадр) при `IoU >= 0.3`.
* **Порог выпуска (Quality Gate):** **`Recall@FPPI=1.0 >= 0.60`**, `avg_latency_ms <= 800.0 мс`, `invalid_handled_ratio == 1.0`.

### Сравнение моделей на `eval_v1` ([`models_comparison.json`](artifacts/models_comparison.json))

| Модель | Роль / Статус | `Recall@FPPI=1.0` | `mAP@0.5` | `F1` | `FP / 1000` | Latency (мс) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `yolo11s_zeroshot` | Baseline COCO | 0.6667 | 0.1733 | 0.0000 | 250.00 | 210.01 |
| `yolo11s_finetuned` | Кандидат 1 | 0.6667 | 0.3707 | 0.3636 | 1083.33 | 360.83 |
| `yolo26s_zeroshot` | Baseline YOLO26 | 0.6667 | 0.1881 | 0.2500 | 0.00 | 376.98 |
| **`yolo26s_finetuned`** | **Выбранный релиз** | **0.8333** | **0.3595** | **0.4348** | **166.67** | **221.37** |
| `rtdetr_l_zeroshot` | Заблокирован Gate | 0.5833 *(fail)* | 0.0739 | — | — | 911.43 *(fail)* |
| `rtdetr_l_finetuned` | Кандидат 2 *(fail)* | 0.5833 *(fail)* | 0.4783 | 0.3333 | 1333.33 | 424.37 |

> **Статистическая устойчивость (`yolo26s_finetuned`):** 95% ДИ для `Recall@FPPI=1.0` составляет `[0.5552, 1.0]`; прирост `mAP@0.5` над `zeroshot` по парному бутстрэпу — **`+7.92 п.п.`** (`p = 0.0`), `Robustness = 1.1111`.

### Разбор двух характерных ошибок

1. **Предел обнаружения сверхмалых целей (`AP_small = 0.0`) — `case_11` / `case_12` (`edge_small_person`):**
   На исходном 4K-снимке (`3840×2160`) человек занимает площадь `19×31 = 589 px²` (< 0.01% площади кадра). При сжатии входа до `800×800` объект уменьшается до `4×11 px` и теряет различимые признаки. *План улучшения:* внедрение тайлинга (SAHI) на следующих итерациях.
2. **Избыточные ложные срабатывания у архитектур без подавления дубликатов (`rtdetr_l_finetuned` и `yolo11s_finetuned`):**
   Обе модели показали высокий `mAP@0.5` (`0.4783` и `0.3707`), но генерировали более `1000 FP / 1000 кадров` на контрастных элементах ландшафта. End-to-end архитектура `yolo26s_finetuned` снизила этот показатель до `166.67 FP / 1000 кадров`.

## 4. MLflow и трекинг артефактов
* **Хранилище MLflow:** `sqlite:///mlflow.db` ([`mlflow.db`](mlflow.db)), эксперименты `sar_person_detection_v2` (обучение) и `sar_person_detection` (пайплайн выпуска).
* **Run ID выбранного выпуска (`yolo26s_finetuned`):** `b6853edff126479bb14ee85913965024` (обучение: `f86f169c581b4e5882e11bd9cdd7a9d2`).
* **Model Registry:** модель `sar_person_detector`, версия **`1`** (`v1_yolo26s_finetuned`, актуальный манифест — `artifacts/published/active_release.json`).
* **Артефакты и логи:**
  * Сводка и отчёты: [`models_comparison.json`](artifacts/models_comparison.json), `eval_report_*.json`
  * Интерпретация моделей (D-RISE): [`artifacts/xai/`](artifacts/xai/)
  * Журнал запросов API: [`service_requests.jsonl`](artifacts/service_requests.jsonl)


## 5. Pipeline и Airflow
* **Шаги конвейера ([`pipeline/steps.py`](pipeline/steps.py)):** `prepare` → `evaluate` → `validate` → `publish`.
* **Airflow DAG:** `sar_person_detection_lifecycle` ([`dags/sar_detection_dag.py`](dags/sar_detection_dag.py)).
* **Подтверждение работы:**
   * *Заблокированный запуск ([`airflow_blocked_run.log`](artifacts/airflow_blocked_run.log)):* `rtdetr_l_zeroshot.onnx` отклонена на шаге `validate` (`Recall@FPPI=1.0 = 0.5833 < 0.6000`, `Latency = 911.43 мс > 800.0 мс`), шаг `publish` заблокирован.
  * *Успешный запуск ([`airflow_success_run.log`](artifacts/airflow_success_run.log)):* `yolo26s_finetuned.onnx` и `yolo11s_finetuned.onnx` прошли все 4 шага (`APPROVED` → `publish`).
  * *Поведение при повторе (Idempotency):* повторный запуск идемпотентно обновляет манифесты в [`artifacts/pipeline_state/`](artifacts/pipeline_state/) и `artifacts/published/active_release.json`.

## 6. Сервис, контейнер и CI
* **Маршруты FastAPI ([`app/main.py`](app/main.py)):** `GET /health`, `GET /version`, `POST /predict`.
* **Docker-образ:** [`Dockerfile`](Dockerfile) (`python:3.11-slim`), тег `sar-person-detector:v1`.
* **Тесты и CI:** 5 автотестов в [`tests/test_service.py`](tests/test_service.py) (проверка эндпоинтов, валидного фото, пустого/битого файла и блокировки Quality Gate); автоматический запуск в [`.github/workflows/ci.yml`](.github/workflows/ci.yml).


## 7. Мониторинг, ресурсы и безопасность
* **Логирование и метрики эксплуатации:** каждый запрос фиксируется в [`artifacts/service_requests.jsonl`](artifacts/service_requests.jsonl) с полями `timestamp_utc`, `request_id` (UUID4), `status`, `http_code`, `model_version`, `image_resolution`, `input_size_kb`, `detections_count`, `latency_ms`.
* **Сигналы деградации:**
  * *Пороги тревоги:* доля ошибок `HTTP 4xx/5xx > 5%`, задержка `p95 latency > 800 мс` на CPU или падение доли кадров с детекциями на контрольном потоке оператора ниже `0.60`.
  * *Сбор отложенной разметки:* сохранение спорных кадров с пометкой координатора ПСО для пополнения `eval_v2`.
* **Регламент отката (Rollback):** в файле `.env` переключить `ACTIVE_MODEL_VERSION` на резервный профиль `v1_yolo11s_finetuned` (`MODEL_PATH=models/yolo11s_finetuned.onnx`, `CONF_THRESHOLD=0.25`), перезапустить сервис/контейнер и выполнить smoke-test `GET /health` и `POST /predict`.
* **Ресурсы и стоимость:** стоимость эксплуатации — условно бесплатно (локальный CPU); инференс 4K-снимка занимает ~220–415 мс и ~450 МБ RAM.
* **Безопасность и данные:** максимальный размер загружаемого файла ограничен `MAX_IMAGE_SIZE_MB=10` (`HTTP 413`), пустые и неграфические файлы отсекаются до вызова модели (`HTTP 400`). В логи не попадают изображения и секреты; `.env` исключён из Git через [`.gitignore`](.gitignore).

