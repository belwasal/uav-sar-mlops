# Паспорт проекта: SAR Person Detection

## 1. Общие сведения
* **Задача:** обнаружение людей на аэрофотоснимках с БПЛА в условиях природного ландшафта (лес, снег, открытая местность) для ускорения поисково-спасательных работ.
* **Пользователь:** оператор БПЛА / координатор поисково-спасательной группы (ПСО).
* **Выбранный вариант:** **Путь В** (локальная ML-модель с CPU-инференсом через ONNX Runtime).
* **Активная версия выпуска:** `v1_yolo26s_finetuned` (тег Docker-образа: `sar-person-detector:v1`).

## 2. Версии и воспроизводимость (Lineage)
* **Окружение:** Python `3.11.2`, `ultralytics>=8.3.0`, `onnxruntime>=1.19.0`, `fastapi>=0.115.0`, `mlflow=3.18.0`, `apache-airflow==2.10.4` (зависимости зафиксированы в `requirements.txt` и `requirements-airflow.txt`).
* **Данные обучения:** датасет **WiSARD** (`franky0pop/wisard`), спектр `VIS` (6 108 кадров из 8 полётов). Применён строгий **Group Split по вылетам** (`seed=42`, скрипт `scripts/prepare_data.py`), исключающий утечку соседних кадров видеопотока (`train`: 5 полётов, `val`: 2 полёта, `eval`: изолированный полёт `200717_Mission`).
* **Проверочный набор (Eval):** `eval/eval_v1.jsonl` (14 кейсов: 8 `normal`, 2 `edge_empty_forest`, 2 `edge_small_person`, 2 `invalid`).
* **Модель и признаки:** `yolo26s.onnx` (дообученная на сплите WiSARD с заморозкой 10 слоёв `freeze=10`, `imgsz=800`, `lr0=0.001`, `epochs=12`, `batch=8`, `seed=42`) → экспортирована в `artifacts/published/yolo26s_finetuned.onnx` (`SHA-256`: `f8ca4e6fbb4bf543`).

## 3. Оценка качества и разбор ошибок
* **Главная метрика выпуска:** **`Recall@FPPI=1.0`** (полнота обнаружения на FROC-кривой при ограничении не более 1 ложного срабатывания на кадр) при `IoU >= 0.3`.
* **Порог выпуска (Quality Gate):** **`Recall@FPPI=1.0 >= 0.60`**, `avg_latency_ms <= 800.0 мс`, `invalid_handled_ratio == 1.0`.
* **Сравнение моделей на `eval_v1` (`artifacts/models_comparison.json`):**
  * `yolo11s_zeroshot` (baseline COCO): `Recall@FPPI=1.0 = 0.6667`, `mAP@0.5 = 0.1733`, `F1 = 0.0000`, `FP/1000 = 250.0`, `Latency = 210.01 мс`.
  * `yolo11s_finetuned` (кандидат 1): `Recall@FPPI=1.0 = 0.6667`, `mAP@0.5 = 0.3707`, `F1 = 0.3636`, `FP/1000 = 1083.33`, `Latency = 360.83 мс`.
  * `yolo26s_zeroshot` (baseline YOLO26 COCO): `Recall@FPPI=1.0 = 0.6667`, `mAP@0.5 = 0.1881`, `F1 = 0.2500`, `FP/1000 = 0.0`, `Latency = 376.98 мс`.
  * **`yolo26s_finetuned` (выбранный релиз):** **`Recall@FPPI=1.0 = 0.8333`** (95% ДИ: `[0.5552, 1.0]`), **`mAP@0.5 = 0.3595`** (`+7.92 п.п.` по парному бутстрэпу над `zeroshot`, `p=0.0`), **`F1 = 0.4348`**, **`FP/1000 = 166.67`**, **`Robustness = 1.1111`**, `Latency = 221.37 мс`.
  * `rtdetr_l_zeroshot` (заблокирован Quality Gate): `Recall@FPPI=1.0 = 0.5833` (`< 0.60`), `mAP@0.5 = 0.0739`, `Latency = 911.43 мс` (`> 800.0 мс`).
  * `rtdetr_l_finetuned` (кандидат 2): `Recall@FPPI=1.0 = 0.5833`, `mAP@0.5 = 0.4783`, `F1 = 0.3333`, `FP/1000 = 1333.33`, `Latency = 424.37 мс`.
* **Разбор двух конкретных ошибочных прогнозов:**
  1. **Предел обнаружения сверхмалых целей (`AP_small = 0.0`) — `case_11` / `case_12` (`edge_small_person`):** на исходном 4K-снимке (`3840×2160`) человек занимает площадь `19×31 = 589 px²` (< 0.01% площади кадра); при сжатии входа до `800×800` объект сжимается до `4×11 px` и теряет различимые признаки (решается внедрением тайлинга SAHI на следующих итерациях).
  2. **Избыточные ложные срабатывания у архитектур без подавления дубликатов (`rtdetr_l_finetuned` и `yolo11s_finetuned`):** обе модели дали высокий `mAP@0.5` (`0.4783` и `0.3707`), но генерировали более `1000 FP / 1000 кадров` на контрастных элементах ландшафта, тогда как end-to-end архитектура `yolo26s_finetuned` снизила этот показатель до `166.67 FP / 1000 кадров`.

## 4. MLflow и трекинг артефактов
* **Хранилище MLflow:** `sqlite:///mlflow.db`, эксперименты `sar_person_detection_v2` (обучение) и `sar_person_detection` (пайплайн выпуска).
* **Run ID выбранного выпуска (`yolo26s_finetuned`):** `b6853edff126479bb14ee85913965024` (обучение: `f86f169c581b4e5882e11bd9cdd7a9d2`).
* **Model Registry:** модель `sar_person_detector`, версия **`1`** (`v1_yolo26s_finetuned`, актуальный манифест — `artifacts/published/active_release.json`).
* **Артефакты и логи:** `artifacts/models_comparison.json`, `artifacts/eval_report_*.json`, тепловые карты интерпретируемости D-RISE `artifacts/xai/drise_*.png`, структурированный лог API-запросов `artifacts/service_requests.jsonl`.

## 5. Pipeline и Airflow
* **Шаги конвейера (`pipeline/steps.py`):** `prepare` → `evaluate` → `validate` → `publish`.
* **Airflow DAG:** `sar_person_detection_lifecycle` (`dags/sar_detection_dag.py`).
* **Подтверждение работы:**
  * *Заблокированный запуск (`artifacts/airflow_blocked_run.log`):* `rtdetr_l_zeroshot.onnx` отклонена на шаге `validate` (`Recall@FPPI=1.0 = 0.5833 < 0.6000`, `Latency = 911.43 мс > 800.0 мс`), шаг `publish` заблокирован.
  * *Успешный запуск (`artifacts/airflow_success_run.log`):* `yolo26s_finetuned.onnx` и `yolo11s_finetuned.onnx` прошли все 4 шага (`APPROVED` → `publish`).
  * *Поведение при повторе (Idempotency):* повторный запуск идемпотентно обновляет манифесты в `artifacts/pipeline_state/` и `artifacts/published/active_release.json`.

## 6. Сервис, контейнер и CI
* **Маршруты FastAPI (`app/main.py`):** `GET /health`, `GET /version`, `POST /predict`.
* **Docker-образ:** `Dockerfile` (`python:3.11-slim`), тег `sar-person-detector:v1`.
* **Тесты и CI:** 5 автотестов в `tests/test_service.py` (проверка эндпоинтов, валидного фото, пустого/битого файла и блокировки Quality Gate); автоматический запуск в `.github/workflows/ci.yml`.

## 7. Мониторинг, ресурсы и безопасность
* **Логирование и метрики эксплуатации:** каждый запрос фиксируется в `artifacts/service_requests.jsonl` с полями `timestamp_utc`, `request_id` (UUID4), `status`, `http_code`, `model_version`, `image_resolution`, `input_size_kb`, `detections_count`, `latency_ms`.
* **Сигналы деградации и откат (Rollback):**
  * *Пороги тревоги:* доля ошибок `HTTP 4xx/5xx > 5%`, задержка `p95 latency > 800 мс` на CPU или падение доли кадров с детекциями на контрольном потоке оператора ниже `0.60` (сбор отложенной разметки — через сохранение спорных кадров с пометкой координатора ПСО для пополнения `eval_v2`).
  * *Процедура отката:* в файле `.env` переключить `ACTIVE_MODEL_VERSION` на резервный профиль `v1_yolo11s_finetuned` (`MODEL_PATH=models/v1_yolo11s_finetuned.onnx`, `CONF_THRESHOLD=0.25`), перезапустить сервис/контейнер и выполнить smoke-test `GET /health` и `POST /predict`.
* **Ресурсы и стоимость:** стоимость эксплуатации — условно бесплатно (локальный CPU); инференс 4K-снимка занимает ~220–415 мс и ~450 МБ RAM.
* **Безопасность и данные:** максимальный размер загружаемого файла ограничен `MAX_IMAGE_SIZE_MB=10` (`HTTP 413`), пустые и неграфические файлы отсекаются до вызова модели (`HTTP 400`). В логи не попадают изображения и секреты; `.env` исключён из Git через `.gitignore`.
