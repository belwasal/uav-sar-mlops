import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient
from pipeline.evaluator import evaluate_model

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

def step_prepare(
    model_path: str,
    eval_path: str = "eval/eval_v1.jsonl",
    state_dir: str = "artifacts/pipeline_state",
) -> str:
    """Шаг 1 (prepare): проверка входов и фиксация версий/хешей артефактов (lineage)."""
    m_path = Path(model_path)
    e_path = Path(eval_path)
    s_dir = Path(state_dir)
    s_dir.mkdir(parents=True, exist_ok=True)

    if not m_path.exists():
        raise FileNotFoundError(f"[PREPARE FAILED] Файл модели не найден: {m_path}")
    if not e_path.exists():
        raise FileNotFoundError(f"[PREPARE FAILED] Eval-набор не найден: {e_path}")

    records = [json.loads(l) for l in e_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(records) < 8:
        raise ValueError(f"[PREPARE FAILED] Слишком мало кейсов в eval: {len(records)}")

    manifest = {
        "step": "prepare",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": m_path.stem,
        "model_path": str(m_path),
        "model_sha256": file_sha256(m_path),
        "eval_path": str(e_path),
        "eval_sha256": file_sha256(e_path),
        "eval_cases_count": len(records),
    }

    out_file = s_dir / "prepare_manifest.json"
    out_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PREPARE OK] Модель: {manifest['model_name']} (sha256={manifest['model_sha256']})")
    return str(out_file)

def step_evaluate(
    manifest_path: str = "artifacts/pipeline_state/prepare_manifest.json",
    conf_threshold: float = 0.25,
    mlflow_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "sar_person_detection",
    state_dir: str = "artifacts/pipeline_state",
) -> str:
    """Шаг 2 (evaluate): быстрый прогон модели на eval_v1 (без медленного D-RISE) и запись в MLflow."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    s_dir = Path(state_dir)
    s_dir.mkdir(parents=True, exist_ok=True)

    metrics = evaluate_model(
        model_path=manifest["model_path"],
        eval_jsonl_path=manifest["eval_path"],
        conf_threshold=conf_threshold,
        run_xai=False,
    )
    metrics.pop("raw_predictions_low_conf", None)

    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"pipeline_{manifest['model_name']}") as run:
        mlflow.set_tags({
            "pipeline_step": "evaluate",
            "model_sha256": manifest["model_sha256"],
            "eval_sha256": manifest["eval_sha256"],
        })
        mlflow.log_params({
            "model_name": manifest["model_name"],
            "conf_threshold": conf_threshold,
        })
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        mlflow.log_metrics(numeric_metrics)
        run_id = run.info.run_id

    eval_output = {
        "step": "evaluate",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_id": run_id,
        "manifest": manifest,
        "metrics": metrics,
    }

    out_file = s_dir / "eval_metrics.json"
    out_file.write_text(json.dumps(eval_output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[EVALUATE OK] {manifest['model_name']} | "
        f"Recall@FPPI=1.0: {metrics['Recall_at_FPPI_1_0']} | "
        f"mAP@0.5: {metrics['mAP_50']} | Latency: {metrics['avg_latency_ms']} ms"
    )
    return str(out_file)

def step_validate(
    eval_metrics_path: str = "artifacts/pipeline_state/eval_metrics.json",
    min_recall_fppi1: float = 0.60,
    max_latency_ms: float = 800.0,
    state_dir: str = "artifacts/pipeline_state",
) -> str:
    """Шаг 3 (validate / Quality Gate): проверка порогов выпуска. Блокирует слабую модель."""
    data = json.loads(Path(eval_metrics_path).read_text(encoding="utf-8"))
    metrics = data["metrics"]
    manifest = data["manifest"]
    s_dir = Path(state_dir)

    actual_recall = metrics["Recall_at_FPPI_1_0"]
    actual_latency = metrics["avg_latency_ms"]
    actual_invalid = metrics["invalid_handled_ratio"]

    reasons = []
    if actual_recall < min_recall_fppi1:
        reasons.append(f"Recall@FPPI=1.0 ({actual_recall:.4f}) < порога ({min_recall_fppi1:.4f})")
    if actual_latency > max_latency_ms:
        reasons.append(f"avg_latency_ms ({actual_latency:.1f} мс) > лимита ({max_latency_ms:.1f} мс)")
    if actual_invalid < 1.0:
        reasons.append(f"Не обработаны невалидные файлы (ratio={actual_invalid})")

    passed = len(reasons) == 0
    decision = {
        "step": "validate",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "APPROVED" if passed else "REJECTED",
        "thresholds": {
            "min_recall_fppi1": min_recall_fppi1,
            "max_latency_ms": max_latency_ms,
        },
        "actual": {
            "Recall_at_FPPI_1_0": actual_recall,
            "avg_latency_ms": actual_latency,
            "invalid_handled_ratio": actual_invalid,
        },
        "reasons": reasons,
        "mlflow_run_id": data["mlflow_run_id"],
        "manifest": manifest,
        "metrics": metrics,
    }

    out_file = s_dir / "validation_result.json"
    out_file.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")

    if not passed:
        msg = f"[QUALITY GATE BLOCKED] Модель {manifest['model_name']} отклонена: {'; '.join(reasons)}"
        print(msg)
        raise ValueError(msg)

    print(f"[QUALITY GATE APPROVED] Модель {manifest['model_name']} прошла проверку (Recall@FPPI=1.0={actual_recall:.4f})")
    return str(out_file)

def step_publish(
    validation_path: str = "artifacts/pipeline_state/validation_result.json",
    release_dir: str = "artifacts/published",
    mlflow_uri: str = "sqlite:///mlflow.db",
    registered_model_name: str = "sar_person_detector",
) -> str:
    """Шаг 4 (publish): выпуск одобренной модели и регистрация версии в MLflow Model Registry."""
    v_path = Path(validation_path)
    if not v_path.exists():
        raise FileNotFoundError("[PUBLISH BLOCKED] Отсутствует результат валидации!")

    decision = json.loads(v_path.read_text(encoding="utf-8"))
    if decision.get("status") != "APPROVED":
        raise RuntimeError(f"[PUBLISH BLOCKED] Попытка выпустить неодобренную модель: {decision.get('reasons')}")

    r_dir = Path(release_dir)
    r_dir.mkdir(parents=True, exist_ok=True)

    manifest = decision["manifest"]
    src_model = Path(manifest["model_path"])
    published_model_path = r_dir / src_model.name
    if src_model.exists():
        shutil.copy2(src_model, published_model_path)

    mlflow.set_tracking_uri(mlflow_uri)
    client = MlflowClient(tracking_uri=mlflow_uri)
    try:
        client.create_registered_model(registered_model_name)
    except Exception:
        pass

    run_id = decision["mlflow_run_id"]
    mv = client.create_model_version(
        name=registered_model_name,
        source=f"runs:/{run_id}/model",
        run_id=run_id,
        description=f"Approved {manifest['model_name']} | Recall@FPPI=1.0={decision['actual']['Recall_at_FPPI_1_0']}",
    )

    release_record = {
        "step": "publish",
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
        "active_model_version": f"v{mv.version}_{manifest['model_name']}",
        "registry_model_name": registered_model_name,
        "registry_version": mv.version,
        "mlflow_run_id": run_id,
        "model_path": str(published_model_path),
        "model_sha256": manifest["model_sha256"],
        "metrics": decision["actual"],
    }

    release_file = r_dir / "active_release.json"
    release_file.write_text(json.dumps(release_record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PUBLISH OK] Выпущена версия {release_record['active_model_version']} -> {release_file}")
    return str(release_file)
