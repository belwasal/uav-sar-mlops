import subprocess
import sys
from datetime import datetime
from pathlib import Path
from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "sar_mlops",
    "depends_on_past": False,
    "retries": 0,
}

REPO_ROOT = Path(__file__).resolve().parents[1]


def _exec_step(py_code: str):
    venv_python = REPO_ROOT / ".venv" / "bin" / "python"
    python_bin = str(venv_python) if venv_python.exists() else sys.executable
    res = subprocess.run(
        [python_bin, "-c", py_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if res.stdout:
        print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed with exit code {res.returncode}:\n{res.stderr}")


def _run_prepare(**context):
    conf = context["dag_run"].conf or {}
    model_path = conf.get("model_path", "models/yolo26s_finetuned.onnx")
    _exec_step(f"from pipeline.steps import step_prepare; step_prepare({model_path!r}, 'eval/eval_v1.jsonl')")


def _run_evaluate(**context):
    conf = context["dag_run"].conf or {}
    conf_th = float(conf.get("conf_threshold", 0.25))
    _exec_step(f"from pipeline.steps import step_evaluate; step_evaluate(conf_threshold={conf_th})")


def _run_validate(**context):
    conf = context["dag_run"].conf or {}
    min_rec = float(conf.get("min_recall_fppi1", 0.60))
    max_lat = float(conf.get("max_latency_ms", 800.0))
    _exec_step(f"from pipeline.steps import step_validate; step_validate(min_recall_fppi1={min_rec}, max_latency_ms={max_lat})")


def _run_publish(**context):
    _exec_step("from pipeline.steps import step_publish; step_publish()")


with DAG(
    dag_id="sar_person_detection_lifecycle",
    default_args=default_args,
    description="4-шаговый MLOps пайплайн: prepare -> evaluate -> validate -> publish",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["sar", "cv", "mlops"],
) as dag:

    t_prepare = PythonOperator(task_id="prepare", python_callable=_run_prepare)
    t_evaluate = PythonOperator(task_id="evaluate", python_callable=_run_evaluate)
    t_validate = PythonOperator(task_id="validate", python_callable=_run_validate)
    t_publish = PythonOperator(task_id="publish", python_callable=_run_publish)

    t_prepare >> t_evaluate >> t_validate >> t_publish