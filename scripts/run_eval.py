import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow

sys.path.append(str(Path(__file__).resolve().parents[1]))
from pipeline.inference import SARDetector, load_env
from pipeline.metrics import compute_froc_and_ap50, compute_risk_coverage_curve, compute_sar_metrics


def load_eval_cases(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description="Оценка детектора на eval_v1 с записью в MLflow")
    parser.add_argument("--model", type=str, required=True, help="yolo11n, rtdetr-l или yolo26n")
    parser.add_argument("--eval-file", type=Path, default=Path("eval/eval_v1.jsonl"))
    args = parser.parse_args()

    load_env()
    cases = load_eval_cases(args.eval_file)
    cases_map = {c["id"]: c for c in cases}
    detector = SARDetector(model_name=args.model)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "uav_sar_routing"))

    with mlflow.start_run(run_name=f"{args.model}_zeroshot"):
        mlflow.set_tags({
            "git_commit": get_git_commit(),
            "eval_version": args.eval_file.stem,
            "model_name": args.model,
        })
        mlflow.log_params({
            "model_name": args.model,
            "eval_dataset": args.eval_file.name,
            "low_conf_threshold": detector.low_th,
            "high_conf_threshold": detector.high_th,
            "iou_threshold": detector.iou_th,
            "num_cases": len(cases),
        })

        predictions = []
        for case in cases:
            res = detector.predict(case["image_path"])
            predictions.append({"id": case["id"], "category": case["category"], **res})

        metrics = compute_sar_metrics(predictions, cases, low_th=detector.low_th)
        rc_curve = compute_risk_coverage_curve(predictions, cases)
        _, _, froc_points = compute_froc_and_ap50(predictions, cases_map, iou_th=0.50)

        mlflow.log_metrics(metrics)

        out_dir = Path("artifacts")
        out_dir.mkdir(exist_ok=True)

        pred_file = out_dir / f"preds_{args.model}.json"
        pred_file.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(pred_file))

        rc_file = out_dir / f"risk_coverage_{args.model}.json"
        rc_file.write_text(json.dumps(rc_curve, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(rc_file))

        froc_file = out_dir / f"froc_{args.model}.json"
        froc_file.write_text(json.dumps(froc_points, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(froc_file))

        trace_file = out_dir / f"trace_{args.model}.json"
        trace_data = {
            "request_id": "eval-sample-001",
            "model_version": args.model,
            "eval_version": args.eval_file.stem,
            "input_id": predictions[0]["id"],
            "output": predictions[0],
        }
        trace_file.write_text(json.dumps(trace_data, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(trace_file))

        print(f"=== {args.model} ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
