import argparse
import json
import os
import sys
from pathlib import Path

import mlflow

sys.path.append(str(Path(__file__).resolve().parents[1]))
from pipeline.inference import SARDetector, load_env


def load_eval_cases(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Оценка детектора на eval_v1 с записью в MLflow")
    parser.add_argument("--model", type=str, required=True, help="yolo11n, rtdetr-l или yolo26n")
    parser.add_argument("--eval-file", type=Path, default=Path("eval/eval_v1.jsonl"))
    args = parser.parse_args()

    load_env()
    cases = load_eval_cases(args.eval_file)
    detector = SARDetector(model_name=args.model)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "uav_sar_routing"))

    with mlflow.start_run(run_name=f"{args.model}_zeroshot"):
        mlflow.log_params({
            "model_name": args.model,
            "eval_dataset": args.eval_file.name,
            "low_conf_threshold": detector.low_th,
            "high_conf_threshold": detector.high_th,
            "iou_threshold": detector.iou_th,
            "num_cases": len(cases),
        })

        tp = fp = fn = tn = 0
        invalid_total = invalid_ok = 0
        routed_to_human = valid_total = 0
        latencies = []
        predictions = []

        for case in cases:
            res = detector.predict(case["image_path"])
            predictions.append({"id": case["id"], "category": case["category"], **res})

            if case["category"] == "invalid":
                invalid_total += 1
                if res["route"] == "error":
                    invalid_ok += 1
                continue

            valid_total += 1
            latencies.append(res["latency_ms"])
            if res["route"] in ("priority_review", "manual_review"):
                routed_to_human += 1

            gt = case["expected_has_person"]
            pred = res["has_person_pred"]

            if gt and pred:
                tp += 1
            elif not gt and pred:
                fp += 1
            elif gt and not pred:
                fn += 1
            else:
                tn += 1

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        false_reject_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0
        operator_workload = routed_to_human / valid_total if valid_total > 0 else 0.0
        invalid_handled = invalid_ok / invalid_total if invalid_total > 0 else 1.0
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

        metrics = {
            "recall_person": round(recall, 4),
            "precision_alert": round(precision, 4),
            "false_reject_rate": round(false_reject_rate, 4),
            "operator_workload_rate": round(operator_workload, 4),
            "invalid_handled_rate": round(invalid_handled, 4),
            "avg_latency_ms": round(avg_latency, 2),
        }
        mlflow.log_metrics(metrics)

        out_dir = Path("artifacts")
        out_dir.mkdir(exist_ok=True)
        pred_file = out_dir / f"preds_{args.model}.json"
        pred_file.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(pred_file))

        print(f"=== {args.model} ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
