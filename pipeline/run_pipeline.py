import argparse
from pipeline.steps import step_prepare, step_evaluate, step_validate, step_publish

def main():
    parser = argparse.ArgumentParser(description="SAR Person Detection MLOps Pipeline")
    parser.add_argument("--model", required=True, help="Путь к .onnx модели")
    parser.add_argument("--eval", default="eval/eval_v1.jsonl", help="Путь к eval JSONL файлу")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности детекции")
    parser.add_argument("--min-recall", type=float, default=0.60, help="Порог Quality Gate для Recall@FPPI=1.0")
    parser.add_argument("--max-latency", type=float, default=800.0, help="Лимит задержки (мс)")
    args = parser.parse_args()

    manifest = step_prepare(model_path=args.model, eval_path=args.eval)
    eval_res = step_evaluate(manifest_path=manifest, conf_threshold=args.conf)
    val_res = step_validate(eval_metrics_path=eval_res, min_recall_fppi1=args.min_recall, max_latency_ms=args.max_latency)
    step_publish(validation_path=val_res)

if __name__ == "__main__":
    main()
