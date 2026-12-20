import json
import shutil
from pathlib import Path
import mlflow
from ultralytics import YOLO, RTDETR
from pipeline.evaluator import evaluate_model
from pipeline.metrics import paired_bootstrap_diff

DATA_YAML = "data/wisard_split/data.yaml"
EVAL_JSONL = "eval/eval_v1.jsonl"
MODELS_DIR = Path("models")
ARTIFACTS_DIR = Path("artifacts")
XAI_DIR = ARTIFACTS_DIR / "xai"

MLFLOW_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "sar_person_detection_v2"

# (run_name, класс, веса, дообучать, imgsz, epochs, batch, freeze, lr0)
EXPERIMENTS = [
    ("yolo11s_zeroshot",   YOLO,   "yolo11s.pt",  False, 800, 0,  8, 0,  0.001),
    ("yolo11s_finetuned",  YOLO,   "yolo11s.pt",  True,  800, 12, 8, 10, 0.001),
    ("yolo26s_zeroshot",   YOLO,   "yolo26s.pt",  False, 800, 0,  8, 0,  0.001),
    ("yolo26s_finetuned",  YOLO,   "yolo26s.pt",  True,  800, 12, 8, 10, 0.001),
    ("rtdetr_l_zeroshot",  RTDETR, "rtdetr-l.pt", False, 512, 0,  4, 0,  0.0005),
    ("rtdetr_l_finetuned", RTDETR, "rtdetr-l.pt", True,  512, 8,  4, 0,  0.0005),
]

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    XAI_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    records = [json.loads(l) for l in Path(EVAL_JSONL).read_text(encoding="utf-8").splitlines() if l.strip()]
    summary_table = []
    all_raw_preds = {}

    for run_name, model_cls, weights_name, do_train, imgsz, epochs, batch, freeze, lr0 in EXPERIMENTS:
        print(f"\n{'='*60}\nЗапуск эксперимента: {run_name}\n{'='*60}")
        onnx_target = MODELS_DIR / f"{run_name}.onnx"

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tag("model_family", weights_name.replace(".pt", ""))
            mlflow.set_tag("training_mode", "finetuned" if do_train else "zeroshot_coco")
            mlflow.set_tag("eval_version", "eval_v1")

            mlflow.log_params({
                "base_weights": weights_name,
                "fine_tuned": do_train,
                "imgsz": imgsz,
                "epochs": epochs,
                "batch": batch,
                "freeze_layers": freeze,
                "lr0": lr0,
                "device": "cpu",
            })

            model = model_cls(weights_name)

            if do_train:
                results = model.train(
                    data=DATA_YAML,
                    epochs=epochs,
                    imgsz=imgsz,
                    batch=batch,
                    freeze=freeze,
                    lr0=lr0,
                    cos_lr=True,
                    close_mosaic=4,
                    device="cpu",
                    workers=2,
                    project="runs/sar_v2",
                    name=run_name,
                    exist_ok=True,
                    seed=42,
                )
                best_pt = Path(results.save_dir) / "weights" / "best.pt"
                model = model_cls(str(best_pt))

            exported_path = Path(model.export(format="onnx", imgsz=imgsz, simplify=True))
            shutil.move(str(exported_path), str(onnx_target))
            print(f"[OK] ONNX модель сохранена: {onnx_target}")

            metrics = evaluate_model(
                onnx_target,
                EVAL_JSONL,
                conf_threshold=0.25,
                run_xai=True,
                xai_output_dir=XAI_DIR,
            )

            all_raw_preds[run_name] = metrics.pop("raw_predictions_low_conf")

            numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
            mlflow.log_metrics(numeric_metrics)

            report_path = ARTIFACTS_DIR / f"eval_report_{run_name}.json"
            report_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            mlflow.log_artifact(str(report_path))

            xai_img = XAI_DIR / f"drise_{run_name}.png"
            if xai_img.exists():
                mlflow.log_artifact(str(xai_img))

            summary_row = {
                "run_name": run_name,
                "run_id": run.info.run_id,
                "Recall@FPPI=1.0": metrics["Recall_at_FPPI_1_0"],
                "CI95": [metrics["Recall_at_FPPI_1_0_ci95_low"], metrics["Recall_at_FPPI_1_0_ci95_high"]],
                "mAP_50": metrics["mAP_50"],
                "AP_small": metrics["AP_small"],
                "F1": metrics["f1_score"],
                "FP/1000": metrics["FP_per_1000_frames"],
                "Robustness": metrics["relative_robustness"],
                "GT_Saliency": metrics.get("gt_saliency_share"),
                "Latency_ms": metrics["avg_latency_ms"],
            }
            summary_table.append(summary_row)
            print(f"[RESULT] {summary_row}")

    paired_comparisons = {}
    pairs = [
        ("yolo11s_finetuned_vs_zeroshot", "yolo11s_zeroshot", "yolo11s_finetuned"),
        ("yolo26s_finetuned_vs_zeroshot", "yolo26s_zeroshot", "yolo26s_finetuned"),
        ("rtdetr_finetuned_vs_zeroshot",  "rtdetr_l_zeroshot", "rtdetr_l_finetuned"),
        ("rtdetr_vs_yolo11s_finetuned",   "yolo11s_finetuned", "rtdetr_l_finetuned"),
        ("rtdetr_vs_yolo26s_finetuned",   "yolo26s_finetuned", "rtdetr_l_finetuned"),
    ]
    for label, m_a, m_b in pairs:
        if m_a in all_raw_preds and m_b in all_raw_preds:
            paired_comparisons[label] = paired_bootstrap_diff(all_raw_preds[m_a], all_raw_preds[m_b], records)

    final_output = {
        "models": summary_table,
        "paired_bootstrap_comparisons": paired_comparisons,
    }
    summary_path = ARTIFACTS_DIR / "models_comparison.json"
    summary_path.write_text(json.dumps(final_output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nВсе 6 экспериментов завершены! Сводка и парный бутстрэп сохранены в {summary_path}")

if __name__ == "__main__":
    main()
