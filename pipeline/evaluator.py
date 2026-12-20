import json
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

from pipeline.metrics import (
    compute_coco_detection_metrics,
    compute_froc_metrics,
    compute_relative_robustness,
    cluster_bootstrap_ci,
)
from pipeline.tide_errors import compute_tide_errors
from pipeline.xai_drise import generate_drise_saliency, evaluate_xai_metrics


class OnnxPersonDetector:
    """Универсальный CPU-детектор через ONNX Runtime для YOLO11, YOLO26 и RT-DETR."""

    def __init__(self, model_path: str | Path, conf_threshold: float = 0.25, iou_threshold: float = 0.45):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Модель не найдена: {self.model_path}")

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.imgsz = input_shape[2] if isinstance(input_shape[2], int) else 640
        self.is_rtdetr = "rtdetr" in self.model_path.name.lower()

    def predict(self, image_path: str | Path, conf_override: float | None = None) -> list[dict]:
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Невозможно декодировать изображение: {image_path}")

        orig_h, orig_w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img_rgb, (self.imgsz, self.imgsz))
        blob = resized.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})[0]
        return self._postprocess(outputs, orig_w, orig_h, conf_override=conf_override)

    def _postprocess(self, outputs: np.ndarray, orig_w: int, orig_h: int, conf_override: float | None = None) -> list[dict]:
        conf_th = conf_override if conf_override is not None else self.conf_threshold
        preds = np.squeeze(outputs)
        detections = []

        # 1. Формат RT-DETR: [num_queries, 4 + num_classes]
        if self.is_rtdetr:
            if preds.ndim == 1:
                preds = preds[None, :]
            for row in preds:
                cx, cy, w, h = row[:4]
                person_score = float(row[4])
                if person_score < conf_th:
                    continue
                x1 = int((cx - w / 2) * orig_w)
                y1 = int((cy - h / 2) * orig_h)
                x2 = int((cx + w / 2) * orig_w)
                y2 = int((cy + h / 2) * orig_h)
                detections.append({
                    "box": [max(0, x1), max(0, y1), min(orig_w, x2), min(orig_h, y2)],
                    "conf": person_score,
                })
            return detections

        # 2. Формат YOLO26 end-to-end (без NMS): [N, 6]
        if preds.ndim == 2 and preds.shape[1] == 6:
            scale_x, scale_y = orig_w / self.imgsz, orig_h / self.imgsz
            for x1, y1, x2, y2, conf, cls_id in preds:
                if int(cls_id) == 0 and conf >= conf_th:
                    detections.append({
                        "box": [
                            max(0, int(x1 * scale_x)),
                            max(0, int(y1 * scale_y)),
                            min(orig_w, int(x2 * scale_x)),
                            min(orig_h, int(y2 * scale_y)),
                        ],
                        "conf": float(conf),
                    })
            return detections

        # 3. Классический формат YOLO11 / YOLO26: [4 + num_classes, num_boxes]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes_xywh, scores = [], []
        scale_x, scale_y = orig_w / self.imgsz, orig_h / self.imgsz

        for row in preds:
            person_score = float(row[4])
            if person_score >= conf_th:
                cx, cy, w, h = row[:4]
                x1 = int((cx - w / 2) * scale_x)
                y1 = int((cy - h / 2) * scale_y)
                boxes_xywh.append([x1, y1, int(w * scale_x), int(h * scale_y)])
                scores.append(person_score)

        if not boxes_xywh:
            return []

        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_th, self.iou_threshold)
        for idx in np.array(indices).flatten():
            x, y, bw, bh = boxes_xywh[idx]
            detections.append({
                "box": [max(0, x), max(0, y), min(orig_w, x + bw), min(orig_h, y + bh)],
                "conf": scores[idx],
            })
        return detections


def evaluate_model(
    model_path: str | Path,
    eval_jsonl_path: str | Path,
    conf_threshold: float = 0.25,
    run_xai: bool = True,
    xai_output_dir: str | Path | None = None,
) -> dict:
    """
    Комплексная оценка модели:
      - Стандартные метрики COCO (mAP@0.5, mAP@0.5:0.95, AP_small)
      - FROC-кривая (Recall@FPPI = 0.1, 0.5, 1.0 и FP на 1000 кадров)
      - Относительная устойчивость (Relative Robustness)
      - Кластерный бутстрэп (95% CI для Recall@FPPI=1.0)
      - Статистическая декомпозиция ошибок TIDE
      - D-RISE карты значимости и Deletion/Insertion AUC (опционально на контрольном кадре)
    """
    detector = OnnxPersonDetector(model_path, conf_threshold=conf_threshold)
    records = [
        json.loads(line)
        for line in Path(eval_jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    all_preds_low_conf = []  # Для построения полной FROC-кривой и mAP (порог 0.05)
    op_preds = []            # Для рабочей точки (conf >= conf_threshold)
    ground_truths = {}

    invalid_handled = 0
    invalid_total = 0
    latencies_ms = []
    valid_records = []

    for rec in records:
        if rec["category"] == "invalid":
            invalid_total += 1
            try:
                detector.predict(rec["image_path"])
            except Exception:
                invalid_handled += 1
            continue

        valid_records.append(rec)
        ground_truths[rec["id"]] = rec["boxes"]

        t0 = time.perf_counter()
        raw_preds = detector.predict(rec["image_path"], conf_override=0.05)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        for p in raw_preds:
            item = {"image_id": rec["id"], "box": p["box"], "conf": p["conf"]}
            all_preds_low_conf.append(item)
            if p["conf"] >= conf_threshold:
                op_preds.append(item)

    # 4.1. COCO метрики + Precision / Recall / F1 в рабочей точке
    coco_metrics = compute_coco_detection_metrics(all_preds_low_conf, ground_truths)
    tide_metrics = compute_tide_errors(op_preds, ground_truths, conf_thresh=conf_threshold)

    tp = tide_metrics["tide_tp"]
    fp = tide_metrics["tide_bkg_fp"] + tide_metrics["tide_loc_err"] + tide_metrics["tide_dup_fp"]
    fn = tide_metrics["tide_miss_fn"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # 4.2. FROC и прикладные метрики поиска
    froc_metrics = compute_froc_metrics(
        all_preds_low_conf,
        ground_truths,
        num_images=len(valid_records),
        iou_thresh=0.3,
        fppi_points=(0.1, 0.5, 1.0),
        operating_conf=conf_threshold,
    )

    # 4.3. Относительная устойчивость
    robustness_metrics = compute_relative_robustness(all_preds_low_conf, valid_records, iou_thresh=0.3)

    # 4.4. Кластерный бутстрэп (1000 итераций)
    bootstrap_metrics = cluster_bootstrap_ci(all_preds_low_conf, valid_records, n_iterations=1000)

    # 6.2 & 6.3. XAI (D-RISE + Deletion/Insertion AUC) на первом кадре с человеком
    xai_metrics = {}
    if run_xai:
        sample_rec = next((r for r in valid_records if r["boxes"]), None)
        if sample_rec:
            target_box = sample_rec["boxes"][0]
            sal_map = generate_drise_saliency(detector, sample_rec["image_path"], target_box, n_masks=60)
            overlay_path = Path(xai_output_dir) / f"drise_{Path(model_path).stem}.png" if xai_output_dir else None
            xai_metrics = evaluate_xai_metrics(
                detector, sample_rec["image_path"], target_box, sal_map, steps=8, save_overlay_path=overlay_path
            )

    return {
        "model_name": Path(model_path).stem,
        "operating_conf": conf_threshold,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        **coco_metrics,
        **froc_metrics,
        **robustness_metrics,
        **bootstrap_metrics,
        **tide_metrics,
        **xai_metrics,
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        "invalid_handled_ratio": round(invalid_handled / invalid_total, 2) if invalid_total > 0 else 1.0,
        "raw_predictions_low_conf": all_preds_low_conf,  # сохраняем для парного бутстрэпа между моделями!
    }
