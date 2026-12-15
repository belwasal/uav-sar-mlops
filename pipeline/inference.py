import os
import time
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from ultralytics import RTDETR, YOLO


def load_env(env_path: str | Path = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip())


class SARDetector:
    def __init__(self, model_name: str = "yolo11n"):
        load_env()
        self.model_name = model_name
        self.low_th = float(os.getenv("LOW_CONF_THRESHOLD", "0.25"))
        self.high_th = float(os.getenv("HIGH_CONF_THRESHOLD", "0.65"))
        self.iou_th = float(os.getenv("IOU_THRESHOLD", "0.45"))

        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        weights_path = str(models_dir / f"{model_name}.pt")

        if model_name.startswith("rtdetr"):
            self.model = RTDETR(weights_path)
        else:
            self.model = YOLO(weights_path)

    def predict(self, image_path: str | Path) -> dict:
        start = time.perf_counter()
        path = Path(image_path)

        if not path.exists() or path.stat().st_size == 0:
            return self._error_result("Empty or missing file", start)

        try:
            with Image.open(path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError):
            return self._error_result("Corrupted image file", start)

        results = self.model.predict(
            source=str(path),
            classes=[0],  # person в COCO
            conf=self.low_th,
            iou=self.iou_th,
            verbose=False,
        )

        boxes = results[0].boxes
        confs = boxes.conf.tolist() if boxes is not None and len(boxes) > 0 else []
        max_conf = max(confs) if confs else 0.0

        if max_conf >= self.high_th:
            route = "priority_review"
        elif max_conf >= self.low_th:
            route = "manual_review"
        else:
            route = "safe_reject"

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "route": route,
            "has_person_pred": route != "safe_reject",
            "max_conf": round(max_conf, 4),
            "num_detections": len(confs),
            "latency_ms": latency_ms,
            "error": None,
        }

    def _error_result(self, message: str, start: float) -> dict:
        return {
            "route": "error",
            "has_person_pred": None,
            "max_conf": 0.0,
            "num_detections": 0,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "error": message,
        }
