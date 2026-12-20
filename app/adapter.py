import hashlib
import tempfile
from pathlib import Path
import cv2
import numpy as np
from pipeline.evaluator import OnnxPersonDetector

class ModelAdapter:
    """Адаптер модели: поддерживает реальный ONNX-инференс и легкий mock-режим для тестов/CI."""

    def __init__(self, model_path: str, conf_threshold: float = 0.35, iou_threshold: float = 0.45, use_mock: bool = False):
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.use_mock = use_mock
        self.detector: OnnxPersonDetector | None = None
        self.model_sha256 = "mock_sha256"

        if not self.use_mock:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Файл модели не найден: {self.model_path}")
            self.detector = OnnxPersonDetector(
                model_path=self.model_path,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
            )
            self.model_sha256 = self._calc_sha256(self.model_path)

    @staticmethod
    def _calc_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    def predict_bytes(self, image_bytes: bytes, filename: str = "upload.jpg") -> tuple[list[dict], tuple[int, int]]:
        """Проверяет байты изображения, декодирует кадр и запускает детекцию."""
        if not image_bytes:
            raise ValueError("Передан пустой файл (0 байт).")

        np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Не удалось декодировать изображение: файл поврежден или не является картинкой.")

        h, w = img.shape[:2]
        if h < 16 or w < 16:
            raise ValueError(f"Слишком маленькое разрешение изображения: {w}x{h}.")

        if self.use_mock:
            detections = [{"box": [int(w * 0.2), int(h * 0.2), int(w * 0.4), int(h * 0.5)], "conf": 0.88}]
            return detections, (w, h)

        suffix = Path(filename).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(image_bytes)
            tmp.flush()
            detections = self.detector.predict(tmp.name)

        return detections, (w, h)
