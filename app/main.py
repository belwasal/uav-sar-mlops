import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.adapter import ModelAdapter
from app.config import settings

app = FastAPI(
    title="SAR Person Detection Service",
    description="Микросервис обнаружения людей на снимках с БПЛА для поисково-спасательных операций",
    version="1.0.0",
)

adapter = ModelAdapter(
    model_path=settings.model_path,
    conf_threshold=settings.conf_threshold,
    iou_threshold=settings.iou_threshold,
    use_mock=settings.use_mock_model,
)

class DetectionItem(BaseModel):
    box: list[int]
    conf: float

class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    image_size: list[int]
    person_detected: bool
    detections_count: int
    detections: list[DetectionItem]
    latency_ms: float

def write_request_log(payload: dict) -> None:
    log_path = Path(settings.log_file_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": adapter.use_mock or (adapter.detector is not None),
        "active_model_version": settings.active_model_version,
    }

@app.get("/version")
def get_version():
    return {
        "active_model_version": settings.active_model_version,
        "model_path": settings.model_path,
        "model_sha256": adapter.model_sha256,
        "conf_threshold": settings.conf_threshold,
        "iou_threshold": settings.iou_threshold,
        "mock_mode": adapter.use_mock,
    }

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    if not file.filename:
        raise HTTPException(status_code=400, detail="Имя файла не передано.")

    content = await file.read()
    size_mb = len(content) / (1024 * 1024)

    if len(content) == 0:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        write_request_log({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "status": "error_empty_file",
            "http_code": 400,
            "model_version": settings.active_model_version,
            "input_size_kb": 0.0,
            "latency_ms": dt_ms,
        })
        raise HTTPException(status_code=400, detail="Пустой запрос: размер файла 0 байт.")

    if size_mb > settings.max_image_size_mb:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        write_request_log({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "status": "error_payload_too_large",
            "http_code": 413,
            "model_version": settings.active_model_version,
            "input_size_kb": round(len(content) / 1024, 2),
            "latency_ms": dt_ms,
        })
        raise HTTPException(
            status_code=413,
            detail=f"Файл слишком большой ({size_mb:.2f} МБ). Лимит: {settings.max_image_size_mb} МБ.",
        )

    try:
        detections, (w, h) = adapter.predict_bytes(content, filename=file.filename)
    except ValueError as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        write_request_log({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "status": "error_invalid_image",
            "http_code": 400,
            "model_version": settings.active_model_version,
            "input_size_kb": round(len(content) / 1024, 2),
            "latency_ms": dt_ms,
        })
        raise HTTPException(status_code=400, detail=str(exc))

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    formatted_dets = [{"box": d["box"], "conf": round(float(d["conf"]), 4)} for d in detections]

    write_request_log({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "status": "success",
        "http_code": 200,
        "model_version": settings.active_model_version,
        "image_resolution": f"{w}x{h}",
        "input_size_kb": round(len(content) / 1024, 2),
        "detections_count": len(formatted_dets),
        "latency_ms": dt_ms,
    })

    return PredictResponse(
        request_id=request_id,
        model_version=settings.active_model_version,
        image_size=[w, h],
        person_detected=len(formatted_dets) > 0,
        detections_count=len(formatted_dets),
        detections=formatted_dets,
        latency_ms=dt_ms,
    )
