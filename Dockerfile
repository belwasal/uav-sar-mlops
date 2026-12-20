FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    fastapi>=0.115.0 \
    uvicorn[standard]>=0.30.0 \
    python-multipart>=0.0.12 \
    pydantic>=2.9.0 \
    pydantic-settings>=2.5.0 \
    opencv-python-headless>=4.10.0 \
    onnxruntime>=1.19.0 \
    numpy>=1.26.4 \
    Pillow>=10.4.0 \
    scipy>=1.11.0 \
    mlflow>=2.16.0

COPY app/ ./app/
COPY pipeline/ ./pipeline/
COPY eval/ ./eval/
COPY artifacts/published/ ./artifacts/published/

ENV PYTHONPATH=/app
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
