FROM python:3.12-slim

WORKDIR /app

# OpenCV headless system libs
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*

# Lightweight edge runtime (ONNX Runtime + FastAPI + OpenCV — no heavy PyTorch needed!)
RUN pip install --no-cache-dir \
    fastapi \
    "uvicorn[standard]" \
    onnxruntime \
    opencv-python-headless \
    numpy \
    matplotlib

COPY src/ ./src/
COPY dashboard/ ./dashboard/
COPY models/ ./models/
COPY samples/ ./samples/

ENV PYTHONPATH=/app
EXPOSE 8088

CMD ["uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "8088"]
