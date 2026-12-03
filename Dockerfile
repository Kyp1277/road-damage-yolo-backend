# Road Damage Detection Backend — Deploy ke Render / Docker
# Default: mode YOLO_ONLY (hemat RAM untuk free tier 512MB).
FROM python:3.11-slim

# Hindari buffer log agar muncul realtime di dashboard Render
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    DEPLOY_YOLO_ONLY=1

WORKDIR /app

# Dependensi sistem OpenCV (headless sudah include, tapi libGL kadang dibutuhkan)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Pasang dependensi Python (varian Render: tanpa TensorFlow, lebih ringan)
COPY requirements-render.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-render.txt

# Salin kode + bobot model (best.pt YOLOv8s)
COPY app.py .
COPY models_yolo ./models_yolo

# Jangan salin folder models/ (SSD) di mode YOLO_ONLY untuk menghemat image size.

EXPOSE 7860

# Render menyuntikkan $PORT; fallback ke 7860 untuk lokal/Docker lain
CMD sh -c "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"
