# Road Damage Detection Backend — Deploy ke Render / Docker
# Default: mode YOLO_ONLY (hemat RAM untuk free tier 512MB).
FROM python:3.11-slim

# Hindari buffer log agar muncul realtime di dashboard Render
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    MPLBACKEND=Agg \
    DEPLOY_YOLO_ONLY=1

WORKDIR /app

# Dependensi sistem OpenCV (headless sudah include, tapi libGL kadang dibutuhkan)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Pasang dependensi Python (varian host free: tanpa TensorFlow, lebih ringan)
#
# PENTING (mengatasi build timeout/OOM di SnapDeploy free 512MB RAM):
# torch & torchvision versi CUDA (~800MB+) bikin build gagal. Kita pakai roda
# CPU-only (~200MB) dari index resmi PyTorch. torchvision WAJIB ikut dari index
# CPU, sebab dari PyPI biasa (Linux) ia menarik CUDA. numpy 1.26.4 dipasang
# terakhir (--no-deps) agar ultralytics tidak menaikkan numpy ke 2.x.
COPY requirements-render.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.2.2+cpu torchvision==0.17.2+cpu \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements-render.txt && \
    pip install --no-cache-dir --no-deps "numpy==1.26.4"

# Salin kode + bobot model (best.pt YOLOv8s)
COPY app.py .
COPY models_yolo ./models_yolo

# Jangan salin folder models/ (SSD) di mode YOLO_ONLY untuk menghemat image size.

EXPOSE 7860

# Render menyuntikkan $PORT; fallback ke 7860 untuk lokal/Docker lain
CMD sh -c "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"
