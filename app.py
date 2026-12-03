import os
import time
import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

# ------------------------------------------------------------------------------
# MODE DEPLOYMENT
# ------------------------------------------------------------------------------
# DEPLOY_YOLO_ONLY=1  -> hanya YOLOv8s yang dimuat (hemat RAM untuk host free
#                        seperti Render free 512MB, yang tidak cukup untuk
#                        memuat TF-SSD + 3 YOLO sekaligus).
# Tanpa flag ini (lokal) -> semua model (SSD + YOLO) dimuat penuh.
YOLO_ONLY = os.environ.get("DEPLOY_YOLO_ONLY", "0") == "1"

# TensorFlow for SSD model inference (dilewati di mode YOLO_ONLY agar hemat RAM)
if not YOLO_ONLY:
    import tensorflow as tf

# PyTorch / Ultralytics for YOLOv8s inference (hasil Kaggle)
from ultralytics import YOLO

# FastAPI & Gradio
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import gradio as gr

# ==============================================================================
# 1. KONFIGURASI STANDAR KELAS KERUSAKAN JRA 2013
# ==============================================================================
CLASS_NAMES = {
    1: {'code': 'D00', 'name': 'Retak Memanjang', 'en': 'Longitudinal Crack', 'color': (236, 72, 153)},
    2: {'code': 'D10', 'name': 'Retak Melintang', 'en': 'Transverse Crack', 'color': (249, 115, 22)},
    3: {'code': 'D20', 'name': 'Retak Kulit Buaya', 'en': 'Alligator Crack', 'color': (34, 197, 94)},
    4: {'code': 'D40', 'name': 'Lubang Jalan', 'en': 'Pothole', 'color': (239, 68, 68)}
}

# ==============================================================================
# 2. REGISTRY TENSORFLOW SAVEDMODELS (LAZY-LOADING)
# ==============================================================================
# Model TIDAK dimuat di startup. Model dimuat sekali saat pertama kali dipakai
# (_get_ssd_model). Ini menghemat RAM startup & mencegah OOM di host free.
MODELS = {}
BASE_DIR = Path(__file__).parent / "models"

if YOLO_ONLY:
    print("[DEPLOY] Mode YOLO_ONLY aktif: model SSD-MobileNetV2 TIDAK dimuat.")


def _get_ssd_model(opt_name: str):
    """Muat (sekali) & kembalikan model SSD untuk optimizer tertentu."""
    if opt_name in MODELS:
        return MODELS[opt_name]
    model_dir = BASE_DIR / opt_name
    if not (model_dir / "saved_model.pb").exists():
        print(f"Peringatan: Direktori model {opt_name} tidak ditemukan di {model_dir}")
        return None
    print(f"[Lazy] Loading SSD {opt_name.upper()} dari {model_dir}...")
    MODELS[opt_name] = tf.saved_model.load(str(model_dir))
    print(f"✔ Model SSD {opt_name.upper()} berhasil dimuat!")
    return MODELS[opt_name]

# ------------------------------------------------------------------------------
# 2b. LOAD YOLOv8s MODELS (hasil Kaggle, bobot PyTorch .pt)
# ------------------------------------------------------------------------------
# Pemetaan kelas YOLOv8s: model dilatih dengan index 0..3 (D00,D10,D20,D40).
# ID internal = 0-based. Kita konversi ke ID standar SSD (1..4) agar konsisten
# dengan CLASS_NAMES dan logika severity di frontend.
YOLO_CLASS_ID_OFFSET = 1  # YOLO 0->1(D00), 1->2(D10), 2->3(D20), 3->4(D40)

YOLO_MODELS = {}
YOLO_BASE_DIR = Path(__file__).parent / "models_yolo"


def _get_yolo_model(opt_name: str):
    """Muat (sekali) & kembalikan model YOLOv8s untuk optimizer tertentu."""
    if opt_name in YOLO_MODELS:
        return YOLO_MODELS[opt_name]
    weights_path = YOLO_BASE_DIR / opt_name / "best.pt"
    if not weights_path.exists():
        print(f"Peringatan: Bobot YOLOv8s {opt_name} tidak ditemukan di {weights_path}")
        return None
    print(f"[Lazy] Loading YOLOv8s {opt_name.upper()} dari {weights_path}...")
    YOLO_MODELS[opt_name] = YOLO(str(weights_path), task="detect")
    print(f"✔ YOLOv8s {opt_name.upper()} berhasil dimuat!")
    return YOLO_MODELS[opt_name]

# ==============================================================================
# 3. FUNGSI INFERENSI INTI
# ==============================================================================
def run_model_inference(image_np: np.ndarray, optimizer: str = "adam", conf_thresh: float = 0.30):
    """
    Menjalankan inferensi model SSD-MobileNetV2 pada citra input (RGB numpy array).
    """
    if YOLO_ONLY:
        raise RuntimeError("Mode YOLO_ONLY aktif: endpoint SSD tidak tersedia. Gunakan /detect_yolo.")

    opt_key = optimizer.lower()
    tersedia = [o for o in ["adam", "sgd", "rmsprop"] if (BASE_DIR / o / "saved_model.pb").exists()]
    if opt_key not in tersedia:
        opt_key = "adam" if "adam" in tersedia else (tersedia[0] if tersedia else opt_key)

    model = _get_ssd_model(opt_key)
    if model is None:
        raise RuntimeError(f"Model SSD '{opt_key}' gagal dimuat.")
    h, w, _ = image_np.shape

    # Preprocessing tensor
    input_tensor = tf.convert_to_tensor(image_np, dtype=tf.uint8)
    input_tensor = input_tensor[tf.newaxis, ...]

    # Hitung waktu inferensi
    start_time = time.time()
    detections = model(input_tensor)
    latency_ms = (time.time() - start_time) * 1000.0
    fps = 1000.0 / max(0.1, latency_ms)

    # Ekstraksi tensor keluaran
    boxes = detections['detection_boxes'][0].numpy()
    classes = detections['detection_classes'][0].numpy().astype(int)
    scores = detections['detection_scores'][0].numpy()
    num_detections = int(detections['num_detections'][0].numpy())

    detected_list = []
    for i in range(num_detections):
        score = float(scores[i])
        if score >= conf_thresh:
            class_id = int(classes[i])
            cls_info = CLASS_NAMES.get(class_id, {
                'code': f'C{class_id}', 'name': 'Unknown', 'en': 'Unknown', 'color': (255, 255, 255)
            })

            # Normalised coordinates [ymin, xmin, ymax, xmax]
            ymin, xmin, ymax, xmax = [float(x) for x in boxes[i]]

            detected_list.append({
                'class_id': class_id,
                'class_code': cls_info['code'],
                'class_name': cls_info['name'],
                'class_en': cls_info['en'],
                'confidence': round(score, 4),
                'confidence_pct': round(score * 100, 1),
                'box': [round(ymin, 4), round(xmin, 4), round(ymax, 4), round(xmax, 4)],
                'box_pixels': [int(xmin * w), int(ymin * h), int(xmax * w), int(ymax * h)]
            })

    return {
        'optimizer': opt_key.upper(),
        'detections': detected_list,
        'total_damages': len(detected_list),
        'latency_ms': round(latency_ms, 2),
        'fps': round(fps, 1),
        'image_size': [w, h]
    }

def run_yolo_inference(image_np: np.ndarray, optimizer: str = "adam", conf_thresh: float = 0.30):
    """
    Menjalankan inferensi model YOLOv8s (hasil Kaggle) pada citra input (RGB numpy array).
    """
    opt_key = optimizer.lower()
    tersedia = [o for o in ["adam", "sgd", "rmsprop"] if (YOLO_BASE_DIR / o / "best.pt").exists()]
    if opt_key not in tersedia:
        opt_key = "sgd" if "sgd" in tersedia else (tersedia[0] if tersedia else opt_key)

    yolo_model = _get_yolo_model(opt_key)
    if yolo_model is None:
        raise RuntimeError(f"Model YOLOv8s '{opt_key}' gagal dimuat.")
    h, w, _ = image_np.shape

    start_time = time.time()
    # verbose=False agar tidak membanjiri log per request
    results = yolo_model.predict(image_np, conf=conf_thresh, verbose=False)
    latency_ms = (time.time() - start_time) * 1000.0
    fps = 1000.0 / max(0.1, latency_ms)

    detected_list = []
    if results:
        result = results[0]
        boxes = result.boxes
        for i in range(len(boxes)):
            score = float(boxes.conf[i])
            if score < conf_thresh:
                continue
            cls_idx = int(boxes.cls[i])          # 0..3
            class_id = cls_idx + YOLO_CLASS_ID_OFFSET  # 1..4 (standar SSD)
            cls_info = CLASS_NAMES.get(class_id, {
                'code': f'C{class_id}', 'name': 'Unknown', 'en': 'Unknown', 'color': (255, 255, 255)
            })

            # boxes.xyxy -> [xmin, ymin, xmax, xmax] dalam piksel
            x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i]]
            bw, bh = x2 - x1, y2 - y1
            # Normalisasi ke format [ymin, xmin, ymax, xmax] agar konsisten dengan SSD
            ymin_n, xmin_n, ymax_n, xmax_n = y1 / h, x1 / w, y2 / h, x2 / w

            detected_list.append({
                'class_id': class_id,
                'class_code': cls_info['code'],
                'class_name': cls_info['name'],
                'class_en': cls_info['en'],
                'confidence': round(score, 4),
                'confidence_pct': round(score * 100, 1),
                'box': [round(ymin_n, 4), round(xmin_n, 4), round(ymax_n, 4), round(xmax_n, 4)],
                'box_pixels': [int(x1), int(y1), int(x2), int(y2)]
            })

    return {
        'architecture': 'YOLOv8s 640x640',
        'optimizer': opt_key.upper(),
        'detections': detected_list,
        'total_damages': len(detected_list),
        'latency_ms': round(latency_ms, 2),
        'fps': round(fps, 1),
        'image_size': [w, h]
    }

def draw_detection_boxes(image_pil: Image.Image, detections: list):
    """Menggambar kotak deteksi warna-warni standar JRA 2013 pada citra PIL."""
    draw = ImageDraw.Draw(image_pil)
    w, h = image_pil.size

    for det in detections:
        cid = det['class_id']
        cls_info = CLASS_NAMES.get(cid, {'color': (255, 255, 255), 'code': 'UNK'})
        color = cls_info['color']

        ymin, xmin, ymax, xmax = det['box']
        left, top, right, bottom = xmin * w, ymin * h, xmax * w, ymax * h

        # Draw box
        draw.rectangle([left, top, right, bottom], outline=color, width=3)

        # Label banner
        label = f"{cls_info['code']} {det['confidence_pct']}%"
        draw.rectangle([left, max(0, top - 20), left + 80, top], fill=color)
        draw.text((left + 4, max(0, top - 18)), label, fill=(0, 0, 0))

    return image_pil

# ==============================================================================
# 4. FASTAPI BACKEND (REST API UNTUK FRONTEND VERCEL)
# ==============================================================================
fastapi_app = FastAPI(
    title="Road Damage Detection API — SSD-MobileNetV2 FPNLite 640",
    description="Backend API Deep Learning untuk Skripsi Rifky Naufal Athaya (UIN Suska Riau)",
    version="1.0.0"
)

# Aktifkan CORS agar frontend Vercel bisa memanggil tanpa halangan
fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@fastapi_app.get("/health")
def health_check():
    ssd_tersedia = [o for o in ["adam", "sgd", "rmsprop"] if (BASE_DIR / o / "saved_model.pb").exists()] if not YOLO_ONLY else []
    yolo_tersedia = [o for o in ["adam", "sgd", "rmsprop"] if (YOLO_BASE_DIR / o / "best.pt").exists()]
    return {
        "status": "online",
        "yolo_only_mode": YOLO_ONLY,
        "ssd_available": ssd_tersedia,
        "yolo_available": yolo_tersedia,
        "ssd_in_memory": list(MODELS.keys()),
        "yolo_in_memory": list(YOLO_MODELS.keys()),
        "author": "Rifky Naufal Athaya",
        "nim": "12350312904",
        "institution": "UIN Sultan Syarif Kasim Riau"
    }

@fastapi_app.post("/detect")
async def api_detect(
    file: UploadFile = File(...),
    optimizer: str = Form("adam"),
    threshold: float = Form(0.30)
):
    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(pil_img)

        # Jika user memilih membandingkan ketiganya
        if optimizer.lower() == "all":
            results = {}
            for opt in ["adam", "sgd", "rmsprop"]:
                if not YOLO_ONLY and (BASE_DIR / opt / "saved_model.pb").exists():
                    results[opt] = run_model_inference(image_np, optimizer=opt, conf_thresh=threshold)
            return JSONResponse(content={"status": "success", "mode": "comparison", "results": results})

        # Single model inference
        result = run_model_inference(image_np, optimizer=optimizer, conf_thresh=threshold)
        return JSONResponse(content={"status": "success", "mode": "single", "result": result})

    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

@fastapi_app.post("/detect_yolo")
async def api_detect_yolo(
    file: UploadFile = File(...),
    optimizer: str = Form("sgd"),
    threshold: float = Form(0.30)
):
    """
    Endpoint deteksi menggunakan model YOLOv8s (hasil Kaggle).
    Mendukung optimizer: adam, sgd, rmsprop, atau all (bandingkan ketiganya).
    """
    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(pil_img)

        if optimizer.lower() == "all":
            results = {}
            for opt in ["adam", "sgd", "rmsprop"]:
                if (YOLO_BASE_DIR / opt / "best.pt").exists():
                    results[opt] = run_yolo_inference(image_np, optimizer=opt, conf_thresh=threshold)
            return JSONResponse(content={"status": "success", "mode": "comparison",
                                         "architecture": "YOLOv8s 640x640", "results": results})

        result = run_yolo_inference(image_np, optimizer=optimizer, conf_thresh=threshold)
        return JSONResponse(content={"status": "success", "mode": "single", "result": result})

    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

# ==============================================================================
# 5. GRADIO WEB INTERFACE (UNTUK HALAMAN UTAMA HUGGING FACE SPACE)
# ==============================================================================
def gradio_predict(input_img, model_choice, conf_slider):
    if input_img is None:
        return None, {"error": "Harap unggah gambar jalan"}

    pil_img = Image.fromarray(input_img).convert("RGB")
    image_np = np.array(pil_img)

    # Deteksi arsitektur dari pilihan model
    arch = "yolo" if model_choice.startswith("YOLOv8s") else "ssd"
    opt_key = "adam"
    if "SGD" in model_choice:
        opt_key = "sgd"
    elif "RMSprop" in model_choice:
        opt_key = "rmsprop"

    if arch == "yolo":
        res = run_yolo_inference(image_np, optimizer=opt_key, conf_thresh=conf_slider / 100.0)
        nama_model = f"YOLOv8s 640 ({res['optimizer']})"
    else:
        res = run_model_inference(image_np, optimizer=opt_key, conf_thresh=conf_slider / 100.0)
        nama_model = f"SSD-MobileNetV2 FPNLite 640 ({res['optimizer']})"

    annotated_img = draw_detection_boxes(pil_img.copy(), res['detections'])

    summary = {
        "Model": nama_model,
        "Terdeteksi": f"{res['total_damages']} Kerusakan",
        "Waktu Inferensi": f"{res['latency_ms']} ms",
        "Kecepatan Real-time": f"{res['fps']} FPS",
        "Rincian Objek": [
            f"{d['class_code']} ({d['class_name']}): {d['confidence_pct']}%" for d in res['detections']
        ]
    }

    return annotated_img, summary

demo = gr.Interface(
    fn=gradio_predict,
    inputs=[
        gr.Image(type="numpy", label="Unggah Foto Permukaan Jalan"),
        gr.Radio(
            choices=(
                [
                    "YOLOv8s 640 — SGD (🏆 54.91% mAP@50 - Terbaik)",
                    "YOLOv8s 640 — Adam (🥈 54.89% mAP@50)",
                    "YOLOv8s 640 — RMSprop (🥉 44.93% mAP@50)",
                ]
                if YOLO_ONLY
                else [
                    "SSD-MobileNetV2 — Adam (🏆 35.23% mAP - Terbaik)",
                    "SSD-MobileNetV2 — SGD Momentum (🥈 29.63% mAP)",
                    "SSD-MobileNetV2 — RMSprop (🥉 1.46% mAP - Gagal)",
                    "YOLOv8s 640 — SGD (🏆 54.91% mAP@50 - Terbaik)",
                    "YOLOv8s 640 — Adam (🥈 54.89% mAP@50)",
                    "YOLOv8s 640 — RMSprop (🥉 44.93% mAP@50)",
                ]
            ),
            value="YOLOv8s 640 — SGD (🏆 54.91% mAP@50 - Terbaik)",
            label="Pilih Model & Optimizer"
        ),
        gr.Slider(minimum=10, maximum=90, value=30, step=5, label="Confidence Threshold (%)")
    ],
    outputs=[
        gr.Image(type="pil", label="Hasil Deteksi Model"),
        gr.JSON(label="Statistik Inferensi")
    ],
    title="Road Damage Detection AI (YOLOv8s & SSD-MobileNetV2)",
    description="Backend AI Pengujian Optimizer (Adam vs SGD vs RMSprop) pada Dataset RDD2022 — mendukung <b>YOLOv8s 640</b> (PyTorch) dan <b>SSD-MobileNetV2 FPNLite 640</b> (TensorFlow).<br>Peneliti: <b>Rifky Naufal Athaya (NIM: 12350312904)</b> - UIN Suska Riau.",
    theme="default"
)

# Mount Gradio ke FastAPI
app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
