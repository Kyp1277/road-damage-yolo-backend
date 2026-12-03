---
title: Road Damage Detection AI Backend
emoji: 🛣️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# Road Damage Detection Backend (SSD-MobileNetV2 FPNLite 640)

Backend API & Gradio UI untuk Pengujian Komparasi Tiga Model Optimizer (Adam vs. SGD vs. RMSprop) pada Dataset RDD2022.

- **Peneliti:** Rifky Naufal Athaya (NIM: 12350312904)
- **Program Studi:** Sistem Informasi, Fakultas Sains dan Teknologi
- **Institusi:** Universitas Islam Negeri Sultan Syarif Kasim Riau
- **Judul Tugas Akhir:** *Penerapan YOLOv8 dan Convolutional Neural Network untuk Mendeteksi Kerusakan Jalan Berbasis Citra Digital*

## Endpoint REST API untuk Frontend (Vercel):

### 1. Health Check
`GET /health`

### 2. Deteksi Kerusakan Jalan
`POST /detect`
- **Form Data:**
  - `file`: Berkas citra (JPG, PNG)
  - `optimizer`: `adam`, `sgd`, `rmsprop`, atau `all`
  - `threshold`: Nilai ambang batas keyakinan (default: `0.30`)
