# 🚀 Hướng dẫn Khởi động iCare AI Edge

Hướng dẫn chi tiết để chạy project trên **Jetson AGX Xavier** (JetPack 5.1.3).

---

## 📋 Prerequisites

### Hardware
- Jetson AGX Xavier
- Camera(s) RTSP

### Software (đã có sẵn trên JetPack 5.1.3)
- Python 3.8
- DeepStream 6.2+
- TensorRT 8.5+
- CUDA 11.4+

### Services cần chạy
- Redis server
- Qdrant vector database
- PostgreSQL (backend)

---

## 📁 Cấu trúc Project

```
icare_ai_edge/
├── main.py                     # FastAPI main app
├── deepstream/
│   ├── stream_manager_nvinfer.py   # DeepStream pipeline
│   └── redis_consumer_nvinfer.py   # AI Consumer  
├── models/
│   ├── onnx/                   # ONNX models
│   └── trt-engines/            # TensorRT engines
└── .env                        # Environment config
```

---

## ⚙️ Bước 1: Cấu hình Environment

### Tạo file `.env`

```bash
cp .env.example .env
nano .env
```

### Nội dung `.env`:

```env
# Redis
REDIS_URL=redis://localhost:6379

# Qdrant
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION=delegates

# MinIO (Storage)
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=icare
MINIO_SECURE=false

# Backend API
BACKEND_URL=http://localhost:8000
```

---

## 🔧 Bước 2: Build TensorRT Engines

> ⚠️ Phải build engine **trên Jetson** (không thể copy từ PC)

### YOLOv11n-face (Detection)
```bash
cd /path/to/icare_ai_edge

/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/yolov11n-face/yolov11n-face.onnx \
  --saveEngine=models/trt-engines/yolov11n-face/yolov11n-face.engine \
  --fp16 \
  --workspace=1024
```

### w600k_r50 (Recognition)
```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/w600k_r50/w600k_r50.onnx \
  --saveEngine=models/trt-engines/w600k_r50/w600k_r50.engine \
  --fp16 \
  --workspace=1024
```

### Build nvinfer Custom Parser
```bash
cd deepstream/nvinfer
./build_parser.sh
```

---

## 🐳 Bước 3: Khởi động Services

### Option A: Docker Compose (Recommended)

```bash
# Khởi động Qdrant + Redis
docker-compose up -d qdrant redis

# Kiểm tra
docker-compose ps
```

### Option B: Native Services

```bash
# Redis
redis-server &

# Qdrant
docker run -d -p 6333:6333 qdrant/qdrant:latest
```

---

## ▶️ Bước 4: Chạy Application

### Terminal 1: DeepStream Pipeline
```bash
cd /path/to/icare_ai_edge/deepstream
python3 stream_manager_nvinfer.py
```

**Output mong đợi:**
```
============================================================
   DeepStream nvinfer Stream Manager
   YOLOv11n-face Detection Pipeline
============================================================
✅ Loaded 3 cameras from API
✅ Pipeline built successfully
🚀 Pipeline started
```

### Terminal 2: AI Consumer
```bash
cd /path/to/icare_ai_edge/deepstream
python3 redis_consumer_nvinfer.py
```

**Output mong đợi:**
```
============================================================
   AI Consumer (nvinfer mode)
   Recognition only - faces pre-detected by DeepStream
============================================================
✅ Recognition model initialized!
✅ Redis connected
🧠 Consuming pre-detected faces...
```

### Terminal 3: FastAPI Main App (Optional)
```bash
cd /path/to/icare_ai_edge
python3 main.py
```

---

## 🔍 Bước 5: Verify hoạt động

### Kiểm tra Redis Queue
```bash
redis-cli LLEN icare:frames
redis-cli KEYS "cooldown:*"
```

### Kiểm tra Logs
```bash
# DeepStream logs
tail -f /var/log/deepstream.log

# Xem camera nào đang active
curl http://localhost:8001/status
```

### Monitor GPU
```bash
tegrastats
# hoặc
jtop
```

---

## ❌ Troubleshooting

| Lỗi | Nguyên nhân | Giải pháp |
|-----|-------------|-----------|
| `nvinfer engine not found` | Chưa build TensorRT | Chạy lại Bước 2 |
| `Redis connection refused` | Redis chưa chạy | `docker-compose up -d redis` |
| `RTSP connection failed` | Camera URL sai | Kiểm tra `cameras.json` |
| `No face detected` | Threshold quá cao | Giảm `pre-cluster-threshold` trong nvinfer config |

---

## 🔄 Restart Services

```bash
# Dừng tất cả
pkill -f stream_manager_nvinfer
pkill -f redis_consumer_nvinfer

# Khởi động lại
cd /path/to/icare_ai_edge/deepstream
python3 stream_manager_nvinfer.py &
python3 redis_consumer_nvinfer.py &
```

---

## 📊 Performance Tuning

| Setting | File | Recommended |
|---------|------|-------------|
| Batch size | `nvinfer/config_infer_primary_yolov11.txt` | = số cameras |
| Frame interval | `config.py` | 5 (6 FPS) |
| Recognition threshold | Environment | 0.5 |
| Cooldown | Environment | 60s |
