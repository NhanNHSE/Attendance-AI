# 🚀 Hướng dẫn Khởi động iCare AI Edge

## Demo Mode (Không cần Database)

---

## 📋 Prerequisites

- Jetson AGX Xavier (JetPack 5.1.3)
- 4 cameras RTSP
- Redis + Qdrant (docker)

---

## ⚙️ Bước 1: Cấu hình

### `.env`
```env
REDIS_URL=redis://localhost:6379/0
QDRANT_URL=http://localhost:6333
RECOGNITION_THRESHOLD=0.5
CHECKIN_COOLDOWN=60.0
```

### `cameras.json`
Đã config 4 cameras. Sửa username/password nếu cần.

---

## 🔧 Bước 2: Build TensorRT

```bash
# YOLOv11n-face
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/yolov11n-face/yolov11n-face.onnx \
  --saveEngine=models/trt-engines/yolov11n-face/yolov11n-face.engine \
  --fp16

# w600k_r50
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/w600k_r50/w600k_r50.onnx \
  --saveEngine=models/trt-engines/w600k_r50/w600k_r50.engine \
  --fp16
```

---

## 🐳 Bước 3: Khởi động Services

```bash
docker run -d -p 6333:6333 qdrant/qdrant:latest
docker run -d -p 6379:6379 redis:alpine
```

---

## ▶️ Bước 4: Chạy Demo

```bash
# Terminal 1: RTSP Server (xem video qua VLC)
cd deepstream
python3 rtsp_server.py

# Terminal 2: DeepStream Pipeline
cd deepstream
python3 stream_manager_nvinfer.py

# Terminal 3: AI Consumer
cd deepstream
python3 redis_consumer_nvinfer.py
```

---

## 📺 Xem Video

Mở **VLC** trên PC → Media → Open Network Stream:
```
rtsp://<jetson_ip>:8554/ds-output
```

Bạn sẽ thấy video với **bounding boxes** xung quanh faces!

---

## 🔍 Verify

```bash
redis-cli LLEN icare:frames
redis-cli KEYS "cooldown:*"
```

---

## ❌ Troubleshooting

| Lỗi | Giải pháp |
|-----|-----------|
| Engine not found | Build TensorRT engine trước |
| Redis connection refused | `docker run -d -p 6379:6379 redis:alpine` |
| RTSP not working | Kiểm tra VLC URL và port 8554 |
| No faces detected | Giảm threshold trong nvinfer config |
