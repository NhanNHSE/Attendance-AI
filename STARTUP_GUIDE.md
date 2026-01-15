# 🚀 Hướng dẫn Khởi động iCare AI Edge

## 🐳 Docker Deployment (Khuyến nghị)

### Bước 1: Build Docker Image (trên Jetson)

```bash
cd /path/to/icare_ai_edge

# Build image
docker-compose build
```

### Bước 2: Chuẩn bị Models

Copy TensorRT engines vào thư mục `models/trt-engines/`:
```
models/
├── onnx/
│   └── yolov11n-face/yolov11n-face.onnx
│   └── w600k_r50/w600k_r50.onnx
└── trt-engines/
    └── yolov11n-face/yolov11n-face.engine  # Build trên Jetson
    └── w600k_r50/w600k_r50.engine          # Build trên Jetson
```

### Bước 3: Chạy toàn bộ hệ thống

```bash
# Start tất cả services
docker-compose up -d

# Xem logs
docker-compose logs -f

# Dừng
docker-compose down
```

---

## 📺 Xem Video (VLC trên PC)

```
rtsp://<jetson_ip>:8554/ds-output
```

---

## 🔍 Kiểm tra trạng thái

```bash
# Xem containers
docker ps

# Xem logs từng service
docker logs icare_deepstream -f
docker logs icare_ai_consumer -f
docker logs icare_rtsp_server -f

# Kiểm tra Redis queue
docker exec icare_redis redis-cli LLEN icare:frames
```

---

## ⚙️ Cấu hình

### cameras.json
Sửa `deepstream/cameras.json` với RTSP URLs của bạn.

### Environment Variables
Thay đổi trong `docker-compose.deepstream.yml`:
- `RECOGNITION_THRESHOLD`: Ngưỡng nhận diện (0.5)
- `CHECKIN_COOLDOWN`: Thời gian cooldown (60s)

---

## 🔧 Build TensorRT Engines

```bash
# Chạy container để build engines
docker run --rm --runtime nvidia -v $(pwd)/models:/models \
  nvcr.io/nvidia/deepstream-l4t:6.3-samples \
  /usr/src/tensorrt/bin/trtexec \
    --onnx=/models/onnx/yolov11n-face/yolov11n-face.onnx \
    --saveEngine=/models/trt-engines/yolov11n-face/yolov11n-face.engine \
    --fp16
```

---

## ❌ Troubleshooting

| Lỗi | Giải pháp |
|-----|-----------|
| `nvidia runtime not found` | Cài nvidia-docker2 |
| `Permission denied` | `sudo chmod 666 /var/run/docker.sock` |
| `Engine not found` | Build TensorRT engine trước |
| `RTSP không hiển thị` | Kiểm tra port 8554 và ffmpeg |
