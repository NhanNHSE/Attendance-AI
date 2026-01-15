# 🚀 Hướng dẫn Khởi động iCare AI Edge

## Môi trường: Jetson AGX Xavier (JetPack 5.1.3)

---

## 📋 Bước 1: Clone và Pull code

```bash
# SSH vào Jetson
ssh user@jetson_ip

# Clone hoặc pull code mới
cd /path/to/icare_ai_edge
git pull origin dev_ds_2
```

---

## 🔧 Bước 2: Chuẩn bị Models

### Build TensorRT engines (chạy 1 lần)

```bash
# YOLOv11n-face (Detection)
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/yolov11n-face/yolov11n-face.onnx \
  --saveEngine=models/trt-engines/yolov11n-face/yolov11n-face.engine \
  --fp16

# w600k_r50 (Recognition)
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/w600k_r50/w600k_r50.onnx \
  --saveEngine=models/trt-engines/w600k_r50/w600k_r50.engine \
  --fp16
```

---

## 🐳 Bước 3: Build Docker Images

```bash
cd /path/to/icare_ai_edge

# Build tất cả images (lần đầu sẽ lâu ~10-15 phút)
docker-compose build
```

---

## ▶️ Bước 4: Khởi động Services

```bash
# Start tất cả containers
docker-compose up -d

# Kiểm tra containers đang chạy
docker ps
```

---

## 🎮 Bước 5: Chạy DeepStream (Thủ công)

### Terminal 1: DeepStream Pipeline
```bash
docker exec -it icare_deepstream python3 /app/deepstream/stream_manager_nvinfer.py
```

### Terminal 2: AI Consumer
```bash
docker exec -it icare_ai_consumer python3 /app/deepstream/redis_consumer_nvinfer.py
```

---

## 📺 Xem Video (VLC trên PC)

Mở VLC → Media → Network Stream:
```
rtsp://<jetson_ip>:8554/ds-output
```

---

## 🔍 Debug & Logs

```bash
# Vào shell container để debug
docker exec -it icare_deepstream /bin/bash
docker exec -it icare_ai_consumer /bin/bash

# Xem logs
docker logs icare_deepstream -f
docker logs icare_ai_consumer -f
docker logs icare_redis -f

# Kiểm tra Redis queue
docker exec icare_redis redis-cli LLEN icare:frames
```

---

## 🛑 Dừng hệ thống

```bash
# Dừng và xóa containers
docker-compose down

# Hoặc chỉ dừng (giữ containers)
docker-compose stop
```

---

## ⚙️ Cấu hình

### cameras.json
Sửa file `deepstream/cameras.json` với RTSP URLs camera của bạn:
```json
{
  "cameras": [
    {"id": 1, "rtsp_url": "rtsp://admin:pass@192.168.1.x:554/stream1", ...}
  ]
}
```

### Environment
Thay đổi trong `.env`:
- `RECOGNITION_THRESHOLD`: Ngưỡng nhận diện (0.5)
- `CHECKIN_COOLDOWN`: Cooldown giữa các lần check-in (60s)

---

## ❌ Troubleshooting

| Lỗi | Giải pháp |
|-----|-----------|
| `nvidia runtime not found` | `sudo apt install nvidia-docker2` |
| `Engine not found` | Build TensorRT engine (Bước 2) |
| `pyds not available` | Parser sẽ tự build trong Docker |
| `nvinfer config error` | Kiểm tra file config trong `deepstream/nvinfer/` |
| Container exit ngay | Xem logs: `docker logs <container_name>` |
