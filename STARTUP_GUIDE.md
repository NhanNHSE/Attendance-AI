# 🚀 Hướng dẫn Khởi động iCare AI Edge

## Môi trường: Jetson AGX Xavier (JetPack 5.1.3)

---

## 📋 Bước 1: Clone và Pull code

```bash
ssh user@jetson_ip
cd /path/to/icare_ai_edge
git pull origin dev_ds_2
```

---

## 🔧 Bước 2: Build DeepStream-Yolo Parser

```bash
# Clone và build (chỉ 1 lần)
cd ~
git clone https://github.com/marcoslucianops/DeepStream-Yolo.git
cd DeepStream-Yolo
export CUDA_VER=11.4
make -C nvdsinfer_custom_impl_Yolo

# Copy vào project
mkdir -p /path/to/icare_ai_edge/deepstream/nvinfer/nvdsinfer_custom_impl_Yolo
cp nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so \
   /path/to/icare_ai_edge/deepstream/nvinfer/nvdsinfer_custom_impl_Yolo/
```

---

## 🔧 Bước 3: Build TensorRT Engines

```bash
cd /path/to/icare_ai_edge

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

## 🐳 Bước 4: Build & Start Docker

```bash
cd /path/to/icare_ai_edge
docker-compose build
docker-compose up -d
docker ps  # Verify containers
```

**Lưu ý**: Qdrant sử dụng container cũ `insightface-rest-qdrant-1` (nếu đã có).

---

## 🎮 Bước 5: Chạy DeepStream (Thủ công)

### Terminal 1: DeepStream Pipeline
```bash
docker exec -it icare_deepstream /bin/bash
python3 /app/deepstream/stream_manager_nvinfer.py
```

### Terminal 2: AI Consumer
```bash
docker exec -it icare_ai_consumer /bin/bash
python3 /app/deepstream/redis_consumer_nvinfer.py
```

---

## 📺 Xem Video

VLC → Media → Network Stream:
```
rtsp://<jetson_ip>:8554/ds-output
```

---

## 🔍 Debug

```bash
docker logs icare_deepstream -f
docker logs icare_ai_consumer -f
docker exec icare_redis redis-cli LLEN icare:frames
```

---

## 🛑 Dừng

```bash
docker-compose down
```
