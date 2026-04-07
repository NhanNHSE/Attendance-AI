# iCare AI Edge - Startup Guide

## Environment: Jetson AGX Xavier (JetPack 5.1.3)

---

## Step 0: Initial System Setup (Fresh Device)

### 1. Maximize Performance
```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 2. Install Docker Compose
```bash
sudo apt-get update
sudo apt-get install -y libffi-dev python3-pip curl

sudo curl -L "https://github.com/docker/compose/releases/download/v2.24.1/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

sudo usermod -aG docker $USER
newgrp docker
```

### 3. Verify Nvidia Runtime
```bash
sudo systemctl restart docker
docker run --rm --runtime nvidia --network host nvcr.io/nvidia/l4t-base:r35.4.1 nvcc --version
```

---

## Step 1: Clone Code

```bash
ssh user@<jetson_ip>
cd /path/to/icare_ai_edge
git pull origin dev_ds_3
```

---

## Step 2: Build DeepStream-Yolo Parser (one-time)

```bash
cd ~
git clone https://github.com/marcoslucianops/DeepStream-Yolo.git
cd DeepStream-Yolo
export CUDA_VER=11.4
make -C nvdsinfer_custom_impl_Yolo

mkdir -p /path/to/icare_ai_edge/deepstream/nvinfer/nvdsinfer_custom_impl_Yolo
cp nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so \
   /path/to/icare_ai_edge/deepstream/nvinfer/nvdsinfer_custom_impl_Yolo/
```

---

## Step 3: Build TensorRT Engines (one-time)

```bash
cd /path/to/icare_ai_edge

# YOLOv11n-face Detection (batch-size phải >= số camera)
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/yolov11n-face/yolov11n-face.onnx \
  --saveEngine=models/onnx/yolov11n-face/yolov11n-face.onnx_b4_gpu0_fp16.engine \
  --fp16 \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:8x3x640x640

# w600k_r50 Recognition
# Step 3a: Nhúng L2 normalization vào ONNX (chỉ cần chạy 1 lần)
pip install onnx onnx-graphsurgeon
python3 scripts/onnx_add_norm.py \
  --input models/onnx/w600k_r50/w600k_r50.onnx \
  --output models/onnx/w600k_r50/w600k_r50_norm.onnx

# Step 3b: Build TRT engine từ ONNX đã có L2 norm
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/w600k_r50/w600k_r50_norm.onnx \
  --saveEngine=models/trt-engines/w600k_r50/w600k_r50.engine \
  --fp16 \
  --minShapes=input.1:1x3x112x112 \
  --optShapes=input.1:4x3x112x112 \
  --maxShapes=input.1:8x3x112x112

```

> ⚠️ Khi thêm camera vượt batch-size, cần build lại engine với batch-size mới.

---

## Step 4: Build & Start Docker

```bash
cd /path/to/icare_ai_edge

docker-compose build
docker-compose up -d
docker ps
```

**Containers sau khi start:**
| Container | Vai trò | Port |
|-----------|---------|------|
| `icare_redis` | Redis message queue + pubsub | 6379 |
| `icare_deepstream` | Pipeline + Consumer + Dashboard | 8554 (RTSP), 8888 (Web) |
| `icare_ai_consumer` | Register face + các tác vụ khác | - |

> Qdrant Vector DB chạy ngoài Docker tại `http://192.168.1.40:6333`

---

## Step 5: Đăng ký khuôn mặt

Chuẩn bị thư mục ảnh — mỗi folder con = 1 người:
```
test_faces/
├── NhanNH/
│   ├── img1.jpg
│   └── img2.jpg
├── Son/
│   └── img1.jpg
└── DatPQ/
    └── img1.jpg
```

```bash
# Đăng ký tất cả (mỗi người = 1 vector trung bình)
docker exec -it icare_ai_consumer python3 /app/deepstream/register_face.py --all /app/test_faces

# Đăng ký 1 người
docker exec -it icare_ai_consumer python3 /app/deepstream/register_face.py --person /app/test_faces/NhanNH

# Xem danh sách đã đăng ký
docker exec -it icare_ai_consumer python3 /app/deepstream/register_face.py --list

# Kiểm tra 1 người
docker exec -it icare_ai_consumer python3 /app/deepstream/register_face.py --check /app/test_faces/NhanNH

# Kiểm tra tất cả
docker exec -it icare_ai_consumer python3 /app/deepstream/register_face.py --check /app/test_faces

# Xoá collection và đăng ký lại
docker exec icare_ai_consumer python3 -c "
from qdrant_client import QdrantClient
c = QdrantClient(url='http://192.168.1.40:6333')
c.delete_collection('face-2')
print('Deleted face-2')
"

```

### Kiểm tra chất lượng ảnh (cosine similarity)

Trước khi đăng ký, nên kiểm tra cosine similarity giữa các ảnh của cùng 1 người:

```bash
# Kiểm tra 1 người
docker exec -it icare_ai_consumer python3 /app/deepstream/register_face.py --check /app/test_faces/NhanNH

# Kiểm tra tất cả
docker exec -it icare_ai_consumer python3 /app/deepstream/register_face.py --check /app/test_faces
```

Output mẫu:
```
  👤 NhanNH: checking 3 images...

  Pairwise Cosine Similarity:
                                 img1.jpg     img2.jpg     img3.jpg
                      img1.jpg      ---        0.812        0.756
                      img2.jpg     0.812        ---         0.834
                      img3.jpg     0.756       0.834         ---

  📊 Summary:
     Average similarity: 0.801
     Min: 0.756 | Max: 0.834
  ✅ Good — averaging will work well
```

| Score | Đánh giá |
|-------|---------|
| ≥ 0.6 | ✅ Tốt — trung bình vector đáng tin cậy |
| 0.4–0.6 | ⚠️ Cần thêm ảnh hoặc ảnh rõ hơn |
| < 0.4 | ❌ Ảnh quá khác nhau, loại bỏ ảnh outlier |

---

## Step 6: Chạy Pipeline (3 terminals trong icare_deepstream)

### Terminal 1: DeepStream Pipeline
```bash
docker exec -it icare_deepstream python3 /app/deepstream/stream_manager_nvinfer.py
```

Đợi thấy log:
```
[OK] sgie (w600k_r50) added for face recognition
[OK] Pipeline built with RTSP output: rtsp://localhost:8554/ds-output
[PIPELINE] ✓ State changed to PLAYING
```

### Terminal 2: Consumer (sau khi pipeline đã PLAYING)
```bash
docker exec -it icare_deepstream python3 /app/deepstream/redis_consumer_nvinfer.py
```

Đợi thấy log:
```
[OK] Redis connected
[AI] Consuming pre-computed embeddings...
```

### Terminal 3: Dashboard (sau khi pipeline đã PLAYING)
```bash
docker exec -it icare_deepstream python3 /app/deepstream/dashboard.py \
  --rtsp rtsp://localhost:8554/ds-output
```

> ⚠️ **Thứ tự quan trọng:** Pipeline → Consumer → Dashboard
> ⚠️ **All 3 chạy trong `icare_deepstream`** — RTSP dùng `localhost` vì cùng container.

---

## Step 7: Xem kết quả

### Web Dashboard (khuyên dùng)
Mở browser: `http://192.168.1.43:8888`
- Bên trái: Video 2×2 grid với bbox + tracking IDs (từ DeepStream OSD)
- Bên phải: Danh sách điểm danh real-time

### VLC (backup)
VLC → Media → Network Stream:
```
rtsp://192.168.1.43:8554/ds-output
```

---

## Quản lý Camera

### Thêm/sửa/xoá camera
1. Sửa file `deepstream/cameras.json`:
```json
{
    "cameras": [
        {
            "id": 1,
            "name": "Camera 1",
            "rtsp_url": "rtsp://admin:admin@192.168.1.15:554/unicaststream/1",
            "meeting_id": 1,
            "is_active": true
        }
    ]
}
```

2. Cập nhật `batch-size` trong `deepstream/nvinfer/config_infer_primary_yolov11.txt` (phải >= số camera active).

3. Nếu batch-size vượt engine hiện tại → build lại TensorRT engine (Step 3).

4. Restart pipeline (Ctrl+C → chạy lại).

> 💡 Không cần rebuild container. Code được mount volume nên chỉ cần `git pull` + restart.

---

## Monitoring

### Queue Status
```bash
docker exec icare_redis redis-cli LLEN icare:frames
docker exec icare_redis redis-cli KEYS "cooldown:*" | wc -l
```

### Logs
```bash
docker logs icare_deepstream -f     # DeepStream
docker logs icare_ai_consumer -f    # AI Consumer
docker-compose logs -f              # All
```

### Performance Metrics (trong DeepStream logs)
- `new=X` — Track mới xuất hiện
- `updated=X` — Track cập nhật (sau mỗi 10s)
- `skipped=X` — Track đã cached, bỏ qua
- `active_tracks=X` — Tổng track đang active

---

## Environment Variables

| Variable | Container | Default | Mô tả |
|----------|-----------|---------|-------|
| `REDIS_HOST` | cả hai | `redis` | Redis server |
| `STREAM_WIDTH` | deepstream | `1280` | Chiều rộng muxer |
| `STREAM_HEIGHT` | deepstream | `720` | Chiều cao muxer |
| `NUM_PUBLISHERS` | deepstream | `2` | Số thread publish Redis |
| `RECOGNITION_THRESHOLD` | ai-consumer | `0.4` | Ngưỡng similarity Qdrant |
| `CHECKIN_COOLDOWN` | ai-consumer | `60.0` | Giây giữa các lần check-in |
| `INFERENCE_BACKEND` | ai-consumer | `trt` | Backend: `onnx` hoặc `trt` |
| `QDRANT_URL` | ai-consumer | `http://192.168.1.40:6333` | URL Qdrant server |

---

## Stop Services

```bash
# Ctrl+C trên các terminal đang chạy pipeline/consumer/dashboard
# Sau đó:
docker-compose down
```

---

## Troubleshooting

### Pipeline crash / NvBufSurface Error
```bash
# Tăng shared memory
# Sửa docker-compose.yml: shm_size: '4gb'
docker-compose down && docker-compose up -d
```

### Queue quá tải
```bash
docker exec icare_redis redis-cli DEL icare:frames
docker exec icare_redis redis-cli KEYS "cooldown:*" | xargs docker exec -i icare_redis redis-cli DEL
```

### Dashboard không kết nối RTSP
- Đảm bảo pipeline đã PLAYING trước khi start Dashboard
- Thử kill rồi chạy lại: `docker exec icare_ai_consumer pkill -f dashboard.py`
- Thử đổi RTSP URL: `--rtsp rtsp://deepstream:8554/ds-output`

### nvtracker warnings
Các log `Unknown param found` từ nvtracker là warning bình thường, không ảnh hưởng hoạt động.

### Debug mode
```bash
docker exec -it icare_deepstream bash -c "DEBUG_MODE=true python3 /app/deepstream/stream_manager_nvinfer.py"
```
