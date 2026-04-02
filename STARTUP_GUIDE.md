# iCare AI Edge - Startup Guide

## Environment: Jetson AGX Xavier (JetPack 5.1.3)

## Step 0: Initial System Setup (Fresh Device)

Before cloning the code, ensure your Jetson is ready.

### 1. Maximize Performance
```bash
# Set power mode to MAXN (maximum performance)
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 2. Install Docker Compose
JetPack usually comes with Docker, but not Docker Compose.
```bash
# Install Docker Compose dependencies
sudo apt-get update
sudo apt-get install -y libffi-dev python3-pip curl

# Install Docker Compose binary
sudo curl -L "https://github.com/docker/compose/releases/download/v2.24.1/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

# Add user to docker group (fixes permission denied)
sudo usermod -aG docker $USER
newgrp docker
```

### 3. Verify Nvidia Runtime
Ensure Docker can access the GPU.
```bash
# Check nvidia-container-runtime
sudo systemctl restart docker
docker run --rm --runtime nvidia --network host nvcr.io/nvidia/l4t-base:r35.4.1 nvcc --version
```
*Expected output: Cuda compilation tools, release 11.4...*

---

## Step 1: Clone and Pull Code

```bash
ssh user@jetson_ip
cd /path/to/icare_ai_edge
git pull origin dev_ds_2
```

---

## Step 2: Build DeepStream-Yolo Parser

```bash
# Clone and build (one-time setup)
cd ~
git clone https://github.com/marcoslucianops/DeepStream-Yolo.git
cd DeepStream-Yolo
export CUDA_VER=11.4
make -C nvdsinfer_custom_impl_Yolo

# Copy to project
mkdir -p /path/to/icare_ai_edge/deepstream/nvinfer/nvdsinfer_custom_impl_Yolo
cp nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so \
   /path/to/icare_ai_edge/deepstream/nvinfer/nvdsinfer_custom_impl_Yolo/
```

---

## Step 3: Build TensorRT Engines

```bash
cd /path/to/icare_ai_edge

# YOLOv11n-face (batch-size=4 for 4 cameras)
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/yolov11n-face/yolov11n-face.onnx \
  --saveEngine=models/onnx/yolov11n-face/yolov11n-face.onnx_b4_gpu0_fp16.engine \
  --fp16 \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:8x3x640x640

# w600k_r50 (Recognition model)
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/onnx/w600k_r50/w600k_r50.onnx \
  --saveEngine=models/trt-engines/w600k_r50/w600k_r50.engine \
  --fp16
```

---

## Step 4: Build & Start Docker

```bash
cd /path/to/icare_ai_edge

# Build images
docker-compose build

# Start infrastructure (Redis, Qdrant, RTSP Server)
docker-compose up -d

# Verify containers
docker ps
```

**Running containers:**
- `icare_redis` - Redis message queue
- `icare_qdrant` - Vector database
- `icare_rtsp_server` - RTSP output server
- `icare_deepstream` - DeepStream pipeline (waiting)
- `icare_ai_consumer` - AI recognition (waiting)

---

## Step 5: Run DeepStream (Manual)

### Terminal 1: DeepStream Pipeline (with nvtracker)
```bash
docker exec -it icare_deepstream /bin/bash
python3 /app/deepstream/stream_manager_nvinfer.py
```

**Expected output:**
```
============================================================
   DeepStream nvinfer Stream Manager
   YOLOv11n-face Detection + nvtracker Pipeline
============================================================

+--------------------------------------------------------------+
|                 iCare DeepStream Configuration               |
+--------------------------------------------------------------+
| Redis:      redis:6379 (queue: icare:frames)
| Video:      1280x720 @ 200ms latency
| Batch:      4 cameras
| Tracking:   Update every 10.0s, stale after 60.0s
+--------------------------------------------------------------+

[OK] Loaded 4 cameras
[OK] nvtracker (NvDCF) added for multi-object tracking
[OK] Pipeline built with RTSP output: rtsp://localhost:8554/ds-output
[START] Pipeline started
[STATS] Probe: frames=4, objects=2, new=2, updated=0, skipped=0, queue=2, active_tracks=2
```

### Terminal 2: AI Consumer
```bash
docker exec -it icare_ai_consumer /bin/bash
python3 /app/deepstream/redis_consumer_nvinfer.py

python3 /app/deepstream/register_face.py --all /app/test_faces

python3 /app/deepstream/dashboard.py
http://192.168.1.43:8888

```

**Expected output:**
```
[START] Initializing recognition model (onnx)...
[OK] Recognition model initialized!
[OK] Redis connected
[AI] Consuming pre-detected faces...
[NEW] Track 1 from camera 1
[OK] Camera 1: uuid_12345 checked in!
```

---

## Step 6: View Video Output

VLC -> Media -> Network Stream:
```
rtsp://<jetson_ip>:8554/ds-output
```

You will see:
- Bounding boxes around detected faces
- Tracking IDs displayed on each face

---

## Monitoring

### Queue Status
```bash
# Check queue length
docker exec icare_redis redis-cli LLEN icare:frames

# Check active cooldowns
docker exec icare_redis redis-cli KEYS "cooldown:*" | wc -l
```

### Logs
```bash
# DeepStream logs
docker logs icare_deepstream -f

# AI Consumer logs  
docker logs icare_ai_consumer -f

# All logs
docker-compose logs -f
```

### Performance Metrics
In DeepStream logs, observe:
- `new=X` - New tracks (newly appeared persons)
- `updated=X` - Tracks updated (after 10 second interval)
- `skipped=X` - Tracks skipped (already cached)
- `active_tracks=X` - Total active tracks

---

## Configuration

### Camera Config (`deepstream/cameras.json`)
```json
{
  "cameras": [
    {
      "id": 1,
      "name": "Meeting Room Camera",
      "rtsp_url": "rtsp://admin:password@192.168.1.10:554/stream1",
      "meeting_id": 1,
      "is_active": true
    }
  ]
}
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `REDIS_HOST` | `redis` | Redis server hostname |
| `RECOGNITION_THRESHOLD` | `0.5` | Face matching threshold |
| `CHECKIN_COOLDOWN` | `60.0` | Seconds between check-ins |
| `INFERENCE_BACKEND` | `onnx` | Backend: `onnx` or `trt` |
| `DEBUG_MODE` | `false` | Enable verbose logging |
| `TRACK_UPDATE_INTERVAL` | `10.0` | Seconds between track updates |

---

## Stop Services

```bash
docker-compose down
```

---

## Troubleshooting

### nvtracker Not Working
```bash
# Check tracker library exists
docker exec icare_deepstream ls -la /opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so
```

### Pipeline NvBufSurface Error
```bash
# Increase shared memory
docker-compose down
# In docker-compose.yml, increase shm_size: '4gb'
docker-compose up -d
```

### Queue Full
```bash
# Clear queue
docker exec icare_redis redis-cli DEL icare:frames

# Clear cooldown cache
docker exec icare_redis redis-cli KEYS "cooldown:*" | xargs docker exec -i icare_redis redis-cli DEL
```

### View Detailed Errors
Enable debug mode for verbose logging:
```bash
docker exec -it icare_deepstream bash -c "DEBUG_MODE=true python3 /app/deepstream/stream_manager_nvinfer.py"
```

Error logs include:
- Error type and message
- Full stack trace
- Context information (camera_id, track_id, etc.)
