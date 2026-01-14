# 🎥 DeepStream Module (nvinfer mode)

Module xử lý multi-camera streaming với NVIDIA DeepStream SDK + nvinfer face detection.

## 📁 Cấu Trúc

```
deepstream/
├── stream_manager_nvinfer.py  # ⭐ Main: RTSP → nvinfer detection → Redis
├── redis_consumer_nvinfer.py  # AI Consumer: Recognition only
├── config.py                  # Configuration
├── cameras.json               # Fallback camera config
├── nvinfer/
│   ├── config_infer_primary_yolov11.txt  # nvinfer config
│   ├── labels.txt
│   └── build_parser.sh        # Build custom parser
├── Dockerfile.deepstream
├── requirements.txt
├── scripts/
└── test_stream.py
```

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                   DeepStream Pipeline (stream_manager_nvinfer) │
│                                                                │
│  [Camera 1]─┐                                                 │
│  [Camera 2]─┼→ [nvstreammux] → [nvinfer] → [probe] → [Redis] │
│  [Camera 3]─┘   (batching)    (YOLOv11n)   (crop)    Queue    │
│                                                                │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────┐
│                AI Consumer (redis_consumer_nvinfer)            │
│                                                                │
│  [Redis Queue] → [Recognition] → [Qdrant Search] → [Check-in] │
│  (pre_detected)   (w600k_r50)    (similarity)      (DB Log)    │
└────────────────────────────────────────────────────────────────┘
```

### Flow
1. **DeepStream** decode RTSP + chạy **nvinfer** (YOLOv11n-face TensorRT)
2. **Probe** extract face crops (112x112) và push vào Redis với `pre_detected: True`
3. **AI Consumer** chỉ chạy **recognition** (w600k_r50), search Qdrant, ghi attendance log

---

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `REDIS_HOST` | `redis` | Redis server |
| `REDIS_PORT` | `6379` | Redis port |
| `REDIS_QUEUE_KEY` | `icare:frames` | Queue key |
| `API_BASE_URL` | `http://web:8000` | API for camera fetch |
| `FRAME_INTERVAL` | `5` | Process 1/N frames |
| `STREAM_WIDTH` | `1280` | Video width |
| `STREAM_HEIGHT` | `720` | Video height |
| `NUM_PUBLISHERS` | `2` | Redis publisher threads |
| `RECOGNITION_THRESHOLD` | `0.5` | Qdrant similarity threshold |
| `CHECKIN_COOLDOWN` | `60.0` | Seconds between check-ins |
| `INFERENCE_BACKEND` | `onnx` | `onnx` or `trt` |

### nvinfer Config (`nvinfer/config_infer_primary_yolov11.txt`)

```ini
# Key settings
model-engine-file=../../models/trt-engines/yolov11n-face/yolov11n-face.engine
batch-size=5                    # Match number of cameras
network-mode=2                  # FP16
pre-cluster-threshold=0.5       # Detection confidence
```

### Camera Config (`cameras.json`)

```json
{
  "cameras": [
    {
      "id": 1,
      "name": "Camera Phòng họp",
      "rtsp_url": "rtsp://admin:password@192.168.1.10:554/stream1",
      "meeting_id": 1,
      "is_active": true
    }
  ]
}
```

---

## 🚀 Quick Start

### Prerequisites
1. Build TensorRT engine cho YOLOv11n-face:
   ```bash
   # Từ ONNX model
   /usr/src/tensorrt/bin/trtexec \
     --onnx=models/onnx/yolov11n-face/yolov11n-face.onnx \
     --saveEngine=models/trt-engines/yolov11n-face/yolov11n-face.engine \
     --fp16
   ```

2. Build custom parser (DeepStream-Yolo):
   ```bash
   cd nvinfer
   ./build_parser.sh
   ```

### Run

**Option 1: Standalone**
```bash
# Terminal 1: DeepStream pipeline
python stream_manager_nvinfer.py

# Terminal 2: AI Consumer
python redis_consumer_nvinfer.py
```

**Option 2: Docker Compose**
```bash
docker-compose up deepstream ai-consumer
```

---

## 📊 Redis Queue Format

```json
{
  "camera_id": 1,
  "meeting_id": 1,
  "bbox": [100, 50, 200, 150],
  "confidence": 0.92,
  "timestamp": 1704067200.123,
  "face_b64": "/9j/4AAQ...",
  "pre_detected": true
}
```

| Field | Description |
|-------|-------------|
| `pre_detected` | `true` = face đã được detect bởi nvinfer |
| `face_b64` | Base64 JPEG face crop (112x112) |
| `confidence` | Detection confidence từ nvinfer |

---

## 📈 Performance (Jetson AGX Xavier)

| Metric | Value |
|--------|-------|
| Cameras | 5 streams |
| Detection FPS | ~25-30 FPS/stream |
| Recognition latency | ~15-20ms/face |
| GPU Memory | ~2-3 GB |

---

## 🐛 Troubleshooting

### Common Issues

1. **nvinfer engine not found**
   ```
   ERROR: Failed to create nvinfer plugin
   ```
   → Build TensorRT engine trước khi chạy

2. **Custom parser error**
   ```
   ERROR: libnvdsinfer_custom_impl_Yolo.so not found
   ```
   → Chạy `./nvinfer/build_parser.sh`

3. **RTSP connection failed**
   → Kiểm tra camera URL và network connectivity
