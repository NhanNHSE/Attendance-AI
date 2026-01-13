# 🎥 DeepStream Module

Module xử lý multi-camera streaming với NVIDIA DeepStream SDK.

## 📁 Cấu Trúc

```
deepstream/
├── Dockerfile.deepstream    # Docker image
├── config.py                # Configuration
├── stream_manager.py        # ⭐ Main stream manager
├── redis_consumer.py        # Frame consumer
├── test_stream.py           # Testing utilities
├── requirements.txt         # Dependencies
└── scripts/                 # Helper scripts
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    DeepStream Container                      │
│                                                              │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐           │
│  │Camera 1 │ │Camera 2 │ │Camera 3 │ │Camera 4 │ ... (5)   │
│  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘           │
│       │           │           │           │                 │
│       └───────────┴───────────┴───────────┘                 │
│                       │                                      │
│               ┌───────▼───────┐                             │
│               │  GStreamer    │                             │
│               │  Pipelines    │                             │
│               │  (NVDEC)      │                             │
│               └───────┬───────┘                             │
│                       │                                      │
│               ┌───────▼───────┐                             │
│               │ InternalQueue │                             │
│               │ (thread-safe) │                             │
│               └───────┬───────┘                             │
│                       │                                      │
│               ┌───────▼───────┐                             │
│               │Redis Publisher│                             │
│               │  (N threads)  │                             │
│               └───────┬───────┘                             │
└───────────────────────┼─────────────────────────────────────┘
                        │
                ┌───────▼───────┐
                │  Redis Queue  │
                │ (icare:frames)│
                └───────────────┘
```

---

## ⚙️ Configuration (`config.py`)

```python
# Redis
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = int(os.getenv('REDIS_PORT', 6379))
REDIS_QUEUE_KEY = os.getenv('REDIS_QUEUE_KEY', 'icare:frames')

# API
API_BASE_URL = os.getenv('API_BASE_URL', 'http://localhost:8000')

# Stream Processing
FRAME_INTERVAL = int(os.getenv('FRAME_INTERVAL', 5))    # Sample 1/5 frames
JPEG_QUALITY = int(os.getenv('JPEG_QUALITY', 85))        # JPEG compression
MAX_QUEUE_SIZE = int(os.getenv('MAX_QUEUE_SIZE', 100))   # Internal queue

# Video
STREAM_WIDTH = int(os.getenv('STREAM_WIDTH', 1280))
STREAM_HEIGHT = int(os.getenv('STREAM_HEIGHT', 720))
RTSP_LATENCY = int(os.getenv('RTSP_LATENCY', 200))       # ms
DROP_FRAMES = os.getenv('DROP_FRAMES', 'true').lower() == 'true'

# Publishers
NUM_PUBLISHERS = int(os.getenv('NUM_PUBLISHERS', 2))
```

---

## 🎬 Stream Manager (`stream_manager.py`)

### Data Classes

```python
@dataclass
class CameraConfig:
    id: int
    name: str
    rtsp_url: str
    meeting_id: int
    is_active: bool = True

@dataclass
class FrameData:
    camera_id: int
    meeting_id: int
    frame_bytes: bytes  # JPEG encoded
    timestamp: float
    frame_number: int = 0
```

### GStreamer Pipeline

```python
class GStreamerPipeline:
    def _build_pipeline(self) -> Gst.Pipeline:
        """
        GStreamer pipeline với NVIDIA hardware decoding.
        
        Pipeline:
            rtspsrc (RTSP source)
            → rtph264depay (RTP depayloader)
            → h264parse (H.264 parser)
            → nvv4l2decoder (NVDEC hardware decoder)
            → nvvidconv (NVIDIA video converter)
            → videoconvert (Color space conversion)
            → appsink (Frame output)
        """
        pipeline_str = f"""
            rtspsrc location="{self.camera.rtsp_url}" 
                    latency={RTSP_LATENCY} 
                    protocols=tcp !
            rtph264depay !
            h264parse !
            nvv4l2decoder enable-max-performance=true !
            nvvidconv !
            video/x-raw,format=BGRx,width={STREAM_WIDTH},height={STREAM_HEIGHT} !
            videoconvert !
            video/x-raw,format=BGR !
            appsink name=sink_{self.camera.id} 
                    emit-signals=true 
                    max-buffers=2 
                    drop=true
                    sync=false
        """
        return Gst.parse_launch(pipeline_str)
```

### Frame Callback

```python
def _on_new_sample(self, sink) -> Gst.FlowReturn:
    """Callback khi có frame mới."""
    sample = sink.emit("pull-sample")
    self.frame_count += 1
    
    # Frame sampling: chỉ lấy 1/N frames
    if self.frame_count % FRAME_INTERVAL != 0:
        return Gst.FlowReturn.OK
    
    # Extract frame
    buf = sample.get_buffer()
    frame = np.ndarray((height, width, 3), dtype=np.uint8, buffer=map_info.data)
    
    # Encode JPEG
    _, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    
    # Push to internal queue
    frame_data = FrameData(
        camera_id=self.camera.id,
        meeting_id=self.camera.meeting_id,
        frame_bytes=encoded.tobytes(),
        timestamp=time.time()
    )
    internal_queue.put(frame_data)
    
    return Gst.FlowReturn.OK
```

### Redis Publisher

```python
class RedisPublisher(threading.Thread):
    """Thread đẩy frames vào Redis queue."""
    
    def run(self):
        while self.running:
            frame_data = internal_queue.get(timeout=1.0)
            if frame_data:
                self._publish_frame(frame_data)
    
    def _publish_frame(self, frame_data: FrameData):
        payload = {
            "camera_id": frame_data.camera_id,
            "meeting_id": frame_data.meeting_id,
            "timestamp": frame_data.timestamp,
            "frame_b64": base64.b64encode(frame_data.frame_bytes).decode('utf-8')
        }
        self._redis.lpush(REDIS_QUEUE_KEY, json.dumps(payload))
```

### Main Application

```python
class StreamManagerApp:
    def run(self):
        # 1. Connect to Redis
        # 2. Load cameras from API
        # 3. Start Redis publishers (N threads)
        # 4. Start camera pipelines
        # 5. Run GLib main loop
        # 6. Print stats every 30s
```

---

## 🐳 Docker Configuration

### Dockerfile.deepstream

```dockerfile
FROM nvcr.io/nvidia/deepstream:6.3-triton-multiarch

# Install Python dependencies
RUN pip install redis opencv-python numpy requests

WORKDIR /app
COPY . .

CMD ["python3", "stream_manager.py"]
```

### Docker Compose Service

```yaml
deepstream:
  build:
    context: .
    dockerfile: deepstream/Dockerfile.deepstream
  container_name: attendance_deepstream
  privileged: true
  runtime: nvidia
  environment:
    REDIS_HOST: redis
    REDIS_PORT: 6379
    REDIS_QUEUE_KEY: icare:frames
    API_BASE_URL: http://web:8000
    FRAME_INTERVAL: 5
    JPEG_QUALITY: 85
    STREAM_WIDTH: 1280
    STREAM_HEIGHT: 720
    NUM_PUBLISHERS: 2
  devices:
    - /dev/nvhost-gpu
    - /dev/nvhost-ctrl
    - /dev/nvhost-nvdec
    - /dev/nvhost-nvenc
```

---

## 📊 Redis Queue Format

```json
{
    "camera_id": 1,
    "meeting_id": 1,
    "timestamp": 1704067200.123,
    "frame_b64": "/9j/4AAQ..."  // Base64 JPEG
}
```

---

## 📈 Performance

| Setting | Recommended | Notes |
|---------|-------------|-------|
| FRAME_INTERVAL | 5 | 1 frame / 5 = ~6 FPS |
| JPEG_QUALITY | 85 | Balance quality/size |
| MAX_QUEUE_SIZE | 100 | Internal buffer |
| NUM_PUBLISHERS | 2 | Redis publishers |
| DROP_FRAMES | true | Drop if buffer full |
