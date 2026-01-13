# 🧠 Core Module

Module chứa logic nghiệp vụ cốt lõi và các AI models của hệ thống iCare.

## 📁 Cấu Trúc

```
core/
├── __init__.py
├── config.py              # Configuration & Settings
├── clients.py             # External service clients
├── constants.py           # Constants
├── validators.py          # Pydantic validators
├── socket_manager.py      # Socket.IO manager
│
├── face_model.py          # ⭐ FaceAnalysis class
├── configs_model.py       # Model configurations
├── processing.py          # Image preprocessing
├── prepare_models.py      # Model preparation
│
├── model_zoo/             # AI Model Loaders
│   ├── getter.py          # Model factory
│   ├── face_detectors.py  # Detector classes
│   ├── face_processors.py # Processor classes
│   ├── detectors/         # Detection backends
│   └── exec_backends/     # Execution backends
│
├── converters/            # Model converters
│   └── ...
│
└── utils/                 # Utilities
    ├── helpers.py
    ├── image_provider.py
    └── fast_face_align.py
```

---

## ⚙️ Configuration (`config.py`)

### Settings Class

Quản lý tất cả cấu hình hệ thống từ environment variables:

```python
class Settings(BaseSettings):
    # Security
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    
    # Database
    DATABASE_URL: str  # async: postgresql+asyncpg://...
    SYNC_DATABASE_URL: str  # sync: postgresql://...
    
    # External Services
    REDIS_URL: str
    QDRANT_URL: str
    QDRANT_API_KEY: str
    MINIO_ENDPOINT: str
    MINIO_ACCESS_KEY: str
    MINIO_SECRET_KEY: str
    MINIO_BUCKET_NAME: str
    
    # Encryption
    DATA_ENCRYPTION_KEY: str
    
    # AI Models (nested)
    models: AIModels
    defaults: AIDefaults
```

### AIModels Class

Cấu hình AI models:

```python
class AIModels(BaseSettings):
    inference_backend: str = 'onnx'     # onnx | trt | triton
    det_name: str = 'yolov5l-face'      # Face detector
    rec_name: str = 'w600k_r50'         # Face recognizer
    max_size: List[int] = [640, 640]    # Input size
    ga_name: str = None                 # Gender/Age model
    mask_detector: str = None           # Mask detector
    rec_batch_size: int = 1             # Recognition batch
    det_batch_size: int = 1             # Detection batch
    force_fp16: bool = False            # Half precision
    triton_uri: str = None              # Triton server URL
    
    model_config = SettingsConfigDict(env_prefix='AI_MODELS_')
```

### AIDefaults Class

Cấu hình mặc định cho AI inference:

```python
class AIDefaults(BaseSettings):
    return_face_data: bool = False      # Return cropped face
    return_landmarks: bool = False      # Return 5-point landmarks
    extract_embedding: bool = True      # Extract face vector
    extract_ga: bool = False            # Extract gender/age
    detect_masks: bool = False          # Detect masks
    det_thresh: float = 0.6             # Detection threshold
    
    model_config = SettingsConfigDict(env_prefix='DEF_')
```

**Sử dụng:**
```python
from core.config import settings

# Access settings
db_url = settings.DATABASE_URL
det_model = settings.models.det_name
threshold = settings.defaults.det_thresh
```

---

## 🔌 Clients (`clients.py`)

Pre-configured clients cho external services:

```python
# Qdrant Vector Database
QDRANT_CLIENT = AsyncQdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
QDRANT_COLLECTION_NAME = 'face'

# MinIO Object Storage
MINIO_CLIENT = Minio(
    endpoint=MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False
)
MINIO_BUCKET_NAME = settings.MINIO_BUCKET_NAME
```

---

## 🎯 Face Model (`face_model.py`)

### Face Named Tuple

Cấu trúc dữ liệu khuôn mặt:

```python
Face = collections.namedtuple("Face", [
    'bbox',           # [x1, y1, x2, y2] bounding box
    'landmark',       # 5-point landmarks
    'det_score',      # Detection confidence
    'embedding',      # 512-dim vector
    'gender',         # 0: Female, 1: Male
    'age',            # Estimated age
    'embedding_norm', # L2 norm
    'normed_embedding', # Normalized embedding
    'face_data',      # Cropped face image
    'scale',          # Resize scale factor
    'num_det',        # Detection index
    'mask',           # Wearing mask or not
    'mask_probs'      # {mask: 0.9, no_mask: 0.1}
])
```

### Detector Class

Wrapper cho face detection model:

```python
class Detector:
    def __init__(self, det_name, max_size, backend_name, ...):
        self.retina = get_model(det_name, ...)
        self.retina.prepare(nms=0.35)
    
    def detect(self, data, threshold=0.3):
        bboxes, landmarks = self.retina.detect(data, threshold)
        boxes = [e[:, 0:4] for e in bboxes]
        probs = [e[:, 4] for e in bboxes]
        return boxes, probs, landmarks
```

### FaceAnalysis Class

Main class quản lý full pipeline:

```python
class FaceAnalysis:
    def __init__(
        self,
        det_name: str = 'retinaface_r50_v1',  # Detector model
        rec_name: str = 'arcface_r100_v1',     # Recognizer model
        ga_name: str = 'genderage_v1',         # Gender/Age model
        mask_detector: str = 'mask_detector',
        max_size: List[int] = [640, 640],
        max_rec_batch_size: int = 1,
        max_det_batch_size: int = 1,
        backend_name: str = 'trt',             # onnx | trt | triton
        force_fp16: bool = False,
        triton_uri: str = None,
        root_dir: str = './models'
    ):
        # Initialize detector
        self.det_model = Detector(...)
        
        # Initialize recognizer
        self.rec_model = get_model(rec_name, ...)
        
        # Optional: Gender/Age
        self.ga_model = get_model(ga_name, ...) if ga_name else None
        
        # Optional: Mask detector
        self.mask_model = get_model(mask_detector, ...) if mask_detector else None
```

#### `get()` Method

Phương thức chính để detect và embed faces:

```python
def get(self, images,
        extract_embedding: bool = True,
        extract_ga: bool = True,
        detect_masks: bool = True,
        return_face_data: bool = True,
        max_size: List[int] = None,
        threshold: float = 0.6,
        min_face_size: int = 0,
        mask_thresh: float = 0.89,
        limit_faces: int = 0
    ) -> List[List[dict]]:
    """
    Detect và embed faces từ danh sách images.
    
    Args:
        images: List[np.ndarray] - Danh sách ảnh BGR
        extract_embedding: Có extract vector không
        extract_ga: Có extract gender/age không
        detect_masks: Có detect khẩu trang không
        return_face_data: Có trả về ảnh crop không
        threshold: Ngưỡng detection
        min_face_size: Kích thước face tối thiểu (pixel)
        limit_faces: Số face tối đa mỗi ảnh (0 = unlimited)
    
    Returns:
        List[List[dict]] - Faces grouped by image
    """
```

**Flow:**
```
1. Resize images → max_size
2. Batch detection → boxes, probs, landmarks
3. For each detection:
   - Reproject coordinates to original size
   - Align & crop face (112x112)
4. Batch processing:
   - Extract embeddings (rec_model)
   - Extract gender/age (ga_model)
   - Detect masks (mask_model)
5. Return faces_by_img
```

#### `embed()` Method

Full embedding pipeline với serialization:

```python
def embed(self, images: Dict[str, list], ...):
    """
    Embed images và serialize kết quả.
    
    Returns:
        {
            "took": {...},
            "data": [
                {
                    "status": "ok",
                    "took_ms": 45.5,
                    "faces": [
                        {
                            "bbox": [100, 50, 200, 180],
                            "size": 100,
                            "prob": 0.98,
                            "vec": [...],  # 512-dim
                            "norm": 23.5,
                            "gender": 1,
                            "age": 35,
                            "mask": false,
                            "mask_probs": {"mask": 0.1, "no_mask": 0.9}
                        }
                    ]
                }
            ]
        }
    """
```

#### `process_faces()` Method

Xử lý đã crop faces:

```python
def process_faces(self, faces, extract_embedding=True, extract_ga=True,
                  return_face_data=False, detect_masks=True, mask_thresh=0.89):
    """
    Process đã aligned faces.
    Chạy embedding, gender/age, mask detection trong batch.
    """
    chunked_faces = to_chunks(faces, self.max_rec_batch_size)
    for chunk in chunked_faces:
        crops = [e['facedata'] for e in chunk]
        
        if extract_embedding:
            embeddings = self.rec_model.get_embedding(crops)
        
        if extract_ga and self.ga_model:
            ga = self.ga_model.get(crops)
        
        if detect_masks and self.mask_model:
            masks = self.mask_model.get(crops)
        
        # Normalize embeddings, assign to faces
        for i, crop in enumerate(crops):
            face['vec'] = embeddings[i] / norm(embeddings[i])
            yield face
```

#### `draw_faces()` Method

Vẽ bounding boxes lên ảnh (debug):

```python
def draw_faces(self, image, faces, draw_landmarks=True, 
               draw_scores=True, draw_sizes=True):
    """Vẽ boxes, landmarks, scores lên ảnh."""
    for face in faces:
        bbox = face["bbox"].astype(int)
        cv2.rectangle(image, pt1, pt2, color, 1)
        # Draw landmarks, scores, sizes...
    return image
```

---

## 🏭 Model Zoo (`model_zoo/`)

### Model Factory (`getter.py`)

```python
def get_model(name: str, backend_name: str, force_fp16: bool, 
              im_size: List[int], root_dir: str, download_model: bool,
              triton_uri: str, max_batch_size: int):
    """
    Factory function để load model.
    
    Supported models:
    - Detectors: retinaface_r50, retinaface_mnet, yolov5l-face, scrfd_*
    - Recognizers: arcface_*, w600k_r50, glint360k_r*
    - Others: genderage_v1, mask_detector
    
    Supported backends:
    - onnx: ONNX Runtime (CPU/GPU)
    - trt: TensorRT (GPU only)
    - triton: Triton Inference Server
    """
```

### Detection Backend

```python
# ONNX Backend
class DetectorONNX:
    def __init__(self, model_path, input_shape):
        self.ort_session = ort.InferenceSession(model_path, providers=[...])
    
    def detect(self, images, threshold):
        # Preprocess → Inference → Postprocess NMS
        return boxes, landmarks

# TensorRT Backend  
class DetectorTRT:
    def __init__(self, engine_path, input_shape):
        self.engine = trt.Runtime().deserialize_cuda_engine(...)
    
    def detect(self, images, threshold):
        # CUDA inference
        return boxes, landmarks
```

---

## 🛠️ Utilities

### Image Provider (`utils/image_provider.py`)

```python
def resize_image(image: np.ndarray, max_size: List[int]) -> Tuple[np.ndarray, float]:
    """
    Resize ảnh giữ aspect ratio.
    
    Returns:
        (resized_image, scale_factor)
    """

def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode bytes → BGR numpy array."""
```

### Face Alignment (`utils/fast_face_align.py`)

```python
def norm_crop(image: np.ndarray, landmark: np.ndarray, image_size: int = 112):
    """
    Align và crop face theo 5-point landmark.
    Output: 112x112 aligned face.
    """

def norm_crop_batched(image: np.ndarray, landmarks: np.ndarray):
    """Batch version của norm_crop."""
```

### Helpers (`utils/helpers.py`)

```python
def to_chunks(iterable, size: int):
    """Split iterable thành chunks."""

def colorize_log(text: str, color: str) -> str:
    """Add ANSI color codes to text."""

def validate_max_size(max_size) -> List[int]:
    """Validate và normalize max_size parameter."""
```

---

## 📊 Socket Manager (`socket_manager.py`)

Real-time communication qua Socket.IO:

```python
import socketio

sio = socketio.AsyncServer(
    async_mode='asgi',
    cors_allowed_origins='*'
)

socket_app = socketio.ASGIApp(sio)

# Emit event
await sio.emit('new_recognition', {
    "delegate_id": 1,
    "full_name": "Nguyễn Văn A",
    "meeting_id": 1
})
```

---

## 🔧 Environment Variables

| Variable | Default | Mô tả |
|----------|---------|-------|
| `AI_MODELS_DET_NAME` | yolov5l-face | Face detector model |
| `AI_MODELS_REC_NAME` | w600k_r50 | Face recognizer model |
| `AI_MODELS_INFERENCE_BACKEND` | onnx | Backend: onnx/trt/triton |
| `AI_MODELS_MAX_SIZE` | [640,640] | Input image size |
| `AI_MODELS_DET_BATCH_SIZE` | 1 | Detection batch size |
| `AI_MODELS_REC_BATCH_SIZE` | 1 | Recognition batch size |
| `AI_MODELS_FORCE_FP16` | false | Use FP16 precision |
| `DEF_DET_THRESH` | 0.6 | Detection threshold |
| `DEF_EXTRACT_EMBEDDING` | true | Extract face vectors |
| `DEF_EXTRACT_GA` | false | Extract gender/age |

---

## 📈 Performance Notes

1. **Batch Processing**: Tăng `det_batch_size` và `rec_batch_size` khi có nhiều faces
2. **TensorRT**: Convert ONNX → TRT cho Jetson production
3. **FP16**: Bật `force_fp16=True` trên Jetson để tăng tốc 2x
4. **Input Size**: Giảm `max_size` nếu face lớn, tăng nếu face nhỏ
