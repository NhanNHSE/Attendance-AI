# 🎯 iCare - Hệ Thống Điểm Danh Đại Biểu Bằng AI

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![Docker](https://img.shields.io/badge/Docker-Compose-blue.svg)
![Platform](https://img.shields.io/badge/Platform-Jetson%20AGX%20Xavier-red.svg)

**Hệ thống nhận diện khuôn mặt và điểm danh tự động cho cuộc họp/hội nghị**

</div>

---

## 📋 Mục Lục

- [Tổng Quan](#-tổng-quan)
- [Kiến Trúc Hệ Thống](#-kiến-trúc-hệ-thống)
- [Công Nghệ Sử Dụng](#-công-nghệ-sử-dụng)
- [Cấu Trúc Thư Mục](#-cấu-trúc-thư-mục)
- [Hướng Dẫn Cài Đặt](#-hướng-dẫn-cài-đặt)
- [Cấu Hình](#-cấu-hình)
- [API Documentation](#-api-documentation)
- [Module Chi Tiết](#-module-chi-tiết)

---

## 🌟 Tổng Quan

**iCare** là hệ thống điểm danh thông minh sử dụng công nghệ nhận diện khuôn mặt AI, được thiết kế cho các cuộc họp, hội nghị và sự kiện. Hệ thống cho phép:

- ✅ **Nhận diện khuôn mặt tự động** qua camera RTSP  
- ✅ **Điểm danh theo thời gian thực** với Socket.IO  
- ✅ **Quản lý đại biểu** với hình ảnh và vector embedding  
- ✅ **Quản lý cuộc họp** với nhiều camera kết nối  
- ✅ **Dashboard thống kê** tỷ lệ tham dự  
- ✅ **Báo cáo** xuất Excel chi tiết  

---

## 🏗️ Kiến Trúc Hệ Thống

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (React/Next.js)                  │
└───────────────────────────────┬─────────────────────────────────┘
                                │ HTTP/WebSocket
┌───────────────────────────────▼─────────────────────────────────┐
│                         FastAPI Backend                          │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐   │
│  │  Auth   │ │Delegates│ │Meetings │ │Cameras  │ │Dashboard│   │
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘ └─────────┘   │
└───────┬───────────┬───────────┬───────────┬───────────┬─────────┘
        │           │           │           │           │
┌───────▼───────────▼───────────▼───────────▼───────────▼─────────┐
│                         Services Layer                           │
│  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐   │
│  │ AI Service │ │Vector Svc  │ │Storage Svc │ │Attendance  │   │
│  │ (Face Rec) │ │ (Qdrant)   │ │  (MinIO)   │ │  Service   │   │
│  └──────┬─────┘ └──────┬─────┘ └──────┬─────┘ └────────────┘   │
└─────────┼──────────────┼──────────────┼─────────────────────────┘
          │              │              │
┌─────────▼─────┐ ┌──────▼──────┐ ┌─────▼──────┐ ┌──────────────┐
│  AI Models    │ │   Qdrant    │ │   MinIO    │ │  PostgreSQL  │
│ (ONNX/TRT)    │ │ Vector DB   │ │  Storage   │ │   Database   │
└───────────────┘ └─────────────┘ └────────────┘ └──────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                    DeepStream / GStreamer                        │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐   │
│  │Camera 1 │ │Camera 2 │ │Camera 3 │ │Camera 4 │ │Camera 5 │   │
│  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘   │
│       └───────────┴───────────┴───────────┴───────────┘         │
│                              │ NVDEC (Hardware Decoding)         │
│                              ▼                                   │
│                      ┌───────────────┐                          │
│                      │  Redis Queue  │                          │
│                      │ (Frame Buffer)│                          │
│                      └───────────────┘                          │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Công Nghệ Sử Dụng

### Backend & Framework
| Công nghệ | Phiên bản | Mô tả |
|-----------|-----------|-------|
| **Python** | 3.8+ | Ngôn ngữ lập trình chính |
| **FastAPI** | 0.100+ | Web framework async hiệu năng cao |
| **Uvicorn** | 0.20+ | ASGI server |
| **SQLAlchemy** | 2.0+ | ORM async với PostgreSQL |
| **Alembic** | - | Database migration |
| **Celery** | 5.3.x | Background task queue |

### AI & Machine Learning
| Công nghệ | Mô tả |
|-----------|-------|
| **ONNX Runtime GPU** | Inference engine (aarch64 optimized) |
| **YOLOv5-Face** | Face detection model |
| **ArcFace (w600k_r50)** | Face recognition/embedding |
| **OpenCV** | Image processing |
| **NumPy** | Numerical computing |

### Infrastructure
| Công nghệ | Mô tả |
|-----------|-------|
| **PostgreSQL 15** | Relational database |
| **Redis 7** | Cache & message queue |
| **Qdrant** | Vector similarity search |
| **MinIO** | S3-compatible object storage |
| **Docker Compose** | Container orchestration |

### Streaming & Video
| Công nghệ | Mô tả |
|-----------|-------|
| **NVIDIA DeepStream** | Video analytics SDK |
| **GStreamer** | Multimedia framework |
| **NVDEC** | Hardware video decoding |

---

## 📁 Cấu Trúc Thư Mục

```
icare/
├── 📄 main.py                    # Entry point - FastAPI app
├── 📄 docker-compose.yml         # Docker services definition
├── 📄 Dockerfile                 # Main app container
├── 📄 requirements.txt           # Python dependencies
├── 📄 entrypoint.sh              # Container startup script
├── 📄 alembic.ini                # Database migration config
│
├── 📂 api/                       # API Layer
│   ├── deps.py                   # Dependency injection
│   └── routers/                  # API endpoints
│       ├── auth.py               # Authentication endpoints
│       ├── delegates.py          # Delegate CRUD
│       ├── meetings.py           # Meeting management
│       ├── cameras.py            # Camera management
│       ├── attendance.py         # Check-in endpoints
│       ├── dashboard.py          # Statistics API
│       ├── department.py         # Department CRUD
│       ├── reports.py            # Export reports
│       └── system.py             # System settings
│
├── 📂 core/                      # Core Business Logic
│   ├── config.py                 # Settings & configuration
│   ├── clients.py                # External service clients
│   ├── face_model.py             # FaceAnalysis class
│   ├── processing.py             # Image preprocessing
│   ├── model_zoo/                # AI model loaders
│   │   ├── getter.py             # Model factory
│   │   ├── face_detectors.py     
│   │   └── face_processors.py    
│   └── utils/                    # Helper utilities
│       ├── helpers.py
│       ├── image_provider.py
│       └── fast_face_align.py
│
├── 📂 db/                        # Database Layer
│   ├── base.py                   # SQLAlchemy Base
│   ├── session.py                # Database session
│   └── models/                   # ORM Models
│       ├── delegate_model.py     # Delegate & Department
│       ├── meeting_model.py      # Meeting & Attendee
│       ├── attendance_log_model.py
│       ├── resource_model.py     # Camera
│       └── auth_model.py         # Admin users
│
├── 📂 schemas/                   # Pydantic Schemas
│   ├── delegate_schema.py        # Delegate DTOs
│   ├── meeting_schema.py         # Meeting DTOs
│   ├── attendance_schema.py      # Check-in DTOs
│   ├── auth_schema.py            # Auth DTOs
│   └── ...
│
├── 📂 services/                  # Business Services
│   ├── ai_service.py             # Face embedding extraction
│   ├── vector_service.py         # Qdrant operations
│   ├── storage_service.py        # MinIO operations
│   ├── delegate_service.py       # Delegate logic
│   ├── meeting_service.py        # Meeting logic
│   ├── attendance_service.py     # Check-in logic
│   └── ...
│
├── 📂 tasks/                     # Background Tasks
│   ├── celery_app.py             # Celery configuration
│   └── ai_tasks.py               # Face processing tasks
│
├── 📂 deepstream/                # Video Streaming
│   ├── Dockerfile.deepstream     # DeepStream container
│   ├── config.py                 # Stream configuration
│   ├── stream_manager.py         # Multi-camera manager
│   └── redis_consumer.py         # Frame consumer
│
├── 📂 models/                    # AI Model Files
│   ├── models.json               # Model configurations
│   ├── onnx/                     # ONNX model files
│   ├── pt/                       # PyTorch model files
│   └── trt-engines/              # TensorRT engines
│
├── 📂 alembic/                   # Database Migrations
│   ├── env.py
│   └── versions/
│
└── 📂 util/                      # Utilities
    ├── security.py               # Encryption utilities
    └── text_processing.py        # Text normalization
```

---

## 🚀 Hướng Dẫn Cài Đặt

### Yêu Cầu Hệ Thống

- **Hardware**: NVIDIA Jetson AGX Xavier (khuyến nghị) hoặc GPU NVIDIA
- **OS**: Linux (Ubuntu 18.04+) hoặc JetPack 5.1.3
- **Docker**: 20.10+ với nvidia-container-toolkit
- **Docker Compose**: 2.0+

### Bước 1: Clone Repository

```bash
git clone <repository-url>
cd icare
```

### Bước 2: Cấu Hình Environment

```bash
cp .env.example .env
# Chỉnh sửa file .env với các giá trị phù hợp
```

### Bước 3: Build Base Docker Image

```bash
# Build image cơ bản với CUDA support
docker build -t insightface-cuda11 -f Dockerfile.base .
```

### Bước 4: Khởi Chạy Services

```bash
# Khởi chạy tất cả services
docker-compose up -d

# Xem logs
docker-compose logs -f web
```

### Bước 5: Chạy Database Migration

```bash
docker-compose exec web alembic upgrade head
```

---

## ⚙️ Cấu Hình

### File `.env` - Biến Môi Trường

```env
# ===== Database =====
POSTGRES_USER=icare_user
POSTGRES_PASSWORD=your_secure_password
POSTGRES_DB=icare_db
DATABASE_URL=postgresql+asyncpg://user:pass@db:5432/icare_db
SYNC_DATABASE_URL=postgresql://user:pass@db:5432/icare_db

# ===== Redis =====
REDIS_URL=redis://redis:6379/0

# ===== Qdrant (Vector DB) =====
QDRANT_URL=http://qdrant:6333
QDRANT_API_KEY=

# ===== MinIO (Object Storage) =====
MINIO_ENDPOINT=minio:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=icare
MINIO_PUBLIC_HOST=http://localhost:9000

# ===== Security =====
SECRET_KEY=your-super-secret-key-here
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30
DATA_ENCRYPTION_KEY=your-32-byte-encryption-key

# ===== AI Models =====
AI_MODELS_DET_NAME=yolov5l-face
AI_MODELS_REC_NAME=w600k_r50
AI_MODELS_INFERENCE_BACKEND=onnx
AI_MODELS_MAX_SIZE=[640,640]

# ===== Logging =====
LOG_LEVEL=INFO
```

---

## 📡 API Documentation

Sau khi khởi chạy, truy cập:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

### Các Endpoint Chính

#### 🔐 Authentication
| Method | Endpoint | Mô tả |
|--------|----------|-------|
| POST | `/api/v1/auth/login` | Đăng nhập admin |
| POST | `/api/v1/auth/refresh` | Làm mới token |

#### 👤 Delegates (Đại Biểu)
| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/api/v1/delegates` | Danh sách đại biểu |
| POST | `/api/v1/delegates` | Tạo đại biểu mới |
| GET | `/api/v1/delegates/{id}` | Chi tiết đại biểu |
| PUT | `/api/v1/delegates/{id}` | Cập nhật đại biểu |
| DELETE | `/api/v1/delegates/{id}` | Xóa đại biểu |

#### 📅 Meetings (Cuộc Họp)
| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/api/v1/meetings` | Danh sách cuộc họp |
| POST | `/api/v1/meetings` | Tạo cuộc họp mới |
| GET | `/api/v1/meetings/{id}` | Chi tiết cuộc họp |
| POST | `/api/v1/meetings/{id}/invite` | Mời đại biểu |

#### ✅ Attendance (Điểm Danh)
| Method | Endpoint | Mô tả |
|--------|----------|-------|
| POST | `/api/v1/attendance/check-in` | Điểm danh bằng ảnh |

---

## 📦 Module Chi Tiết

### 1. 🤖 AI Service (`services/ai_service.py`)

Module xử lý nhận diện khuôn mặt:

```python
# Trích xuất embedding từ ảnh
embedding = await get_face_embedding_from_image(image_bytes)

# Detect và embed nhiều khuôn mặt
faces = await detect_faces_and_embed(image_bytes)
```

**Tính năng:**
- **FaceAnalysis**: Sử dụng YOLOv5-Face + ArcFace
- **Async processing**: Chạy AI trong thread pool
- **Warm-up**: Khởi động model khi start app

---

### 2. 🧠 Face Model (`core/face_model.py`)

Lớp `FaceAnalysis` quản lý pipeline AI:

```python
class FaceAnalysis:
    def __init__(self, det_name, rec_name, ga_name, mask_detector, ...):
        # Khởi tạo các model
        
    def get(self, images, extract_embedding=True, threshold=0.6, ...):
        # Detect + Embed faces in batch
        
    def embed(self, images, ...):
        # Full pipeline: detect -> align -> embed
```

**Models hỗ trợ:**
| Model | Mục đích | Backend |
|-------|----------|---------|
| yolov5l-face | Face detection | ONNX/TRT |
| w600k_r50 | Face recognition | ONNX/TRT |
| genderage_v1 | Gender/Age estimation | ONNX |
| mask_detector | Mask detection | ONNX |

---

### 3. 🎥 DeepStream Manager (`deepstream/stream_manager.py`)

Quản lý nhiều camera RTSP với hardware decoding:

```python
class DeepStreamManager:
    def load_cameras(self):
        # Lấy danh sách camera từ API
        
    def start_all(self):
        # Khởi động pipeline cho tất cả camera
        
class GStreamerPipeline:
    def _build_pipeline(self):
        # GStreamer pipeline với NVDEC
        """
        rtspsrc → rtph264depay → h264parse → nvv4l2decoder → 
        nvvidconv → videoconvert → appsink
        """
```

**Đặc điểm:**
- **Hardware decoding**: NVDEC trên Jetson
- **Multi-stream**: Xử lý 5+ camera đồng thời
- **Frame sampling**: Lấy mẫu 1/N frames để tối ưu
- **Redis Queue**: Push frames qua Redis list

---

### 4. 🔍 Vector Service (`services/vector_service.py`)

Quản lý vector database Qdrant:

```python
# Tìm kiếm người quen thuộc
qdrant_uuid = await search_qdrant(embedding, threshold=0.5)

# Lưu vector mới
await upsert_vector(point_id=uuid, vector=embedding, payload={...})

# Xóa vector
await delete_vector(point_id=uuid)
```

---

### 5. 📦 Storage Service (`services/storage_service.py`)

Quản lý file với MinIO:

```python
# Upload file
image_url, object_key = await upload_file_to_minio(file, folder="delegates")

# Upload từ bytes
url, key = await upload_image_bytes_to_minio(image_bytes, folder="evidence")

# Xóa file
await delete_file_from_minio(object_key)
```

---

### 6. 📊 Attendance Service (`services/attendance_service.py`)

Xử lý check-in:

```python
async def process_check_in(db, meeting_id, check_in_data, background_tasks):
    # 1. Decode Base64 → Image
    # 2. AI Extract Vector
    # 3. Search Qdrant → Get UUID
    # 4. Finding Delegate by UUID
    # 5. Check if already checked-in
    # 6. Write Log (background)
    # 7. Emit Socket event
```

---

### 7. 🔧 Celery Tasks (`tasks/ai_tasks.py`)

Background processing:

```python
@celery_app.task(bind=True, max_retries=3)
def process_face_data(self, delegate_id, qdrant_id, object_key):
    """
    1. Download ảnh từ MinIO
    2. Extract face embedding
    3. Upsert to Qdrant
    4. Update delegate status
    """
```

---

### 8. 🗃️ Database Models

#### Delegate (Đại Biểu)
```python
class Delegate(Base):
    delegate_code    # Mã đại biểu
    full_name        # Họ tên
    department_id    # Đơn vị
    avatar_url       # URL ảnh đại diện
    qdrant_id        # UUID trong Qdrant
    processing_status  # PENDING, SUCCESS, NO_FACE_DETECTED, etc.
```

#### Meeting (Cuộc Họp)
```python
class Meeting(Base):
    name             # Tên cuộc họp
    meeting_code     # Mã cuộc họp
    start_time       # Thời gian bắt đầu
    end_time         # Thời gian kết thúc
    status           # SCHEDULED, ONGOING, FINISHED, CANCELED
    connected_cameras  # Danh sách camera kết nối
```

#### AttendanceLog (Log Điểm Danh)
```python
class AttendanceLog(Base):
    meeting_id       # Cuộc họp
    delegate_id      # Đại biểu
    check_in_time    # Thời gian check-in
    captured_image_url  # Ảnh chụp
    confidence_score # Độ tin cậy AI
```

---

## 🐳 Docker Services

| Service | Container Name | Port | Mô tả |
|---------|----------------|------|-------|
| **web** | attendance_web | 8000 | FastAPI application |
| **worker** | attendance_worker | - | Celery worker |
| **deepstream** | attendance_deepstream | - | Camera streaming |
| **db** | attendance_db | 5432 | PostgreSQL database |
| **redis** | attendance_redis | 6379 | Redis cache/queue |
| **minio** | attendance_minio | 9000, 9001 | Object storage |
| **qdrant** | attendance_qdrant | 6333, 6334 | Vector database |

---

## 🔒 Bảo Mật

- **JWT Authentication**: Access + Refresh tokens
- **Password Encryption**: Camera passwords được mã hóa
- **CORS**: Giới hạn origins cho frontend
- **Non-root Container**: (optional) Chạy với user non-root

---

## 📈 Performance Tips

1. **TensorRT Engines**: Convert ONNX → TRT cho production
2. **Batch Processing**: Tăng `det_batch_size`, `rec_batch_size`
3. **Frame Sampling**: Điều chỉnh `FRAME_INTERVAL` trong deepstream
4. **Redis Queue Size**: Monitor và điều chỉnh `MAX_QUEUE_SIZE`
5. **Connection Pooling**: SQLAlchemy async session pool

---

## 🧪 Testing

```bash
# Chạy tests
docker-compose exec web pytest tests/

# Test API health
curl http://localhost:8000/
```

---

## 📝 License

**Proprietary** - All rights reserved.

---

## 👥 Contributors

- Development Team

---

<div align="center">

**Built with ❤️ for Smart Attendance**

</div>
