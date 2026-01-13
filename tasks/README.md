# ⚡ Tasks Module

Module xử lý background tasks với Celery.

## 📁 Cấu Trúc

```
tasks/
├── __init__.py
├── celery_app.py       # Celery configuration
└── ai_tasks.py         # ⭐ AI processing tasks
```

---

## ⚙️ Celery App (`celery_app.py`)

```python
from celery import Celery

celery_app = Celery(
    'tasks',
    broker=settings.REDIS_URL,        # Redis broker
    backend=settings.REDIS_URL,       # Redis result backend
    include=['tasks.ai_tasks']
)

celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='Asia/Ho_Chi_Minh',
    enable_utc=True,
)
```

---

## 🤖 AI Tasks (`ai_tasks.py`)

### `process_face_data`

Background task xử lý ảnh khuôn mặt của đại biểu:

```python
@celery_app.task(bind=True, max_retries=3, default_retry_delay=10)
def process_face_data(self, delegate_id: int, qdrant_id: str, object_key: str):
    """
    Xử lý ảnh đại biểu: extract embedding và lưu vào Qdrant.
    
    Flow:
        1. Download ảnh từ MinIO
        2. Extract face embedding (FaceAnalysis)
        3. Upsert vector vào Qdrant
        4. Update processing_status trong DB
    
    Retries: 3 lần với delay 10s
    """
    asyncio.run(async_process_face_data(delegate_id, qdrant_id, object_key))
```

### Async Implementation

```python
async def async_process_face_data(delegate_id: int, qdrant_id: str, object_key: str):
    try:
        # 1. Download từ MinIO (chạy trong executor)
        image_data = await loop.run_in_executor(
            None, fetch_image_from_minio, object_key
        )
        
        # 2. Extract embedding
        embedding = await get_face_embedding_from_image(image_data)
        
        if not embedding:
            await _update_status(delegate_id, "NO_FACE_DETECTED")
            return
        
        # 3. Upsert vào Qdrant
        await upsert_vector(
            point_id=qdrant_id,
            vector=embedding,
            payload={"delegate_id": delegate_id}
        )
        
        # 4. Update status
        await _update_status(delegate_id, "SUCCESS")
        
    except Exception as e:
        await _update_status(delegate_id, "AI_PROCESSING_FAILED")
        raise e  # Trigger retry
```

### Helper Functions

```python
def fetch_image_from_minio(object_key: str) -> bytes:
    """Download ảnh từ MinIO (sync function cho executor)."""
    response = MINIO_CLIENT.get_object(MINIO_BUCKET_NAME, object_key)
    return response.read()

async def _update_status(delegate_id: int, status: str):
    """Update processing_status trong database."""
    async with TaskSession() as db:
        stmt = update(Delegate).where(Delegate.id == delegate_id).values(processing_status=status)
        await db.execute(stmt)
        await db.commit()
```

---

## 🚀 Running Celery Worker

### Docker Compose

```yaml
worker:
  build: .
  container_name: attendance_worker
  privileged: true
  runtime: nvidia
  command: celery -A tasks.celery_app worker --pool=solo -c 1
  environment:
    QDRANT_HOST: qdrant
    QDRANT_PORT: 6333
    NVIDIA_VISIBLE_DEVICES: all
```

### Manual

```bash
# Chạy worker
celery -A tasks.celery_app worker --loglevel=info

# Với solo pool (cho AI model)
celery -A tasks.celery_app worker --pool=solo -c 1
```

---

## 📊 Processing Status

| Status | Mô tả |
|--------|-------|
| `NO_IMAGE` | Chưa có ảnh |
| `PENDING` | Đang chờ xử lý |
| `SUCCESS` | Xử lý thành công |
| `NO_FACE_DETECTED` | Không phát hiện khuôn mặt |
| `IMAGE_DOWNLOAD_FAILED` | Lỗi tải ảnh từ MinIO |
| `AI_PROCESSING_FAILED` | Lỗi AI model |

---

## ⚠️ Notes

- **Solo Pool**: Sử dụng `--pool=solo` vì AI model không thread-safe
- **Concurrency**: `-c 1` để tránh OOM với AI model nặng
- **Windows Fix**: Tự động set `WindowsSelectorEventLoopPolicy` cho asyncio
