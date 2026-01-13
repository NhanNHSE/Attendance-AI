# 🔧 Services Module

Module chứa các business services của hệ thống iCare.

## 📁 Cấu Trúc

```
services/
├── ai_service.py          # ⭐ AI Face Recognition
├── vector_service.py      # Qdrant Vector Operations
├── storage_service.py     # MinIO File Storage
├── delegate_service.py    # Delegate Business Logic
├── meeting_service.py     # Meeting Business Logic
├── attendance_service.py  # Check-in Processing
├── department_service.py  # Department CRUD
├── camera_service.py      # Camera Management
├── auth_service.py        # Authentication
├── dashboard_service.py   # Statistics
├── report_service.py      # Excel Reports
└── stream_service.py      # Stream Management
```

---

## 🤖 AI Service (`ai_service.py`)

### Functions

#### `get_face_embedding_from_image()`
```python
async def get_face_embedding_from_image(image_bytes: bytes) -> Optional[List[float]]:
    """Trích xuất 512-dim face embedding từ ảnh."""
```

#### `detect_faces_and_embed()`
```python
async def detect_faces_and_embed(image_bytes: bytes) -> List[Dict[str, Any]]:
    """Detect tất cả faces và extract embeddings."""
```

---

## 🔍 Vector Service (`vector_service.py`)

```python
# Tìm kiếm face tương tự
async def search_qdrant(embedding: List[float], threshold=0.5) -> Optional[str]

# Upsert vector
async def upsert_vector(point_id: str, vector: List[float], payload: dict = None)

# Xóa vector
async def delete_vector(point_id: str)
```

---

## 📦 Storage Service (`storage_service.py`)

```python
# Upload file
async def upload_file_to_minio(file: UploadFile, folder: str) -> Tuple[str, str]

# Upload bytes
async def upload_image_bytes_to_minio(image_bytes: bytes, folder: str) -> Tuple[str, str]

# Xóa file
async def delete_file_from_minio(object_key: str)
```

---

## 👤 Delegate Service (`delegate_service.py`)

```python
# CRUD operations
async def create_delegate(db, delegate_in, image_file) -> Delegate
async def get_delegate_by_id(db, delegate_id) -> Delegate
async def get_all_delegates(db, search, department_id, skip, limit)
async def update_delegate(db, delegate_id, delegate_update, image_file)
async def delete_delegate(db, delegate_id)
async def bulk_update_delegates_department(db, update_info)
```

---

## 📅 Meeting Service (`meeting_service.py`)

```python
# Meeting CRUD
async def create_meeting(db, meeting_in) -> Meeting
async def get_meeting_by_id(db, meeting_id)
async def update_meeting(db, meeting_id, meeting_update)
async def delete_meeting(db, meeting_id)

# Attendees
async def invite_delegates(db, meeting_id, invite_data)
async def remove_attendeess_from_meeting(db, meeting_id, remove_data)
async def get_all_attendees_for_meeting(db, meeting_id, skip, limit, search)

# Dashboard
async def get_meeting_dashboard_detail(db, meeting_id, filter_status, skip, limit)
```

---

## ✅ Attendance Service (`attendance_service.py`)

```python
async def process_check_in(db, meeting_id, check_in_data, background_tasks):
    """
    Check-in flow:
    1. Decode Base64 → Image
    2. AI Extract embedding
    3. Search Qdrant → UUID
    4. Find Delegate by UUID
    5. Verify invited to meeting
    6. Log attendance (background)
    7. Emit Socket event
    """
```

---

## 📝 Processing Status

| Status | Mô tả |
|--------|-------|
| `NO_IMAGE` | Chưa có ảnh |
| `PENDING` | Đang chờ xử lý |
| `SUCCESS` | Thành công |
| `NO_FACE_DETECTED` | Không phát hiện khuôn mặt |
| `AI_PROCESSING_FAILED` | Lỗi AI model |
