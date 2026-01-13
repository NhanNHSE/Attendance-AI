# 📡 API Module

Module chứa các API endpoints của hệ thống iCare, được xây dựng với FastAPI.

## 📁 Cấu Trúc

```
api/
├── __init__.py
├── deps.py              # Dependency injection
└── routers/             # API endpoints
    ├── auth.py          # Authentication
    ├── delegates.py     # Đại biểu
    ├── meetings.py      # Cuộc họp
    ├── attendance.py    # Điểm danh
    ├── cameras.py       # Camera
    ├── dashboard.py     # Thống kê
    ├── department.py    # Đơn vị
    ├── reports.py       # Báo cáo
    ├── room.py          # Phòng họp
    ├── stream.py        # Streaming
    ├── system.py        # Cài đặt hệ thống
    └── admins.py        # Quản trị viên
```

---

## 🔧 Dependencies (`deps.py`)

Cung cấp các dependency dùng chung trong toàn bộ API:

### `get_db()`
Tạo async database session:
```python
async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        yield session
```

### `get_current_admin()`
Xác thực và trả về admin hiện tại từ JWT token:
```python
async def get_current_admin(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db)
) -> Admin:
    # Validate JWT token
    # Return Admin object
```

---

## 📋 Routers

### 🔐 Auth Router (`auth.py`)

**Prefix**: `/api/v1/auth`

| Method | Endpoint | Mô tả | Auth |
|--------|----------|-------|------|
| POST | `/login` | Đăng nhập admin | ❌ |
| POST | `/refresh` | Làm mới access token | 🔑 Refresh Token |
| GET | `/me` | Thông tin admin hiện tại | ✅ |

**Request/Response:**
```python
# Login Request
{
    "username": "admin",
    "password": "password123"
}

# Login Response
{
    "access_token": "eyJ...",
    "refresh_token": "eyJ...",
    "token_type": "bearer"
}
```

---

### 👤 Delegates Router (`delegates.py`)

**Prefix**: `/api/v1/delegates`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| POST | `/` | Tạo đại biểu mới (multipart/form-data) |
| GET | `/` | Danh sách đại biểu (phân trang, tìm kiếm) |
| GET | `/{delegate_id}` | Chi tiết đại biểu |
| PUT | `/{delegate_id}` | Cập nhật đại biểu |
| DELETE | `/{delegate_id}` | Xóa đại biểu |
| GET | `/{delegate_id}/attendance-logs` | Lịch sử điểm danh |
| PATCH | `/bulk-update-department` | Cập nhật hàng loạt đơn vị |

**Tạo Đại Biểu (Form Data):**
```
POST /api/v1/delegates/
Content-Type: multipart/form-data

Fields:
- full_name (required): Họ tên
- department_id (required): ID đơn vị
- email: Email
- phone: Số điện thoại
- position: Chức vụ
- gender: Giới tính
- delegate_code: Mã đại biểu
- image_file: Ảnh khuôn mặt
```

**Response:**
```json
{
    "id": 1,
    "full_name": "Nguyễn Văn A",
    "delegate_code": "NVA001",
    "department": {
        "id": 1,
        "name": "Ban Tổ chức"
    },
    "avatar_url": "http://minio/bucket/delegates/abc.jpg",
    "processing_status": "PENDING"
}
```

---

### 📅 Meetings Router (`meetings.py`)

**Prefix**: `/api/v1/meetings`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| POST | `/` | Tạo cuộc họp mới |
| GET | `/` | Danh sách cuộc họp |
| GET | `/{meeting_id}` | Chi tiết cuộc họp |
| PUT | `/{meeting_id}` | Cập nhật cuộc họp |
| DELETE | `/{meeting_id}` | Xóa cuộc họp |
| POST | `/{meeting_id}/invite` | Mời đại biểu tham dự |
| DELETE | `/{meeting_id}/attendees` | Xóa đại biểu khỏi cuộc họp |
| GET | `/{meeting_id}/attendees` | Danh sách đại biểu được mời |
| POST | `/{meeting_id}/end` | Kết thúc cuộc họp |

**Tạo Cuộc Họp:**
```json
{
    "name": "Hội nghị tổng kết Q4",
    "meeting_code": "HN-Q4-2024",
    "start_time": "2024-12-20T09:00:00+07:00",
    "end_time": "2024-12-20T11:30:00+07:00",
    "person_in_charge": "Trưởng ban",
    "notes": "Ghi chú",
    "camera_ids": [1, 2],
    "delegate_ids": [1, 2, 3, 4, 5]
}
```

---

### ✅ Attendance Router (`attendance.py`)

**Prefix**: `/api/v1/attendance`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| POST | `/check-in` | Điểm danh bằng ảnh khuôn mặt |

**Request:**
```json
{
    "meeting_id": 1,
    "camera_id": 1,
    "image_base64": "data:image/jpeg;base64,/9j/4AAQ..."
}
```

**Response:**
```json
{
    "status": "SUCCESS",
    "delegate_id": 1,
    "delegate_name": "Nguyễn Văn A",
    "delegate_department": "Ban Tổ chức",
    "welcome_message": "Xin chào, Nguyễn Văn A!",
    "has_meal": true
}
```

**Các trạng thái:**
- `SUCCESS`: Điểm danh thành công
- `ALREADY_CHECKED_IN`: Đã điểm danh trước đó
- Error 400: Không nhận diện được khuôn mặt
- Error 403: Đại biểu không được mời
- Error 404: Không tìm thấy đại biểu

---

### 📊 Dashboard Router (`dashboard.py`)

**Prefix**: `/api/v1/dashboard`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/stats` | Thống kê tổng quan |
| GET | `/meetings/today` | Danh sách cuộc họp hôm nay |
| GET | `/meetings/{meeting_id}` | Chi tiết dashboard cuộc họp |

**Thống Kê Tổng Quan:**
```json
{
    "total_delegates": 150,
    "meetings_today": {
        "total": 3,
        "ongoing": 1
    }
}
```

---

### 📹 Cameras Router (`cameras.py`)

**Prefix**: `/api/v1/cameras`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| POST | `/` | Thêm camera mới |
| GET | `/` | Danh sách cameras |
| GET | `/{camera_id}` | Chi tiết camera |
| PUT | `/{camera_id}` | Cập nhật camera |
| DELETE | `/{camera_id}` | Xóa camera |
| POST | `/{camera_id}/test` | Test kết nối camera |

**Thêm Camera:**
```json
{
    "name": "Camera Phòng họp A",
    "ip_address": "192.168.1.100",
    "username": "admin",
    "password": "camera_password",
    "location": "Tầng 1, Phòng họp A"
}
```

> ⚠️ **Lưu ý**: Password được mã hóa trước khi lưu vào database.

---

### 🏢 Department Router (`department.py`)

**Prefix**: `/api/v1/departments`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| POST | `/` | Tạo đơn vị mới |
| GET | `/` | Danh sách đơn vị |
| GET | `/{department_id}` | Chi tiết đơn vị |
| PUT | `/{department_id}` | Cập nhật đơn vị |
| DELETE | `/{department_id}` | Xóa đơn vị |

---

### 📄 Reports Router (`reports.py`)

**Prefix**: `/api/v1/reports`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/meetings/{meeting_id}/export` | Xuất báo cáo Excel |

**Response**: File Excel (.xlsx) với các sheet:
- Thông tin cuộc họp
- Danh sách đại biểu tham dự
- Thống kê điểm danh

---

### ⚙️ System Router (`system.py`)

**Prefix**: `/api/v1/system`

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/health` | Kiểm tra trạng thái hệ thống |
| GET | `/settings` | Cài đặt hệ thống |

---

## 🔒 Authentication Flow

```
1. Client gọi POST /api/v1/auth/login với username/password
2. Server trả về access_token + refresh_token
3. Client gửi access_token trong header: Authorization: Bearer <token>
4. Khi access_token hết hạn, client gọi POST /api/v1/auth/refresh với refresh_token
5. Server trả về access_token mới
```

---

## 📝 Query Parameters

Các endpoint danh sách hỗ trợ:

| Parameter | Type | Default | Mô tả |
|-----------|------|---------|-------|
| `skip` | int | 0 | Số bản ghi bỏ qua |
| `limit` | int | 100 | Số bản ghi trả về |
| `search` | string | - | Tìm kiếm theo tên |
| `department_id` | int | - | Lọc theo đơn vị |
| `status` | string | - | Lọc theo trạng thái |
| `from_date` | timestamp | - | Từ ngày |
| `to_date` | timestamp | - | Đến ngày |

---

## 🚨 Error Responses

```json
{
    "detail": "Thông báo lỗi chi tiết"
}
```

| Status Code | Mô tả |
|-------------|-------|
| 400 | Bad Request - Dữ liệu không hợp lệ |
| 401 | Unauthorized - Chưa xác thực |
| 403 | Forbidden - Không có quyền |
| 404 | Not Found - Không tìm thấy |
| 500 | Internal Server Error - Lỗi server |
