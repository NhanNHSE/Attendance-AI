# 📋 Schemas Module

Module chứa Pydantic schemas cho validation và serialization.

## 📁 Cấu Trúc

```
schemas/
├── __init__.py
├── delegate_schema.py       # Delegate DTOs
├── meeting_schema.py        # Meeting DTOs
├── attendance_schema.py     # Check-in DTOs
├── auth_schema.py           # Authentication DTOs
├── department_schema.py     # Department DTOs
├── dashboard_schema.py      # Statistics DTOs
├── recognition_schema.py    # Face recognition DTOs
├── report_schema.py         # Report DTOs
├── resource_schema.py       # Camera DTOs
└── system_schema.py         # System settings DTOs
```

---

## 👤 Delegate Schemas

```python
class DelegateCreate(BaseModel):
    full_name: str
    department_id: int
    email: Optional[str] = None
    phone: Optional[str] = None
    position: Optional[str] = None
    gender: Optional[str] = None
    delegate_code: Optional[str] = None

class DelegateUpdate(BaseModel):
    full_name: Optional[str] = None
    department_id: Optional[int] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    position: Optional[str] = None
    gender: Optional[str] = None
    delegate_code: Optional[str] = None
    is_active: Optional[bool] = None

class DelegateResponse(BaseModel):
    id: int
    delegate_code: Optional[str]
    full_name: str
    email: Optional[str]
    phone: Optional[str]
    position: Optional[str]
    gender: Optional[str]
    avatar_url: Optional[str]
    processing_status: str
    is_active: bool
    department: Optional[DepartmentResponse]
    attended: Optional[bool] = None  # For meeting context
    
    model_config = ConfigDict(from_attributes=True)

class DelegatePaginatedResponse(BaseModel):
    items: List[DelegateResponse]
    total: int
```

---

## 📅 Meeting Schemas

```python
class MeetingCreate(BaseModel):
    name: str
    meeting_code: Optional[str] = None
    description: Optional[str] = None
    start_time: datetime
    end_time: datetime
    person_in_charge: Optional[str] = None
    notes: Optional[str] = None
    camera_ids: Optional[List[int]] = []
    delegate_ids: Optional[List[int]] = []

class MeetingUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    status: Optional[str] = None
    person_in_charge: Optional[str] = None
    notes: Optional[str] = None
    camera_ids: Optional[List[int]] = None

class MeetingSummaryResponse(BaseModel):
    id: int
    name: str
    meeting_code: Optional[str]
    start_time: datetime
    end_time: datetime
    status: str
    person_in_charge: Optional[str]
    notes: Optional[str]
    connected_cameras: List[CameraBase] = []
    total_delegates: int = 0
    present_delegates: int = 0
    total_meals: int = 0
    delegates: Optional[List[DelegateResponse]] = None

class MeetingInviteRequest(BaseModel):
    delegate_ids: List[int]
```

---

## ✅ Attendance Schemas

```python
class CheckInRequest(BaseModel):
    meeting_id: int
    camera_id: Optional[int] = None
    image_base64: str  # data:image/jpeg;base64,... hoặc raw base64

class CheckInResponse(BaseModel):
    status: str  # SUCCESS, ALREADY_CHECKED_IN
    delegate_id: int
    delegate_name: str
    delegate_department: str
    welcome_message: str
    has_meal: bool
```

---

## 🔐 Auth Schemas

```python
class LoginRequest(BaseModel):
    username: str
    password: str

class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"

class TokenData(BaseModel):
    username: Optional[str] = None
```

---

## 📹 Resource Schemas

```python
class CameraCreate(BaseModel):
    name: str
    ip_address: str
    username: Optional[str] = None
    password: Optional[str] = None
    location: Optional[str] = None

class CameraBase(BaseModel):
    id: int
    name: str
    ip_address: str
    location: Optional[str]
    is_active: bool
    
    model_config = ConfigDict(from_attributes=True)
```

---

## 📊 Dashboard Schemas

```python
class DashboardStats(BaseModel):
    total_delegates: int
    meetings_today: dict  # {total: int, ongoing: int}

class MeetingDashboardDetailResponse(BaseModel):
    id: int
    name: str
    meeting_code: Optional[str]
    status: str
    start_time: datetime
    end_time: datetime
    connected_cameras: List[CameraBase]
    stats: dict  # total_invited, total_present, checkin_rate
    attendees: dict  # {items: [...], total: int}
```
