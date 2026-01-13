# 🗃️ Database Module

Module quản lý database layer với SQLAlchemy 2.0 async.

## 📁 Cấu Trúc

```
db/
├── __init__.py
├── base.py              # SQLAlchemy Base class
├── session.py           # Database session factory
└── models/              # ORM Models
    ├── __init__.py
    ├── delegate_model.py      # Delegate & Department
    ├── meeting_model.py       # Meeting & Attendee
    ├── attendance_log_model.py
    ├── resource_model.py      # Camera
    ├── auth_model.py          # Admin users
    └── system_model.py        # System settings
```

---

## ⚙️ Base Class (`base.py`)

```python
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import Column, Integer, DateTime
from sqlalchemy.sql import func

class Base(DeclarativeBase):
    """Base class cho tất cả models."""
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
```

---

## 🔌 Session (`session.py`)

```python
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

engine = create_async_engine(settings.DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)

# Usage
async with AsyncSessionLocal() as session:
    result = await session.execute(stmt)
```

---

## 📊 Models

### 👤 Delegate Model

```python
class Department(Base):
    __tablename__ = "departments"
    department_code = Column(String(20), unique=True, index=True)
    name = Column(String(100), unique=True)
    description = Column(String(255))
    
    # Relationships
    delegates = relationship("Delegate", back_populates="department")

class Delegate(Base):
    __tablename__ = "delegates"
    delegate_code = Column(String(20), unique=True, index=True)
    full_name = Column(String(100), nullable=False)
    email = Column(String(100), unique=True, index=True)
    phone = Column(String(20))
    position = Column(String(100))
    gender = Column(String(20))
    
    # AI Integration
    avatar_url = Column(String(255))       # URL ảnh trong MinIO
    qdrant_id = Column(String(100), index=True)  # UUID trong Qdrant
    processing_status = Column(String(50), default="NO_IMAGE")
    
    # Soft Delete
    is_active = Column(Boolean, default=True)
    deleted_at = Column(DateTime(timezone=True), nullable=True)
    
    # Relationships
    department_id = Column(Integer, ForeignKey("departments.id"))
    department = relationship("Department", back_populates="delegates")
    meeting_attendances = relationship("MeetingAttendee", back_populates="delegate")
    attendance_logs = relationship("AttendanceLog", back_populates="delegate")
```

### 📅 Meeting Model

```python
class MeetingStatus(str, enum.Enum):
    SCHEDULED = "SCHEDULED"
    ONGOING = "ONGOING"
    FINISHED = "FINISHED"
    CANCELED = "CANCELED"

class RSVPStatus(str, enum.Enum):
    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    DECLINED = "DECLINED"

# Many-to-many: Meeting <-> Camera
meeting_cameras = Table(
    'meeting_cameras', Base.metadata,
    Column('meeting_id', Integer, ForeignKey('meetings.id'), primary_key=True),
    Column('camera_id', Integer, ForeignKey('cameras.id'), primary_key=True)
)

class Meeting(Base):
    __tablename__ = "meetings"
    name = Column(String(255), nullable=False)
    meeting_code = Column(String(50), unique=True, index=True)
    description = Column(String)
    start_time = Column(DateTime(timezone=True), nullable=False)
    end_time = Column(DateTime(timezone=True), nullable=False)
    status = Column(Enum(MeetingStatus), default=MeetingStatus.SCHEDULED)
    person_in_charge = Column(String(255))
    notes = Column(String)
    
    # Relationships
    connected_cameras = relationship("Camera", secondary=meeting_cameras)
    attendees = relationship("MeetingAttendee", back_populates="meeting")
    attendance_logs = relationship("AttendanceLog", back_populates="meeting")

class MeetingAttendee(Base):
    """Bảng trung gian: Đại biểu được mời tham dự"""
    __tablename__ = "meeting_attendees"
    meeting_id = Column(Integer, ForeignKey("meetings.id"))
    delegate_id = Column(Integer, ForeignKey("delegates.id"))
    is_required = Column(Boolean, default=True)
    rsvp_status = Column(Enum(RSVPStatus), default=RSVPStatus.PENDING)
    registered_meal = Column(Boolean, default=False)
    is_meal_consumed = Column(Boolean, default=False)
```

### ✅ Attendance Log Model

```python
class AttendanceLog(Base):
    """Log check-in từ Camera/AI"""
    __tablename__ = "attendance_logs"
    meeting_id = Column(Integer, ForeignKey("meetings.id"))
    delegate_id = Column(Integer, ForeignKey("delegates.id"))
    camera_id = Column(Integer, ForeignKey("cameras.id"))
    check_in_time = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    
    # AI Evidence
    captured_image_url = Column(String(255))  # URL ảnh chụp
    confidence_score = Column(Float)          # Độ tin cậy AI
    is_unknown = Column(Boolean, default=False)
```

### 📹 Resource Model (Camera)

```python
class Camera(Base):
    __tablename__ = "cameras"
    name = Column(String(100), nullable=False)
    ip_address = Column(String(50), nullable=False)
    username = Column(String(50))
    encrypted_password = Column(String(255))  # Mã hóa password
    location = Column(String(255))
    is_active = Column(Boolean, default=True)
    
    # Relationships
    meetings = relationship("Meeting", secondary=meeting_cameras, back_populates="connected_cameras")
    attendance_logs = relationship("AttendanceLog", back_populates="camera")
```

### 🔐 Auth Model

```python
class Admin(Base):
    __tablename__ = "admins"
    username = Column(String(50), unique=True, index=True)
    hashed_password = Column(String(255))
    full_name = Column(String(100))
    is_active = Column(Boolean, default=True)
    is_superuser = Column(Boolean, default=False)
```

---

## 🔄 Migrations (Alembic)

```bash
# Tạo migration mới
alembic revision --autogenerate -m "add_new_column"

# Chạy migrations
alembic upgrade head

# Rollback
alembic downgrade -1
```
