from sqlalchemy import Column, String, Boolean, Integer, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from db.base import Base

class Department(Base):
    __tablename__ = "departments"
    department_code = Column(String(20), unique=True, index=True, nullable=False)
    name = Column(String(100), unique=True, nullable=False)
    description = Column(String(255))
    
    delegates = relationship("Delegate", back_populates="department")

class Delegate(Base):
    __tablename__ = "delegates"
    delegate_code = Column(String(20), unique=True, index=True, nullable=False)
    full_name = Column(String(100), nullable=False)
    email = Column(String(100), unique=True, index=True)
    phone = Column(String(20))
    position = Column(String(100))
    gender = Column(String(20))
    
    # AI & Storage Integration
    avatar_url = Column(String(255)) #
    qdrant_id = Column(String(100), index=True) 
    
    is_active = Column(Boolean, default=True)
    deleted_at = Column(DateTime(timezone=True), nullable=True) # Soft Delete logic
    
    processing_status=Column(String(50), default="NO_IMAGE")

    department_id = Column(Integer, ForeignKey("departments.id"))
    department = relationship("Department", back_populates="delegates")
    
    meeting_attendances = relationship(
        "MeetingAttendee", 
        back_populates="delegate",
        cascade="all, delete-orphan" 
    )
    attendance_logs = relationship("AttendanceLog", back_populates="delegate")
