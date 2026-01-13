from sqlalchemy import Column, String, Boolean, ForeignKey, Integer
from sqlalchemy.orm import relationship
from db.base import Base


class Camera(Base):
    __tablename__ = "cameras"
    name = Column(String(100))
    ip_address = Column(String(50), nullable=False, unique=True)
    rtsp_url = Column(String(255)) 
    username = Column(String(100))
    encrypted_password = Column(String(255)) 

    is_active = Column(Boolean, default=True)
    
    meetings = relationship(
        "Meeting",
        secondary="meeting_cameras", 
        back_populates="connected_cameras"
    )
    attendance_logs = relationship("AttendanceLog", back_populates="camera")