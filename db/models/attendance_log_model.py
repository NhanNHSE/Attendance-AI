from sqlalchemy import Column, String, Boolean, ForeignKey, DateTime, Float, Integer
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from db.base import Base
class AttendanceLog(Base):
    """Log lịch sử check-in từ Camera/AI"""
    __tablename__ = "attendance_logs"
    
    meeting_id = Column(Integer, ForeignKey("meetings.id"))
    delegate_id = Column(Integer, ForeignKey("delegates.id"), nullable=True) 
    camera_id = Column(Integer, ForeignKey("cameras.id"))
    
    check_in_time = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    
    # AI Evidence
    captured_image_url = Column(String(255)) 
    confidence_score = Column(Float) 
    
    is_unknown = Column(Boolean, default=False)

    meeting = relationship("Meeting", back_populates="attendance_logs")
    delegate = relationship("Delegate", back_populates="attendance_logs")
    camera = relationship("Camera", back_populates="attendance_logs")
