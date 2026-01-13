from sqlalchemy import Column, String, Boolean, Table, ForeignKey, DateTime, Enum, Integer
from sqlalchemy.orm import relationship
from db.base import Base
import enum

class MeetingStatus(str, enum.Enum):
    SCHEDULED = "SCHEDULED"
    ONGOING = "ONGOING"
    FINISHED = "FINISHED"
    CANCELED = "CANCELED"

class RSVPStatus(str, enum.Enum):
    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    DECLINED = "DECLINED"

class DietaryPreference(str, enum.Enum):
    NORMAL = "NORMAL"
    VEGETARIAN = "VEGETARIAN"

meeting_cameras = Table(
    'meeting_cameras',
    Base.metadata,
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

    person_in_charge = Column(String(255), nullable=True)
    notes = Column(String, nullable=True)
    
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=True)

    connected_cameras = relationship(
        "Camera",
        secondary=meeting_cameras,
        back_populates="meetings",
        lazy="selectin"
    )
    attendees = relationship("MeetingAttendee", back_populates="meeting")
    attendance_logs = relationship("AttendanceLog", back_populates="meeting")

class MeetingAttendee(Base):
    """Bản
    g trung gian quản lý khách mời và đặt ăn"""
    __tablename__ = "meeting_attendees"
    
    meeting_id = Column(Integer, ForeignKey("meetings.id"), nullable=False)
    delegate_id = Column(Integer, ForeignKey("delegates.id"), nullable=False)
    
    is_required = Column(Boolean, default=True) 
    rsvp_status = Column(Enum(RSVPStatus), default=RSVPStatus.PENDING)
    
    registered_meal = Column(Boolean, default=False) 
    dietary_preference = Column(Enum(DietaryPreference), default=DietaryPreference.NORMAL)
    is_meal_consumed = Column(Boolean, default=False) 
    
    meeting = relationship("Meeting", back_populates="attendees")
    delegate = relationship("Delegate", back_populates="meeting_attendances")
