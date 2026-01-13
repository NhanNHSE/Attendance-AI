from pydantic import BaseModel, ConfigDict, Field
from datetime import datetime
from typing import List, Optional
from enum import Enum
from .resource_schema import CameraResponse
from .delegate_schema import DelegateResponse

class MeetingStatus(str, Enum):
    SCHEDULED = "SCHEDULED"
    ONGOING = "ONGOING"
    FINISHED = "FINISHED"
    CANCELLED = "CANCELLED"

class RSVPStatus(str, Enum):
    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    DECLINED = "DECLINED"

class DietaryPreference(str, Enum):
    NORMAL = "NORMAL"
    VEGETARIAN = "VEGETARIAN"

class MeetingInviteRequest(BaseModel):
    delegate_ids: List[int]


class AttendeeUpdateInfo(BaseModel):
    """Dùng để cập nhật trạng thái khách mời (RSVP, ăn uống)"""
    rsvp_status: Optional[RSVPStatus] = None
    registered_meal: Optional[bool] = None
    dietary_preference: Optional[DietaryPreference] = None
    is_meal_consumed: Optional[bool] = None

class MeetingAttendeeResponse(BaseModel):
    id: int
    delegate: DelegateResponse
    is_required: bool
    
    rsvp_status: RSVPStatus
    registered_meal: bool
    dietary_preference: DietaryPreference
    is_meal_consumed: bool

    model_config = ConfigDict(from_attributes=True)

class MeetingBase(BaseModel):
    name: str
    meeting_code: Optional[str] = None
    description: Optional[str] = None
    start_time: datetime
    end_time: datetime
    person_in_charge: Optional[str] = None
    notes: Optional[str] = None

class MeetingCreate(MeetingBase):
    delegate_ids: Optional[List[int]] = [] 
    camera_ids: Optional[List[int]] = []

class MeetingUpdate(BaseModel):
    name: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    status: Optional[MeetingStatus] = None
    notes: Optional[str] = None
    person_in_charge: Optional[str] = None
    camera_ids: Optional[List[int]] = []

class MeetingResponse(MeetingBase):
    id: int
    status: MeetingStatus
    connected_cameras: List[CameraResponse] = []
    
    total_attendees: int = 0
    present_count: int = 0
    
    model_config = ConfigDict(from_attributes=True)

class MeetingSummaryResponse(MeetingBase):
    id: int
    status: MeetingStatus
    
    connected_cameras: Optional[List[CameraResponse]] = None
    # Computed fields
    total_delegates: int = 0
    present_delegates: int = 0
    
    """Chi tiết cuộc họp bao gồm danh sách người tham dự"""
    total_meals: int = 0
    
    delegates: List[DelegateResponse] = [] 
    model_config = ConfigDict(from_attributes=True)

class MeetingPaginatedResponse(BaseModel):
    items: List[MeetingSummaryResponse]
    total: int

    model_config = ConfigDict(from_attributes=True)

# Dashboard
class MeetingStatsResponse(BaseModel):
    total_invited: int
    total_present: int
    total_absent: int
    total_meals: int
    checkin_rate: float = 0.0

class MeetingAttendeeItems(BaseModel):
    id: int
    full_name: str
    position: Optional[str] = None
    avatar_url: Optional[str] = None
    department_name: Optional[str] = None

    status: str
    check_in_time: Optional[datetime] = None
    registered_meal: bool

    model_config = ConfigDict(from_attributes=True)

class MeetingAttendeeListResponse(BaseModel):
    items: List[MeetingAttendeeItems]
    total: int

    model_config = ConfigDict(from_attributes=True)

class MeetingDashboardDetailResponse(BaseModel):
    id: int
    name: str
    meeting_code: str
    start_time: datetime
    end_time: datetime
    person_in_charge: Optional[str] = None
    status: str
    note: Optional[str] = None

    connected_cameras: List[CameraResponse] = []
    stats: MeetingStatsResponse
    attendees: MeetingAttendeeListResponse

    documents: List[str] = []

    model_config = ConfigDict(from_attributes=True)