from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime
from typing import Optional
from .meeting_schema import MeetingResponse
from .delegate_schema import DelegateResponse

class CheckInRequest(BaseModel):
    image_base64: str
    camera_ip: Optional[str] = None 

class CheckInResponse(BaseModel):
    delegate_id: int
    delegate_name: str
    delegate_department: str
    welcome_message: str
    has_meal: bool

class AttendanceLogResponse(BaseModel):
    id: int
    check_in_time: datetime
    captured_image_url: Optional[str] = None
    confidence_score: Optional[float] = None
    is_unknown: bool
    
    meeting: Optional[MeetingResponse] = None
    delegate: Optional[DelegateResponse] = None
    
    model_config = ConfigDict(from_attributes=True)