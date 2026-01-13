from pydantic import BaseModel, ConfigDict, Field
from typing import Optional, List

# Camera schema
class CameraBase(BaseModel):
    name: Optional[str] = None
    ip_address: str
    rtsp_url: Optional[str] = None 
    username: str
    is_active: bool = True

class CameraCreate(CameraBase):
    password: str 

class CameraUpdate(BaseModel):
    name: Optional[str] = None
    ip_address: Optional[str] = None
    rtsp_url: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None 
    is_active: Optional[bool] = None
    
class CameraResponse(CameraBase):
    id: int
    # Không trả về password và encrypted_password vì lý do bảo mật
    model_config = ConfigDict(from_attributes=True)

class CameraPaginatedResponse(BaseModel):
    items: List[CameraResponse]
    total: int
    model_config = ConfigDict(from_attributes=True)