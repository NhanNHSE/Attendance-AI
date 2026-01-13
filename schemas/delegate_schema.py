from pydantic import BaseModel, ConfigDict, EmailStr, Field, HttpUrl
from typing import Optional, List
from datetime import datetime
from .department_schema import DepartmentResponse

class DelegateBase(BaseModel):
    full_name: str
    delegate_code: Optional[str] = None 
    
    department_id: Optional[int] = None 
    
    email: Optional[EmailStr] = None
    phone: Optional[str] = None
    position: Optional[str] = None
    gender: Optional[str] = None
    processing_status: Optional[str] = None

class DelegateCreate(DelegateBase):
    department_id: int 

class DelegateUpdate(BaseModel):
    full_name: Optional[str] = None
    delegate_code: Optional[str] = None
    department_id: Optional[int] = None
    email: Optional[EmailStr] = None
    phone: Optional[str] = None
    position: Optional[str] = None
    gender: Optional[str] = None
    is_active: Optional[bool] = True

class DelegateBulkUpdateDepartment(BaseModel):
    delegate_ids: List[int]
    department_id: Optional[int] = None 

class DelegateResponse(DelegateBase):
    id: int
    avatar_url: Optional[str] = None 
    qdrant_id: Optional[str] = None
    
    is_active: Optional[bool] = True
    processing_status: str
    created_at: datetime
    updated_at: datetime
    
    department: Optional[DepartmentResponse] = None 
    
    attended: bool = False 

    model_config = ConfigDict(from_attributes=True)

class DelegatePaginatedResponse(BaseModel):
    items: List[DelegateResponse]
    total: int

    model_config = ConfigDict(from_attributes=True)