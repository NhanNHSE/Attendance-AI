from pydantic import BaseModel, ConfigDict, Field
from typing import Optional, List

class DepartmentBase(BaseModel):
    department_code: str = Field(..., max_length=20) 
    name: str
    description: Optional[str] = None

class DepartmentCreate(DepartmentBase):
    pass

class DepartmentUpdate(BaseModel):
    department_code: Optional[str] = None
    name: Optional[str] = None
    description: Optional[str] = None

class DepartmentResponse(DepartmentBase):
    id: int 
    representative_count: int = 0

    model_config = ConfigDict(from_attributes=True)

class DepartmentPaginatedResponse(BaseModel):
    items: List[DepartmentResponse]
    total: int
    model_config = ConfigDict(from_attributes=True)