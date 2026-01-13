from pydantic import BaseModel, ConfigDict
from typing import Optional, List

class RoleBase(BaseModel):
    name: str
    description: Optional[str] = None

class RoleResponse(RoleBase):
    id: int
    model_config = ConfigDict(from_attributes=True)

class AdminBase(BaseModel):
    full_name: Optional[str] = None
    username: str
    is_active: bool = True

class AdminCreate(AdminBase):
    password: str
    role_id: int 

class AdminUpdate(BaseModel):
    full_name: Optional[str] = None
    password: Optional[str] = None
    role_id: Optional[int] = None
    is_active: Optional[bool] = None

class AdminResponse(AdminBase):
    id: int
    role: Optional[RoleResponse] = None 
    
    model_config = ConfigDict(from_attributes=True)

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: Optional[str] = None

class LoginResponse(BaseModel):
    access_token: str
    token_type: str
    user: AdminResponse