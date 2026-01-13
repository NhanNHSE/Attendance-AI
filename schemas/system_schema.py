from pydantic import BaseModel, ConfigDict, Field
from typing import Optional, Dict, Any, List
from datetime import datetime

class AuditLogFilter(BaseModel):
    action: Optional[str] = None
    target_table: Optional[str] = None
    actor_name: Optional[str] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None

class AuditLogResponse(BaseModel):
    id: int
    actor_id: Optional[int] = None
    actor_name: Optional[str] = None
    action: str
    target_table: str
    target_id: Optional[int] = None

    # JSONB trong Postgres sẽ map sang Dict
    changes: Optional[Dict[str, Any]] = None

    ip_address: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class AuditLogPaginatedResponse(BaseModel):
    items: List[AuditLogResponse]
    total: int

    model_config = ConfigDict(from_attributes=True)