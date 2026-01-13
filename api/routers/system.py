from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional
from datetime import datetime

from api import deps
from services import audit_service
from schemas import system_schema
from db.models.auth_model import Admin

router = APIRouter(prefix="/system", tags=["System & Audit"])

@router.get("/audit-logs", response_model=system_schema.AuditLogPaginatedResponse)
async def view_audit_logs(
    action: Optional[str] = Query(None, description="CREATE, UPDATE, DELETE, LOGIN"),
    target_table: Optional[str] = Query(None, description="Tên bảng bị tác động"),
    actor_name: Optional[str] = Query(None, description="Tên người thực hiện"),
    start_date: Optional[datetime] = Query(None),
    end_date: Optional[datetime] = Query(None),

    skip: int = 0,
    limit: int = 50,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_superuser)
):
    return await audit_service.get_audit_log(
        db=db,
        skip=skip,
        limit=limit,
        action=action,
        target_table=target_table,
        actor_name=actor_name,
        start_date=start_date,
        end_date=end_date
    )