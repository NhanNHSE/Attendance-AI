from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, desc, and_
from typing import Optional, Dict, Any
from datetime import datetime

from db.models.system_model import AuditLog
from db.session import AsyncSessionLocal
from logger import logger

async def create_audit_log(
    actor_id: Optional[int],
    actor_name: Optional[str],
    action: str,
    target_table: str,
    target_id: Optional[int],
    changes: Optional[Dict[str, Any]] = None,
    ip_address: Optional[str] = None,
    # user_agent: Optional[str] = None
):
    async with AsyncSessionLocal() as db:
        try:
            log_entry = AuditLog(
                actor_id=actor_id,
                actor_name=actor_name,
                action=action,
                target_table=target_table,
                target_id=target_id,
                changes=changes,
                ip_address=ip_address,
                # user_agent=user_agent
            )

            db.add(log_entry)
            await db.commit()
        except Exception as e:
            logger.error(f"Failed to write audit log: {e}")

    
async def get_audit_log(
    db: AsyncSession,
    skip: int = 0,
    limit: int = 50,
    action: Optional[str] = None,
    target_table: Optional[str] = None,
    actor_name: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None
):
    stmt = select(AuditLog)

    filters = []

    if action:
        filters.append(AuditLog.action == action)
    
    if target_table:
        filters.append(AuditLog.target_table == target_table)

    if actor_name:
        filters.append(func.lower(AuditLog.actor_name).ilike(f"%{actor_name.lower()}%"))

    if start_date:
        filters.append(AuditLog.created_at >= start_date)

    if end_date:
        filters.append(AuditLog.created_at <= end_date)

    if filters:
        stmt = stmt.where(and_(*filters))

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = (await db.execute(count_stmt)).scalar_one()

    if total == 0:
        return {"items": [], "total": 0}
    
    stmt = stmt.order_by(desc(AuditLog.created_at)).offset(skip).limit(limit)

    result = await db.execute(stmt)
    items = result.scalars().all()

    return {"items": items, "total": total}