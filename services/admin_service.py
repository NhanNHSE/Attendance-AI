from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import joinedload 
from fastapi import HTTPException, status
from typing import Optional

from db.models.auth_model import Admin, Role
from schemas import auth_schema
from services import auth_service

async def get_admin_by_username(db: AsyncSession, username: str):
    stmt = (
        select(Admin)
        .options(joinedload(Admin.role))
        .where(Admin.username == username)
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()

async def get_all_admins(db: AsyncSession, skip: int = 0, limit: int = 100):
    stmt = (
        select(Admin)
        .options(joinedload(Admin.role))
        .offset(skip)
        .limit(limit)
    )
    result = await db.execute(stmt)
    return result.scalars().all()

async def create_admin(db: AsyncSession, admin_in: auth_schema.AdminCreate):
    existing_admin = await get_admin_by_username(db, username=admin_in.username)

    if existing_admin:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered"
        )

    role_stmt = select(Role).where(Role.id == admin_in.role_id)
    role_result = await db.execute(role_stmt)
    role_db = role_result.scalar_one_or_none()

    if not role_db:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Role with id {admin_in.role_id} does not exist"
        ) 

    hashed_password = auth_service.get_password_hash(admin_in.password)
    db_admin = Admin(
        username=admin_in.username, 
        full_name=admin_in.full_name,
        hashed_password=hashed_password,
        role_id=admin_in.role_id,
        is_active=admin_in.is_active
    )

    db.add(db_admin)
    await db.commit()
    await db.refresh(db_admin)
    db_admin.role = role_db

    return db_admin

async def authenticate_admin(db: AsyncSession, username: str, password: str) -> Optional[Admin]:
    admin = await get_admin_by_username(db, username)
    if not admin:
        return None

    if not admin.is_active:
        return None
    
    if not auth_service.verify_password(password, admin.hashed_password):
        return None
    
    return admin