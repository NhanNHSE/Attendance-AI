import asyncio
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from schemas import auth_schema
from services import admin_service
from db.models.auth_model import Admin
from api import deps

router = APIRouter(prefix="/admin", tags=["Admins"])

@router.post("/", response_model=auth_schema.AdminResponse)
async def create_new_admin(
    admin: auth_schema.AdminCreate,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await admin_service.create_admin(db=db, admin_in=admin)

@router.get("/me", response_model=auth_schema.AdminResponse)
async def read_admin_me(current_admin = Depends(deps.get_current_admin)):
    return current_admin

@router.get('/')
async def get_all_admins(
    skip: int = 0,
    limit: int = 100,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin) 
):
    return await admin_service.get_all_admins(db=db, skip=skip, limit=limit)