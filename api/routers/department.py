from typing import List, Optional
from fastapi import APIRouter, Depends, Path
from sqlalchemy.ext.asyncio import AsyncSession
from schemas import department_schema, delegate_schema
from services import department_service
from db.models.auth_model import Admin
from api import deps

router = APIRouter(prefix="/departments", tags=["Departments"])

@router.post('/', response_model=department_schema.DepartmentResponse)
async def create_new_department(
    department_in: department_schema.DepartmentCreate,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await department_service.create_department(db=db, department_in=department_in)

@router.get('/', response_model=department_schema.DepartmentPaginatedResponse)
async def get_all_departments(
    skip: int = 0, limit: int = 100, 
    search: Optional[str] = None,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await department_service.get_all_departments(
        db=db, 
        skip=skip, 
        limit=limit,
        search=search
    )

@router.put('/{department_id}', response_model=department_schema.DepartmentUpdate)
async def update_existing_department(
    department_id: int,
    dept_update: department_schema.DepartmentUpdate,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await department_service.update_deparment(
        db=db, 
        department_id=department_id, 
        dept_update=dept_update
    )

@router.delete('/{department_id}')
async def delete_existing_department(
    department_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await department_service.delete_department(db=db, department_id=department_id)

@router.get("/{department_id}/delegates", response_model=delegate_schema.DelegatePaginatedResponse)
async def get_delegates_in_department(
    department_id: int = Path(..., description="ID của phòng ban cần lấy đại biểu"),
    db: AsyncSession = Depends(deps.get_db),
    skip: int = 0,
    limit: int = 100,
    search: Optional[str] = None
):
    return await department_service.get_delegates_by_department(
        db=db, 
        department_id=department_id,
        skip=skip,
        limit=limit,
        search=search
    )

@router.get("/selections")
async def get_departments_for_select(
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await department_service.get_all_departments_for_selections(db=db)