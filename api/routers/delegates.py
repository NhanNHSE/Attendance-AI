from fastapi import APIRouter, Depends, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession

from typing import List, Optional
from schemas import delegate_schema
from services import delegate_service
from db.models.auth_model import Admin
from api import deps

router = APIRouter(prefix="/delegates", tags=["Delegates"])

@router.post("/", response_model=delegate_schema.DelegateResponse)
async def create_new_delegate(
    full_name: str = Form(...),
    department_id: int = Form(...),
    email: str = Form(None),
    phone: str = Form(None),
    position: str = Form(None),
    gender: str = Form(None),
    delegate_code: Optional[str] = Form(None),
    image_file: UploadFile = File(None),
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    """
    Tạo một đại biểu mới.
    - Nhận thông tin và ảnh.
    - Lưu vào DB.
    - Kích hoạt một tác vụ nền để xử lý nhận diện khuôn mặt.
    """
    delegate_in = delegate_schema.DelegateCreate(
        full_name=full_name,
        department_id=department_id,
        email=email,
        phone=phone,
        position=position,
        gender=gender,
        delegate_code=delegate_code
    )
    return await delegate_service.create_delegate(
        db=db, 
        delegate_in=delegate_in, 
        image_file=image_file
    )

@router.get("/", response_model=delegate_schema.DelegatePaginatedResponse)
async def get_all_delegates(
    department_id: Optional[int] = None,
    search: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await delegate_service.get_all_delegates(
        db=db, 
        search=search, 
        skip=skip, 
        limit=limit,
        department_id=department_id
    )

@router.get("/{delegate_id}", response_model=delegate_schema.DelegateResponse)
async def get_delegate_info(
    delegate_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await delegate_service.get_delegate_by_id(
        db=db,
        delegate_id=delegate_id
    )

@router.put("/{delegate_id}")
async def update_delegate(
    delegate_id: int, 
    image_file: Optional[UploadFile] = File(None),
    full_name: Optional[str] = Form(None),
    department_id: Optional[int] = Form(None), 
    delegate_code: Optional[str] = Form(None), 
    email: Optional[str] = Form(None),
    phone: Optional[str] = Form(None),
    position: Optional[str] = Form(None),
    gender: Optional[str] = Form(None),
    is_active: Optional[bool] = Form(None),
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    update_data_schema = delegate_schema.DelegateUpdate(
        full_name=full_name,
        department_id=department_id,
        delegate_code=delegate_code,
        email=email,
        phone=phone,
        position=position,
        gender=gender,
        is_active=is_active
    )
    return await delegate_service.update_delegate(
        db=db, 
        delegate_id=delegate_id, 
        delegate_update=update_data_schema,
        image_file=image_file
    )

@router.delete("/{delegate_id}")
async def delete_delegate(
    delegate_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await delegate_service.delete_delegate(
        db=db, 
        delegate_id=delegate_id
    )

@router.get("/{delegate_id}/attendance-logs")
async def get_delegate_history(
    delegate_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await delegate_service.get_attendance_history(
        db=db, 
        delegate_id=delegate_id
    )


@router.patch("/bulk-update-department", status_code=200)
async def bulk_update_department_for_delegates(
    update_info: delegate_schema.DelegateBulkUpdateDepartment,
    db: AsyncSession = Depends(deps.get_db), 
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await delegate_service.bulk_update_delegates_department(
        db=db,
        update_info=update_info
    )