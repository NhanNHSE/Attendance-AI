from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from fastapi import HTTPException, status
from sqlalchemy.orm import joinedload 
from typing import Optional

from db.models.resource_model import Camera
from schemas import resource_schema as camera_schema 
from util.text_processing import normalize_search_string
from util.security import encrypt_password, decrypt_password

async def get_camera_or_404(db: AsyncSession, camera_id: int) -> Camera:
    stmt = (
        select(Camera)
        .where(Camera.id == camera_id)
    )
    result = await db.execute(stmt)
    camera = result.scalar_one_or_none()
    
    if not camera:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, 
            detail="Camera not found"
        )
    return camera

async def create_new_camera(db: AsyncSession, camera_in: camera_schema.CameraCreate):
    existing_cam = await db.scalar(select(Camera).where(Camera.ip_address == camera_in.ip_address))
    if existing_cam:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="Camera with this IP address already exists."
        )
    
    encrypted_pass = encrypt_password(camera_in.password)

    db_camera = Camera(
        name=camera_in.name,
        ip_address=camera_in.ip_address,
        username=camera_in.username,
        encrypted_password=encrypted_pass, 
        rtsp_url=camera_in.rtsp_url,
        is_active=camera_in.is_active
    )

    db.add(db_camera)
    await db.commit()
    await db.refresh(db_camera)
    return db_camera


async def get_all_cameras(
    db: AsyncSession, 
    skip: int = 0, 
    limit: int = 100,
    search: Optional[str] = None
) -> camera_schema.CameraPaginatedResponse:
    base_query = select(Camera)

    if search:
        normalize_search_term = normalize_search_string(search)
        search_term = f"%{normalize_search_term}%"

        base_query = base_query.where(
            func.lower(func.unaccent(Camera.name)).ilike(search_term)
        )

    count_stmt = select(func.count()).select_from(base_query.subquery())
    total_result = await db.execute(count_stmt)
    total = total_result.scalar_one()

    if total == 0:
        return camera_schema.CameraPaginatedResponse(items=[], total=0)

    stmt = (
        base_query
        .order_by(Camera.id.desc())
        .offset(skip)
        .limit(limit)
    )

    result = await db.execute(stmt)
    items = result.scalars().all()

    return camera_schema.CameraPaginatedResponse(
        items=items,
        total=total
    )

async def get_camera_by_id(db: AsyncSession, camera_id: int):
   return await get_camera_or_404(db=db, camera_id=camera_id)

async def update_camera(db: AsyncSession, camera_id: int, camera: camera_schema.CameraUpdate):
    db_camera = await get_camera_or_404(db=db, camera_id=camera_id)
    
    update_data = camera.model_dump(exclude_unset=True)

    if "password" in update_data and update_data["password"]:
        db_camera.encrypted_password = encrypt_password(update_data["password"])
        del update_data["password"]

    for key, value in update_data.items():
        if hasattr(db_camera, key):
            setattr(db_camera, key, value)

    db.add(db_camera)
    await db.commit()
    await db.refresh(db_camera)

    return db_camera

async def delete_camera(db: AsyncSession, camera_id: int):
    db_camera = await get_camera_or_404(db=db, camera_id=camera_id)
    await db.delete(db_camera)
    await db.commit()

    return {"detail": "Camera deleted successfully!"}
    
async def count_active_cameras(db: AsyncSession):
    stmt = select(func.count(Camera.id)).where(Camera.is_active == True)
    return (await db.execute(stmt)).scalar_one() or 0
