from typing import List, Optional
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from pydantic import BaseModel

from schemas import resource_schema
from services import camera_service
from db.models.auth_model import Admin
from db.models.resource_model import Camera
from util.security import decrypt_password
from api import deps

router = APIRouter(prefix="/cameras", tags=["Cameras"])


# ============================================
# DeepStream Integration: Camera Streams API
# ============================================
class CameraStreamInfo(BaseModel):
    """Camera info with full RTSP URL for DeepStream"""
    id: int
    name: str
    rtsp_url: str
    is_active: bool

    class Config:
        from_attributes = True


@router.get("/streams", response_model=List[CameraStreamInfo])
async def get_camera_streams_for_deepstream(
    db: AsyncSession = Depends(deps.get_db)
):
    """
    Lấy danh sách cameras với RTSP URL đầy đủ 
    (bao gồm username/password đã decrypt)
    
    Endpoint này dành cho DeepStream service sử dụng nội bộ.
    Không yêu cầu authentication vì chỉ được gọi từ internal network.
    """
    stmt = select(Camera).where(Camera.is_active == True)
    result = await db.execute(stmt)
    cameras = result.scalars().all()

    streams = []
    for cam in cameras:
        # Build full RTSP URL with credentials
        if cam.rtsp_url and cam.rtsp_url.startswith("rtsp://"):
            # URL đã có sẵn credentials
            full_url = cam.rtsp_url
        else:
            # Build URL từ components
            password = ""
            if cam.encrypted_password:
                try:
                    password = decrypt_password(cam.encrypted_password)
                except Exception:
                    password = ""

            # Default stream path
            stream_path = cam.rtsp_url or "stream1"
            if stream_path.startswith("/"):
                stream_path = stream_path[1:]

            if cam.username and password:
                full_url = f"rtsp://{cam.username}:{password}@{cam.ip_address}:554/{stream_path}"
            else:
                full_url = f"rtsp://{cam.ip_address}:554/{stream_path}"

        streams.append(CameraStreamInfo(
            id=cam.id,
            name=cam.name or f"Camera {cam.id}",
            rtsp_url=full_url,
            is_active=cam.is_active
        ))

    return streams


# ============================================
# Original Camera CRUD Endpoints
# ============================================

@router.post("/", response_model=resource_schema.CameraResponse)
async def create_new_camera(
    camera_in: resource_schema.CameraCreate,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await camera_service.create_new_camera(db=db, camera_in=camera_in)

@router.get("/", response_model=resource_schema.CameraPaginatedResponse)
async def get_all_cameras(
    skip: int = 0,
    limit: int = 100,
    search: Optional[str] = None,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await camera_service.get_all_cameras(
        db=db, 
        skip=skip, 
        limit=limit, 
        search=search
    )

@router.get("/count_active")
async def count_active_cameras(
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await camera_service.count_active_cameras(db=db)

@router.get("/{camera_id}", response_model=resource_schema.CameraResponse)
async def get_camera_info(
    camera_id: int,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await camera_service.get_camera_by_id(db=db, camera_id=camera_id)

@router.put("/{camera_id}", response_model=resource_schema.CameraResponse)
async def update_camera(
    camera_id: int,
    camera: resource_schema.CameraUpdate,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await camera_service.update_camera(db=db, camera_id=camera_id, camera=camera)

@router.delete("/{camera_id}")
async def delete_camera(
    camera_id: int,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await camera_service.delete_camera(db=db, camera_id=camera_id)

