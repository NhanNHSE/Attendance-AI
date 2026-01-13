from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional
from schemas import meeting_schema, resource_schema, delegate_schema
from services import meeting_service
from db.models.auth_model import Admin
from api import deps

from datetime import datetime

router = APIRouter(prefix="/meetings", tags=["Meetings"])

@router.post("/", response_model=meeting_schema.MeetingResponse)
async def create_new_meetings(
    meeting_in: meeting_schema.MeetingCreate,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.create_meeting(db=db, meeting_in=meeting_in)

@router.post('/{meeting_id}/invite')
async def invite_delegates_to_meetings(
    meeting_id: int, 
    invite_data: meeting_schema.MeetingInviteRequest,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.invite_delegates(
        db=db, 
        meeting_id=meeting_id, 
        invite_data=invite_data
    )

@router.get("/", response_model=meeting_schema.MeetingPaginatedResponse)
async def get_meetings_list(
    skip: int = 0,
    limit: int = 100,
    search: Optional[str] = None,
    from_date: Optional[datetime] = None,
    to_date: Optional[datetime] = None,
    status: Optional[str] = None,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    
    return await meeting_service.get_all_meeting_summary(
        db=db, 
        skip=skip, 
        limit=limit,
        search=search,
        from_date=from_date,
        to_date=to_date,
        status=status
    )

# @router.get("/", response_model=List[meeting_schema.MeetingResponse])
# async def get_all_meetings(
#     skip: int = 0,
#     limit: int = 100,
#     db: AsyncSession = Depends(deps.get_db),
# ):
#     return await meeting_service.get_all_meetings(db=db, skip=skip, limit=limit)

@router.get("/{meeting_id}", response_model=meeting_schema.MeetingResponse)
async def get_meeting_info(
    meeting_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.get_meeting_by_id(db=db, meeting_id=meeting_id)

@router.put("/{meeting_id}", response_model=meeting_schema.MeetingUpdate)
async def update_meeting(
    meeting_id: int, 
    meeting_update: meeting_schema.MeetingUpdate,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.update_meeting(
        db=db, 
        meeting_update=meeting_update, 
        meeting_id=meeting_id
    )

@router.delete("/{meeting_id}")
async def delete_meeting(
    meeting_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.delete_meeting(db=db, meeting_id=meeting_id)

@router.get("/{meeting_id}/cameras", response_model=List[resource_schema.CameraResponse])
async def get_meetings_cameras(
    meeting_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.get_camera_for_meeting(db=db, meeting_id=meeting_id)

@router.get("/{meeting_id}/attendees", response_model=delegate_schema.DelegatePaginatedResponse)
async def get_attendees_for_meeting(
    meeting_id: int,
    skip: Optional[int] = 0,
    limit: Optional[int] = 100,
    search: Optional[str] = None,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.get_all_attendees_for_meeting(
        db=db,
        meeting_id=meeting_id,
        skip=skip,
        limit=limit,
        search=search
    )

@router.patch("/{meeting_id}/end")
async def end_meeting_endpoint(
    meeting_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.end_meeting_now(db=db, meeting_id=meeting_id)

@router.get("/{meeting_id}/dashboard-detail", response_model=meeting_schema.MeetingDashboardDetailResponse)
async def get_meeting_dashboard_detail(
    meeting_id: int,
    status: Optional[str] = Query(None, description="Filter: PRESENT, ABSENT"),
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.get_meeting_dashboard_detail(
        db=db,
        meeting_id=meeting_id,
        filter_status=status,
        skip=skip,
        limit=limit
    )

@router.post("/{meeting_id}/remove-attendees")
async def remove_attendees_endpoint(
    meeting_id: int,
    remove_data: meeting_schema.MeetingInviteRequest,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await meeting_service.remove_attendeess_from_meeting(
        db=db,
        meeting_id=meeting_id,
        remove_data=remove_data
    )