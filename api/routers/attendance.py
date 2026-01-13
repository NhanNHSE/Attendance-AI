from fastapi import APIRouter, Depends, BackgroundTasks
from core.socket_manager import sio
from sqlalchemy.ext.asyncio import AsyncSession
from services import attendance_service
from schemas import attendance_schema
from api import deps

router = APIRouter(prefix="/attendance", tags=["Attendance"])

@router.post("/check-in/{meeting_id}", response_model=attendance_schema.CheckInResponse)
async def check_in_delegate(
    meeting_id: int,
    check_in_data: attendance_schema.CheckInRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(deps.get_db)
):  
    return await attendance_service.process_check_in(
        db=db, 
        meeting_id=meeting_id, 
        check_in_data=check_in_data,
        background_tasks=background_tasks
    )
