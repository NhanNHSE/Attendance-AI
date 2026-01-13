from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from services.stream_service import get_stream_generator

router = APIRouter(prefix="/stream", tags=["Live Stream"])

@router.get("/monitor/{meeting_id}/{camera_id}")
async def stream_monitor(meeting_id: int, camera_id: int):
    return StreamingResponse(
        get_stream_generator(camera_id, meeting_id),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )