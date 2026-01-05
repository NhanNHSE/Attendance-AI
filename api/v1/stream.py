from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from services.stream_service import get_video_stream

router = APIRouter(prefix="/stream", tags=["Streaming"])

@router.get("/video_feed/{camera_id}")
async def video_feed(camera_id: int):
    return StreamingResponse(
        get_video_stream(camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )