from fastapi import APIRouter
from services.audio_service import start_recording, stop_recording
from services.speech_service import speech_to_text
from services.summarizer_service import summarize_meeting

router = APIRouter(prefix="/meeting", tags=["Meeting"])

@router.post("/start")
async def start_meeting(meeting_id: str):
    start_recording(meeting_id)
    return {"status": "recording_started", "meeting_id": meeting_id}

@router.post("/stop")
async def stop_meeting(meeting_id: str):
    audio_path = stop_recording(meeting_id)
    transcript_path = speech_to_text(audio_path, meeting_id)
    summary_path = summarize_meeting(transcript_path, meeting_id)

    return {
        "status": "completed",
        "meeting_id": meeting_id,
        "transcript": transcript_path,
        "summary": summary_path
    }
