import os
import requests

from core.config import (
    AZURE_STT_ENDPOINT,
    AZURE_STT_DEPLOYMENT,
    AZURE_STT_API_VERSION,
    AZURE_STT_API_KEY,
    TRANSCRIPT_STORAGE_PATH
)
from utils.text_util import save_transcript

def speech_to_text(audio_file: str, meeting_id: str) -> str:
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    url = (
        f"{AZURE_STT_ENDPOINT}/openai/deployments/"
        f"{AZURE_STT_DEPLOYMENT}/audio/transcriptions"
        f"?api-version={AZURE_STT_API_VERSION}"
    )

    headers = {
        "Authorization": f"Bearer {AZURE_STT_API_KEY}"
    }

    with open(audio_file, "rb") as f:
        files = {
            "file": (os.path.basename(audio_file), f, "audio/mpeg")
        }
        data = {
            "model": AZURE_STT_DEPLOYMENT
        }

        response = requests.post(
            url,
            headers=headers,
            files=files,
            data=data,
            timeout=300
        )

    if response.status_code != 200:
        raise RuntimeError(
            f"Azure STT failed ({response.status_code}): {response.text}"
        )

    result = response.json()
    text = result.get("text", "").strip()

    if not text:
        raise RuntimeError("Azure STT returned empty text")

    transcript_path = save_transcript(
        meeting_id=meeting_id,
        text=text,
        base_path=TRANSCRIPT_STORAGE_PATH
    )
    return transcript_path