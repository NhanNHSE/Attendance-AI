import os
import requests
from core.config import settings
from utils.text_util import save_transcript

def speech_to_text(audio_file: str, meeting_id: str, transcript_base_path: str) -> str:
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    endpoint = settings.AZURE_STT_OPENAI_ENDPOINT
    api_key = settings.AZURE_STT_OPENAI_API_KEY
    deployment = settings.AZURE_STT_OPENAI_DEPLOYMENT
    api_version = settings.AZURE_STT_OPENAI_API_VERSION

    url = (
        f"{endpoint}/openai/deployments/"
        f"{deployment}/audio/transcriptions"
        f"?api-version={api_version}"
    )

    headers = {"Authorization": f"Bearer {api_key}"}

    with open(audio_file, "rb") as f:
        files = {
            "file": (os.path.basename(audio_file), f, "audio/mpeg")
        }
        data = {
            "model": deployment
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
        base_path=transcript_base_path
    )
    return transcript_path