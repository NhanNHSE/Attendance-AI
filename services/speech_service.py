import os
import requests
from core.config import AppConfig
from utils.text_util import save_transcript

# Load config
_cfg = AppConfig()
_stt_cfg = _cfg.azure_stt

def speech_to_text(audio_file: str, meeting_id: str, transcript_base_path: str) -> str:
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    url = (
        f"{_stt_cfg.endpoint}/openai/deployments/"
        f"{_stt_cfg.deployment}/audio/transcriptions"
        f"?api-version={_stt_cfg.api_version}"
    )

    headers = {
        "Authorization": f"Bearer {_stt_cfg.api_key}"
    }

    with open(audio_file, "rb") as f:
        files = {
            "file": (os.path.basename(audio_file), f, "audio/mpeg")
        }
        data = {
            "model": _stt_cfg.deployment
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