import os
import subprocess
from pathlib import Path

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def get_audio_paths(meeting_id: str, base_path: str):
    wav_path = os.path.join(base_path, f"{meeting_id}.wav")
    mp3_path = os.path.join(base_path, f"{meeting_id}.mp3")
    return wav_path, mp3_path

def convert_wav_to_mp3(wav_path: str, mp3_path: str):
    subprocess.run(
        ["ffmpeg", "-y", "-i", wav_path, mp3_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )
