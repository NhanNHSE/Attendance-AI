import threading
import wave
import pyaudio

from utils.audio_util import ensure_dir, get_audio_paths, convert_wav_to_mp3
from core.config import (
    AUDIO_SAMPLE_RATE,
    AUDIO_CHANNELS,
    AUDIO_CHUNK_SIZE,
    AUDIO_STORAGE_PATH
)
FORMAT = pyaudio.paInt16

_audio_sessions = {}  # meeting_id -> control flag cho audio queue

def _record_worker(meeting_id: str):
    audio = pyaudio.PyAudio()
    stop_flag = _audio_sessions[meeting_id]
    ensure_dir(AUDIO_STORAGE_PATH)
    wav_path, mp3_path = get_audio_paths(meeting_id, AUDIO_STORAGE_PATH)

    stream = audio.open(
        format=FORMAT,
        channels=AUDIO_CHANNELS,
        rate=AUDIO_SAMPLE_RATE,
        input=True,
        frames_per_buffer=AUDIO_CHUNK_SIZE
    )
    frames = []

    while not stop_flag["stop"]:
        data = stream.read(AUDIO_CHUNK_SIZE, exception_on_overflow=False)
        frames.append(data)

    stream.stop_stream()
    stream.close()
    audio.terminate()

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(AUDIO_CHANNELS)
        wf.setsampwidth(audio.get_sample_size(FORMAT))
        wf.setframerate(AUDIO_SAMPLE_RATE)
        wf.writeframes(b"".join(frames))

    convert_wav_to_mp3(wav_path, mp3_path)

def start_recording(meeting_id: str):
    if meeting_id in _audio_sessions:
        raise RuntimeError("Recording already started")

    _audio_sessions[meeting_id] = {"stop": False}

    thread = threading.Thread(
        target=_record_worker,
        args=(meeting_id,),
        daemon=True
    )
    thread.start()

def stop_recording(meeting_id: str) -> str:
    if meeting_id not in _audio_sessions:
        raise RuntimeError("Recording not found")

    _audio_sessions[meeting_id]["stop"] = True
    del _audio_sessions[meeting_id]

    _, mp3_path = get_audio_paths(meeting_id, AUDIO_STORAGE_PATH)
    return mp3_path