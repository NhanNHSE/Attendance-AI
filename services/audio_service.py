import threading
import wave
import pyaudio
import time
from datetime import datetime
from pathlib import Path

from utils.audio_util import ensure_dir, convert_wav_to_mp3

AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1
AUDIO_CHUNK_SIZE = 1024
MAX_DURATION_SEC = 1200  #20 min 
OVERLAP_SEC = 30         

FORMAT = pyaudio.paInt16
AUDIO_STORAGE_PATH = "data/audio"

_audio_sessions = {}  

def _record_worker(meeting_id: str):
    session = _audio_sessions[meeting_id]

    audio = pyaudio.PyAudio()

    meeting_start_ts = session["start_ts"]
    meeting_dir = Path(AUDIO_STORAGE_PATH) / meeting_id
    ensure_dir(meeting_dir)

    stream = audio.open(
        format=FORMAT,
        channels=AUDIO_CHANNELS,
        rate=AUDIO_SAMPLE_RATE,
        input=True,
        frames_per_buffer=AUDIO_CHUNK_SIZE,
    )

    part_idx = 1
    overlap_frames = []
    overlap_frame_limit = int(
        OVERLAP_SEC * AUDIO_SAMPLE_RATE / AUDIO_CHUNK_SIZE
    )

    def open_new_wave(part: int):
        ts = meeting_start_ts
        wav_path = meeting_dir / f"{meeting_id}_{ts}_part_{part}.wav"
        wf = wave.open(str(wav_path), "wb")
        wf.setnchannels(AUDIO_CHANNELS)
        wf.setsampwidth(audio.get_sample_size(FORMAT))
        wf.setframerate(AUDIO_SAMPLE_RATE)
        return wf, wav_path

    wf, wav_path = open_new_wave(part_idx)
    file_start_time = time.time()

    try:
        while not session["stop"]:
            data = stream.read(AUDIO_CHUNK_SIZE, exception_on_overflow=False)

            wf.writeframes(data)

            overlap_frames.append(data)
            if len(overlap_frames) > overlap_frame_limit:
                overlap_frames.pop(0)

            elapsed = time.time() - file_start_time
            if elapsed >= MAX_DURATION_SEC:
                # rotate file
                wf.close()
                convert_wav_to_mp3(wav_path, wav_path.with_suffix(".mp3"))

                part_idx += 1
                wf, wav_path = open_new_wave(part_idx)

                for frame in overlap_frames:
                    wf.writeframes(frame)

                file_start_time = time.time() - OVERLAP_SEC

    finally:
        wf.close()
        convert_wav_to_mp3(wav_path, wav_path.with_suffix(".mp3"))

        stream.stop_stream()
        stream.close()
        audio.terminate()

def start_recording(meeting_id: str):
    if meeting_id in _audio_sessions:
        raise RuntimeError("Recording already started")

    start_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    _audio_sessions[meeting_id] = {
        "stop": False,
        "start_ts": start_ts,
    }

    thread = threading.Thread(
        target=_record_worker,
        args=(meeting_id,),
        daemon=True,
    )
    thread.start()


def stop_recording(meeting_id: str):
    if meeting_id not in _audio_sessions:
        raise RuntimeError("Recording not found")

    _audio_sessions[meeting_id]["stop"] = True
    del _audio_sessions[meeting_id]