import pyaudio
import wave
import asyncio
from datetime import datetime
from core.clients import MINIO_CLIENT, redis_client
from core.config import settings
from logger import logger

class AudioRecoreder:
    def __init__(self, meeting_id: str):
        self.meeting_id = meeting_id
        self.is_recording = True
        self.chunk_duration = 300

    async def record_loop(self):
        audio = pyaudio.PyAudio()
        stream = audio.open(format=pyaudio.paInt16, channels=1, rate=16000, 
                          input=True, frames_per_buffer=1024)
        
        part = 1
        logger.info(f"🎙️ Bắt đầu ghi âm cuộc họp {self.meeting_id}")

        while self.is_recording:
            frames = []
            start_time = datetime.now()

            for _ in range(0, int(16000 / 1024 * self.chunk_duration)):
                if not self.is_recording: break

                data = stream.read(1024, exception_on_overflow=False)
                frames.append(data)

            filename = f"meeting_{self.meeting_id}_part_{part}.wav"
            object_key = f"audio/{self.meeting_id}/{filename}"

            await self._upload_to_minio(frames, object_key)

            await redis_client.xadd("speech:tasks", {
                "meeting_id": self.meeting_id,
                "object_key": object_key,
                "part": str(part)
            })
            part += 1
        
        stream.stop_stream()
        stream.close()
        audio.terminate()