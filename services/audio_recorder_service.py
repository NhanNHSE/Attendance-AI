import io
import wave
import pyaudio
import asyncio
import functools
from datetime import datetime
from typing import List
from core.clients import MINIO_CLIENT, redis_client, AUDIO_FOLDER
from core.config import settings
from logger import logger

class AudioRecorder:
    def __init__(self, meeting_id: str):
        self.meeting_id = meeting_id
        self.is_running = False
        
        self.rate = 16000
        self.chunk_size = 1024
        self.channels = 1
        self.format = pyaudio.paInt16
        self.sample_width = 2 # 16 bit

        self.part_duration_sec = 300
        self._queue = asyncio.Queue()
        self._loop = None

    def _mic_callback(self, in_data, frame_count, time_info, status):
        if self.is_running:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, in_data)

        return (None, pyaudio.paContinue)

    async def _processor_worker(self):
        part_count = 1
        chunks_per_part  = int(self.rate / self.chunk_size * self.part_duration_sec)

        logger.info(f"🚀 Worker khởi tạo cho Meeting {self.meeting_id}")

        while self.is_running or not self._queue.empty():
            current_part_frames = []

            for _ in range(chunks_per_part ):
                try:
                    chunk = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                    current_part_frames.append(chunk)
                except asyncio.TimeoutError:
                    if not self.is_running: break
                    continue
            
            if current_part_frames:
                asyncio.create_task(self._process_and_upload(current_part_frames, part_count))
                part_count += 1
        
    def _create_wav_bytes(self, frames: List[bytes]) -> bytes:
        buffer = io.BytesIO()

        with wave.open(buffer, 'wb') as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.sample_width)
            wf.setframerate(self.rate)
            wf.writeframes(b"".join(frames))
        return buffer.getvalue()
    
    async def _process_and_upload(self, frames: List[bytes], part_number: int):
        try:
            wav_data = await self._loop.run_in_executor(
                None, self._create_wav_bytes, frames
            )

            if not wav_data.startswith(b'RIFF'):
                logger.error("❌ Critical: Generated data for Part {} is not a valid WAV!".format(part_number))
                return

            if len(wav_data) < 1000: # File quá ngắn (< 0.03s) thì bỏ qua
                return

            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"part_{part_number}_{timestamp}.wav"
            object_key = f"{AUDIO_FOLDER}/{self.meeting_id}/{filename}"

            upload_func = functools.partial(
                MINIO_CLIENT.put_object,
                bucket_name=settings.MINIO_BUCKET_NAME,
                object_name=object_key,
                data=io.BytesIO(wav_data),
                length=len(wav_data),
                content_type='audio/wav'
            )
            await self._loop.run_in_executor(None, upload_func)

            await redis_client.xadd("speech:tasks", {
                "meeting_id": self.meeting_id,
                "object_key": object_key,
                "part": str(part_number),
                "filename": filename 
            })
            logger.info(f"✅ Part {part_number} uploaded: {object_key}")

        except Exception as e:
            logger.error(f"❌ Worker Error (Part {part_number}): {e}", exc_info=True)


    async def start(self):
        self._loop = asyncio.get_running_loop()
        self.is_running = True

        p = pyaudio.PyAudio()
        stream = p.open(
            format=self.format,
            channels=self.channels,
            rate=self.rate,
            input=True,
            input_device_index=1,
            frames_per_buffer=self.chunk_size,
            stream_callback=self._mic_callback
        )
        try:
            logger.info(f"🎙️ Started Senior Recorder (Py3.8) for {self.meeting_id}")
            await self._processor_worker()
        finally:
            self.is_running = False
            stream.stop_stream()
            stream.close()
            p.terminate()

    def stop(self):
        self.is_running = False