import io
import wave
import pyaudio
import audioop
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
        
        self.target_rate = 16000
        self.actual_rate = 16000
        self.chunk_size = 1024
        self.channels = 1
        self.format = pyaudio.paInt16
        self.sample_width = 2 # 16 bit

        self.part_duration_sec = 60
        self._queue = asyncio.Queue()
        self._loop = None

    def _find_best_rate(self, p, device_index):
        for rate in [16000, 44100, 48000]:
            try:
                if p.is_format_supported(rate, input_device=device_index, 
                                        input_channels=self.channels, 
                                        input_format=self.format):
                    return rate
            except Exception:
                continue

        return None

    def _mic_callback(self, in_data, frame_count, time_info, status):
        if self.is_running and in_data:
            if self.actual_rate != self.target_rate:
                in_data, _ = audioop.ratecv(in_data, 2, self.channels, 
                                           self.actual_rate, self.target_rate, None)
            self._loop.call_soon_threadsafe(self._queue.put_nowait, in_data)

        return (None, pyaudio.paContinue)

    async def _processor_worker(self):
        part_count = 1
        # chunks_per_part  = int(self.rate / self.chunk_size * self.part_duration_sec)

        logger.info(f"🚀 Worker khởi tạo cho Meeting {self.meeting_id}")

        while self.is_running:
            current_part_frames = []

            start_time = asyncio.get_event_loop().time()

            last_heartbeat = start_time
            
            logger.info(f"⏳ Đang thu âm Part {part_count}...")

            while (asyncio.get_event_loop().time() - start_time) < self.part_duration_sec:

                try:
                    chunk = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                    current_part_frames.append(chunk)

                    now = asyncio.get_event_loop().time()
                    if now - last_heartbeat > 30:
                        logger.info(f"💓 [Meeting {self.meeting_id}] Recording in progress... Frames in current part: {len(current_part_frames)}")
                        last_heartbeat = now
                except asyncio.TimeoutError:
                    if not self.is_running: break

                    logger.warning(f"🔇 [Meeting {self.meeting_id}] No audio data in the last 1s. Is mic working?")
                    continue
            
            if current_part_frames:
                logger.info(f"📦 Part {part_count} full. Size: {len(current_part_frames)} chunks. Starting upload...")
                asyncio.create_task(self._process_and_upload(current_part_frames, part_count))
                part_count += 1
            else:
                logger.warning("⚠️ Không nhận được dữ liệu âm thanh nào trong 5 phút qua. Mic có vấn đề?")
        
    def _find_l90_index(self, p):
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if "L90" in info['name'] or "USB Audio" in info['name']:
                if info['maxInputChannels'] > 0:
                    return i
        return None

    def _create_wav_bytes(self, frames: List[bytes]) -> bytes:
        buffer = io.BytesIO()

        with wave.open(buffer, 'wb') as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.sample_width)
            wf.setframerate(self.target_rate)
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
        from utils.log_util import suppress_stderr
        self._loop = asyncio.get_running_loop()
        logger.info(f"===> 🎙️ [Step 1] AudioRecorder.start() gọi cho Meeting {self.meeting_id}")

        try:
            # logger.info("===> 🎙️ [Step 2] Khởi tạo PyAudio object...")
            with suppress_stderr():
                p = pyaudio.PyAudio()
                device_index = 24
                
                # logger.info(f"===> 🎙️ [Step 3] Đang kiểm tra Sample Rate cho Index {device_index}...")
                best_rate = self._find_best_rate(p, device_index)
            
            if not best_rate:
                logger.error(f"❌ [Step 3.1] Thiết bị {device_index} không hỗ trợ rate nào.")
                p.terminate()
                return

            self.actual_rate = best_rate
            logger.info(f"✅ [Step 4] Mic OK! Index: {device_index}, Rate: {self.actual_rate}Hz")

            self.is_running = True
            
            # logger.info("===> 🎙️ [Step 5] Đang mở stream p.open()...")
            stream = p.open(
                format=self.format,
                channels=self.channels,
                rate=self.actual_rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._mic_callback
            )
            
            # logger.info(f"🎙️ [Step 6] Senior Recorder LIVE (Đang chạy processor_worker)")
            await self._processor_worker()

        except Exception as e:
            logger.error(f"💥 [CRASH] AudioRecorder gặp lỗi: {str(e)}", exc_info=True)
        finally:
            logger.info("===> 🎙️ [Step Final] Đang dọn dẹp tài nguyên...")
            self.is_running = False
            if 'stream' in locals():
                stream.stop_stream()
                stream.close()
            if 'p' in locals():
                p.terminate()

    def stop(self):
        self.is_running = False