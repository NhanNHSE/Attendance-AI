import io
import json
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


from .stt import WhisperTranscriber
from .azure_service import correct_spelling_errors, merge_texts, map_summarize_chunks, reduce_summaries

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

        self.part_duration_sec = 300
        self._queue = asyncio.Queue()
        self._loop = None

        self._audio = []
        self.whipser_transcriber = WhisperTranscriber()

        self._summary_task = None  # Thêm dòng này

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

            # await redis_client.xadd("speech:tasks", {
            #     "meeting_id": self.meeting_id,
            #     "object_key": object_key,
            #     "part": str(part_number),
            #     "filename": filename 
            # })
            # logger.info(f"✅ Part {part_number} uploaded: {object_key}")

            self._audio.append(
                {
                    "meeting_id": self.meeting_id,
                    "object_key": object_key,
                    "part": str(part_number),
                    "filename": filename 
                }
            )

        except Exception as e:
            logger.error(f"❌ Worker Error (Part {part_number}): {e}", exc_info=True)

    async def _audio_summary(self):
        """Tổng hợp và upload đồng loạt tất cả các file"""
        if not self._audio:
            logger.warning("⚠️ Không có dữ liệu.")
            return

        logger.info(f"📦 Bắt đầu tóm tắt file audio...")

        # lấy dowloadn file byte path từ minIO
        
        logger.info(f"Thông tin audio {self._audio}")

        audio_bytes = []
        object_keys = []

        for idx, item in enumerate(self._audio):
            object_key = item["object_key"]

            try:
                logger.info(f"⬇️ Đang tải file [{idx}] - key={object_key}")

                data = await self._loop.run_in_executor(
                    None,
                    MINIO_CLIENT.get_object,
                    settings.MINIO_BUCKET_NAME,
                    object_key
                )

                content = data.read()
                audio_bytes.append(content)
                object_keys.append(object_key)

                logger.info(
                    f"✅ Tải thành công [{idx}] - key={object_key} - size={len(content)} bytes"
                )
                # ⚠️ tránh leak connection
                data.close()

            except Exception as e:
                logger.error(
                    f"❌ Lỗi khi tải file [{idx}] - key={object_key}: {e}",
                    exc_info=True
                )
        
        # chuyển đổi audio sang text bằng whisperd
        transcript_part = []
        for audio_b in audio_bytes:
            try:
                result = self.whipser_transcriber.transcribe_bytes(audio_b)
                transcript_part.append(result)
            except Exception as e:
                logger.error(f"❌ Lỗi khi transcribe byte: {e}", exc_info=True)

        logger.info(f"Raw speech to text {transcript_part}")

        # sửa lỗi chính tả
        logger.info("Starting spelling correction")
        correct_spelling_errors_part = correct_spelling_errors(transcript_part)

        logger.info(f"Clean speech to text {correct_spelling_errors_part}")


        # gộp lại thành 1 transcipt duy nhất
        logger.info("Merging texts")
        full_script = merge_texts(correct_spelling_errors_part)

        # tóm tắt text bằng Azure OpenAI
        logger.info("Starting summarization")
        summaries = map_summarize_chunks(correct_spelling_errors_part)
        final_summary = reduce_summaries(summaries)

        logger.info("Summarization complete")

        # Gửi kết quả về client qua Redis Stream 

        redis_data = {
            "meeting_id": self.meeting_id,
            "object_keys": json.dumps(object_keys, ensure_ascii=False),
            "transcript_part": json.dumps(correct_spelling_errors_part, ensure_ascii=False),
            "final_summary": final_summary
        }


        logger.info(f"redis_data: {redis_data}")

        # ⚠️ Use try-finally to ENSURE Redis write happens even if task is cancelled
        try:
            logger.info("🔄 [Before] Attempting to write to Redis Stream...")
            logger.info(f"📍 Redis client type: {type(redis_client)}")
            
            # Health check Redis connection first
            logger.info("📍 Ping Redis to verify connection...")
            try:
                ping_result = await asyncio.wait_for(redis_client.ping(), timeout=2.0)
                logger.info(f"✅ Redis ping successful: {ping_result}")
            except asyncio.TimeoutError:
                logger.error(f"❌ Redis ping timeout: Cannot connect to Redis")
                return
            
            # Attempt to write to Redis with timeout
            try:
                logger.info("📍 About to call xadd()...")
                message_id = await asyncio.wait_for(
                    redis_client.xadd("audio:summary", redis_data),
                    timeout=5.0  # 5 second timeout
                )
                logger.info(f"✅ Sent to Redis Stream: {message_id}")
            except asyncio.TimeoutError:
                logger.error(f"❌ Redis xadd timeout: Operation took longer than 5 seconds")
            except Exception as ex:
                logger.error(f"❌ Redis xadd error: {type(ex).__name__}: {str(ex)}")
        except Exception as e:
            logger.error(f"❌ Exception during Redis operation: {type(e).__name__}: {str(e)}", exc_info=True)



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
            # Chạy worker thu thập dữ liệu (sẽ bị block ở đây cho đến khi stop() được gọi)
            await self._processor_worker()

        except Exception as e:
            logger.error(f"💥 [CRASH] AudioRecorder gặp lỗi: {str(e)}", exc_info=True)
        finally:
            logger.info("===> 🎙️ [Step Final] Đang dọn dẹp tài nguyên...")
            
            # Step 1: Cleanup resources ngay lập tức
            logger.info("📍 [Finally-Step1] Dọn dẹp PyAudio...")
            self.is_running = False
            if 'stream' in locals():
                try:
                    stream.stop_stream()
                    stream.close()
                    logger.info("✅ [Finally-Step1] Stream đóng thành công")
                except Exception as e:
                    logger.error(f"❌ [Finally-Step1] Lỗi đóng stream: {e}")
            
            if 'p' in locals():
                try:
                    p.terminate()
                    logger.info("✅ [Finally-Step1.5] PyAudio kết thúc")
                except Exception as e:
                    logger.error(f"❌ [Finally-Step1.5] Lỗi terminate PyAudio: {e}")
            
            # Step 2: TẠO background task HOÀN TOÀN ĐỘC LẬP
            # ⚠️ KHÔNG AWAIT NÓ - để nó chạy tự do, không bị cancel
            logger.info("📍 [Finally-Step2] Tạo background task cho Redis write...")
            self._summary_task = asyncio.create_task(
                asyncio.shield(self._audio_summary())  # ⭐ Shield ở đây
            )

            # Không cần add_done_callback nếu không muốn, nhưng nên có để log
            self._summary_task.add_done_callback(on_summary_complete)

            # ⭐ QUAN TRỌNG: Chờ 1 chút để task bắt đầu chạy thực sự
            await asyncio.sleep(0.1)

    def stop(self):
        self.is_running = False