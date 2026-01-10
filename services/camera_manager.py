import asyncio
from typing import Dict
from services.stream_service import CameraWorker
from services.audio_recorder_service import AudioRecorder
from logger import logger

class CameraManager:
    def __init__(self):
        self.workers: Dict[int, asyncio.Task] = {}
        self.worker_instances: Dict[int, CameraWorker] = {}

        self.audio_tasks: Dict[int, asyncio.Task] = {}
        self.audio_instances: Dict[str, AudioRecorder] = {}

    async def start_camera(self, camera_id: int, rtsp_url: str):
        if camera_id in self.workers:
            logger.info(f"⚠️ Camera {camera_id} is already running.")
            return
        
        worker = CameraWorker(camera_id, rtsp_url)
        self.worker_instances[camera_id] = worker

        task = asyncio.create_task(worker.run())
        self.workers[camera_id] = task
        logger.info(f"✅ Started dynamic worker for Camera {camera_id}")

    async def stop_camera(self, camera_id: int):
        if camera_id in self.workers:
            logger.info(f"🛑 Stopping worker for Camera {camera_id}")
            self.worker_instances[camera_id].is_running = False
            
            try:
                task = self.workers[camera_id]
                await asyncio.wait_for(task, timeout=2.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                logger.warning(f"⚠️ Task Cam {camera_id} không tự thoát, tiến hành Cancel cưỡng bức.")
                task.cancel()
            
            del self.workers[camera_id]
            del self.worker_instances[camera_id]

    async def start_audio(self, meeting_id: int):
        mid_str = str(meeting_id)
        if mid_str in self.audio_tasks:
            logger.info("⚠️ Audio for Meeting {} is already recording.".format(mid_str))
            return
        
        recorder = AudioRecorder(meeting_id)
        self.audio_instances[mid_str] = recorder
        
        task = asyncio.create_task(recorder.start())
        self.audio_tasks[mid_str] = task
        logger.info("🎙️ Started audio recording for Meeting {}".format(mid_str))

    async def stop_audio(self, meeting_id: int):
        mid_str = str(meeting_id)
        if mid_str in self.audio_tasks:
            logger.info("🛑 Stopping audio for Meeting {}".format(mid_str))
            self.audio_instances[mid_str].stop()

            try:
                task = self.audio_tasks[mid_str]
                await asyncio.wait_for(task, timeout=3.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                task.cancel()

            del self.audio_tasks[mid_str]
            del self.audio_instances[mid_str]

            logger.info("🔌 Audio resources released for Meeting {}".format(mid_str))

camera_manager = CameraManager()