import asyncio
from typing import Dict
from services.stream_service import CameraWorker
from logger import logger

class CameraManager:
    def __init__(self):
        self.workers: Dict[int, asyncio.Task] = {}
        self.worker_instances: Dict[int, CameraWorker] = {}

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
camera_manager = CameraManager()