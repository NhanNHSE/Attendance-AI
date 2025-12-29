import asyncio
from services.stream_service import CameraWorker
from logger import logger

CAMERA_LIST = [
    {"id": 1, "url": "rtsp://admin:password@192.168.1.100:554/stream1"},
    {"id": 2, "url": "rtsp://admin:password@192.168.1.101:554/stream1"}
]

async def start_ai_system():
    logger.info("🔥 Starting iCare AI Edge System (Redis Streams Mode)")

    workers = []
    for cam in CAMERA_LIST:
        worker = CameraWorker(cam["id"], cam["url"])
        workers.append(worker.run())

    await asyncio.gather(*workers)

if __name__ == "__main__":
    try:
        asyncio.run(start_ai_system)
    except KeyboardInterrupt:
        logger.info("🛑 System stopped by user")