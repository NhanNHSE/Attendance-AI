import json
import redis.asyncio as redis
from core.config import settings
from services.camera_manager import camera_manager
from logger import logger

async def start_control_worker():
    r = redis.from_url(settings.REDIS_URL, decode_responses=True)
    pubsub = r.pubsub()

    await pubsub.subscribe("camera_control")

    logger.info("📡 AI Edge Control Worker is listening for commands...")

    async for message in pubsub.items():
        if message['type'] == 'message':
            try:
                data = json.loads(message['data'])
                action = data.get("action")
                cam_id = data.get("camera_id")
                url = data.get("url")

                if action == "START":
                    await camera_manager.start_camera(cam_id, url)
                elif action == "STOP":
                    await camera_manager.stop_camera(cam_id)
            except Exception as e:
                logger.error(f"❌ Control Command Error: {e}")