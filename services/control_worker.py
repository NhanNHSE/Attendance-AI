import json
import redis.asyncio as redis
from core.config import settings
from services.camera_manager import camera_manager
from logger import logger

async def start_control_worker():
    logger.info("🛠️ Control Worker: Khởi tạo kết nối...")
    try:
        from core.clients import redis_client as r

        await r.ping()
        logger.info("✅ Control Worker: Đã kết nối Redis thành công.")

        pubsub = r.pubsub()

        await pubsub.subscribe("camera_control")

        logger.info("📡 AI Edge Control Worker is listening for commands...")

        async for message in pubsub.listen():
            if message['type'] == 'message':
                try:
                    data = json.loads(message['data'])
                    action = data.get("action")
                    cam_id = data.get("camera_id")
                    meeting_id = data.get("meeting_id")
                    url = data.get("url")

                    print(data)

                    if action == "START":
                        if cam_id and url:
                            await camera_manager.start_camera(cam_id, url)
                        if meeting_id:
                            await camera_manager.start_audio(meeting_id)
                            logger.info("Start audio for meeting {} successfully.".format(meeting_id))
                    elif action == "STOP":
                        if cam_id:
                            await camera_manager.stop_camera(cam_id)
                        if meeting_id:
                            await camera_manager.stop_audio(meeting_id)
                except Exception as e:
                    logger.error(f"❌ Control Command Error: {e}")
    except asyncio.CancelledError:
        logger.info("🛑 Control Worker is being cancelled...")
        raise
    except Exception as e:
        logger.error(f"💥 Control Worker CRASHED: {e}", exc_info=True)