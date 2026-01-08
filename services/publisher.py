import redis.asyncio as redis
import json
from datetime import datetime
import os
from logger import logger

class StreamPublisher:
    def __init__(self):
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.client = redis.from_url(redis_url, decode_responses=True)
        self.stream_name = "attendance:events"
        self.max_len = 10000 # limit 10k write 

    async def publish_detection(self, delegate_id: str, camera_id: int, score: float):
        try:
            payload = {
                "delegate_id": str(delegate_id),
                "camera_id": str(camera_id),
                "score": f"{score:.4f}",
                "timestamp": datetime.now().isoformat()
            }
            # XADD: Thêm vào stream. maxlen=10000 giúp tự xóa tin cũ nhất
            await self.client.xadd(
                self.stream_name,
                payload,
                maxlen=self.max_len,
                approximate=True
            )
            # logger.info("Add payload detection to stream {}".format(self.stream_name))
        except Exception as e:
            logger.error(f"Redis Stream Error: {e}")

publisher = StreamPublisher()
