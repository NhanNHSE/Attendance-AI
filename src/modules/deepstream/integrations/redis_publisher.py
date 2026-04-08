import threading
import json
import redis
from typing import Optional

from src.configs.config import REDIS_HOST, REDIS_PORT, REDIS_QUEUE_KEY, DEBUG_MODE
from src.modules.common.logger import logger
from src.modules.common.metrics import metrics, log_error, log_detection
from src.modules.deepstream.core.models import DetectedFace
from src.modules.deepstream.components.utils import detection_queue

class RedisPublisher(threading.Thread):
    """Publisher thread that pushes detected faces to Redis"""
    
    def __init__(self, publisher_id: int):
        super().__init__(daemon=True, name=f"RedisPublisher-{publisher_id}")
        self.publisher_id = publisher_id
        self.running = True
        self._redis: Optional[redis.Redis] = None
        self._published = 0
        self._failed = 0
    
    def _connect_redis(self) -> bool:
        try:
            self._redis = redis.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                db=0,
                socket_timeout=5,
                socket_connect_timeout=5
            )
            self._redis.ping()
            logger.info(f"Publisher {self.publisher_id} connected to Redis")
            return True
        except Exception as e:
            logger.error(f"Redis connection failed: {e}")
            return False
    
    def run(self):
        if not self._connect_redis():
            return
        
        logger.info(f"Redis Publisher {self.publisher_id} started")
        
        while self.running:
            detected_face = detection_queue.get(timeout=1.0)
            if detected_face is None:
                continue
            
            self._publish_face(detected_face)
    
    def _publish_face(self, face: DetectedFace):
        """Push detected face embedding to Redis queue"""
        try:
            payload = {
                "camera_id": face.camera_id,
                "meeting_id": face.meeting_id,
                "bbox": face.bbox,
                "confidence": face.confidence,
                "timestamp": face.timestamp,
                "embedding": face.embedding,  # 512-dim vector
                "track_id": face.track_id,
                "is_new_track": face.is_new_track
            }
            
            json_data = json.dumps(payload)
            self._redis.lpush(REDIS_QUEUE_KEY, json_data)
            self._published += 1
            
            # Update metrics
            metrics.increment('total_published')
            metrics.tick('publish')
            
            # Debug logging for new tracks
            if DEBUG_MODE or face.is_new_track:
                log_detection(
                    face.camera_id, face.track_id, face.bbox,
                    face.confidence, face.is_new_track
                )
                
        except redis.RedisError as e:
            self._failed += 1
            metrics.increment('total_errors')
            if self._failed % 10 == 0:
                log_error('RedisPublisher', e, {'publisher_id': self.publisher_id})
        except Exception as e:
            metrics.increment('total_errors')
            log_error('RedisPublisher', e)
    
    def stop(self):
        """Stop the publisher thread gracefully"""
        self.running = False
    
    def join_graceful(self, timeout: float = 5.0):
        """Wait for thread to finish gracefully"""
        self.stop()
        self.join(timeout=timeout)
        if self.is_alive():
            logger.warning(f"Publisher {self.publisher_id} did not stop gracefully")
