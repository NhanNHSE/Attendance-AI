#!/usr/bin/env python3
"""
AI Consumer for Pre-detected Faces (nvinfer mode)
==================================================
Receives pre-detected and cropped faces from DeepStream nvinfer pipeline.
Only runs face recognition (w600k_r50) - detection already done.

This is a lightweight version of redis_consumer.py for use with nvinfer pipeline.
"""

import os
import sys
import json
import base64
import time
import asyncio
from typing import Optional, Dict, List
from dataclasses import dataclass
import logging
import threading

import redis
import numpy as np
import cv2
from typing import Tuple
from tenacity import retry, stop_after_attempt, wait_exponential

# Add root path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ============================================
# Configuration
# ============================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_QUEUE_KEY = os.getenv("REDIS_QUEUE_KEY", "icare:frames")

RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.5"))
CHECKIN_COOLDOWN = float(os.getenv("CHECKIN_COOLDOWN", "60.0"))
INFERENCE_BACKEND = os.getenv("INFERENCE_BACKEND", "onnx")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
STREAM_WIDTH = int(os.getenv("STREAM_WIDTH", "1280"))
STREAM_HEIGHT = int(os.getenv("STREAM_HEIGHT", "720"))

# ============================================
# Logging
# ============================================
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("AIConsumer-nvinfer")

# Suppress noisy httpx/httpcore logs (Qdrant HTTP requests)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


# ============================================
# Recognition-Only Processor
# ============================================
class RecognitionProcessor:
    """
    Face recognition processor.
    Uses w600k_r50 model for embedding extraction.
    Detection is skipped - faces are pre-detected by nvinfer.
    """
    
    def __init__(self, backend: str = "onnx"):
        self.backend = backend
        self.rec_model = None
        self._initialized = False
    
    def initialize(self):
        """Initialize recognition model only"""
        if self._initialized:
            return
        
        logger.info(f"[START] Initializing recognition model ({self.backend})...")
        
        try:
            if self.backend == "trt":
                from core.model_zoo.exec_backends.tensorrt_backend import Arcface as ArcfaceTRT
                self.rec_model = ArcfaceTRT(
                    rec_name="./models/trt-engines/w600k_r50/w600k_r50.engine"
                )
            else:
                from core.model_zoo.exec_backends.onnxrt_backend import Arcface
                self.rec_model = Arcface(
                    rec_name="./models/onnx/w600k_r50/w600k_r50.onnx"
                )
            
            self.rec_model.prepare()
            self._initialized = True
            logger.info("[OK] Recognition model initialized!")
            
        except Exception as e:
            logger.error(f"[ERROR] Failed to initialize: {e}")
            raise
    
    def get_embedding(self, face_bytes: bytes) -> Optional[List[float]]:
        """
        Extract embedding from pre-cropped face image.
        Face should be 112x112 from nvinfer pipeline.
        """
        if not self._initialized:
            self.initialize()
        
        try:
            # Decode JPEG
            nparr = np.frombuffer(face_bytes, np.uint8)
            face_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if face_img is None:
                return None
            
            # Ensure 112x112
            if face_img.shape[:2] != (112, 112):
                face_img = cv2.resize(face_img, (112, 112))
            
            # Get embedding
            embedding = self.rec_model.get_embedding([face_img])
            
            if embedding is not None and len(embedding) > 0:
                emb = embedding[0]
                # L2 normalize to match registration path
                # Registration uses: normed_embedding = embedding / norm(embedding)
                # (see face_model.py process_faces() line 250-251)
                emb_norm = np.linalg.norm(emb)
                if emb_norm > 0:
                    emb = emb / emb_norm
                return emb.tolist() if hasattr(emb, 'tolist') else list(emb)
            
            return None
            
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return None


# ============================================
# Check-in Service
# ============================================
class CheckinService:
    """Handle check-in logic with Redis-based atomic cooldown"""
    
    def __init__(self, redis_client: redis.Redis):
        self._redis = redis_client
    
    def _check_cooldown(self, qdrant_uuid: str, meeting_id: int) -> bool:
        """
        Check cooldown using Redis SETNX for atomic operation.
        Returns True if within cooldown (should skip), False if can proceed.
        """
        cache_key = f"cooldown:{qdrant_uuid}:{meeting_id}"
        # SETNX returns True if key was set (first time), False if exists
        was_set = self._redis.setnx(cache_key, "1")
        if was_set:
            # Set TTL for cooldown
            self._redis.expire(cache_key, int(CHECKIN_COOLDOWN))
            return False  # Can proceed
        return True  # Within cooldown, skip
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        reraise=True
    )
    async def process_recognition(
        self,
        embedding: List[float],
        camera_id: int,
        meeting_id: int,
        confidence: float,
        face_bytes: bytes
    ) -> Optional[dict]:
        """
        Search Qdrant for face matching.
        Returns dict with name, score, uuid if found.
        """
        from services.vector_service import search_qdrant, qdrant_client, COLLECTION_NAME
        
        # Search Qdrant - returns Tuple[Optional[str], float]
        qdrant_uuid, similarity_score = await search_qdrant(embedding, threshold=RECOGNITION_THRESHOLD)
        
        if not qdrant_uuid:
            return None
        
        # Check cooldown using Redis atomic operation
        if self._check_cooldown(qdrant_uuid, meeting_id):
            return None  # Within cooldown, skip
        
        # Lookup person name from Qdrant payload
        person_name = "Unknown"
        try:
            points = await qdrant_client.retrieve(
                collection_name=COLLECTION_NAME,
                ids=[qdrant_uuid],
                with_payload=True,
                with_vectors=False
            )
            if points and points[0].payload:
                person_name = points[0].payload.get("name", "Unknown")
        except Exception as e:
            logger.debug(f"Failed to lookup name: {e}")
        
        return {
            "name": person_name,
            "uuid": qdrant_uuid,
            "score": similarity_score
        }


# ============================================
# Statistics
# ============================================
class Stats:
    def __init__(self):
        self.processed = 0
        self.recognized = 0
        self.unknown = 0
        self.errors = 0
        self.start_time = time.time()
        self._lock = threading.Lock()
    
    def increment(self, field: str):
        with self._lock:
            setattr(self, field, getattr(self, field) + 1)
    
    def summary(self) -> str:
        elapsed = time.time() - self.start_time
        fps = self.processed / elapsed if elapsed > 0 else 0
        return (
            f"Processed={self.processed} | "
            f"Recognized={self.recognized} | "
            f"Unknown={self.unknown} | "
            f"FPS={fps:.1f}"
        )


# ============================================
# Main Consumer
# ============================================
async def main():
    logger.info("=" * 60)
    logger.info("   AI Consumer (nvinfer mode)")
    logger.info("   Recognition only - faces pre-detected by DeepStream")
    logger.info("=" * 60)
    logger.info(f"   Backend: {INFERENCE_BACKEND}")
    logger.info(f"   Threshold: {RECOGNITION_THRESHOLD}")
    logger.info("=" * 60)
    
    # Initialize
    processor = RecognitionProcessor(backend=INFERENCE_BACKEND)
    stats = Stats()
    
    try:
        processor.initialize()
    except Exception as e:
        logger.error(f"[ERROR] Init failed: {e}")
        return
    
    # Connect Redis
    logger.info(f"Connecting to Redis at {REDIS_HOST}:{REDIS_PORT}...")
    try:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0)
        r.ping()
        logger.info("[OK] Redis connected")
    except Exception as e:
        logger.error(f"[ERROR] Redis failed: {e}")
        return
    
    # Initialize CheckinService with Redis client
    checkin_service = CheckinService(redis_client=r)
    
    logger.info("[AI] Consuming pre-detected faces...")
    
    last_stats = time.time()
    
    try:
        while True:
            result = r.brpop(REDIS_QUEUE_KEY, timeout=1)
            
            if result is None:
                continue
            
            _, data = result
            
            try:
                payload = json.loads(data)
                
                # Check if pre-detected (from nvinfer)
                pre_detected = payload.get("pre_detected", False)
                
                if pre_detected:
                    # Face already cropped by nvinfer
                    face_bytes = base64.b64decode(payload["face_b64"])
                    camera_id = payload["camera_id"]
                    meeting_id = payload["meeting_id"]
                    confidence = payload.get("confidence", 0.0)
                    track_id = payload.get("track_id", 0)
                    is_new_track = payload.get("is_new_track", True)
                    
                    # Log track info for debugging
                    if is_new_track:
                        logger.debug(f"[NEW] Track {track_id} from camera {camera_id}")
                else:
                    # Legacy format - skip (should use regular consumer)
                    logger.warning("Received non-nvinfer frame, skipping")
                    continue
                
                # Get embedding
                embedding = processor.get_embedding(face_bytes)
                stats.increment('processed')
                
                if not embedding:
                    stats.increment('errors')
                    continue
                
                # Check-in
                result = await checkin_service.process_recognition(
                    embedding, camera_id, meeting_id, confidence, face_bytes
                )
                
                if result:
                    stats.increment('recognized')
                    logger.info(
                        f"✅ RECOGNIZED: {result['name']} "
                        f"(score={result['score']:.2f}) "
                        f"cam={camera_id} track={track_id}"
                    )
                    det_name = result['name']
                else:
                    stats.increment('unknown')
                    det_name = "Unknown"
                
                # Publish detection to dashboard
                try:
                    raw_bbox = payload.get("bbox", [0, 0, 0, 0])
                    # Convert [x1, y1, x2, y2] → {x, y, w, h}
                    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
                        bbox_dict = {
                            "x": raw_bbox[0],
                            "y": raw_bbox[1],
                            "w": raw_bbox[2] - raw_bbox[0],
                            "h": raw_bbox[3] - raw_bbox[1]
                        }
                    elif isinstance(raw_bbox, dict):
                        bbox_dict = raw_bbox
                    else:
                        bbox_dict = {"x": 0, "y": 0, "w": 0, "h": 0}
                    
                    detection_event = json.dumps({
                        "cam_id": camera_id,
                        "frame_width": STREAM_WIDTH,
                        "frame_height": STREAM_HEIGHT,
                        "detections": [{
                            "track_id": track_id,
                            "name": det_name,
                            "score": result['score'] if result else 0.0,
                            "bbox": bbox_dict
                        }]
                    })
                    r.publish("icare:detections", detection_event)
                except Exception:
                    pass
                    
            except json.JSONDecodeError:
                stats.increment('errors')
            except Exception as e:
                logger.error(f"Error: {e}")
                stats.increment('errors')
            
            # Stats every 30s
            now = time.time()
            if now - last_stats > 30:
                logger.info(f"[STATS] {stats.summary()} | Queue={r.llen(REDIS_QUEUE_KEY)}")
                last_stats = now
            

                
    except KeyboardInterrupt:
        logger.info("Stopping...")
    
    logger.info(f"Final: {stats.summary()}")


if __name__ == "__main__":
    asyncio.run(main())
