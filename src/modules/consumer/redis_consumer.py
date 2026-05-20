#!/usr/bin/env python3
"""
AI Consumer for sgie-embedded Faces
=====================================
Receives pre-computed embeddings from DeepStream sgie pipeline.
Only runs Qdrant search + attendance logic.

No TensorRT inference needed - embedding already extracted by sgie (w600k_r50).
"""

import os
import sys
import json
import time
import asyncio
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
import logging
import threading
from collections import Counter

import redis
import numpy as np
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

RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.4"))
CHECKIN_COOLDOWN = float(os.getenv("CHECKIN_COOLDOWN", "60.0"))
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
logger = logging.getLogger("AIConsumer-sgie")

# Suppress noisy httpx/httpcore logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


# ============================================
# Check-in Service
# ============================================
@dataclass
class TrackState:
    history: List[dict]  # List of {"is_match": bool, "uuid": str, "score": float, "name": str}
    confirmed: bool = False
    confirmed_name: str = ""
    confirmed_score: float = 0.0
    last_seen: float = 0.0



class CheckinService:
    """Handle check-in logic with Redis-based atomic cooldown & Sliding Window"""
    
    def __init__(self, redis_client: redis.Redis):
        self._redis = redis_client
        self.track_history: Dict[Tuple[int, int], TrackState] = {}
    
    def check_cooldown(self, qdrant_uuid: str, meeting_id: int) -> bool:
        """
        Check cooldown using Redis SETNX for atomic operation.
        Returns True if within cooldown (should skip), False if can proceed.
        """
        cache_key = f"cooldown:{qdrant_uuid}:{meeting_id}"
        was_set = self._redis.setnx(cache_key, "1")
        if was_set:
            self._redis.expire(cache_key, int(CHECKIN_COOLDOWN))
            return False  # Can proceed
        return True  # Within cooldown, skip
    
    async def search_face(
        self,
        embedding: List[float]
    ) -> Optional[dict]:
        """
        Search Qdrant for face matching using pre-computed embedding.
        Only returns match info, does not enforce cooldown here.
        """
        from src.modules.consumer.vector_service import search_qdrant, qdrant_client, COLLECTION_NAME
        
        qdrant_uuid, similarity_score = await search_qdrant(embedding, threshold=RECOGNITION_THRESHOLD)
        
        if not qdrant_uuid:
            return None
        
        # Lookup person name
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

    def cleanup_tracks(self):
        """Clean up tracks that haven't been seen in the last 60 seconds"""
        now = time.time()
        inactive_keys = [
            k for k, state in self.track_history.items()
            if now - state.last_seen > 60.0
        ]
        for k in inactive_keys:
            camera_id, track_id = k
            del self.track_history[k]
            try:
                self._redis.hdel("icare:track_names", f"{camera_id}:{track_id}")
            except Exception:
                pass
            logger.debug(f"🧹 Cleaned up inactive track {k} from memory and Redis hash")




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
    logger.info("   AI Consumer (sgie mode)")
    logger.info("   Embedding pre-computed by DeepStream sgie (w600k_r50)")
    logger.info("   Only runs: Qdrant search + attendance")
    logger.info("=" * 60)
    logger.info(f"   Threshold: {RECOGNITION_THRESHOLD}")
    logger.info(f"   Cooldown: {CHECKIN_COOLDOWN}s")
    logger.info("=" * 60)
    
    stats = Stats()
    
    # Connect Redis
    logger.info(f"Connecting to Redis at {REDIS_HOST}:{REDIS_PORT}...")
    try:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0)
        r.ping()
        logger.info("[OK] Redis connected")
    except Exception as e:
        logger.error(f"[ERROR] Redis failed: {e}")
        return
    
    checkin_service = CheckinService(redis_client=r)
    
    logger.info("[AI] Consuming pre-computed embeddings...")
    
    last_stats = time.time()
    
    try:
        while True:
            result = r.brpop(REDIS_QUEUE_KEY, timeout=1)
            
            if result is None:
                continue
            
            _, data = result
            
            try:
                payload = json.loads(data)
                
                # Read pre-computed embedding from sgie
                embedding = payload.get("embedding")
                camera_id = payload.get("camera_id", 0)
                meeting_id = payload.get("meeting_id", 1)
                confidence = payload.get("confidence", 0.0)
                track_id = payload.get("track_id", 0)
                is_new_track = payload.get("is_new_track", True)
                
                if not embedding:
                    # Legacy format with face_b64 — skip
                    if payload.get("face_b64"):
                        logger.warning("Received legacy face_b64 format, skipping (need sgie pipeline)")
                    stats.increment('errors')
                    continue
                
                stats.increment('processed')
                
                if is_new_track:
                    logger.debug(f"[NEW] Track {track_id} from camera {camera_id}")
                
                # 1. Search Qdrant
                search_result = await checkin_service.search_face(embedding)
                
                # 2. Cập nhật Sliding Window của track
                track_key = (camera_id, track_id)
                now_ts = time.time()
                
                if track_key not in checkin_service.track_history:
                    checkin_service.track_history[track_key] = TrackState(history=[], last_seen=now_ts)
                
                track_state = checkin_service.track_history[track_key]
                track_state.last_seen = now_ts
                
                if search_result:
                    frame_match = {
                        "is_match": True,
                        "uuid": search_result["uuid"],
                        "score": search_result["score"],
                        "name": search_result["name"]
                    }
                else:
                    frame_match = {
                        "is_match": False,
                        "uuid": None,
                        "score": 0.0,
                        "name": "Unknown"
                    }
                
                track_state.history.append(frame_match)
                if len(track_state.history) > 5:
                    track_state.history.pop(0)
                
                # 3. Phân tích Sliding Window để kiểm tra CONFIRMED
                det_name = "Unknown"
                det_score = 0.0
                
                if track_state.confirmed:
                    det_name = track_state.confirmed_name
                    det_score = track_state.confirmed_score
                    # Cập nhật điểm số cao nhất nếu frame hiện tại tiếp tục khớp với người đã confirm
                    if search_result and search_result["name"] == track_state.confirmed_name:
                        if search_result["score"] > track_state.confirmed_score:
                            track_state.confirmed_score = search_result["score"]
                            det_score = search_result["score"]
                else:
                    # Đếm số lần khớp của từng uuid trong window
                    matches = [f for f in track_state.history if f["is_match"]]
                    if len(matches) >= 3:
                        uuid_counts = Counter([f["uuid"] for f in matches])
                        top_uuid, top_count = uuid_counts.most_common(1)[0]
                        
                        if top_count >= 3:
                            # Tính avg_score cho các frame khớp với top_uuid này
                            matched_scores = [f["score"] for f in matches if f["uuid"] == top_uuid]
                            avg_score = sum(matched_scores) / len(matched_scores)
                            
                            top_name = [f["name"] for f in matches if f["uuid"] == top_uuid][0]
                            track_state.confirmed = True
                            track_state.confirmed_name = top_name
                            track_state.confirmed_score = avg_score
                            det_name = top_name
                            det_score = avg_score

                            
                            stats.increment('recognized')
                            logger.info(
                                f"🔥 [CONFIRMED] {top_name} (avg_score={avg_score:.2f}, "
                                f"matches={top_count}/5) cam={camera_id} track={track_id}"
                            )
                            
                            # Check cooldown chấm công
                            if not checkin_service.check_cooldown(top_uuid, meeting_id):
                                # Gửi sự kiện điểm danh về Redis Stream attendance:events
                                try:
                                    event_payload = {
                                        "delegate_id": top_uuid,
                                        "camera_id": str(camera_id),
                                        "score": f"{avg_score:.4f}",
                                        "timestamp": str(int(now_ts))
                                    }
                                    r.xadd("attendance:events", event_payload)
                                    logger.info(f"📡 [XADD] Event sent to attendance:events for {top_name}")
                                except Exception as e:
                                    logger.error(f"Failed to push to Redis stream: {e}")
                            else:
                                logger.info(f"⏳ [COOLDOWN] {top_name} is in cooldown, skipping attendance event")
                
                # Nếu track chưa được confirm nhưng frame hiện tại match thành công,
                # ta vẫn lấy tên match hiện tại để hiển thị tạm thời trên OSD (giống như chế độ real-time)
                if not track_state.confirmed and search_result:
                    det_name = search_result["name"]
                    det_score = search_result["score"]
                    stats.increment('recognized')
                elif not search_result and not track_state.confirmed:
                    stats.increment('unknown')
                
                # Publish name to Redis hash for OSD overlay
                if det_name != "Unknown":
                    try:
                        osd_key = f"{camera_id}:{track_id}"
                        r.hset("icare:track_names", osd_key, det_name)
                        r.expire("icare:track_names", 120)  # Auto-cleanup after 2 min
                    except Exception:
                        pass
                
                # Publish detection to dashboard
                try:
                    raw_bbox = payload.get("bbox", [0, 0, 0, 0])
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
                            "score": det_score if det_score > 0 else (search_result['score'] if search_result else 0.0),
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
            
            # Stats and Cleanup every 30s
            now = time.time()
            if now - last_stats > 30:
                logger.info(f"[STATS] {stats.summary()} | Queue={r.llen(REDIS_QUEUE_KEY)}")
                checkin_service.cleanup_tracks()
                last_stats = now
            

                
    except KeyboardInterrupt:
        logger.info("Stopping...")
    
    logger.info(f"Final: {stats.summary()}")


if __name__ == "__main__":
    asyncio.run(main())
