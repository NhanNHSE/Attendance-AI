#!/usr/bin/env python3
"""
Redis Queue Consumer - DeepStream AI Integration
=================================================
Consume frames từ Redis queue (từ DeepStream), xử lý AI recognition,
tìm kiếm trong Qdrant và ghi log attendance.

Features:
- YOLOv11n-face detection với TensorRT hoặc ONNX backend
- w600k_r50 face recognition
- Batch processing cho throughput cao
- Socket.IO notification
- Evidence image upload
- Cooldown để tránh spam check-in

Chạy: python redis_consumer.py

Environment Variables:
- REDIS_HOST: Redis server host (default: localhost)
- REDIS_PORT: Redis server port (default: 6379)
- REDIS_QUEUE_KEY: Queue key name (default: icare:frames)
- RECOGNITION_THRESHOLD: Similarity threshold (default: 0.5)
- CHECKIN_COOLDOWN: Cooldown seconds (default: 60.0)
- INFERENCE_BACKEND: onnx hoặc trt (default: onnx)
- LOG_LEVEL: DEBUG, INFO, WARNING, ERROR (default: INFO)
"""

import os
import sys
import json
import base64
import time
import asyncio
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
import logging
from collections import defaultdict
import threading

import redis
import numpy as np
import cv2

# Thêm root path để import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ============================================
# Configuration
# ============================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_QUEUE_KEY = os.getenv("REDIS_QUEUE_KEY", "icare:frames")

RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.5"))
CHECKIN_COOLDOWN = float(os.getenv("CHECKIN_COOLDOWN", "60.0"))  # seconds
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "1"))  # Frames per batch
BATCH_TIMEOUT = float(os.getenv("BATCH_TIMEOUT", "0.1"))  # Max wait for batch

INFERENCE_BACKEND = os.getenv("INFERENCE_BACKEND", "onnx")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# MinIO for evidence upload
UPLOAD_EVIDENCE = os.getenv("UPLOAD_EVIDENCE", "true").lower() == "true"

# ============================================
# Logging
# ============================================
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("AIConsumer")


# ============================================
# Data Classes
# ============================================
@dataclass
class FrameData:
    """Frame data from Redis queue"""
    camera_id: int
    meeting_id: int
    frame_bytes: bytes
    timestamp: float


@dataclass
class RecognitionResult:
    """Recognition result"""
    delegate_id: int
    delegate_name: str
    department_name: str
    qdrant_uuid: str
    confidence: float
    camera_id: int
    meeting_id: int
    frame_bytes: bytes


# ============================================
# AI Service Wrapper
# ============================================
class AIProcessor:
    """
    AI Processor sử dụng YOLOv11n-face + w600k_r50.
    Supports both ONNX và TensorRT backends.
    """
    
    def __init__(self, backend: str = "onnx"):
        self.backend = backend
        self.face_analysis = None
        self._initialized = False
        
    def initialize(self):
        """Initialize AI models"""
        if self._initialized:
            return
        
        logger.info(f"🚀 Initializing AI models with {self.backend} backend...")
        
        try:
            from core.face_model import FaceAnalysis
            
            self.face_analysis = FaceAnalysis(
                det_name='yolov11n-face',
                rec_name='w600k_r50',
                ga_name=None,
                mask_detector=None,
                max_size=[640, 640],
                max_det_batch_size=BATCH_SIZE,
                max_rec_batch_size=BATCH_SIZE,
                backend_name=self.backend,
                force_fp16=False,
                root_dir='./models'
            )
            
            # Warm up
            logger.info("🔥 Warming up models...")
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.face_analysis.get([dummy], extract_embedding=True, threshold=0.3)
            
            self._initialized = True
            logger.info("✅ AI models initialized successfully!")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize AI models: {e}")
            raise
    
    def extract_embedding(self, image_bytes: bytes) -> Optional[List[float]]:
        """
        Extract face embedding từ image bytes.
        
        Returns:
            List[float]: 512-dim embedding vector
            None: Nếu không detect được face
        """
        if not self._initialized:
            self.initialize()
        
        try:
            # Decode image
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                return None
            
            # Resize if too large
            h, w = img.shape[:2]
            if max(h, w) > 800:
                scale = 800 / max(h, w)
                img = cv2.resize(img, None, fx=scale, fy=scale)
            
            # Detect and embed
            faces = self.face_analysis.get(
                [img],
                extract_embedding=True,
                extract_ga=False,
                detect_masks=False,
                threshold=0.5,
                limit_faces=1  # Only get largest face
            )
            
            if not faces or not faces[0]:
                return None
            
            # Return embedding of first (largest) face
            face = faces[0][0]
            embedding = face.get('vec')
            
            if embedding is not None:
                return embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
            
            return None
            
        except Exception as e:
            logger.error(f"Embedding extraction error: {e}")
            return None
    
    def batch_extract_embeddings(self, frames: List[FrameData]) -> List[Tuple[FrameData, Optional[List[float]]]]:
        """
        Batch extract embeddings from multiple frames.
        
        Returns:
            List of (FrameData, embedding) tuples
        """
        results = []
        for frame in frames:
            embedding = self.extract_embedding(frame.frame_bytes)
            results.append((frame, embedding))
        return results


# ============================================
# Recognition Service
# ============================================
class RecognitionService:
    """Service for face recognition and check-in logic"""
    
    def __init__(self):
        self._recent_checkins: Dict[str, float] = {}
        self._lock = threading.Lock()
    
    async def search_and_checkin(
        self,
        embedding: List[float],
        frame: FrameData
    ) -> Optional[RecognitionResult]:
        """
        Search Qdrant và check-in nếu tìm thấy.
        
        Flow:
        1. Search Qdrant by embedding
        2. Check cooldown
        3. Find delegate info
        4. Check if already checked in
        5. Create attendance log
        """
        from services.vector_service import search_qdrant
        from db.session import AsyncSessionLocal
        from db.models.delegate_model import Delegate
        from db.models.meeting_model import MeetingAttendee
        from db.models.attendance_log_model import AttendanceLog
        from sqlalchemy import select, and_, exists
        from sqlalchemy.orm import selectinload
        from sqlalchemy.sql import func
        
        # 1. Search Qdrant
        qdrant_uuid = await search_qdrant(embedding, threshold=RECOGNITION_THRESHOLD)
        
        if not qdrant_uuid:
            return None  # Unknown face
        
        # 2. Check cooldown
        cache_key = f"{qdrant_uuid}:{frame.meeting_id}"
        now = time.time()
        
        with self._lock:
            if cache_key in self._recent_checkins:
                if now - self._recent_checkins[cache_key] < CHECKIN_COOLDOWN:
                    return None  # Recently processed
            self._recent_checkins[cache_key] = now
        
        # 3-5. Database operations
        async with AsyncSessionLocal() as db:
            # Find delegate
            stmt = select(Delegate).options(
                selectinload(Delegate.department)
            ).where(Delegate.qdrant_id == qdrant_uuid)
            result = await db.execute(stmt)
            delegate = result.scalar_one_or_none()
            
            if not delegate:
                logger.warning(f"Delegate not found for qdrant_id: {qdrant_uuid}")
                return None
            
            # Check if invited to meeting
            invite_stmt = select(exists().where(
                and_(
                    MeetingAttendee.meeting_id == frame.meeting_id,
                    MeetingAttendee.delegate_id == delegate.id
                )
            ))
            is_invited = (await db.execute(invite_stmt)).scalar()
            
            if not is_invited:
                logger.debug(f"Delegate {delegate.full_name} not invited to meeting {frame.meeting_id}")
                return None
            
            # Check already checked in
            checkin_stmt = select(exists().where(
                and_(
                    AttendanceLog.meeting_id == frame.meeting_id,
                    AttendanceLog.delegate_id == delegate.id
                )
            ))
            already_checked = (await db.execute(checkin_stmt)).scalar()
            
            if already_checked:
                logger.debug(f"Delegate {delegate.full_name} already checked in")
                return None
            
            # Create attendance log
            new_log = AttendanceLog(
                meeting_id=frame.meeting_id,
                delegate_id=delegate.id,
                camera_id=frame.camera_id,
                check_in_time=func.now(),
                confidence_score=0.0  # Will update after Qdrant returns score
            )
            db.add(new_log)
            await db.commit()
            
            dept_name = delegate.department.name if delegate.department else "N/A"
            
            return RecognitionResult(
                delegate_id=delegate.id,
                delegate_name=delegate.full_name,
                department_name=dept_name,
                qdrant_uuid=qdrant_uuid,
                confidence=0.0,
                camera_id=frame.camera_id,
                meeting_id=frame.meeting_id,
                frame_bytes=frame.frame_bytes
            )
    
    def cleanup_old_entries(self, max_age: float = 300.0):
        """Clean up old cooldown entries to prevent memory leak"""
        now = time.time()
        with self._lock:
            keys_to_remove = [
                k for k, v in self._recent_checkins.items()
                if now - v > max_age
            ]
            for k in keys_to_remove:
                del self._recent_checkins[k]


# ============================================
# Socket.IO Notification
# ============================================
async def emit_recognition_event(result: RecognitionResult):
    """Emit real-time notification via Socket.IO"""
    try:
        from core.socket_manager import sio
        
        await sio.emit('new_recognition', {
            'delegate_id': result.delegate_id,
            'delegate_name': result.delegate_name,
            'department_name': result.department_name,
            'meeting_id': result.meeting_id,
            'camera_id': result.camera_id,
            'timestamp': time.time()
        })
        
        logger.debug(f"📡 Socket event emitted for {result.delegate_name}")
    except Exception as e:
        logger.warning(f"Socket.IO emit failed: {e}")


# ============================================
# Evidence Upload
# ============================================
async def upload_evidence_image(result: RecognitionResult):
    """Upload captured frame as evidence to MinIO"""
    if not UPLOAD_EVIDENCE:
        return
    
    try:
        from services.storage_service import upload_image_bytes_to_minio
        from db.session import AsyncSessionLocal
        from db.models.attendance_log_model import AttendanceLog
        from sqlalchemy import select, and_
        
        # Upload image
        url, _ = await upload_image_bytes_to_minio(
            result.frame_bytes,
            folder="evidence"
        )
        
        # Update attendance log with image URL
        async with AsyncSessionLocal() as db:
            stmt = select(AttendanceLog).where(
                and_(
                    AttendanceLog.meeting_id == result.meeting_id,
                    AttendanceLog.delegate_id == result.delegate_id
                )
            ).order_by(AttendanceLog.check_in_time.desc()).limit(1)
            
            log = (await db.execute(stmt)).scalar_one_or_none()
            if log:
                log.captured_image_url = url
                await db.commit()
                
        logger.debug(f"📷 Evidence uploaded for {result.delegate_name}")
        
    except Exception as e:
        logger.warning(f"Evidence upload failed: {e}")


# ============================================
# Statistics
# ============================================
class Stats:
    """Statistics tracker"""
    def __init__(self):
        self.processed = 0
        self.recognized = 0
        self.no_face = 0
        self.errors = 0
        self.start_time = time.time()
        self._lock = threading.Lock()
    
    def increment(self, field: str, value: int = 1):
        with self._lock:
            setattr(self, field, getattr(self, field) + value)
    
    def get_summary(self) -> str:
        elapsed = time.time() - self.start_time
        fps = self.processed / elapsed if elapsed > 0 else 0
        return (
            f"📊 Processed={self.processed} | "
            f"Recognized={self.recognized} | "
            f"NoFace={self.no_face} | "
            f"Errors={self.errors} | "
            f"FPS={fps:.1f}"
        )


# ============================================
# Main Consumer
# ============================================
async def main():
    logger.info("=" * 60)
    logger.info("   iCare AI Consumer")
    logger.info("   DeepStream → Redis → AI → Attendance")
    logger.info("=" * 60)
    logger.info(f"   Detection: YOLOv11n-face")
    logger.info(f"   Recognition: w600k_r50")
    logger.info(f"   Backend: {INFERENCE_BACKEND}")
    logger.info(f"   Threshold: {RECOGNITION_THRESHOLD}")
    logger.info(f"   Cooldown: {CHECKIN_COOLDOWN}s")
    logger.info("=" * 60)
    
    # Initialize components
    ai_processor = AIProcessor(backend=INFERENCE_BACKEND)
    recognition_service = RecognitionService()
    stats = Stats()
    
    # Initialize AI models
    try:
        ai_processor.initialize()
    except Exception as e:
        logger.error(f"❌ Failed to initialize AI: {e}")
        return
    
    # Connect to Redis
    logger.info(f"Connecting to Redis at {REDIS_HOST}:{REDIS_PORT}...")
    try:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0)
        r.ping()
        logger.info("✅ Redis connected")
    except Exception as e:
        logger.error(f"❌ Cannot connect to Redis: {e}")
        return
    
    logger.info("🧠 Starting to consume frames...")
    logger.info("Press Ctrl+C to stop")
    
    last_stats_time = time.time()
    last_cleanup_time = time.time()
    
    try:
        while True:
            # Blocking pop từ Redis
            result = r.brpop(REDIS_QUEUE_KEY, timeout=1)
            
            if result is None:
                continue
            
            _, data = result
            
            try:
                payload = json.loads(data)
                frame_bytes = base64.b64decode(payload["frame_b64"])
                camera_id = payload["camera_id"]
                meeting_id = payload["meeting_id"]
                timestamp = payload.get("timestamp", time.time())
                
                frame = FrameData(
                    camera_id=camera_id,
                    meeting_id=meeting_id,
                    frame_bytes=frame_bytes,
                    timestamp=timestamp
                )
                
                # Extract embedding
                embedding = ai_processor.extract_embedding(frame_bytes)
                stats.increment('processed')
                
                if not embedding:
                    stats.increment('no_face')
                    continue
                
                # Search and check-in
                recognition_result = await recognition_service.search_and_checkin(
                    embedding, frame
                )
                
                if recognition_result:
                    stats.increment('recognized')
                    logger.info(
                        f"✅ Camera {camera_id}: {recognition_result.delegate_name} "
                        f"({recognition_result.department_name}) checked in!"
                    )
                    
                    # Background tasks
                    asyncio.create_task(emit_recognition_event(recognition_result))
                    asyncio.create_task(upload_evidence_image(recognition_result))
                
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON: {e}")
                stats.increment('errors')
            except Exception as e:
                logger.error(f"Process error: {e}")
                stats.increment('errors')
            
            # Print stats every 30 seconds
            now = time.time()
            if now - last_stats_time > 30:
                queue_len = r.llen(REDIS_QUEUE_KEY)
                logger.info(f"{stats.get_summary()} | Queue={queue_len}")
                last_stats_time = now
            
            # Cleanup cooldown cache every 5 minutes
            if now - last_cleanup_time > 300:
                recognition_service.cleanup_old_entries()
                last_cleanup_time = now
                
    except KeyboardInterrupt:
        logger.info("\nStopping...")
    
    logger.info(f"Final: {stats.get_summary()}")


if __name__ == "__main__":
    asyncio.run(main())
