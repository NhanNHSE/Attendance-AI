import asyncio
import json
import io
from datetime import datetime
import redis.asyncio as redis
from typing import Dict, Any, Optional
from minio.error import S3Error
from core.config import settings
from core.clients import MINIO_CLIENT, redis_client  
from services.ai_service import detect_faces_and_embed
from services.vector_service import upsert_vector, delete_vector
from logger import logger

STREAM_NAME = settings.REGISTRATION_STREAM  # "registration:tasks"
GROUP_NAME = "ai_edge_registration_group"
CONSUMER_NAME = "registration_worker_01"

async def fetch_image_from_minio(object_key: str) -> Optional[bytes]:
    try:
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None, 
            lambda: MINIO_CLIENT.get_object(settings.MINIO_BUCKET_NAME, object_key)
        )
        return response.read()
    except S3Error as e:
        if e.code == "NoSuchKey":
            logger.error(f"❌ File không tồn tại trên MinIO (NoSuchKey): {object_key}")
            return b"FILE_NOT_FOUND" 
        logger.error(f"❌ MinIO Error: {e}")
        return None
    except Exception as e:
        logger.error("❌ MinIO Download Error: {}".format(e))
        return None
    finally:
        if 'response' in locals():
            response.close()
            response.release_conn()

async def process_registration_task(payload: Dict[str, Any]) -> bool:
    logger.info(f"📍 WORKER ENTRY: Nhận payload thực tế: {payload}")
    action = payload.get("action", "upsert")
    qdrant_id = payload.get("qdrant_id")
    object_key = payload.get("object_key")
    delegate_id = payload.get("delegate_id")

    final_status = "AI_ERROR"
    try:
        if action == "delete":
            if qdrant_id:
                await delete_vector(qdrant_id)
                logger.info("Deleted delegate with qdrant_id: {}".format(qdrant_id))
            return True

        if not qdrant_id or not object_key or object_key == "DELETE_ACTION":
            logger.warning("Invalid registration payload: {}".format(payload))
            final_status = "INVALID_PAYLOAD"
            await _report_result_to_backend(delegate_id, final_status)
            return True
        
        image_bytes = await fetch_image_from_minio(object_key)

        if image_bytes == b"FILE_NOT_FOUND":
            logger.warning(f"⏩ Bỏ qua task do ảnh đã bị xóa hoặc không tồn tại: {object_key}")
            await _report_result_to_backend(delegate_id, "FILE_NOT_FOUND")
            return True 

        if not image_bytes:
            return False # Try again
        
        faces = await detect_faces_and_embed(image_bytes)
        
        if not faces:
            logger.warning("⚠️ No face detected in registration image for: {}".format(qdrant_id))
            final_status = "NO_FACE_DETECTED"
            await _report_result_to_backend(delegate_id, final_status)
            return True
        
        best_face = max(faces, key=lambda x: x['det_score'])
        embedding = best_face['embedding']

        await upsert_vector(
            point_id=qdrant_id,
            vector=embedding,
            payload={"delegate_id": payload.get("delegate_id")} 
        )
        final_status="SUCCESS"
        logger.info("✅ Successfully registered vector for: {}".format(qdrant_id))
        return True
    except Exception as e:
        logger.error("❌ Registration Error: {}".format(e))
        await _report_result_to_backend(delegate_id, "AI_PROCESSING_FAILED")
        return False
    
async def _report_result_to_backend(delegate_id: Any, status: str):
    if not delegate_id:
        return
    
    try:
        result_payload = {
            "delegate_id": str(delegate_id),
            "status": status,
            "timestamp": datetime.now().isoformat()
        }

        await redis_client.xadd(
            "registration:results",
            result_payload,
            maxlen=1000,
            approximate=True
        )
        logger.info("📤 Reported status '{}' for Delegate {}".format(status, delegate_id))
    except Exception as e:
        logger.error("❌ Failed to report result to Redis: {}".format(e))

async def start_registration_worker():
    r = redis.from_url(settings.REDIS_URL, decode_responses=True)

    try:
        await r.xgroup_create(STREAM_NAME, GROUP_NAME, id="0", mkstream=True)
    except: pass

    logger.info("👷 Registration Worker is ready to process new delegates...")

    while True:
        try:
            for msg_id_to_read in [">", "0"]:
                response = await r.xreadgroup(
                    GROUP_NAME, CONSUMER_NAME, {STREAM_NAME: msg_id_to_read}, count=1, block=5000
                )

                if not response:
                    continue

                for stream, messages in response:
                    for msg_id, payload in messages:
                        try:
                            success = await process_registration_task(payload)
                            
                            await r.xack(STREAM_NAME, GROUP_NAME, msg_id)
                            
                        except Exception as e:
                            logger.error(f"❌ Critical Error processing {msg_id}: {e}")
                            await asyncio.sleep(1) 
        
        except Exception as e:
            logger.error(f"❌ Registration Worker Loop Error: {e}")
            await asyncio.sleep(2)  
