import json
import asyncio
from core.clients import redis_client, MINIO_CLIENT, settings
from services.ai_service import detect_faces_and_embed, detect_faces_only
from logger import logger

async def process_verify_task(payload):
    req_id = payload.get("request_id")
    obj_key = payload.get("object_key")

    try:
        response = MINIO_CLIENT.get_object(settings.MINIO_BUCKET_NAME, obj_key)
        img_bytes = response.read()

        faces = await detect_faces_only(img_bytes)

        msg = "Hợp lệ"
        if len(faces) < 1:
            msg = "Ảnh phải chứa khuôn mặt"
        if len(faces) > 1:
            msg = "Ảnh phải có duy nhất 1 khuôn mặt"

        result = {
            "status": "SUCCESS" if len(faces) == 1 else "FAILED",
            "face_count": len(faces),
            "message": msg
        }

        await redis_client.publish("face_verify_res:{}".format(req_id), json.dumps(result))
    except Exception as e:
        logger.error("❌ Verification failed: {}".format(e))
    finally:
        if 'img_bytes' in locals(): del img_bytes
        if 'response' in locals():
            response.close()
            response.release_conn()

async def start_verification_worker():
    stream_name = "face_verification:tasks"
    group_name = "ai_edge_verify_group"

    try:
        await redis_client.xgroup_create(stream_name, group_name, id="0", mkstream=True)
    except: pass

    logger.info("🛡️ AI Face Verification Worker is online...")

    while True:
        try:
            resp = await redis_client.xreadgroup(group_name, "worker_1", {stream_name: ">"}, count=1, block=5000)
            if resp:
                for _, messages in  resp:
                    for msg_id, payload in messages:
                        await process_verify_task(payload)
                        await redis_client.xack(stream_name, group_name, msg_id)

        except Exception as e:
            await asyncio.sleep(2)