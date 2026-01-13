import sys
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy import select, update
from sqlalchemy.pool import NullPool

from tasks.celery_app import celery_app
from core.clients import MINIO_CLIENT, MINIO_BUCKET_NAME
from core.config import settings
from logger import logger
# from db.session import AsyncSessionLocal
from db.models.delegate_model import Delegate

from services.ai_service import get_face_embedding_from_image
from services.vector_service import upsert_vector

def fetch_image_from_minio(object_key: str) -> bytes:
    """
    Chạy trong Executor để không chặn Event Loop.
    """
    response = None
    try:
        response = MINIO_CLIENT.get_object(MINIO_BUCKET_NAME, object_key)
        return response.read()
    except Exception as e:
        logger.error(f"MinIO Download Error for {object_key}: {e}")
        raise e
    finally:
        if response:
            response.close()
            response.release_conn()

async def async_process_face_data(
    delegate_id: int, 
    qdrant_id: str,
    object_key: str 
):
    try:
        loop = asyncio.get_running_loop()
        try:
            image_data = await loop.run_in_executor(
                None,
                fetch_image_from_minio,
                object_key
            )
        except Exception:
            await _update_status(delegate_id, "IMAGE_DOWNLOAD_FAILED")
            return

        embedding = await get_face_embedding_from_image(image_data)

        if not embedding:
            logger.warning(f"AI: No face detected for Delegate ID {delegate_id}")
            await _update_status(delegate_id, "NO_FACE_DETECTED")
            return
        
        await upsert_vector(
            point_id=qdrant_id,
            vector=embedding,
            payload={"delegate_id": delegate_id}
        )

        await _update_status(delegate_id, "SUCCESS")
        logger.info(f"✅ DONE: Delegate {delegate_id} (UUID: {qdrant_id}) processed successfully.")

    except Exception as e:
        logger.error(f"🔥 Task Failed for Delegate {delegate_id}: {e}")
        await _update_status(delegate_id, "AI_PROCESSING_FAILED")
        raise e
        
async def _update_status(delegate_id: int, status: str):
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    TaskSession = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with TaskSession() as db:
        try:
            stmt = (
                update(Delegate)
                .where(Delegate.id == delegate_id)
                .values(processing_status=status)
            )

            await db.execute(stmt)
            await db.commit()
        except Exception as e:
            logger.error(f"DB Update Error: {e}")
            await db.rollback()
    
    await engine.dispose()

# async def async_process_face_data(delegate_id: str, object_key: str):
#     database = Database(settings.DATABASE_URL)
#     qdrant_client = AsyncQdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)
#     await database.connect()
#     try:
#         query = select(Delegate).where(Delegate.id == delegate_id)
#         delegate_record = await database.fetch_one(query)
#         if not delegate_record:
#             logger.error(f"Lỗi: Không tìm thấy đại biểu với ID {delegate_id}")
#             return
        
#         processing_status = "AI_PROCESSING_FAILED"

#         try:
#             loop = asyncio.get_running_loop()
#             image_data = await loop.run_in_executor(
#                 None,
#                 fetch_image_from_minio_direct, 
#                 object_key
#             )
            
#             embedding = await get_face_embedding_from_image(image_data)
#             if embedding:
#                 await upsert_to_qdrant(qdrant_client, delegate_id, embedding)
#                 processing_status = "SUCCESS"
#                 logger.info(f"DONE: Delegate {delegate_id} - Saved to Qdrant.")
#             else:
#                 logger.warning(f"AI: Không tìm thấy khuôn mặt cho Delegate {delegate_id}")
#         except Exception as e:
#             logger.error(f"Xử lý AI thất bại cho delegate ID: {delegate_id}. Lỗi: {e}")
#         finally:
#             update_query = (
#                 Delegate.__table__.update()
#                 .where(Delegate.id == delegate_id)
#                 .values(processing_status=processing_status)
#             )
#             await database.execute(update_query)
#     finally:
#         await database.disconnect()
#         await qdrant_client.close()

@celery_app.task(bind=True, max_retries=3,  default_retry_delay=10)
def process_face_data(self, delegate_id: str, qdrant_id: str, object_key: str):
    # Fix lỗi Event Loop trên Windows
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    try:
        asyncio.run(async_process_face_data(delegate_id, qdrant_id, object_key))
    except Exception as exc:
        logger.error(f"Task failed, retrying... Reason: {exc}")
        raise self.retry(exc=exc)