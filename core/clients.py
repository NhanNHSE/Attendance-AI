import asyncio
import redis.asyncio as redis
import httpx
from minio import Minio
from qdrant_client import AsyncQdrantClient
from openai import AsyncAzureOpenAI, AzureOpenAI

from core.config import settings
from logger import logger

DELEGATE_FOLDER = "uploads/delegates"
AUDIO_FOLDER = "uploads/audio_meetings"

raw_endpoint = settings.MINIO_ENDPOINT.replace("http://", "").replace("https://", "").strip("/")
minio_secure_bool = str(settings.MINIO_SECURE).lower() == 'true'

redis_client = redis.from_url(
    settings.REDIS_URL,
    decode_responses=True,
    encoding="utf-8",
    max_connections=20
)

MINIO_CLIENT = Minio(
    endpoint=raw_endpoint, 
    access_key=settings.MINIO_ACCESS_KEY, 
    secret_key=settings.MINIO_SECRET_KEY,
    secure=minio_secure_bool # Nếu MinIO chạy với HTTPS thì bật True
)

QDRANT_CLIENT = AsyncQdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
    timeout=30.0
)


AZURE_CLIENT = AzureOpenAI(
    api_key=settings.AZURE_OPENAI_API_KEY,
    azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
    api_version=settings.AZURE_OPENAI_API_VERSION,
)

HTTP_CLIENT = httpx.AsyncClient(timeout=10.0)

async def init_infrastructure():
    try:
        loop = asyncio.get_event_loop()
        bucket_exists = await loop.run_in_executor(
            None, 
            lambda: MINIO_CLIENT.bucket_exists(settings.MINIO_BUCKET_NAME)
        )
        
        if not bucket_exists:
            await loop.run_in_executor(
                None, 
                lambda: MINIO_CLIENT.make_bucket(settings.MINIO_BUCKET_NAME)
            )
            logger.info("📦 Created MinIO Bucket: {}".format(settings.MINIO_BUCKET_NAME))
        else:
            logger.info("✅ Bucket '{}' is ready.".format(settings.MINIO_BUCKET_NAME))
    except Exception as e:
        logger.error("⚠️ Infrastructure initialization warning: {}".format(e))
        


