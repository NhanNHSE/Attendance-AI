import os
import redis.asyncio as redis
from minio import Minio
import httpx
from qdrant_client import AsyncQdrantClient
from core.config import settings
from dotenv import load_dotenv

load_dotenv()

MINIO_ENDPOINT=os.getenv('MINIO_ENDPOINT', "")
MINIO_ACCESS_KEY=os.getenv('MINIO_ACCESS_KEY', "")
MINIO_SECRET_KEY=os.getenv('MINIO_SECRET_KEY', "")
MINIO_BUCKET_NAME=os.getenv('MINIO_BUCKET_NAME', "")
MINIO_PUBLIC_HOST = os.getenv("MINIO_PUBLIC_HOST", "http://localhost:9000")

QDRANT_URL = os.getenv('QDRANT_URL', "")
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY', "")


MINIO_CLIENT = Minio(
    endpoint=MINIO_ENDPOINT, 
    access_key=MINIO_ACCESS_KEY, 
    secret_key=MINIO_SECRET_KEY,
    secure=False # Nếu MinIO chạy với HTTPS thì bật True
)

if not MINIO_CLIENT.bucket_exists(MINIO_BUCKET_NAME):
    MINIO_CLIENT.make_bucket(MINIO_BUCKET_NAME)

QDRANT_COLLECTION_NAME  = 'face'
QDRANT_CLIENT = AsyncQdrantClient(
    api_key=os.getenv('QDRANT_API_KEY', ""), 
    url=os.getenv('QDRANT_URL', ""), 
)

HTTP_CLIENT = httpx.AsyncClient()

redis_client = redis.from_url(
    settings.REDIS_URL,
    decode_responses=True,
    encoding="utf-8",
    max_connections=20
)


