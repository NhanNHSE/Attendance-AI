import os
from typing import Optional, List 
from qdrant_client import AsyncQdrantClient, models
from logger import logger
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv('QDRANT_URL', "http://localhost:6333")
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY', None)
COLLECTION_NAME = 'face'

qdrant_client = AsyncQdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=20.0
)

async def search_qdrant(embedding: List[float], threshold = 0.5) -> Optional[str]:
    try:
        hits = await qdrant_client.search(
            collection_name=COLLECTION_NAME,
            query_vector=embedding,
            limit=1,
            score_threshold=threshold, 
            with_payload=False,
            with_vectors=False
        )

        if hits:
            print(
                f"[FACE DEBUG] Max similarity: {hits[0].score:.4f} | "
                f"Threshold: {threshold:.4f} | "
                f"Hit: {hits[0].score >= threshold}"
            )            
            print(f"[FACE DEBUG] Recognized person ID: {hits[0].id}")
            return str(hits[0].id)
            
        return None
    except Exception as e:
        logger.info(f"Failed to searching in Qdrant: {e}")
        return None
        
async def upsert_vector(
    point_id: str,
    vector: List[float],
    payload: dict = None
):
    try:
        await qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload or {}
                )
            ]
        )
        logger.info(f"Upserted vector {point_id} to Qdrant")
    except Exception as e:
        logger.error(f"Qdrant Upsert Error: {e}")
        raise e
    
async def delete_vector(point_id: str):
    try:
        await qdrant_client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.PointIdsList(points=[point_id])
        )
        logger.info(f"Deleted vector {point_id} from Qdrant")
    except Exception as e:
        logger.error(f"Qdrant Delete Error: {e}")