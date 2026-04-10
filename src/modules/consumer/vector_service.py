import os
from typing import Optional, List, Tuple 
from qdrant_client import AsyncQdrantClient, models
from src.modules.common.logger import logger
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv('QDRANT_URL', "http://192.168.1.40:6333")
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY', None)
COLLECTION_NAME = 'face-2'

qdrant_client = AsyncQdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=3.0
)

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from qdrant_client.http.exceptions import UnexpectedResponse

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, UnexpectedResponse)),
    reraise=True
)
async def search_qdrant(embedding: List[float], threshold = 0.5) -> Tuple[Optional[str], float]:
    try:
        # DEBUG: Search WITHOUT threshold to see raw scores
        hits = await qdrant_client.search(
            collection_name=COLLECTION_NAME,
            query_vector=embedding,
            limit=1,
            # score_threshold=threshold,  # Temporarily disabled for debugging
            with_payload=True,
            with_vectors=False
        )

        if hits:
            score = float(hits[0].score)
            name = hits[0].payload.get('name', '?') if hits[0].payload else '?'
            logger.info(f"[DEBUG-QDRANT] Best match: {name} score={score:.4f} (threshold={threshold})")
            
            if score >= threshold:
                return str(hits[0].id), score
            else:
                return None, 0.0
        else:
            logger.info(f"[DEBUG-QDRANT] No results at all (collection empty?)")
        return None, 0.0
    except Exception as e:
        logger.warning(f"Failed to search in Qdrant: {e}")
        return None, 0.0
    
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, UnexpectedResponse)),
    reraise=True
)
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
    
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, UnexpectedResponse)),
    reraise=True
)
async def delete_vector(point_id: str):
    try:
        await qdrant_client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.PointIdsList(points=[point_id])
        )
        logger.info(f"Deleted vector {point_id} from Qdrant")
    except Exception as e:
        logger.error(f"Qdrant Delete Error: {e}")
