import os
import uuid
import asyncio
import mimetypes
from io import BytesIO
from functools import partial
from typing import Tuple, Optional
from fastapi import UploadFile, HTTPException

from core.clients import MINIO_CLIENT, MINIO_BUCKET_NAME, MINIO_PUBLIC_HOST
from logger import logger

async def upload_file_to_minio(file: UploadFile, folder: str) -> Tuple[str, str]:
    try: 
        filename = file.filename or ""
        ext = filename.split('.')[-1].lower() if "." in filename else ""
        if ext:
            object_key = f"uploads/{folder}/{uuid.uuid4().hex}.{ext}"
        else:
            object_key = f"uploads/{folder}/{uuid.uuid4().hex}"
        
        content_type = file.content_type or mimetypes.guess_type(file.filename or "")[0] or "application/octet-stream"

        file.file.seek(0, os.SEEK_END)
        size = file.file.tell()
        file.file.seek(0)

        loop = asyncio.get_running_loop()

        func = partial(
            MINIO_CLIENT.put_object,
            bucket_name=MINIO_BUCKET_NAME,
            object_name=object_key,
            data=file.file,
            length=size,
            content_type=content_type
        )

        # Tham số đầu tiên là None nghĩa là dùng Default ThreadPoolExecutor
        await loop.run_in_executor(None, func)

        base_url = MINIO_PUBLIC_HOST.rstrip("/")

        clean_url = f"{base_url}/{MINIO_BUCKET_NAME}/{object_key}"

        return clean_url, object_key

    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail="Failed to upload image.")

async def delete_file_from_minio(object_key: str):
    try:
        loop = asyncio.get_running_loop()

        func = partial(
            MINIO_CLIENT.remove_object, 
            bucket_name=MINIO_BUCKET_NAME, 
            object_name=object_key
        )

        await loop.run_in_executor(None, func)
    except Exception as e:
        logger.error(f"MinIO Delete Error (Ignored): {e}")

async def upload_image_bytes_to_minio(image_data: bytes, folder: str) -> Tuple[str, str]:
    """
    Save evidence for processed checkin.
    """
    try:
        object_key = f"uploads/{folder}/{uuid.uuid4().hex}.jpg"
        content_type = "image/jpeg"

        data_stream = BytesIO(image_data)
        size = len(image_data)

        loop = asyncio.get_running_loop()

        func = partial(
            MINIO_CLIENT.put_object,
            bucket_name=MINIO_BUCKET_NAME,
            object_name=object_key,
            data=data_stream,
            length=size,
            content_type=content_type
        )

        await loop.run_in_executor(None, func)

        base_url = MINIO_PUBLIC_HOST.rstrip("/")
        clean_url = f"{base_url}/{MINIO_BUCKET_NAME}/{object_key}"

        return clean_url, object_key
    except Exception as e:
        logger.error(f"MinIO Bytes Upload Error: {e}")
        return "", ""