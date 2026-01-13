import base64
import time
import uuid
import cv2
import asyncio
import numpy as np
from typing import Optional

from fastapi import HTTPException, status, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, exists
from sqlalchemy.sql import func
from sqlalchemy.orm import joinedload 

from db.models.delegate_model import Delegate, Department
from db.models.meeting_model import MeetingAttendee, Meeting
from db.models.attendance_log_model import AttendanceLog
from schemas import attendance_schema

from services.ai_service import get_face_embedding_from_image 
from services.vector_service import search_qdrant 

from core.socket_manager import sio
from services.storage_service import upload_image_bytes_to_minio 
from logger import logger

def _resize_image_if_too_large(image_bytes: bytes, max_width=800) -> bytes:
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return image_bytes
        
        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / w
            new_h = int(h * scale)
            img = cv2.resize(img, (max_width, new_h))

            _, encoded_img = cv2.imencode('.jpg', img)
            return encoded_img.tobytes()
        return image_bytes
    except Exception:
        return image_bytes
    


async def process_check_in(
    db: AsyncSession, 
    meeting_id: int, 
    check_in_data: attendance_schema.CheckInRequest,
    background_tasks: BackgroundTasks
):
    """
    Processed checkin:
    1. Decode Base64 -> Image
    2. AI Extract Vector
    3. Search Qdrant -> Get UUID
    4. Finding Delegate in DB by UUID
    5. Check Attendance (MeetingAttendee)
    6. Write Log
    """


    try:
        if "," in check_in_data.image_base64:
            _, encoded_data = check_in_data.image_base64.split(",", 1)
        else:
            encoded_data = check_in_data.image_base64
        
        image_bytes = base64.b64decode(encoded_data)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Base64 image string.")
    
    resized_bytes = _resize_image_if_too_large(image_bytes=image_bytes)

    try:
        start_emb = time.time()
        embedding = await get_face_embedding_from_image(resized_bytes)
        end_emb = time.time()
        logger.info(f"Time embedding: {end_emb - start_emb:.4f}s")
    except Exception as e:
        logger.error(f"AI Engine Critical Error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail="AI Processing System Error. Please try again."
        )
    
    if not embedding:
        raise HTTPException(status_code=400, detail="No face detected in the image.")

    start_search = time.time()
    qdrant_uuid = await search_qdrant(embedding, threshold=0.3)
    end_search = time.time()
    logger.info(f"Time search qdrant: {end_search - start_search:.4f}s")
    logger.info(f"Current uuid: {qdrant_uuid}")
    
    if not qdrant_uuid:
        raise HTTPException(status_code=404, detail="Delegate not recognized.")
    
    start_db = time.time()

    stmt = (
        select(
            Delegate,
            MeetingAttendee.registered_meal,
            exists().where(
                and_(
                    AttendanceLog.meeting_id == meeting_id,
                    AttendanceLog.delegate_id == Delegate.id
                )
            ).label("is_checked_in")
        )
        .join(MeetingAttendee, MeetingAttendee.delegate_id == Delegate.id)
        .options(joinedload(Delegate.department))
        .where(
            and_(
                Delegate.qdrant_id == str(qdrant_uuid),
                MeetingAttendee.meeting_id == meeting_id
            )
        )
    )
    
    result = (await db.execute(stmt)).first()
    logger.info(f"DB Time: {time.time() - start_db:.3f}s")

    if not result:
        raise HTTPException(status_code=403, detail="Delegate not invited or not found.")
    
    delegate, has_meal, is_checked_in = result
    
    response_data = {
        "delegate_id": delegate.id,
        "delegate_name": delegate.full_name,
        "delegate_department": delegate.department.name if delegate.department else "",
        "welcome_message": f"Xin chào, {delegate.full_name}!",
        "has_meal": has_meal 
    }

    try:
        await sio.emit("new_recognition", response_data)
        logger.info(f"📡 Socket Emitted for Delegate ID: {delegate.id}")
    except Exception as e:
        logger.error(f"Failed to emit socket event: {e}")

    if is_checked_in:
        response_data["status"] = "ALREADY_CHECKED_IN"
        return response_data
    
    background_tasks.add_task(
        upload_evidence_and_log_db,
        meeting_id,
        delegate.id,
        image_bytes
    )

    response_data["status"] = "SUCCESS"
    return response_data


# Function runs in the background (Does not block user requests)
async def upload_evidence_and_log_db(meeting_id: int, delegate_id: int, image_bytes: bytes):
    from db.session import AsyncSessionLocal

    evidence_url = None
    try:
        evidence_url, _ = await upload_image_bytes_to_minio(image_bytes, "evidence")
    except Exception as e:
        logger.error(f"Evidence upload failed: {e}")

    async with AsyncSessionLocal() as db:
        try:
            new_log = AttendanceLog(
                meeting_id=meeting_id,
                delegate_id=delegate_id,
                captured_image_url=evidence_url,
                confidence_score=0.95,
                check_in_time=func.now()
            )

            db.add(new_log)
            await db.commit()
            logger.info(f"Background Log saved for Delegate {delegate_id}")
        except Exception as e:
            logger.error(f"Failed to save log in background: {e}")


async def process_silent_checkin(db, meeting_id: int, delegate_id: int):
    try:
        stmt_check = select(exists().where(
            and_(
                AttendanceLog.meeting_id == meeting_id,
                AttendanceLog.delegate_id == delegate_id
            )
        ))
        is_checked_in = await db.scalar(stmt_check)

        if is_checked_in:
            return
        
        new_log = AttendanceLog(
            meeting_id=meeting_id,
            delegate_id=delegate_id,
            captured_image_url=None, 
            confidence_score=0.9,    
            check_in_time=func.now()
        )
        db.add(new_log)
        await db.commit()

        stmt_info = select(Delegate).options(joinedload(Delegate.department)).where(Delegate.id == delegate_id)
        delegate = (await db.execute(stmt_info)).scalar_one()

        socket_payload = {
            "delegate_id": delegate.id,
            "full_name": delegate.full_name,
            "department_name": delegate.department.name if delegate.department else "",
            "meeting_id": meeting_id,
            "timestamp": str(func.now())
        }

        await sio.emit("new_recognition", socket_payload)

        logger.info(f"✅ Silent Check-in & Socket sent for: {delegate.full_name}")
    except Exception as e:
        logger.error(f"Silent check-in error: {e}")