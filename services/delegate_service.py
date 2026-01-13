import asyncio
import uuid
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, or_, update, cast, String, and_
from sqlalchemy.orm import joinedload 
from fastapi import UploadFile, HTTPException, status
from qdrant_client import models

from core.clients import QDRANT_CLIENT, QDRANT_COLLECTION_NAME
from db.models.delegate_model import Delegate, Department
from db.models.attendance_log_model import AttendanceLog
from db.models.meeting_model import Meeting
from schemas import delegate_schema

from services.storage_service import upload_file_to_minio, delete_file_from_minio
from services.vector_service import delete_vector
from tasks.ai_tasks import process_face_data
from util.text_processing import normalize_search_string
from logger import logger


async def create_delegate(
    db: AsyncSession, 
    delegate_in: delegate_schema.DelegateCreate, 
    image_file: Optional[UploadFile]
):
    object_key = None
    image_url = None

    qdrant_id = str(uuid.uuid4())
    
    try:
        if image_file:
            image_url, object_key = await upload_file_to_minio(
                file=image_file,
                folder="delegates"                                    
            )

        db_delegate = Delegate(
            full_name=delegate_in.full_name,
            delegate_code=delegate_in.delegate_code,
            department_id=delegate_in.department_id,
            email=delegate_in.email,
            phone=delegate_in.phone,
            position=delegate_in.position,
            gender=delegate_in.gender,

            qdrant_id=qdrant_id,
            avatar_url=image_url,
            processing_status="PENDING" if image_file else "NO_IMAGE",
        )

        db.add(db_delegate)
        await db.commit()
        await db.refresh(db_delegate, attribute_names=['department'])

        if not object_key:
            logger.error(f"No object key")
        if object_key:
            process_face_data.delay(
                delegate_id=db_delegate.id,
                qdrant_id=qdrant_id,
                object_key=object_key
            )

        return db_delegate
    except Exception as e:
        await db.rollback()
        logger.error(f"Create Delegate Failed: {e}")
        if object_key:
            await delete_file_from_minio(object_key=object_key)
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail=f"Could not create delegate. {str(e)}"
        )


async def get_delegate_by_id(db: AsyncSession, delegate_id: int) -> Delegate:
    stmt = (
        select(Delegate)
        .where(Delegate.id == delegate_id)
        .options(joinedload(Delegate.department))
    )

    result = await db.execute(stmt)
    delegate = result.scalar_one_or_none()
    if not delegate:
        raise HTTPException(status_code=404, detail="Delegate not found")
    return delegate

async def get_all_delegates(
    db: AsyncSession, 
    search: Optional[str] = None, 
    department_id: Optional[int] = None,
    skip: int = 0, 
    limit: int = 100
):
    stmt = select(Delegate)
    
    if department_id:
        stmt = stmt.where(Delegate.department_id == department_id)
    
    if search:
        normalize_search_term = normalize_search_string(search)
        search_term = f"%{normalize_search_term}%"
        stmt = stmt.where(
            or_(
                func.lower(func.unaccent(Delegate.full_name)).ilike(search_term),
                func.lower(Delegate.delegate_code).ilike(search_term), 
                cast(Delegate.id, String).ilike(search_term)
            )
        )

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = (await db.execute(count_stmt)).scalar_one()

    stmt = (
        stmt
        .order_by(Delegate.created_at.desc())
        .options(joinedload(Delegate.department))
        .offset(skip)
        .limit(limit)
    )

    result = await db.execute(stmt)
    items = result.scalars().all()
    return delegate_schema.DelegatePaginatedResponse(items=items, total=total)

# async def cleanup_old_data(delegate_id: int, old_image_url: str):
#     old_object_key = get_object_from_url(old_image_url)
#     if not old_object_key:
#         return
    
#     logger.info(f"Starting background cleanup for ID: {delegate_id}")

#     try:
#         await QDRANT_CLIENT.delete(
#             collection_name=QDRANT_COLLECTION_NAME,
#             points_selector=models.PointIdsList(points=[delegate_id])
#         )
#     except Exception as e:
#         logger.warning(f"Failed to clean old Qdrant vector: {e}")

#     try:
#         await delete_from_minio(old_object_key)
#     except Exception as e:
#         logger.warning(f"Failed to clean old MinIO file: {e}")

async def update_delegate(
    db: AsyncSession, 
    delegate_id: int, 
    delegate_update: delegate_schema.DelegateUpdate,
    image_file: Optional[UploadFile] = None
):
    db_delegate = await get_delegate_by_id(db=db, delegate_id=delegate_id)

    old_avatar_url = db_delegate.avatar_url
    new_object_key = None

    try:
        update_data = delegate_update.model_dump(exclude_unset=True)
        for key, value in update_data.items():
            if hasattr(db_delegate, key):
                setattr(db_delegate, key, value)

        if image_file:
            logger.info(f"Start uploading new image for delegate ID: {delegate_id}")
            new_image_url, new_object_key = await upload_file_to_minio(
                image_file,
                "delegates"
            )

            db_delegate.avatar_url = new_image_url
            db_delegate.processing_status = "PENDING"

            if not db_delegate.qdrant_id:
                db_delegate.qdrant_id = str(uuid.uuid4())

        db.add(db_delegate)
        await db.commit()
        await db.refresh(db_delegate, attribute_names=['department'])
        logger.info(f"Successfully committed DB updates for delegate ID: {delegate_id}")

        if new_object_key:
            process_face_data.delay(
                delegate_id=db_delegate.id,
                qdrant_id=db_delegate.qdrant_id,
                object_key=new_object_key
            )

            if old_avatar_url:
                from util.common_util import get_object_from_url 
                # http://minio/bucket/uploads/abc.jpg -> uploads/abc.jpg
                old_key = get_object_from_url(old_avatar_url)
                if old_key:
                    asyncio.create_task(delete_file_from_minio(old_key))
        return db_delegate
    except Exception as e:
        await db.rollback()
        logger.error(f"FAILED: Transaction rolled back for ID {delegate_id}. Error: {e}")
        if new_object_key:
            logger.warning(f"Cleaning up orphaned file: {new_object_key}")
            await delete_file_from_minio(new_object_key)
        
        raise HTTPException(status_code=500, detail="Failed to update delegate")

async def delete_delegate(db: AsyncSession, delegate_id: int):
    db_delegate = await get_delegate_by_id(db=db, delegate_id=delegate_id)
    print(db_delegate)
    qdrant_id_to_delete = db_delegate.qdrant_id
    avatar_url_to_delelte = db_delegate.avatar_url

    await db.delete(db_delegate)
    await db.commit()
    logger.info(f"qdrant_id: {qdrant_id_to_delete}")
    if qdrant_id_to_delete:
        try:
            await delete_vector(qdrant_id_to_delete)
            logger.info(f"Successfully deleted vector for delegate ID: {qdrant_id_to_delete} from Qdrant.")
        except Exception as e:
            logger.error(f"Failed to delete Qdrant vector: {e}")
    if avatar_url_to_delelte:
        from util.common_util import get_object_from_url
        object_key = get_object_from_url(avatar_url_to_delelte)
        if object_key:
            try:
                await delete_file_from_minio(object_key)
                logger.info(f"Successfully deleted MinIO object: {object_key}")
            except Exception as e:
                logger.error(f"Failed to delete MinIO file: {e}")

    return {"detail": "Delegate deleted successfully"}


async def get_attendance_history(db: AsyncSession, delegate_id: int):
    stmt = (
        select(AttendanceLog)
        .options(joinedload(AttendanceLog.meeting))
        .where(AttendanceLog.delegate_id == delegate_id)
        .order_by(AttendanceLog.check_in_time.desc())
    )

    result = await db.execute(stmt)
    history = result.scalars().all()
    return history


async def bulk_update_delegates_department(
    db: AsyncSession,
    update_info: delegate_schema.DelegateBulkUpdateDepartment
):
    if not update_info.delegate_ids:
        return {"updated_count": 0, "message": "No delegates selected."}
    
    if update_info.department_id is not None:
        dept_check = await db.scalar(
            select(Department).where(Department.id == update_info.department_id)
        )

        if not dept_check:
            raise HTTPException(status_code=404, detail="Target department not found")

    stmt = (
        update(Delegate)
        .where(Delegate.id.in_(update_info.delegate_ids))
        .values(department_id=update_info.department_id)
    )

    result = await db.execute(stmt)
    await db.commit()

    action_msg = (
        f"Moved to department {update_info.department_id}" 
        if update_info.department_id 
        else "Removed from department"
    )

    return {
        "updated_count": result.rowcount, 
        "message": f"Successfully: {action_msg} for {result.rowcount} delegates."
    }

async def count_total_delegates(db: AsyncSession):
    stmt = select(func.count(Delegate.id)).where(
        and_(
            Delegate.deleted_at.is_(None),
            Delegate.is_active == True
        )
    )
    
    result = await db.execute(stmt)
    return result.scalar_one_or_none() or 0