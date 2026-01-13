# from typing import Optional
# from sqlalchemy.ext.asyncio import AsyncSession
# from sqlalchemy import select, func, or_
# from fastapi import HTTPException, status, BackgroundTasks

# from schemas.resource_schema import RoomCreate, RoomPaginatedResponse, RoomUpdate
# from db.models.resource_model import Room
# from util.text_processing import normalize_search_string

# from services.audit_service import create_audit_log
# from schemas.resource_schema import RoomCreate, RoomPaginatedResponse

# from db.models.resource_model import Room
# from db.models.auth_model import Admin
# from util.text_processing import normalize_search_string

# async def get_room_or_404(db: AsyncSession, room_id: int):
#     stmt = select(Room).where(Room.id == room_id)
#     result = await db.execute(stmt)
#     room = result.scalar_one_or_none()
#     if not room:
#         raise HTTPException(
#             status_code=404,
#             detail=f"Room with room ID {room_id} not found."
#         )

#     return room

# async def create_new_room(
#     db: AsyncSession, 
#     room_in: RoomCreate,
#     current_admin: Admin,
#     background_tasks: BackgroundTasks,
# ):
#     existing_room = await db.scalar(select(Room).where(Room.name == room_in.name))
#     if existing_room:
#         raise HTTPException(
#             status_code=status.HTTP_400_BAD_REQUEST,
#             detail=f"Room name '{room_in.name}' already exists."
#         )

#     room_data = room_in.model_dump()
#     db_room = Room(**room_data)

#     db.add(db_room)
#     await db.commit()
#     await db.refresh(db_room)

#     background_tasks.add_task(
#         create_audit_log,
#         actor_id=current_admin.id,
#         actor_name=current_admin.username,
#         action="CREATE",
#         target_table="rooms",
#         target_id=db_room.id,
#         changes={"new": room_in.model_dump()},
#         ip_address="Unknown"
#     )

#     return db_room

# async def get_all_rooms(
#     db: AsyncSession,
#     skip: int = 0,
#     limit: int = 100,
#     search: Optional[str] = None
# ) -> RoomPaginatedResponse:
#     base_query = select(Room)

#     if search:
#         normalize_search_term = normalize_search_string(search)
#         search_term = f"%{normalize_search_term}%"
#         base_query = base_query.where(
#             or_(
#                 func.lower(func.unaccent(Room.name)).ilike(search_term),
#                 func.lower(func.unaccent(Room.location)).ilike(search_term) 
#             )
#         )

#     count_stmt = select(func.count()).select_from(base_query.subquery())
#     total_result = await db.execute(count_stmt)
#     total = total_result.scalar_one()

#     if total == 0:
#         return RoomPaginatedResponse(items=[], total=0)

#     stmt = base_query.order_by(Room.id.desc()).offset(skip).limit(limit)

#     result = await db.execute(stmt)
#     items = result.scalars().all()

#     return RoomPaginatedResponse(
#         items=items,
#         total=total
#     )

# async def get_room_by_id(db: AsyncSession, room_id: int):
#     return await get_room_or_404(db, room_id)

# async def update_room(
#     db: AsyncSession, 
#     room_id: int,
#     room_update: RoomUpdate,
#     current_admin: Admin,
#     background_tasks: BackgroundTasks
# ):
#     db_room = await get_room_or_404(db, room_id)

#     old_snapshot = {
#         "name": db_room.name,
#         "room_id": db_room.id
#     }

#     room_data = room_update.model_dump(exclude_unset=True)

#     for key, value in room_data.items():
#         if hasattr(db_room, key):
#             setattr(db_room, key, value)

#     db.add(db_room)
#     await db.commit()
#     await db.refresh(db_room)

#     background_tasks.add_task(
#         create_audit_log,
#         actor_id=current_admin.id,
#         actor_name=current_admin.username,
#         action="UPDATE",
#         target_table="rooms",
#         target_id=room_id,
#         changes={
#             "old": old_snapshot,
#             "new": room_data
#         }
#     )

#     return db_room

# async def delete_room(
#     db: AsyncSession, 
#     room_id: int,
#     current_admin: Admin,
#     background_tasks: BackgroundTasks
# ):
#     db_room = await get_room_or_404(db, room_id)
#     room_name = db_room.name
    
#     await db.delete(db_room)
#     await db.commit()

#     background_tasks.add_task(
#         create_audit_log,
#         actor_id=current_admin.id,
#         actor_name=current_admin.username,
#         action="DELETE",
#         target_table="rooms",
#         target_id=room_id,
#         changes={"deleted_info": {"name": room_name}}
#     )

#     return {"detail": "Room deleted successfully!"}
