# from typing import Optional
# from fastapi import APIRouter, Depends, BackgroundTasks
# from sqlalchemy.ext.asyncio import AsyncSession

# from api import deps
# from services import room_service
# from schemas.resource_schema import RoomCreate, RoomResponse, RoomPaginatedResponse, RoomUpdate
# from db.models.auth_model import Admin

# router = APIRouter(prefix="/rooms", tags=["Rooms"])

# @router.post("/", response_model=RoomResponse)
# async def create_new_room(
#     room_in: RoomCreate,
#     background_tasks: BackgroundTasks,
#     db: AsyncSession = Depends(deps.get_db),
#     current_admin: Admin = Depends(deps.get_current_admin)
# ):
#     return await room_service.create_new_room(
#         db=db, 
#         room_in=room_in,
#         background_tasks=background_tasks,
#         current_admin=current_admin
#     )

# @router.get("/", response_model=RoomPaginatedResponse)
# async def get_all_rooms(
#     skip: int = 0,
#     limit: int = 100,
#     search: Optional[str] = None,
#     db: AsyncSession = Depends(deps.get_db),
#     current_admin: Admin = Depends(deps.get_current_admin)
# ):
#     return await room_service.get_all_rooms(
#         db=db,
#         skip=skip,
#         limit=limit,
#         search=search
#     )

# @router.get("/{room_id}", response_model=RoomResponse)
# async def get_room_by_id(
#     room_id: int,
#     db: AsyncSession = Depends(deps.get_db),
#     current_admin: Admin = Depends(deps.get_current_admin)
# ):
#     return await room_service.get_room_by_id(db=db, room_id=room_id)

# @router.put("/{room_id}", response_model=RoomResponse)
# async def update_room(
#     room_id: int,
#     room_update: RoomUpdate,
#     background_tasks: BackgroundTasks,
#     db: AsyncSession = Depends(deps.get_db),
#     current_admin: Admin = Depends(deps.get_current_admin)
# ):
#     return await room_service.update_room(
#         db=db,
#         room_id=room_id,
#         room_update=room_update,
#         background_tasks=background_tasks,
#         current_admin=current_admin
#     )


# @router.delete("/{room_id}")
# async def delete_room(
#     room_id: int,
#     background_tasks: BackgroundTasks,
#     db: AsyncSession = Depends(deps.get_db),
#     current_admin: Admin = Depends(deps.get_current_admin)
# ):
#     return await room_service.delete_room(
#         db=db, 
#         room_id=room_id,
#         background_tasks=background_tasks,
#         current_admin=current_admin
#     )


