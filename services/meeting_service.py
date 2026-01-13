from typing import List, Optional, Set
from datetime import datetime, timezone, time
import pytz
from dateutil.relativedelta import relativedelta
import asyncio

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, and_, or_, distinct, case, desc, delete
from sqlalchemy.orm import selectinload, joinedload, aliased
from fastapi import HTTPException, status

from db.models.meeting_model import Meeting, MeetingAttendee, MeetingStatus, meeting_cameras
from db.models.resource_model import Camera
from db.models.delegate_model import Delegate, Department
from db.models.attendance_log_model import AttendanceLog
from schemas import meeting_schema, delegate_schema
from util.text_processing import normalize_search_string

async def _get_meeting_or_404(db: AsyncSession, meeting_id: int) -> Meeting:
    stmt = (
        select(Meeting)
        .where(Meeting.id == meeting_id)
        .options(selectinload(Meeting.connected_cameras))
    )
    result = await db.execute(stmt)
    meeting = result.scalar_one_or_none()

    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")
    return meeting

async def check_cameras_availability(
    db: AsyncSession,
    camera_ids: List[int],
    start_time: datetime,
    end_time: datetime,
    exclude_meeting_id: Optional[int] = None
):
    if not camera_ids:
        return
    
    stmt = (
        select(Meeting)
        .join(Meeting.connected_cameras)
        .where(
            Meeting.status != MeetingStatus.CANCELED,
            Meeting.start_time < end_time,
            Meeting.end_time > start_time,
            Camera.id.in_(camera_ids)
        )
    )

    if exclude_meeting_id:
        stmt = stmt.where(Meeting.id != exclude_meeting_id)

    conflict_meeting = await db.scalar(stmt)

    if conflict_meeting:
        raise HTTPException(
            status_code=400, 
            detail=f"Xung đột lịch: Camera đã được dùng trong cuộc họp '{conflict_meeting.name}'."
        )

async def create_meeting(
    db: AsyncSession, 
    meeting_in: meeting_schema.MeetingCreate
):
    if meeting_in.camera_ids:
        await check_cameras_availability(
            db, meeting_in.camera_ids, meeting_in.start_time, meeting_in.end_time
        )

        camera_stmt = select(Camera).where(Camera.id.in_(meeting_in.camera_ids))
        cameras = (await db.execute(camera_stmt)).scalars().all()

        if len(cameras) != len(set(meeting_in.camera_ids)):
            raise HTTPException(status_code=400, detail="Một số Camera ID không tồn tại.")

    meeting_data = meeting_in.model_dump(exclude={"delegate_ids", "camera_ids"}, exclude_unset=True)
    db_meeting = Meeting(**meeting_data)
    db_meeting.status = MeetingStatus.SCHEDULED

    if meeting_in.camera_ids and cameras:
        db_meeting.connected_cameras = list(cameras)

    db.add(db_meeting)
    await db.commit()
    await db.refresh(db_meeting)

    if meeting_in.delegate_ids:
        invite_req = meeting_schema.MeetingInviteRequest(delegate_ids=meeting_in.delegate_ids)
        await invite_delegates(db, db_meeting.id, invite_req)

    return await get_meeting_by_id(db, db_meeting.id)

async def invite_delegates(
    db: AsyncSession, 
    meeting_id: int, 
    invite_data: meeting_schema.MeetingInviteRequest
):
    if not invite_data.delegate_ids:
        return {"detail": "No delegates provided"}
    
    existing_stmt = select(MeetingAttendee.delegate_id).where(
        MeetingAttendee.meeting_id == meeting_id
    )

    existing_ids_result = await db.execute(existing_stmt)
    existing_ids: Set[int] = set(existing_ids_result.scalars().all())

    new_ids = set(invite_data.delegate_ids) - existing_ids

    if not new_ids:
        return {"detail": "All delegates are already invited."}
    
    new_attendees = [
        MeetingAttendee(meeting_id=meeting_id, delegate_id=d_id)
        for d_id in new_ids
    ]
    
    db.add_all(new_attendees)
    await db.commit()

    return {"detail": f"Successfully invited {len(new_attendees)} new delegates."}

async def get_all_meeting_summary(
    db: AsyncSession, 
    skip: int = 0, 
    limit: int = 100,
    search: Optional[str] = None,
    from_date: Optional[int] = None,
    to_date: Optional[int] = None,
    status: Optional[str] = None
):
    base_stmt = select(Meeting)

    if search:
        normalize_search_term = normalize_search_string(search)
        search_term = f"%{normalize_search_term}%"
        base_stmt = base_stmt.where(
            func.lower(func.unaccent(Meeting.name)).ilike(search_term)
        )

    if from_date:
        base_stmt = base_stmt.where(Meeting.start_time >= from_date)
    if to_date:
        base_stmt = base_stmt.where(Meeting.start_time <= to_date)

    if status:
        base_stmt = base_stmt.where(Meeting.status == status)
        
    count_stmt = select(func.count()).select_from(base_stmt.subquery())
    total = (await db.execute(count_stmt)).scalar_one()

    if total == 0:
        return {"items": [], "total": 0}

    stmt = base_stmt.order_by(Meeting.start_time.desc()).offset(skip).limit(limit)

    meetings = (await db.execute(stmt)).scalars().all()
    
    meeting_ids = [m.id for m in meetings]
    if not meeting_ids:
        return {"items": [], "total": 0}

    invite_stmt = (
        select(MeetingAttendee.meeting_id, func.count(MeetingAttendee.id))
        .where(MeetingAttendee.meeting_id.in_(meeting_ids))
        .group_by(MeetingAttendee.meeting_id)
    )

    invite_count = dict((await db.execute(invite_stmt)).all())

    present_stmt = (
        select(AttendanceLog.meeting_id, func.count(distinct(AttendanceLog.delegate_id)))
        .where(AttendanceLog.meeting_id.in_(meeting_ids))
        .group_by(AttendanceLog.meeting_id)
    )
    present_counts = dict((await db.execute(present_stmt)).all())

    response_list = []
    for m in meetings:
        m_resp = meeting_schema.MeetingSummaryResponse.model_validate(m)
        m_resp.total_delegates = invite_count.get(m.id, 0)
        m_resp.present_delegates = present_counts.get(m.id, 0)
        response_list.append(m_resp)

    return {
        "items": response_list,
        "total": total
    }

# async def get_all_meetings(db: AsyncSession, skip: int = 0, limit: int = 100):
#     stmt = select(Meeting).order_by(Meeting.start_time.desc()).offset(skip).limit(limit).options(
#         selectinload(Meeting.attendees).selectinload(MeetingAttendee.delegate)
#         .selectinload(Delegate.department)
#     )
#     return (await db.execute(stmt)).scalars().all()

async def get_meeting_by_id(db: AsyncSession, meeting_id: int):
    stmt = (
        select(Meeting)
        .where(Meeting.id == meeting_id)
        .options(
            selectinload(Meeting.connected_cameras),
            selectinload(Meeting.attendees).options(
                joinedload(MeetingAttendee.delegate).joinedload(Delegate.department)
            )
        )
   )
    
    db_meeting = (await db.execute(stmt)).scalar_one_or_none()
    if not db_meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")
    
    attended_stmt = select(distinct(AttendanceLog.delegate_id)).where(AttendanceLog.meeting_id == meeting_id)
    attended_ids = set((await db.execute(attended_stmt)).scalars().all())

    total_meals_count = sum(1 for att in db_meeting.attendees if att.registered_meal)

    processed_delegates = []
    for attendee in db_meeting.attendees:
        delegate = attendee.delegate
        delegate.attended = delegate.id in attended_ids
        d_resp = delegate_schema.DelegateResponse.model_validate(delegate)
        processed_delegates.append(d_resp)

    return meeting_schema.MeetingSummaryResponse(
        id=db_meeting.id,
        name=db_meeting.name,
        meeting_code=db_meeting.meeting_code,
        start_time=db_meeting.start_time,
        end_time=db_meeting.end_time,
        status=db_meeting.status,
        notes=db_meeting.notes,
        person_in_charge=db_meeting.person_in_charge,

        connected_cameras=db_meeting.connected_cameras,

        total_delegates=len(db_meeting.attendees),
        present_delegates=len(attended_ids),
        total_meals=total_meals_count,
        delegates=processed_delegates
    )


async def update_meeting(
    db: AsyncSession,
    meeting_id: int,
    meeting_update: meeting_schema.MeetingUpdate
):
    db_meeting = await _get_meeting_or_404(db=db, meeting_id=meeting_id)
    update_data = meeting_update.model_dump(exclude_unset=True)

    new_camera_ids = update_data.get("camera_ids")
    new_start = update_data.get("start_time", db_meeting.start_time)
    new_end = update_data.get("end_time", db_meeting.end_time)

    should_check_availability = False

    if new_camera_ids is not None:
        cameras = await db.execute(select(Camera).where(Camera.id.in_(new_camera_ids)))
        db_meeting.connected_cameras = cameras.scalars().all()
        should_check_availability = True

    if "start_time" in update_data or "end_time" in update_data:
        should_check_availability = True

    if should_check_availability:
        current_cam_ids = [c.id for c in db_meeting.connected_cameras]
        if current_cam_ids:
            await check_cameras_availability(
                db, current_cam_ids, new_start, new_end, exclude_meeting_id=meeting_id
            )

    for key, value in update_data.items():
        if key != "camera_ids": 
            setattr(db_meeting, key, value)

    db.add(db_meeting)
    await db.commit()
    
    return await get_meeting_by_id(db, meeting_id)

async def delete_meeting(
    db: AsyncSession,
    meeting_id: int
):
    db_meeting = await _get_meeting_or_404(db=db, meeting_id=meeting_id)
    await db.delete(db_meeting)
    await db.flush()
    await db.commit()
    return {"detail": "Meeting deleted successfully"}

async def get_camera_for_meeting(db: AsyncSession, meeting_id: int):
    db_meeting = await _get_meeting_or_404(db, meeting_id)
    return db_meeting.connected_cameras

async def get_all_attendees_for_meeting(
    db: AsyncSession,
    meeting_id: int,
    skip: int = 0,
    limit: int = 100,
    search: Optional[str] = None
) -> List[dict]:
    
    await _get_meeting_or_404(db, meeting_id)

    base_stmt = (
        select(MeetingAttendee)
        .join(MeetingAttendee.delegate)
        .where(MeetingAttendee.meeting_id == meeting_id)
    )

    if search:
        normalize_search_term = normalize_search_string(search)
        search_term = f"%{normalize_search_term}%"
        base_stmt = base_stmt.join(MeetingAttendee.delegate).where(
            func.lower(func.unaccent(Delegate.full_name)).ilike(search_term)
        )

    count_stmt = select(func.count()).select_from(base_stmt.subquery())
    total_count = (await db.execute(count_stmt)).scalar_one()

    paginated_stmt = (
        base_stmt
        .order_by(Delegate.full_name)
        .offset(skip)
        .limit(limit)
        .options(
            joinedload(MeetingAttendee.delegate).joinedload(Delegate.department)
        )
    )

    # delegates were invited
    attendees = (await db.execute(paginated_stmt)).scalars().all()

    attended_ids_stmt = select(distinct(AttendanceLog.delegate_id)).where(AttendanceLog.meeting_id == meeting_id)
    attended_ids = set((await db.execute(attended_ids_stmt)).scalars().all())

    processed_items = []
    for att in attendees:
        delegate = att.delegate
        delegate.attended = delegate.id in attended_ids
        d_resp = delegate_schema.DelegateResponse.model_validate(delegate)
        processed_items.append(d_resp)
    
    return {
        "items": processed_items,
        "total": total_count
    }

async def end_meeting_now(db: AsyncSession, meeting_id: int) -> Meeting:
    db_meeting = await _get_meeting_or_404(db=db, meeting_id=meeting_id)
    if db_meeting.status == MeetingStatus.FINISHED:
         raise HTTPException(status_code=400, detail="Meeting already finished")
    
    now_utc = datetime.now(timezone.utc)
    db_meeting.end_time = now_utc
    db_meeting.status = MeetingStatus.FINISHED

    db.add(db_meeting)
    await db.commit()
    await db.refresh(db_meeting)

    return db_meeting


VN_TZ = pytz.timezone('Asia/Ho_Chi_Minh')
UTC_TZ = pytz.utc

async def count_meeting_dashboard(db: AsyncSession):
    now_vn = datetime.now(VN_TZ)
    start_of_day_vn = datetime.combine(now_vn.date(), time.min).replace(tzinfo=VN_TZ)
    end_of_day_vn = datetime.combine(now_vn.date(), time.max).replace(tzinfo=VN_TZ)

    start_utc = start_of_day_vn.astimezone(UTC_TZ)
    end_utc = end_of_day_vn.astimezone(UTC_TZ)

    stmt = select(
        func.count(Meeting.id).label("total_today"),
        func.count(Meeting.id).filter(Meeting.status == MeetingStatus.ONGOING).label("ongoing"),
    ).where(
        and_(
            Meeting.start_time >= start_utc,
            Meeting.end_time <= end_utc
        )
    )

    result = (await db.execute(stmt)).one()

    return {
        "total": result.total_today or 0,
        "ongoing": result.ongoing or 0,
    }


async def get_meeting_dashboard_detail(
    db: AsyncSession,
    meeting_id: int,
    filter_status: Optional[str] = None, # PRESENT or ABSENT
    skip: int = 0,
    limit: int = 100,
):
    stmt_meeting = (
        select(Meeting)
        .where(Meeting.id == meeting_id)
        .options(selectinload(Meeting.connected_cameras))
    )

    db_meeting = (await db.execute(stmt_meeting)).scalar_one_or_none()

    if not db_meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")

    # Join MeetingAttendee -> AttendanceLog (Left Join để biết ai chưa đến)
    stats_stmt = (
        select(
            func.count(MeetingAttendee.id).label("total_invited"),
            func.sum(case((MeetingAttendee.registered_meal == True, 1), else_=0)).label("total_meals"),
            func.count(distinct(AttendanceLog.delegate_id)).label("total_present")
        )
        .select_from(MeetingAttendee)
        .outerjoin(
            AttendanceLog,
            and_(
                MeetingAttendee.meeting_id == AttendanceLog.meeting_id,
                MeetingAttendee.delegate_id == AttendanceLog.delegate_id
            )
        )
        .where(MeetingAttendee.meeting_id == meeting_id)
    )

    base_list_stmt = (
        select(
            Delegate.id, 
            Delegate.full_name,
            Delegate.position,
            Delegate.avatar_url,
            Department.name.label("department_name"),
            MeetingAttendee.registered_meal,
            func.min(AttendanceLog.check_in_time).label("check_in_time")
        )
        .select_from(MeetingAttendee)
        .join(Delegate, MeetingAttendee.delegate_id == Delegate.id)
        .outerjoin(Department, Delegate.department_id == Department.id)
        .outerjoin(
            AttendanceLog,
            and_(
                MeetingAttendee.meeting_id == AttendanceLog.meeting_id,
                MeetingAttendee.delegate_id == AttendanceLog.delegate_id
            )
        )
        .where(MeetingAttendee.meeting_id == meeting_id)
        .group_by(
            Delegate.id, 
            Delegate.full_name, 
            Delegate.position, 
            Delegate.avatar_url,
            Department.name,
            MeetingAttendee.registered_meal
        )
    )

    if filter_status == "PRESENT":
        base_list_stmt = base_list_stmt.having(func.min(AttendanceLog.check_in_time).is_not(None))
        base_list_stmt = base_list_stmt.order_by(desc("check_in_time"))
    elif filter_status == "ABSENT":
        base_list_stmt = base_list_stmt.having(func.min(AttendanceLog.check_in_time).is_(None))
        base_list_stmt = base_list_stmt.order_by(Delegate.full_name)
    else:
        base_list_stmt = base_list_stmt.order_by(Delegate.full_name)

    count_stmt = select(func.count()).select_from(base_list_stmt.subquery())

    data_stmt = base_list_stmt.offset(skip).limit(limit)

    results = await asyncio.gather(
        db.execute(stats_stmt),
        db.scalar(count_stmt),
        db.execute(data_stmt)
    )

    stats_result = results[0].one()
    total_items = results[1] or 0
    attendees_data = results[2].all()

    total_invited = stats_result.total_invited or 0
    total_present = stats_result.total_present or 0
    total_meals = stats_result.total_meals or 0
    total_absent = total_invited - total_present
    rate = round((total_present / total_invited * 100), 2) if total_invited > 0 else 0.0

    attendee_list = []
    for row in attendees_data:
        status_str = "PRESENT" if row.check_in_time else "ABSENT"
        attendee_list.append({
            "id": row.id,
            "full_name": row.full_name,
            "position": row.position,
            "avatar_url": row.avatar_url,
            "department_name": row.department_name,
            "status": status_str,
            "check_in_time": row.check_in_time,
            "registered_meal": row.registered_meal
        })

    return meeting_schema.MeetingDashboardDetailResponse(
        id=db_meeting.id,
        name=db_meeting.name,
        meeting_code=db_meeting.meeting_code,
        status=db_meeting.status,
        start_time=db_meeting.start_time,
        end_time=db_meeting.end_time,
        person_in_charge=db_meeting.person_in_charge,
        notes=db_meeting.notes,

        connected_cameras=db_meeting.connected_cameras,

        stats={
            "total_invited": total_invited,
            "total_present": total_present,
            "total_absent": total_absent,
            "total_meals": total_meals,
            "checkin_rate": rate
        },

        attendees={
            "items": attendee_list,
            "total": total_items
        },
        documents=[]
    )

async def remove_attendeess_from_meeting(
    db: AsyncSession,
    meeting_id: int,
    remove_data: meeting_schema.MeetingInviteRequest
):
    if not remove_data.delegate_ids:
        return {"detail": "No delegates seleted to remove."}
    
    await _get_meeting_or_404(db, meeting_id)

    stmt = (
        delete(MeetingAttendee)
        .where(
            MeetingAttendee.meeting_id == meeting_id,
            MeetingAttendee.delegate_id.in_(remove_data.delegate_ids)
        )
    )

    result = await db.execute(stmt);
    await db.commit()

    return {
        "removed_count": result.rowcount,
        "detail": f"Successfully removed {result.rowcount} delegates from meeting."
    }