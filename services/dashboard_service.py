from typing import Optional
from datetime import datetime, time
from dateutil.relativedelta import relativedelta
from sqlalchemy import select, func, and_
from sqlalchemy.ext.asyncio import AsyncSession
import asyncio

from db.models.delegate_model import Delegate, Department
from db.models.meeting_model import Meeting, MeetingAttendee
from db.models.attendance_log_model import AttendanceLog

async def get_dashboard_statistics(db: AsyncSession):
    now = datetime.now()

    this_month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    prev_month_start = this_month_start - relativedelta(months=1)

    total_delegates_stmt = select(func.count(Delegate.id))
    total_departments_stmt = select(func.count(Department.id))
    total_meetings_stmt = select(func.count(Meeting.id))

    prev_month_delegates_stmt = select(func.count(Delegate.id)).where(
       and_(
           Delegate.created_at >= prev_month_start,
           Delegate.created_at < this_month_start
       )
    )

    prev_month_meetings_stmt = select(func.count(Meeting.id)).where(
        and_(
            Meeting.start_time >= prev_month_start,
            Meeting.start_time < this_month_start
        )
    )
    
    results = await asyncio.gather(
        db.scalar(total_delegates_stmt),
        db.scalar(total_departments_stmt),
        db.scalar(total_meetings_stmt),
        db.scalar(prev_month_delegates_stmt),
        db.scalar(prev_month_meetings_stmt)
    )

    (
        total_delegates, 
        total_departments, 
        total_meetings, 
        prev_month_delegates, 
        prev_month_meetings
    ) = results

    return {
        "total_delegates": total_delegates or 0,
        "total_departments": total_departments or 0,
        "total_meetings": total_meetings or 0,
        "previous_month_delegates": prev_month_delegates or 0,
        "previous_month_meetings": prev_month_meetings,
    }

async def get_checkin_ratio(
    db: AsyncSession, 
    year: Optional[int] = None, 
    month: Optional[int] = None
):
    now = datetime.now()

    if year is None:
        year = now.year

    if month is None:
        month = now.month

    
    start_date = datetime(year, month, 1)
    end_date = start_date + relativedelta(months=1)
    
    total_invited_stmt = (
        select(func.count(MeetingAttendee.id))
        .join(Meeting, Meeting.id == MeetingAttendee.meeting_id)
        .where(
            and_(
                Meeting.start_time >= start_date,
                Meeting.start_time < end_date  
            )
        )
    )


    checked_in_stmt = (
        select(func.count(func.distinct(AttendanceLog.meeting_id, AttendanceLog.delegate_id)))
        .select_from(AttendanceLog)
        .join(Meeting, Meeting.id == AttendanceLog.meeting_id)
        .where(
            and_(
                Meeting.start_time >= start_date,
                Meeting.start_time < end_date,
                AttendanceLog.delegate_id.is_not(None) # Loại bỏ người lạ (Unknown)
            )
        )
    )

    results = await asyncio.gather(
        db.scalar(total_invited_stmt),
        db.scalar(checked_in_stmt)
    )

    total_invited, checked_in = results
    ratio = 0.0
    if total_invited > 0:
        ratio = round((checked_in / total_invited) * 100, 2)

    return {
        "checked_in": checked_in or 0, 
        "total_invited": total_invited or 0,
        "ratio_percent": ratio
    }


async def get_detail_meeting(db: AsyncSession, meeting_id: int):
    stmt = (
        select(
            Delegate,
            func.count(MeetingAttendee.id).filter(MeetingAttendee.registered_meal == True).label("total_meals")
        )
        .join(MeetingAttendee, MeetingAttendee.delegate_id == Delegate.id)
        .where(MeetingAttendee.meeting_id == meeting_id)
    )

    result = (await db.execute(stmt)).one()
    total_delegates = result.Delegate
    total_meals = result.total_meals

    checked_in = [delegate for delegate in total_delegates if delegate.attended]
    not_checked_in = total_delegates - checked_in
    
    return {
        "checked_in": checked_in,
        "not_checked_in": not_checked_in,
        "total_meals": total_meals
    }
