import pandas as pd
import asyncio
import pytz
from io import BytesIO
from datetime import date, datetime, time, timedelta
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import func, select, case, and_
from sqlalchemy.orm import aliased

from typing import List

from db.models.delegate_model import Delegate, Department
from db.models.meeting_model import Meeting, MeetingAttendee
from db.models.attendance_log_model import AttendanceLog
from schemas.report_schema import DailySummaryResponse

from logger import logger

VN_TZ = pytz.timezone('Asia/Ho_Chi_Minh')
UTC_TZ = pytz.utc

async def get_attendance_report(
    db: AsyncSession, 
    meeting_id: int
):
    stmt_details = (
        select(
            Delegate.full_name,
            Delegate.delegate_code,
            Department.name.label("department_name"),
            MeetingAttendee.is_meal_consumed,
            AttendanceLog.check_in_time
        ).select_from(
            MeetingAttendee
        ).join(
            Delegate, MeetingAttendee.delegate_id == Delegate.id
        ).join(
            Department, Delegate.department_id == Department.id
        ).outerjoin( # left join
            AttendanceLog,
            (MeetingAttendee.delegate_id == AttendanceLog.delegate_id) &
            (MeetingAttendee.meeting_id == AttendanceLog.meeting_id)
        ).where(
            MeetingAttendee.meeting_id == meeting_id
        ).order_by(Delegate.full_name)
    )

    stmt_stats = (
        select(
            func.count(MeetingAttendee.id).label("total_invites"),
            func.count(func.distinct(AttendanceLog.delegate_id)).label("total_checked_in"),
            func.sum(case((MeetingAttendee.registered_meal == True, 1), else_=0)).label("total_meals_registered"),
            func.sum(case((MeetingAttendee.is_meal_consumed == True, 1), else_=0)).label("total_meals_consumed")
        )
        .select_from(MeetingAttendee)
        .outerjoin(
            AttendanceLog,
            and_(
                MeetingAttendee.delegate_id == AttendanceLog.delegate_id,
                MeetingAttendee.meeting_id == AttendanceLog.meeting_id
            )
        )
        .where(MeetingAttendee.meeting_id == meeting_id)
    )

    results = await asyncio.gather(
        db.execute(stmt_details),
        db.execute(stmt_stats)
    )

    details_result = results[0]
    stats_result = results[1]


    report_data = details_result.mappings().all()
    stats_row = stats_result.one()

    return {
        "statistics": {
            "total_invites": stats_row.total_invites or 0,
            "total_checked_in": stats_row.total_checked_in or 0,
            "total_meals": stats_row.total_meals_registered or 0, 
            "total_meals_consumed": stats_row.total_meals_consumed or 0
        },
        "details": report_data
    }


def _generate_excel_file(report_details: List[dict], statistics: dict) -> BytesIO:
    if not report_details:
        df = pd.DataFrame(columns=["STT", "Mã ĐB", "Họ và tên", "Đơn vị", "Thời gian Check-in", "Đăng ký ăn", "Trạng thái"])
    else:
        df = pd.DataFrame(report_details)

        df.rename(columns={
            "full_name": "Họ và tên",
            "delegate_code": "Mã ĐB",
            "department_name": "Đơn vị",
        }, inplace=True)

        def format_time(t):
            if pd.isnull(t): return ""
            # Nếu t là naive datetime (không có tz), assume là UTC
            if t.tzinfo is None:
                t = pytz.utc.localize(t)
            return t.astimezone(VN_TZ).strftime('%H:%M:%S %d/%m/%Y')

        df['Thời gian Check-in'] = df['check_in_time'].apply(format_time)
        
        df['Đăng ký ăn'] = df['registered_meal'].map({True: 'Có', False: ''})
        
        df['Trạng thái'] = df['check_in_time'].apply(lambda x: 'Có mặt' if pd.notnull(x) else 'Vắng mặt')

        df.insert(0, 'STT', range(1, len(df) + 1))

        df = df[["STT", "Mã ĐB", "Họ và tên", "Đơn vị", "Thời gian Check-in", "Đăng ký ăn", "Trạng thái"]]

    output = BytesIO()
     # Ghi vào bộ nhớ đệm (buffer)
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        sheet_name = "BaoCaoDiemDanh"
        df.to_excel(writer, index=False, sheet_name=sheet_name, startrow=4)

        worksheet = writer.sheets[sheet_name]

        stats = statistics
        total_inv = stats.get('total_invites', 0)
        total_chk = stats.get('total_checked_in', 0)
        total_meal = stats.get('total_meals', 0)

        checkin_rate = f"{total_chk}/{total_inv} ({round(total_chk/total_inv*100, 1)}%)" if total_inv > 0 else "0/0"

        # Ghi thông tin thống kê vào các ô đầu tiên
        worksheet['A1'] = "BÁO CÁO ĐIỂM DANH ĐẠI BIỂU"
        worksheet['A1'].font = pd.io.excel.ExcelWriter.check_scale(None)

        worksheet['A2'] = f"Tổng mời: {total_inv}"
        worksheet['C2'] = f"Đã điểm danh: {total_chk}"
        worksheet['E2'] = f"Tỷ lệ: {checkin_rate}"
        worksheet['A3'] = f"Tổng suất ăn đăng ký: {total_meal}"

        for column in worksheet.columns:
            column_letter = column[0].column_letter
            max_length = 0
            for cell in column:
                try:
                    if cell.value:
                        max_length = max(max_length, len(str(cell.value)))
                except:
                    pass
            adjusted_width = (max_length + 2)
            worksheet.column_dimensions[column_letter].width = adjusted_width

    output.seek(0)
    return output

async def export_attendance_report(
    db: AsyncSession, 
    meeting_id: int
): 
    report = await get_attendance_report(db, meeting_id)

    loop = asyncio.get_running_loop()

    excel_file_buffer = await loop.run_in_executor(
        None,
        _generate_excel_file,
        report['details'],
        report['statistics']
    )
    return excel_file_buffer

async def get_daily_summary(db: AsyncSession, target_date: date) -> DailySummaryResponse:
    vn_start_dt = datetime.combine(target_date, time.min).replace(tzinfo=VN_TZ)
    vn_end_dt = datetime.combine(target_date, time.max).replace(tzinfo=VN_TZ)

    # Convert sang UTC để query DB
    utc_start = vn_start_dt.astimezone(UTC_TZ)
    utc_end = vn_end_dt.astimezone(UTC_TZ)

    stmt = (
        select(
            func.count(AttendanceLog.id).label("total_checked_in"),
            func.count(case((MeetingAttendee.registered_meal == True, 1))).label("total_meals")
        )
        .select_from(AttendanceLog)
        .join(Meeting, AttendanceLog.meeting_id == Meeting.id)
        .join(
            MeetingAttendee,
            and_(
                AttendanceLog.meeting_id == MeetingAttendee.meeting_id,
                AttendanceLog.delegate_id == MeetingAttendee.delegate_id
            )
        )
        .where(
            and_(
                Meeting.start_time >= utc_start,
                Meeting.start_time <= utc_end
            )
        )
    )

    result = (await db.execute(stmt)).first()

    return {
        "date": target_date,
        "total_checked_in": result.total_checked_in or 0,
        "total_meals": result.total_meals or 0
    }