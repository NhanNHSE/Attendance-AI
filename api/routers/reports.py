from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from datetime import date

from starlette.responses import StreamingResponse
from services import report_service
from schemas.report_schema import DailySummaryResponse
from db.models.auth_model import Admin
from api import deps

router = APIRouter(prefix="/reports", tags=["Reports"])

@router.get("/attendance/{meeting_id}")
async def get_report(
    meeting_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await report_service.get_attendance_report(db=db, meeting_id=meeting_id)

@router.get("/attendance/{meeting_id}/export")
async def export_report_to_excel(
    meeting_id: int, 
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    excel_file = await report_service.export_attendance_report(db=db, meeting_id=meeting_id)

    return StreamingResponse(
        excel_file,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename=bao_cao_diem_danh_{meeting_id}.xlsx"}
    )

@router.get("/summary/daily", response_model=DailySummaryResponse,
    summary="Lấy tổng hợp điểm danh và suất ăn trong một ngày"
)
async def get_daily_summary_endpoint(
    target_date: date = Query(default_factory=date.today),
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await report_service.get_daily_summary(db=db, target_date=target_date)
