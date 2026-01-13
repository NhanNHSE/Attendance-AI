import asyncio
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional
from api import deps
from schemas.dashboard_schema import DashboardStatisticsResponse, CheckinRatioResponse, DashboardFullResponse
from services import delegate_service, meeting_service, dashboard_service
from db.models.auth_model import Admin

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])

@router.get("/overview", response_model=DashboardFullResponse)
async def get_dashboard_overview(
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    results = await asyncio.gather(
        delegate_service.count_total_delegates(db),
        meeting_service.count_meeting_dashboard(db),
        dashboard_service.get_checkin_ratio(db)
    )

    total_delegates, meeting_stats, checkin_stats = results

    return {
        "total_delegates": total_delegates,
        "meeting_today": {
            "total": meeting_stats["total"],
            "ongoing": meeting_stats["ongoing"]
        },
        "checkin_stats": checkin_stats
    }

@router.get("/statistics", response_model=DashboardStatisticsResponse)
async def dashboard_statistics(
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await dashboard_service.get_dashboard_statistics(db=db)

@router.get("/checkin-ratio", response_model=CheckinRatioResponse)
async def check_in_ratio(
    year: Optional[int] = None,
    month: Optional[int] = None,
    db: AsyncSession = Depends(deps.get_db),
    current_admin: Admin = Depends(deps.get_current_admin)
):
    return await dashboard_service.get_checkin_ratio(db=db, year=year, month=month)