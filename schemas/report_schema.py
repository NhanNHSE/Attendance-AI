from pydantic import BaseModel, ConfigDict
from typing import List, Optional
from datetime import datetime, date

class ReportDetailRow(BaseModel):
    full_name: str
    delegate_code: Optional[str] = None
    department_name: Optional[str] = None
    check_in_time: Optional[datetime] = None
    registered_meal: bool = False
    is_meal_consumed: bool = False
    
    model_config = ConfigDict(from_attributes=True)

class ReportStatistics(BaseModel):
    total_invites: int
    total_checked_in: int
    total_meals: int 
    total_meals_consumed: int

class AttendanceReportResponse(BaseModel):
    statistics: ReportStatistics
    details: List[ReportDetailRow]

class DailySummaryResponse(BaseModel):
    date: date
    total_checked_in: int
    total_meals: int

    model_config = ConfigDict(from_attributes=True)