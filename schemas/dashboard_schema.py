from pydantic import BaseModel, ConfigDict

class DashboardStatisticsResponse(BaseModel):
    total_delegates: int
    total_departments: int
    total_meetings: int
    previous_month_delegates: int
    previous_month_meetings: int

    model_config = ConfigDict(from_attributes=True)

class CheckinRatioResponse(BaseModel):
    checked_in: int
    total_invited: int
    ratio_percent: float

    model_config = ConfigDict(from_attributes=True)    

class MeetingToday(BaseModel):
    total: int
    ongoing: int

    model_config = ConfigDict(from_attributes=True)
    
class DashboardFullResponse(BaseModel):
    total_delegates: int
    meeting_today: MeetingToday
    checkin_stats: CheckinRatioResponse

    model_config = ConfigDict(from_attributes=True)
