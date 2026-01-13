import uvicorn
from fastapi import FastAPI
from core.socket_manager import socket_app, sio
from fastapi.middleware.cors import CORSMiddleware
from api.routers import (
    delegates,
    department,
    meetings,
    attendance,
    reports,
    auth,
    admins,
    cameras,
    dashboard,
    # room,
    system,
    stream
)

app = FastAPI(
    title="AI Attendance System API",
    description="API cho hệ thống điểm danh đại biểu bằng AI",
    version="1.0.0"
)

# CORS configuration: Allow all 192.168.1.x addresses and localhost on port 3000

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|192\.168\.1\.\d+):3000",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(delegates.router,  prefix="/api/v1")
app.include_router(department.router, prefix="/api/v1")
app.include_router(meetings.router,   prefix="/api/v1")
app.include_router(attendance.router, prefix="/api/v1")
app.include_router(reports.router,    prefix="/api/v1")
app.include_router(auth.router,       prefix="/api/v1")
app.include_router(admins.router,     prefix="/api/v1")
app.include_router(cameras.router,    prefix="/api/v1")
app.include_router(dashboard.router,  prefix="/api/v1")
# app.include_router(room.router,       prefix="/api/v1")
app.include_router(system.router,     prefix="/api/v1")
app.include_router(stream.router,     prefix="/api/v1")

app.mount('/socket.io', app=socket_app)
app.state.sio = sio

@app.get("/")
def read_root():
    return {"message": "Welcome to the AI Attendance System API"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)