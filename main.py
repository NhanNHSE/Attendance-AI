import uvicorn
import asyncio
from fastapi import FastAPI
from contextlib import asynccontextmanager
import httpx
from services.registration_worker import start_registration_worker
from services.control_worker import start_control_worker
from services.camera_manager import camera_manager
from api.v1 import stream
from core.config import settings
from logger import logger

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 AI Edge System Initializing...")

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(f"{settings.BACKEND_URL}/cameras/active")
            if response.status_code == 200:
                active_cameras = response.json()
                for cam in active_cameras:
                    await camera_manager.start_camera(cam['id'], cam['url'])
    except Exception as e:
        logger.error(f"⚠️ Could not sync active cameras on startup: {e}")

    reg_task = asyncio.create_task(start_registration_worker())
    control_task = asyncio.create_task(start_control_worker())

    yield

    logger.info("🛑 Shutting down AI Edge...")
    reg_task.cancel()
    control_task.cancel()

app = FastAPI(title="iCare AI Edge Engine", lifespan=lifespan)

app.include_router(stream.router)

@app.get("status")
async def get_status():
     return {
        "active_workers": list(camera_manager.workers.keys()),
        "status": "healthy"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)