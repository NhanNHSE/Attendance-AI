import uvicorn
import asyncio
from fastapi import FastAPI
from contextlib import asynccontextmanager
import httpx
from core.clients import init_infrastructure, HTTP_CLIENT, redis_client
from services.registration_worker import start_registration_worker
from services.control_worker import start_control_worker
from services.camera_manager import camera_manager
from services.verification_worker import start_verification_worker
from services.ai_service import engine
from api.v1 import stream
from core.config import settings
from logger import logger

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 AI Edge System Initializing...")
    engine.init_models()
    await init_infrastructure()
    try:
        response = await HTTP_CLIENT.get("{}/cameras/active".format(settings.BACKEND_URL.rstrip("/")))
        if response.status_code == 200:
            data = response.json()
            meeting_id = data.get("meeting_id")
            cameras = data.get("cameras", [])

            for cam in cameras:
                await camera_manager.start_camera(cam['id'], cam['url'])

            if meeting_id:
                # Bọc task để bắt lỗi nếu task crash
                async def wrapped_recorder():
                    try:
                        await camera_manager.start_audio(meeting_id)
                    except Exception as e:
                        logger.error(f"❌ BACKGROUND TASK CRASHED: {e}")

                asyncio.create_task(wrapped_recorder())
    except Exception as e:
        logger.error(f"⚠️ Could not sync active cameras on startup: {e}")

    background_tasks = {
        "registration": asyncio.create_task(start_registration_worker()),
        "control": asyncio.create_task(start_control_worker()),
        "verification": asyncio.create_task(start_verification_worker())
    }

    logger.info("📡 Background Workers are now online.")

    yield

    logger.info("🛑 Shutting down AI Edge...")
    
    for name, task in background_tasks.items():
        logger.info("Stopping {} worker...".format(name))
        task.cancel()

    await asyncio.gather(*background_tasks.values(), return_exceptions=True)

    for cam_id in list(camera_manager.workers.keys()):
        await camera_manager.stop_camera(cam_id)

    for mid in list(camera_manager.audio_tasks.keys()):
        await camera_manager.stop_audio(mid)

    await redis_client.close()
    await HTTP_CLIENT.close()
    logger.info("🔌 All connections closed. AI Edge is offline.")


app = FastAPI(title="iCare AI Edge Engine", lifespan=lifespan)

app.include_router(stream.router)

@app.get("/status")
async def get_status():
     return {
        "active_workers": list(camera_manager.workers.keys()),
        "status": "healthy"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)